from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import time
import unittest

from gateway.config import GatewayConfig, hash_api_key, load_config
from gateway.limiter import AdmissionController, AdmissionError
from gateway.pilot_verify import http_json, run_pilot_checks, stream_chat_via_gateway
from gateway.server import apply_request_policies, create_server


ROOT = Path(__file__).resolve().parents[1]


class MockUpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    received_payloads: list[dict] = []

    def log_message(self, format, *args):
        return

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"OK")
            return
        if self.path == "/metrics":
            body = b'vllm:kv_cache_usage_perc{engine="0"} 0.12\n'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        MockUpstreamHandler.received_payloads.append(payload)
        thinking = bool((payload.get("chat_template_kwargs") or {}).get("enable_thinking"))
        answer = "37 * 43 = 1591." if not thinking else "<think>37*40=1480, 37*3=111</think>1591"
        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            chunks = [
                {"choices": [{"delta": {"content": answer[:8]}, "token_ids": [1, 2]}]},
                {"choices": [{"delta": {"content": answer[8:]}, "token_ids": [3, 4], "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 12 if thinking else 4}},
            ]
            for chunk in chunks:
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        resp = {
            "id": "cmpl-test",
            "choices": [{"message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 6},
        }
        body = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class GatewayTests(unittest.TestCase):
    def setUp(self):
        MockUpstreamHandler.received_payloads.clear()
        self.tmp = TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstreamHandler)
        self.up_port = self.upstream.server_address[1]
        self.up_thread = Thread(target=self.upstream.serve_forever, daemon=True)
        self.up_thread.start()

        self.admin_key = "test-admin-secret"
        self.user_key = "test-user-secret"
        self.limited_key = "test-limited-secret"
        self.quota_key = "test-quota-secret"
        cfg_path = self.dir / "gateway.json"
        cfg_path.write_text(json.dumps({
            "host": "127.0.0.1",
            "port": 0,
            "db_path": str(self.dir / "usage.db"),
            "global_max_concurrent": 32,
            "slo_targets": {"ttft_ms": 2000, "e2e_ms": 15000},
            "models": [
                {
                    "name": "qwen3-30b-a3b-awq",
                    "upstream_url": f"http://127.0.0.1:{self.up_port}",
                    "upstream_model": "qwen3-30b-a3b-awq",
                    "default_enable_thinking": False,
                    "allow_thinking_override": True,
                    "max_tokens_cap": 256,
                    "thinking_max_tokens_cap": 1024,
                },
                {
                    "name": "qwen3-30b-a3b-awq-thinking",
                    "upstream_url": f"http://127.0.0.1:{self.up_port}",
                    "upstream_model": "qwen3-30b-a3b-awq",
                    "default_enable_thinking": True,
                    "allow_thinking_override": True,
                    "max_tokens_cap": 256,
                    "thinking_max_tokens_cap": 1024,
                },
            ],
            "api_keys": [
                {"user_id": "admin", "team": "platform", "role": "admin", "key_sha256": hash_api_key(self.admin_key), "rpm_limit": 200, "max_concurrent": 32, "daily_token_quota": 100000},
                {"user_id": "alice", "team": "research", "role": "user", "key_sha256": hash_api_key(self.user_key), "rpm_limit": 30, "max_concurrent": 8, "daily_token_quota": 100000},
                {"user_id": "throttled", "team": "test", "role": "user", "key_sha256": hash_api_key(self.limited_key), "rpm_limit": 2, "max_concurrent": 4, "daily_token_quota": 100000},
                {"user_id": "tiny-quota", "team": "test", "role": "user", "key_sha256": hash_api_key(self.quota_key), "rpm_limit": 30, "max_concurrent": 4, "daily_token_quota": 20},
            ],
        }), encoding="utf-8")
        self.gw = create_server(load_config(cfg_path))
        self.gw_port = self.gw.server_address[1]
        self.gw_thread = Thread(target=self.gw.serve_forever, daemon=True)
        self.gw_thread.start()

    def tearDown(self):
        self.gw.shutdown()
        self.gw.server_close()
        self.gw.runtime.close()
        self.upstream.shutdown()
        self.upstream.server_close()
        self.tmp.cleanup()

    def test_full_pilot_verification_suite_passes_against_mock_upstream(self):
        report = run_pilot_checks(
            self.gw_port, self.up_port, self.dir,
            admin_key=self.admin_key, user_key=self.user_key, limited_key=self.limited_key, burst_size=6,
        )
        self.assertTrue(report["all_passed"])
        # Verify default non-thinking injection and max_tokens cap reached upstream
        non_thinking = [p for p in MockUpstreamHandler.received_payloads if p.get("chat_template_kwargs", {}).get("enable_thinking") is False]
        thinking = [p for p in MockUpstreamHandler.received_payloads if p.get("chat_template_kwargs", {}).get("enable_thinking") is True]
        self.assertGreaterEqual(len(non_thinking), 2)
        self.assertEqual(len(thinking), 1)
        self.assertTrue(all(p["stream_options"]["include_usage"] for p in MockUpstreamHandler.received_payloads if p.get("stream")))

    def test_daily_token_quota_enforcement(self):
        st1, _, _ = http_json(
            self.gw_port, "POST", "/v1/chat/completions", token=self.quota_key,
            payload={"model": "qwen3-30b-a3b-awq", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 9999},
        )
        self.assertEqual(st1, 200)
        # Mock returned 26 total tokens >= 20 daily quota, so next request must be rejected with 429
        st2, _, body2 = http_json(
            self.gw_port, "POST", "/v1/chat/completions", token=self.quota_key,
            payload={"model": "qwen3-30b-a3b-awq", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(st2, 429)
        self.assertIn("Daily token quota", body2["error"]["message"])
        # Also confirm max_tokens=9999 was clamped to 256
        self.assertEqual(MockUpstreamHandler.received_payloads[-1]["max_tokens"], 256)

    def test_admission_controller_global_cap(self):
        ctrl = AdmissionController(global_max_concurrent=1)
        with ctrl.admit(user_id="u1", rpm_limit=10, user_max_concurrent=2):
            with self.assertRaises(AdmissionError) as ctx:
                with ctrl.admit(user_id="u2", rpm_limit=10, user_max_concurrent=2):
                    pass
            self.assertEqual(ctx.exception.status_code, 503)
            self.assertEqual(ctx.exception.reason, "global_concurrency")

    def test_static_configs_and_notebook_10_sync(self):
        json.loads((ROOT / "gateway/pilot_config.example.json").read_text(encoding="utf-8"))
        dash = json.loads((ROOT / "monitoring/grafana_dashboard.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(dash["panels"]), 6)

        nb = json.loads((ROOT / "notebooks/10_Pilot_Stack_Colab_Test.ipynb").read_text(encoding="utf-8"))
        seen = set()
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            if src.startswith("%%writefile /content/inference-lab/"):
                header, body = src.split("\n", 1)
                rel = header.removeprefix("%%writefile /content/inference-lab/").strip()
                seen.add(rel)
                expected = (ROOT / rel).read_text(encoding="utf-8").strip()
                self.assertEqual(body.strip(), expected, f"Notebook 10 cell drift in {rel}")
                compile(body, rel, "exec")
            else:
                compile(src, f"nb10_cell_{idx}", "exec")
        self.assertIn("gateway/server.py", seen)
        self.assertIn("gateway/pilot_verify.py", seen)


if __name__ == "__main__":
    unittest.main()
