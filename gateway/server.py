"""Stdlib-only OpenAI-compatible inference gateway with auth, quotas, thinking policy, and metering."""

import argparse
from http.client import HTTPConnection, HTTPSConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import signal
import sys
import time
from urllib.parse import parse_qs, urlparse
import uuid

from gateway.config import ApiKeyPolicy, GatewayConfig, ModelRoute, load_config
from gateway.ledger import UsageLedger
from gateway.limiter import AdmissionController, AdmissionError
from gateway.metrics import GatewayMetrics


MAX_REQUEST_BYTES = 4 * 1024 * 1024


def _open_connection(base_url: str, timeout: float):
    parsed = urlparse(base_url)
    if parsed.scheme == "https":
        return HTTPSConnection(parsed.hostname, parsed.port or 443, timeout=timeout), parsed.path.rstrip("/")
    return HTTPConnection(parsed.hostname, parsed.port or 80, timeout=timeout), parsed.path.rstrip("/")


def probe_upstream_health(base_url: str, timeout: float = 3.0) -> bool:
    conn, base_path = _open_connection(base_url, timeout)
    try:
        conn.request("GET", f"{base_path}/health")
        resp = conn.getresponse()
        resp.read()
        return resp.status == 200
    except OSError:
        return False
    finally:
        conn.close()


def apply_request_policies(payload: dict, route: ModelRoute, endpoint: str) -> tuple[dict, bool]:
    out = dict(payload)
    out["model"] = route.upstream_model
    thinking_enabled = route.default_enable_thinking
    if endpoint == "/v1/chat/completions":
        kwargs = dict(out.get("chat_template_kwargs") or {})
        if "enable_thinking" in kwargs:
            requested = bool(kwargs["enable_thinking"])
            thinking_enabled = requested if route.allow_thinking_override else route.default_enable_thinking
        kwargs["enable_thinking"] = thinking_enabled
        out["chat_template_kwargs"] = kwargs
    cap = route.thinking_max_tokens_cap if thinking_enabled else route.max_tokens_cap
    for field in ("max_tokens", "max_completion_tokens"):
        if out.get(field) is not None:
            out[field] = min(int(out[field]), cap)
    if out.get("max_tokens") is None and out.get("max_completion_tokens") is None:
        out["max_tokens"] = cap
    if out.get("stream"):
        stream_opts = dict(out.get("stream_options") or {})
        stream_opts["include_usage"] = True
        out["stream_options"] = stream_opts
    return out, thinking_enabled


def estimate_cost_usd(route: ModelRoute, input_tokens: int, output_tokens: int) -> float:
    return (
        (input_tokens / 1_000_000.0) * route.cost_per_million_input_tokens_usd
        + (output_tokens / 1_000_000.0) * route.cost_per_million_output_tokens_usd
    )


def chunk_has_output_token(chunk: dict) -> bool:
    for choice in chunk.get("choices") or []:
        if choice.get("token_ids"):
            return True
        delta = choice.get("delta") or {}
        if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
            return True
        if choice.get("text"):
            return True
    return False


class GatewayRuntime:
    def __init__(self, config: GatewayConfig):
        self.config = config
        self.ledger = UsageLedger(config.db_path)
        self.admission = AdmissionController(global_max_concurrent=config.global_max_concurrent)
        self.metrics = GatewayMetrics()

    def close(self):
        self.ledger.close()


class GatewayServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, handler_class, runtime: GatewayRuntime):
        self.runtime = runtime
        super().__init__(server_address, handler_class)


class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        # Keep stdout clean and never log request payloads or authorization headers.
        return

    @property
    def runtime(self) -> GatewayRuntime:
        return self.server.runtime  # type: ignore[attr-defined]

    def _bearer_token(self) -> str | None:
        header = self.headers.get("Authorization", "")
        if header.startswith("Bearer "):
            return header[7:].strip()
        return None

    def _authenticate(self) -> ApiKeyPolicy | None:
        return self.runtime.config.authenticate(self._bearer_token())

    def _send_json(self, status: int, data: dict, *, request_id: str, extra_headers: dict | None = None):
        body = (json.dumps(data) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Request-Id", request_id)
        for key, value in (extra_headers or {}).items():
            self.send_header(key, str(value))
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, status: int, message: str, error_type: str, *, request_id: str, extra_headers: dict | None = None):
        self._send_json(
            status,
            {"error": {"message": message, "type": error_type, "code": status}},
            request_id=request_id,
            extra_headers=extra_headers,
        )

    def do_GET(self):
        request_id = uuid.uuid4().hex[:16]
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/healthz":
            self._send_json(200, {"status": "ok"}, request_id=request_id)
            return

        if path == "/readyz":
            upstreams = sorted({r.upstream_url for r in self.runtime.config.models.values()})
            status_map = {url: probe_upstream_health(url) for url in upstreams}
            ready = all(status_map.values())
            self._send_json(200 if ready else 503, {"ready": ready, "upstreams": status_map}, request_id=request_id)
            return

        if path == "/metrics":
            body = self.runtime.metrics.render_prometheus().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Request-Id", request_id)
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/v1/models":
            policy = self._authenticate()
            if not policy:
                self._send_error(401, "Invalid or missing API key.", "authentication_error", request_id=request_id)
                return
            data = [
                {
                    "id": route.name,
                    "object": "model",
                    "owned_by": "inference-lab",
                    "default_enable_thinking": route.default_enable_thinking,
                    "max_tokens_cap": route.max_tokens_cap,
                }
                for route in self.runtime.config.models.values()
            ]
            self._send_json(200, {"object": "list", "data": data}, request_id=request_id)
            return

        if path == "/admin/usage":
            policy = self._authenticate()
            if not policy:
                self._send_error(401, "Invalid or missing API key.", "authentication_error", request_id=request_id)
                return
            if policy.role != "admin":
                self._send_error(403, "Admin role required.", "permission_error", request_id=request_id)
                return
            qs = parse_qs(parsed.query)
            hours = float(qs.get("hours", ["24"])[0])
            user_filter = qs.get("user_id", [None])[0]
            self._send_json(200, self.runtime.ledger.summary(hours=hours, user_id=user_filter), request_id=request_id)
            return

        self._send_error(404, f"Unknown route: {path}", "not_found_error", request_id=request_id)

    def do_POST(self):
        request_id = uuid.uuid4().hex[:16]
        path = urlparse(self.path).path
        if path not in ("/v1/chat/completions", "/v1/completions"):
            self._send_error(404, f"Unknown route: {path}", "not_found_error", request_id=request_id)
            return

        policy = self._authenticate()
        if not policy:
            self._send_error(401, "Invalid or missing API key.", "authentication_error", request_id=request_id)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_error(400, "Invalid Content-Length header.", "invalid_request_error", request_id=request_id)
            return
        if length <= 0 or length > MAX_REQUEST_BYTES:
            self._send_error(413 if length > MAX_REQUEST_BYTES else 400, "Invalid request body size.", "invalid_request_error", request_id=request_id)
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_error(400, "Request body must be valid JSON.", "invalid_request_error", request_id=request_id)
            return

        model_name = payload.get("model")
        route = self.runtime.config.models.get(model_name)
        if not route:
            self._send_error(404, f"Unknown model: {model_name}", "not_found_error", request_id=request_id)
            return

        used_today = self.runtime.ledger.tokens_used_today(policy.user_id)
        if used_today >= policy.daily_token_quota:
            self.runtime.metrics.record_rejection(policy.user_id, "daily_quota", 429, model=route.name)
            self.runtime.ledger.record(
                request_id=request_id, user_id=policy.user_id, team=policy.team, model=route.name,
                endpoint=path, stream=bool(payload.get("stream")), thinking_enabled=False,
                status_code=429, error="daily_token_quota_exceeded",
            )
            self._send_error(429, f"Daily token quota exceeded ({policy.daily_token_quota} tokens).", "rate_limit_error", request_id=request_id)
            return

        try:
            admit_ctx = self.runtime.admission.admit(
                user_id=policy.user_id,
                rpm_limit=policy.rpm_limit,
                user_max_concurrent=policy.max_concurrent,
            )
            admit_ctx.__enter__()
        except AdmissionError as err:
            self.runtime.metrics.record_rejection(policy.user_id, err.reason, err.status_code, model=route.name)
            self.runtime.ledger.record(
                request_id=request_id, user_id=policy.user_id, team=policy.team, model=route.name,
                endpoint=path, stream=bool(payload.get("stream")), thinking_enabled=False,
                status_code=err.status_code, error=err.reason,
            )
            self._send_error(
                err.status_code, err.message, "rate_limit_error",
                request_id=request_id,
                extra_headers={"Retry-After": str(int(round(err.retry_after_seconds)))},
            )
            return

        self.runtime.metrics.inc_in_flight(route.name, 1)
        try:
            upstream_payload, thinking_enabled = apply_request_policies(payload, route, path)
            self._proxy_request(request_id, policy, route, path, upstream_payload, thinking_enabled)
        finally:
            self.runtime.metrics.inc_in_flight(route.name, -1)
            admit_ctx.__exit__(None, None, None)

    def _proxy_request(
        self, request_id: str, policy: ApiKeyPolicy, route: ModelRoute,
        endpoint: str, payload: dict, thinking_enabled: bool,
    ):
        is_stream = bool(payload.get("stream"))
        body_bytes = json.dumps(payload).encode("utf-8")
        started = time.perf_counter()
        conn, base_path = _open_connection(route.upstream_url, self.runtime.config.upstream_timeout_seconds)
        headers = {"Content-Type": "application/json"}
        if is_stream:
            headers["Accept"] = "text/event-stream"

        status_code = 502
        input_tokens = output_tokens = 0
        ttft_ms = e2e_ms = None
        error_text = None
        try:
            conn.request("POST", f"{base_path}{endpoint}", body=body_bytes, headers=headers)
            resp = conn.getresponse()
            status_code = resp.status
            if not is_stream or status_code != 200:
                resp_body = resp.read()
                e2e_ms = 1000.0 * (time.perf_counter() - started)
                ttft_ms = e2e_ms if status_code == 200 else None
                if status_code == 200:
                    try:
                        parsed_resp = json.loads(resp_body.decode("utf-8"))
                        usage = parsed_resp.get("usage") or {}
                        input_tokens = int(usage.get("prompt_tokens") or 0)
                        output_tokens = int(usage.get("completion_tokens") or 0)
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        pass
                else:
                    error_text = f"upstream_http_{status_code}"
                self.send_response(status_code)
                self.send_header("Content-Type", resp.getheader("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(resp_body)))
                self.send_header("X-Request-Id", request_id)
                self.send_header("X-Inference-Thinking", str(thinking_enabled).lower())
                self.end_headers()
                self.wfile.write(resp_body)
            else:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("X-Request-Id", request_id)
                self.send_header("X-Inference-Thinking", str(thinking_enabled).lower())
                self.end_headers()
                self.close_connection = True
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    now = time.perf_counter()
                    if line.startswith(b"data:"):
                        raw = line[5:].strip()
                        if raw and raw != b"[DONE]":
                            try:
                                chunk = json.loads(raw.decode("utf-8"))
                                if ttft_ms is None and chunk_has_output_token(chunk):
                                    ttft_ms = 1000.0 * (now - started)
                                usage = chunk.get("usage")
                                if usage:
                                    input_tokens = int(usage.get("prompt_tokens") or input_tokens)
                                    output_tokens = int(usage.get("completion_tokens") or output_tokens)
                            except (UnicodeDecodeError, json.JSONDecodeError):
                                pass
                    self.wfile.write(line)
                    self.wfile.flush()
                e2e_ms = 1000.0 * (time.perf_counter() - started)
        except OSError as exc:
            error_text = f"upstream_error: {exc}"
            e2e_ms = 1000.0 * (time.perf_counter() - started)
            try:
                self._send_error(502, f"Upstream inference engine unavailable: {exc}", "upstream_error", request_id=request_id)
            except OSError:
                pass
        finally:
            conn.close()
            meets_slo = (
                status_code == 200
                and ttft_ms is not None and ttft_ms <= self.runtime.config.ttft_slo_ms
                and e2e_ms is not None and e2e_ms <= self.runtime.config.e2e_slo_ms
            )
            cost_usd = estimate_cost_usd(route, input_tokens, output_tokens) if status_code == 200 else 0.0
            self.runtime.metrics.record_completion(
                model=route.name, user_id=policy.user_id, status_code=status_code,
                input_tokens=input_tokens, output_tokens=output_tokens,
                ttft_ms=ttft_ms, e2e_ms=e2e_ms, meets_slo=meets_slo, cost_usd=cost_usd,
            )
            self.runtime.ledger.record(
                request_id=request_id, user_id=policy.user_id, team=policy.team, model=route.name,
                endpoint=endpoint, stream=is_stream, thinking_enabled=thinking_enabled,
                status_code=status_code, input_tokens=input_tokens, output_tokens=output_tokens,
                ttft_ms=ttft_ms, e2e_ms=e2e_ms, meets_slo=meets_slo,
                estimated_cost_usd=cost_usd, error=error_text,
            )


def create_server(config: GatewayConfig) -> GatewayServer:
    runtime = GatewayRuntime(config)
    return GatewayServer((config.host, config.port), GatewayHandler, runtime)


def main():
    parser = argparse.ArgumentParser(description="Run the Inference Lab OpenAI-compatible pilot gateway.")
    parser.add_argument("--config", type=Path, required=True, help="Path to gateway JSON config.")
    parser.add_argument("--host", help="Optional host override.")
    parser.add_argument("--port", type=int, help="Optional port override.")
    args = parser.parse_args()
    cfg = load_config(args.config.resolve())
    if args.host or args.port:
        cfg = GatewayConfig(
            host=args.host or cfg.host, port=args.port or cfg.port,
            db_path=cfg.db_path, global_max_concurrent=cfg.global_max_concurrent,
            upstream_timeout_seconds=cfg.upstream_timeout_seconds,
            ttft_slo_ms=cfg.ttft_slo_ms, e2e_slo_ms=cfg.e2e_slo_ms,
            models=cfg.models, keys=cfg.keys,
        )
    server = create_server(cfg)

    def _shutdown(signum, frame):
        server.shutdown()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    print(f"Inference Lab gateway listening on http://{cfg.host}:{cfg.port} (models: {list(cfg.models)})", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        server.runtime.close()


if __name__ == "__main__":
    main()
