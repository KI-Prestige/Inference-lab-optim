"""End-to-end live verification of the Phase 7 pilot stack (tuned vLLM 0.19.1 + gateway) on Colab L4."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPConnection
import json
from pathlib import Path
import secrets
from statistics import mean, median, quantiles
import sys
from threading import Thread
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
VLLM_DIR = ROOT / "engines" / "vllm"
if str(VLLM_DIR) not in sys.path:
    sys.path.insert(0, str(VLLM_DIR))

from gateway.config import hash_api_key, load_config
from gateway.server import create_server
from smoke_test import (
    SERVED_MODEL, available_port, experiment_parser, parse_experiment_args,
    run_experiment, save_json, serve_model,
)


def http_json(port: int, method: str, path: str, *, token: str | None = None, payload: dict | None = None, timeout: float = 120.0):
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(payload).encode("utf-8")
    try:
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = raw
        return resp.status, resp_headers, data
    finally:
        conn.close()


def stream_chat_via_gateway(port: int, token: str, payload: dict, timeout: float = 120.0):
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    body = json.dumps({**payload, "stream": True}).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Authorization": f"Bearer {token}",
    }
    started = time.perf_counter()
    ttft_ms = None
    content_parts = []
    usage = None
    done = False
    try:
        conn.request("POST", "/v1/chat/completions", body=body, headers=headers)
        resp = conn.getresponse()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        if resp.status != 200:
            return dict(status=resp.status, error=resp.read().decode("utf-8", errors="replace"))
        for line in resp:
            now = time.perf_counter()
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip().decode("utf-8")
            if raw == "[DONE]":
                done = True
                break
            chunk = json.loads(raw)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if ttft_ms is None:
                        ttft_ms = 1000.0 * (now - started)
                    content_parts.append(txt)
        e2e_ms = 1000.0 * (time.perf_counter() - started)
        return dict(
            status=200, done=done, headers=resp_headers,
            ttft_ms=ttft_ms, e2e_ms=e2e_ms,
            usage=usage or {}, text="".join(content_parts),
        )
    finally:
        conn.close()


def run_pilot_checks(gw_port: int, vllm_port: int, out: Path, *, admin_key: str, user_key: str, limited_key: str, burst_size: int = 16):
    checks = {}

    # 1. Health, readiness, and authentication
    st_h, _, body_h = http_json(gw_port, "GET", "/healthz")
    st_r, _, body_r = http_json(gw_port, "GET", "/readyz")
    st_unauth, _, _ = http_json(gw_port, "GET", "/v1/models")
    st_models, _, body_models = http_json(gw_port, "GET", "/v1/models", token=user_key)
    checks["health_and_auth"] = dict(
        passed=(st_h == 200 and st_r == 200 and st_unauth == 401 and st_models == 200),
        healthz=st_h, readyz=st_r, unauth_models=st_unauth, auth_models=st_models,
        model_ids=[m["id"] for m in body_models.get("data", [])] if isinstance(body_models, dict) else [],
    )
    if not checks["health_and_auth"]["passed"]:
        raise RuntimeError(f"Health/auth check failed: {checks['health_and_auth']}")

    # 2. Non-streamed chat completion (verifies default enable_thinking=False)
    t0 = time.perf_counter()
    st_ns, hdr_ns, body_ns = http_json(
        gw_port, "POST", "/v1/chat/completions", token=user_key,
        payload=dict(
            model=SERVED_MODEL,
            messages=[{"role": "user", "content": "Compute 37 * 43. Reply with the exact integer and one short sentence."}],
            max_tokens=128, temperature=0, seed=0,
        ),
    )
    ns_e2e_ms = 1000.0 * (time.perf_counter() - t0)
    ns_text = body_ns["choices"][0]["message"]["content"] if st_ns == 200 else ""
    checks["non_stream_default_fast"] = dict(
        passed=(st_ns == 200 and hdr_ns.get("x-inference-thinking") == "false" and "1591" in ns_text),
        status=st_ns, thinking_header=hdr_ns.get("x-inference-thinking"),
        e2e_ms=ns_e2e_ms, usage=body_ns.get("usage") if isinstance(body_ns, dict) else {},
        answer_preview=ns_text[:200],
    )

    # 3. Streamed SSE completion (verifies streaming + auto usage capture)
    st_res = stream_chat_via_gateway(
        gw_port, user_key,
        dict(
            model=SERVED_MODEL,
            messages=[{"role": "user", "content": "In two short sentences, explain why FP8 KV cache helps on an L4 GPU."}],
            max_tokens=128, temperature=0, seed=0,
        ),
    )
    checks["stream_sse_and_usage"] = dict(
        passed=(st_res["status"] == 200 and st_res["done"] and st_res["usage"].get("completion_tokens", 0) > 0),
        ttft_ms=st_res.get("ttft_ms"), e2e_ms=st_res.get("e2e_ms"),
        usage=st_res.get("usage"), thinking_header=(st_res.get("headers") or {}).get("x-inference-thinking"),
    )

    # 4. Explicit thinking alias check
    think_res = stream_chat_via_gateway(
        gw_port, user_key,
        dict(
            model=f"{SERVED_MODEL}-thinking",
            messages=[{"role": "user", "content": "Compute 37 * 43. Reply with the exact integer."}],
            max_tokens=768, temperature=0, seed=0,
        ),
    )
    checks["thinking_alias_opt_in"] = dict(
        passed=(
            think_res["status"] == 200 and think_res["done"]
            and (think_res.get("headers") or {}).get("x-inference-thinking") == "true"
            and "1591" in think_res.get("text", "")
        ),
        ttft_ms=think_res.get("ttft_ms"), e2e_ms=think_res.get("e2e_ms"),
        usage=think_res.get("usage"),
    )

    # 5. Rate-limit (429) & Admin RBAC (403 vs 200)
    rl_statuses = []
    for _ in range(3):
        st_rl, _, _ = http_json(
            gw_port, "POST", "/v1/chat/completions", token=limited_key,
            payload=dict(model=SERVED_MODEL, messages=[{"role": "user", "content": "Reply OK."}], max_tokens=8, temperature=0),
        )
        rl_statuses.append(st_rl)
    st_admin_forbidden, _, _ = http_json(gw_port, "GET", "/admin/usage", token=user_key)
    st_admin_ok, _, _ = http_json(gw_port, "GET", "/admin/usage", token=admin_key)
    checks["rate_limit_and_rbac"] = dict(
        passed=(rl_statuses == [200, 200, 429] and st_admin_forbidden == 403 and st_admin_ok == 200),
        limited_key_statuses=rl_statuses, user_admin_status=st_admin_forbidden, admin_status=st_admin_ok,
    )

    # 6. Concurrent streaming burst through gateway
    shared_prefix = (
        "You are an internal inference engineering assistant at Deterrence. "
        "Keep answers concise and technically precise. " * 25
    )
    burst_start = time.perf_counter()
    burst_rows = []
    with ThreadPoolExecutor(max_workers=burst_size) as pool:
        futs = [
            pool.submit(
                stream_chat_via_gateway, gw_port, admin_key,
                dict(
                    model=SERVED_MODEL,
                    messages=[
                        {"role": "system", "content": shared_prefix},
                        {"role": "user", "content": f"Question {i}: Name one metric used to track LLM serving latency."},
                    ],
                    max_tokens=96, temperature=0, seed=i,
                ),
            )
            for i in range(1, burst_size + 1)
        ]
        for fut in as_completed(futs):
            burst_rows.append(fut.result())
    burst_wall = time.perf_counter() - burst_start
    burst_ok = [r for r in burst_rows if r.get("status") == 200 and r.get("done")]
    ttfts = [r["ttft_ms"] for r in burst_ok if r.get("ttft_ms") is not None]
    e2es = [r["e2e_ms"] for r in burst_ok if r.get("e2e_ms") is not None]
    out_toks = sum(r["usage"].get("completion_tokens", 0) for r in burst_ok)
    p95_ttft = quantiles(ttfts, n=100, method="inclusive")[94] if len(ttfts) > 1 else (ttfts[0] if ttfts else None)
    p95_e2e = quantiles(e2es, n=100, method="inclusive")[94] if len(e2es) > 1 else (e2es[0] if e2es else None)
    checks["concurrent_burst_through_gateway"] = dict(
        passed=(len(burst_ok) == burst_size and (p95_ttft or 9999) <= 2000 and (p95_e2e or 99999) <= 15000),
        burst_size=burst_size, succeeded=len(burst_ok),
        wall_seconds=burst_wall, aggregate_output_tokens_per_second=out_toks / burst_wall if burst_wall else 0.0,
        p50_ttft_ms=median(ttfts) if ttfts else None, p95_ttft_ms=p95_ttft,
        p50_e2e_ms=median(e2es) if e2es else None, p95_e2e_ms=p95_e2e,
    )

    # 7. Ledger & Prometheus metrics verification
    _, _, usage_summary = http_json(gw_port, "GET", "/admin/usage?hours=1", token=admin_key)
    st_gm, _, gw_metrics_text = http_json(gw_port, "GET", "/metrics")
    st_vm, _, vllm_metrics_text = http_json(vllm_port, "GET", "/metrics")
    save_json(out / "admin_usage.json", usage_summary)
    (out / "gateway_metrics.txt").write_text(str(gw_metrics_text), encoding="utf-8")
    (out / "vllm_metrics.txt").write_text(str(vllm_metrics_text), encoding="utf-8")
    checks["metering_and_metrics"] = dict(
        passed=(
            st_gm == 200 and st_vm == 200
            and "gateway_ttft_seconds_bucket" in str(gw_metrics_text)
            and "vllm:kv_cache_usage_perc" in str(vllm_metrics_text)
            and usage_summary["totals"]["requests_ok"] >= burst_size + 5
            and usage_summary["totals"]["output_tokens"] > 0
        ),
        ledger_totals=usage_summary["totals"],
    )

    all_passed = all(c["passed"] for c in checks.values())
    report = dict(all_passed=all_passed, checks=checks)
    save_json(out / "pilot_verification.json", report)
    print(json.dumps(report, indent=2), flush=True)
    if not all_passed:
        failed = [k for k, v in checks.items() if not v["passed"]]
        raise RuntimeError(f"Pilot stack verification failed checks: {failed}")
    return report


def run_pilot_workload(python, model_path, out, *, burst_size=16, gpu_hourly_usd=0.75):
    admin_key = f"ilab-admin-{secrets.token_urlsafe(18)}"
    user_key = f"ilab-user-{secrets.token_urlsafe(18)}"
    limited_key = f"ilab-lim-{secrets.token_urlsafe(18)}"

    with serve_model(
        python, model_path, out,
        max_num_seqs=64, max_model_len=4352,
        gpu_memory_utilization=0.90, kv_cache_dtype="fp8",
        enforce_eager=False, enable_prefix_caching=True,
    ) as (vllm_port, ready_seconds):
        save_json(out / "server_startup.json", {"vllm_ready_seconds": ready_seconds, "vllm_port": vllm_port})
        gw_port = available_port()
        cfg_data = dict(
            host="127.0.0.1", port=gw_port, db_path=str(out / "usage.db"),
            global_max_concurrent=64, upstream_timeout_seconds=180,
            slo_targets={"ttft_ms": 2000, "e2e_ms": 15000},
            models=[
                dict(
                    name=SERVED_MODEL, upstream_url=f"http://127.0.0.1:{vllm_port}",
                    upstream_model=SERVED_MODEL, default_enable_thinking=False,
                    allow_thinking_override=True, max_tokens_cap=2048, thinking_max_tokens_cap=4096,
                    gpu_hourly_usd=gpu_hourly_usd,
                    cost_per_million_input_tokens_usd=0.15, cost_per_million_output_tokens_usd=1.80,
                ),
                dict(
                    name=f"{SERVED_MODEL}-thinking", upstream_url=f"http://127.0.0.1:{vllm_port}",
                    upstream_model=SERVED_MODEL, default_enable_thinking=True,
                    allow_thinking_override=True, max_tokens_cap=2048, thinking_max_tokens_cap=4096,
                    gpu_hourly_usd=gpu_hourly_usd,
                    cost_per_million_input_tokens_usd=0.15, cost_per_million_output_tokens_usd=1.80,
                ),
            ],
            api_keys=[
                dict(user_id="admin", team="platform", role="admin", key_sha256=hash_api_key(admin_key), rpm_limit=200, max_concurrent=32, daily_token_quota=5_000_000),
                dict(user_id="alice", team="research", role="user", key_sha256=hash_api_key(user_key), rpm_limit=30, max_concurrent=8, daily_token_quota=500_000),
                dict(user_id="throttled-bot", team="test", role="user", key_sha256=hash_api_key(limited_key), rpm_limit=2, max_concurrent=4, daily_token_quota=100_000),
            ],
        )
        cfg_path = out / "gateway_config.json"
        save_json(cfg_path, cfg_data)
        gw_server = create_server(load_config(cfg_path))
        gw_thread = Thread(target=gw_server.serve_forever, daemon=True)
        gw_thread.start()
        try:
            run_pilot_checks(gw_port, vllm_port, out, admin_key=admin_key, user_key=user_key, limited_key=limited_key, burst_size=burst_size)
        finally:
            gw_server.shutdown()
            gw_server.server_close()
            gw_server.runtime.close()


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--burst-size", type=int, default=16)
    parser.add_argument("--gpu-hourly-usd", type=float, default=0.75)
    args = parse_experiment_args(parser)
    run_experiment(
        args, "pilot_stack_test", "Phase 7 pilot stack end-to-end verification",
        lambda python, model_path, out: run_pilot_workload(
            python, model_path, out, burst_size=args.burst_size, gpu_hourly_usd=args.gpu_hourly_usd,
        ),
        extra_sources=(
            Path(__file__),
            ROOT / "gateway/config.py",
            ROOT / "gateway/ledger.py",
            ROOT / "gateway/limiter.py",
            ROOT / "gateway/metrics.py",
            ROOT / "gateway/server.py",
        ),
        expected_gpu="NVIDIA L4",
    )


if __name__ == "__main__":
    main()
