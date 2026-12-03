"""Compare tuned SGLang 0.5.22 vs. tuned vLLM 0.19.1 at high load on one Colab L4."""

import csv
from functools import partial
import json
from math import isfinite
from pathlib import Path
import re
import sys
import time
import traceback

from capacity_benchmark import (
    PREFIX_OUTPUT_TOKENS, RATE_WINDOW_SECONDS_DEFAULT, dispatch_trace,
    scaled_mixed_trace, scaled_prefix_trace,
)
from mixed_benchmark import (
    CONTEXT_LENGTH, ENDPOINT, PROFILES, SGLANG_VERSION, TRACE_FIELDS,
    load_payloads, request_for_profile, sglang_environment, sglang_subprocess_env, verify_engine,
)
from optimization_benchmark import parse_kv_cache_tokens, sync_to_drive
from smoke_test import (
    MODEL_ID, MODEL_REVISION, ROOT, SERVED_MODEL, VLLM_VERSION,
    available_port, experiment_parser, parse_experiment_args,
    run_experiment, run_logged, save_json, serve_command, serve_model,
)
from stream_benchmark import (
    LATENCY_FIELDS, measure_request, save_request_records, stream_request,
    summarize_itl, summarize_latency,
)


UNCACHED_RATES_DEFAULT = (60, 120)
PREFIX_RATES_DEFAULT = (120, 240)
MAX_CONCURRENCY_DEFAULT = 64
VLLM_MEM_FRACTION_DEFAULT = 0.90
SGLANG_MEM_FRACTION_DEFAULT = 0.88
ENGINES_DEFAULT = ("sglang", "vllm")
SHARED_PREFIX_TOKENS = 2048
UNIQUE_SUFFIX_TOKENS = 192
ASSISTANT_TAIL_TOKENS = 10
PREFIX_VARIANTS = 10
PREFIX_TOTAL_INPUT_TOKENS = SHARED_PREFIX_TOKENS + UNIQUE_SUFFIX_TOKENS + ASSISTANT_TAIL_TOKENS


def build_pretokenized_prefix_bodies(long_ids):
    """Build 10 distinct 2,250-token prompts sharing a 2,048-token prefix (91.0% overlap) for /v1/completions."""
    if len(long_ids) < SHARED_PREFIX_TOKENS + PREFIX_VARIANTS * UNIQUE_SUFFIX_TOKENS + ASSISTANT_TAIL_TOKENS:
        raise RuntimeError("Archived long prompt is too short to slice distinct shared-prefix variants.")
    shared = long_ids[:SHARED_PREFIX_TOKENS]
    tail = long_ids[-ASSISTANT_TAIL_TOKENS:]
    bodies = []
    for idx in range(PREFIX_VARIANTS):
        start = SHARED_PREFIX_TOKENS + idx * UNIQUE_SUFFIX_TOKENS
        prompt_ids = shared + long_ids[start:start + UNIQUE_SUFFIX_TOKENS] + tail
        payload = dict(
            model=SERVED_MODEL, prompt=prompt_ids,
            max_tokens=PREFIX_OUTPUT_TOKENS, min_tokens=PREFIX_OUTPUT_TOKENS, ignore_eos=True,
            temperature=0, seed=0, stream=True, return_token_ids=True,
            stream_options={"include_usage": True},
        )
        bodies.append(json.dumps(payload).encode("utf-8"))
    return bodies


def parse_engine_kv_tokens(engine, server_log):
    if engine == "vllm":
        return parse_kv_cache_tokens(server_log)
    if not server_log.is_file():
        return None
    text = server_log.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"KV Cache is allocated\..*?#tokens:\s*([\d,]+)", text)
    return int(match.group(1).replace(",", "")) if match else None


def serve_sglang_tuned(
    python, model_path, out, *,
    enable_radix_cache=False,
    max_running_requests=MAX_CONCURRENCY_DEFAULT,
    mem_fraction_static=SGLANG_MEM_FRACTION_DEFAULT,
    attention_backend="flashinfer",
    kv_cache_dtype="fp8_e4m3",
    context_length=CONTEXT_LENGTH,
):
    port = available_port()
    command = [
        str(python), "-m", "sglang.launch_server", "--model-path", str(model_path),
        "--host", "127.0.0.1", "--port", str(port), "--served-model-name", SERVED_MODEL,
        "--dtype", "float16", "--kv-cache-dtype", str(kv_cache_dtype), "--load-format", "safetensors",
        "--quantization", "awq_marlin", "--attention-backend", str(attention_backend),
        "--context-length", str(context_length), "--max-running-requests", str(max_running_requests),
        "--mem-fraction-static", str(mem_fraction_static),
        "--stream-interval", "1",
    ]
    if not enable_radix_cache:
        command.append("--disable-radix-cache")
    return serve_command(
        command, port, out, engine="SGLang", health_path="/ready",
        env_overrides=sglang_subprocess_env(python),
    )


def summarize_engine_level(out, *, engine, mode, rate, duration, records, targets, ready_seconds, kv_tokens, extra_fields):
    successes = [row for row in records if row["status"] == "ok"]
    for row in records:
        row["meets_latency_target"] = (
            row["status"] == "ok" and row["ttft_ms"] <= targets["ttft_ms"] and row["e2e_ms"] <= targets["e2e_ms"]
        )
    qualified = sum(row["meets_latency_target"] for row in records)
    expected = len(records)
    duration_with_drain = max(duration, max((row["completion_offset_seconds"] for row in records), default=0))
    completed_in_window = sum(row["completion_offset_seconds"] < duration for row in successes)
    output_tokens = sum(row["output_tokens"] for row in successes)
    norm_cost = duration_with_drain / (3600 * qualified) if qualified else None
    hourly = targets["gpu_hourly_usd"]
    summary = dict(
        engine=engine, mode=mode, offered_requests_per_minute=rate, status="ok",
        server_ready_seconds=ready_seconds, kv_cache_tokens=kv_tokens,
        measurement_complete=(
            bool(records) and all(row["dispatch_offset_seconds"] < duration for row in records)
        ),
        scheduled_requests=expected, succeeded_requests=len(successes),
        failed_requests=expected - len(successes),
        qualifying_requests=qualified,
        qualifying_share=qualified / expected if expected else 0.0,
        arrival_window_seconds=duration,
        serving_seconds_including_drain=duration_with_drain,
        drain_seconds=duration_with_drain - duration,
        completed_requests_per_minute_in_window=60 * completed_in_window / duration,
        input_tokens=sum(row["input_tokens"] for row in successes),
        output_tokens=output_tokens,
        output_tokens_per_second_including_drain=output_tokens / duration_with_drain,
        qualifying_requests_per_gpu_hour=3600 * qualified / duration_with_drain,
        gpu_cost_per_qualifying_request_at_1_usd_per_hour=norm_cost,
        gpu_cost_per_qualifying_request_usd=norm_cost * hourly if norm_cost is not None and hourly else None,
        max_dispatch_lag_ms=max((row["dispatch_lag_ms"] for row in records), default=None),
        targets=targets, latency=summarize_latency(successes), itl_ms=summarize_itl(successes),
    )
    if mode == "uncached_mixed":
        summary["profiles"] = {}
        for profile in PROFILES:
            group = [row for row in records if row.get("profile") == profile]
            group_ok = [row for row in group if row["status"] == "ok"]
            summary["profiles"][profile] = dict(
                attempted=len(group), qualifying=sum(row["meets_latency_target"] for row in group),
                latency=summarize_latency(group_ok), itl_ms=summarize_itl(group_ok),
            )
    save_request_records(out, records, extra_fields=extra_fields)
    save_json(out / "summary.json", summary)
    return summary


def failed_level_summary(engine, mode, rate, error_text, targets):
    return dict(
        engine=engine, mode=mode, offered_requests_per_minute=rate, status="failed", error=error_text,
        server_ready_seconds=None, kv_cache_tokens=None, measurement_complete=False,
        scheduled_requests=0, succeeded_requests=0, failed_requests=0,
        qualifying_requests=0, qualifying_share=0.0, serving_seconds_including_drain=None,
        completed_requests_per_minute_in_window=None, output_tokens_per_second_including_drain=None,
        qualifying_requests_per_gpu_hour=0.0,
        gpu_cost_per_qualifying_request_at_1_usd_per_hour=None,
        gpu_cost_per_qualifying_request_usd=None,
        targets=targets, latency={}, itl_ms={},
    )


def save_rematch_outputs(out, results, targets):
    rows = []
    for res in results:
        lat = res.get("latency") or {}
        itl = res.get("itl_ms") or {}
        rows.append(dict(
            engine=res["engine"], mode=res["mode"],
            offered_requests_per_minute=res["offered_requests_per_minute"],
            status=res["status"], measurement_complete=res["measurement_complete"],
            server_ready_seconds=res["server_ready_seconds"], kv_cache_tokens=res["kv_cache_tokens"],
            scheduled_requests=res["scheduled_requests"], succeeded_requests=res["succeeded_requests"],
            failed_requests=res["failed_requests"], qualifying_requests=res["qualifying_requests"],
            qualifying_share=res["qualifying_share"],
            serving_seconds_including_drain=res["serving_seconds_including_drain"],
            output_tokens_per_second_including_drain=res["output_tokens_per_second_including_drain"],
            qualifying_requests_per_gpu_hour=res["qualifying_requests_per_gpu_hour"],
            gpu_cost_per_qualifying_request_at_1_usd_per_hour=res["gpu_cost_per_qualifying_request_at_1_usd_per_hour"],
            gpu_cost_per_qualifying_request_usd=res["gpu_cost_per_qualifying_request_usd"],
            p50_ttft_ms=lat.get("ttft_ms", {}).get("p50"), p95_ttft_ms=lat.get("ttft_ms", {}).get("p95"),
            p50_tpot_ms=lat.get("tpot_ms", {}).get("p50"), p95_tpot_ms=lat.get("tpot_ms", {}).get("p95"),
            p50_e2e_ms=lat.get("e2e_ms", {}).get("p50"), p95_e2e_ms=lat.get("e2e_ms", {}).get("p95"),
            p50_itl_ms=itl.get("p50"), p95_itl_ms=itl.get("p95"),
            p99_itl_ms=itl.get("p99"), max_itl_ms=itl.get("max"),
        ))
    save_json(out / "summary.json", dict(
        model_id=MODEL_ID, revision=MODEL_REVISION, gpu="NVIDIA L4",
        vllm=VLLM_VERSION, sglang=SGLANG_VERSION, targets=targets, results=results,
        measurement_complete=bool(results) and all(r["measurement_complete"] and r["status"] == "ok" for r in results),
    ))
    if rows:
        with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


PLOT_REMATCH = """
import csv, os, sys
from pathlib import Path
os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt

out = Path(sys.argv[1])
with (out / "comparison.csv").open(newline="", encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]
if not rows:
    raise SystemExit(0)

scenarios = []
for r in rows:
    key = (r["mode"], int(r["offered_requests_per_minute"]))
    if key not in scenarios:
        scenarios.append(key)
labels = [f"{'Uncached' if m == 'uncached_mixed' else 'Prefix'} {rpm}" for m, rpm in scenarios]
engines = sorted({r["engine"] for r in rows})
by_key = {(r["engine"], r["mode"], int(r["offered_requests_per_minute"])): r for r in rows}

fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
x = list(range(len(scenarios)))
width = 0.36

def get_vals(engine, field, scale=1.0):
    out_vals = []
    for m, rpm in scenarios:
        row = by_key.get((engine, m, rpm))
        out_vals.append(float(row[field]) / scale if row and row.get(field) not in (None, "") else float("nan"))
    return out_vals

for idx, eng in enumerate(engines):
    shift = (idx - (len(engines) - 1) / 2) * width
    xs = [i + shift for i in x]
    axes[0, 0].bar(xs, get_vals(eng, "qualifying_requests_per_gpu_hour"), width=width, label=eng)
    axes[0, 1].bar(xs, get_vals(eng, "p95_ttft_ms", 1000.0), width=width, label=eng)
    axes[1, 0].bar(xs, get_vals(eng, "p95_e2e_ms", 1000.0), width=width, label=eng)
    axes[1, 1].bar(xs, get_vals(eng, "p95_itl_ms"), width=width, label=eng)

axes[0, 0].set(ylabel="Qualifying reqs / GPU-hour", title="High-Load SLO Goodput")
axes[0, 1].axhline(2.0, color="grey", linestyle="--", label="2 s target")
axes[0, 1].set(ylabel="p95 TTFT (s)", title="Time to First Token")
axes[1, 0].axhline(15.0, color="grey", linestyle="--", label="15 s target")
axes[1, 0].set(ylabel="p95 E2E (s)", title="End-to-End Completion Latency")
axes[1, 1].set(ylabel="p95 ITL (ms)", title="Mid-Stream Inter-Token Latency")

for ax in axes.flat:
    ax.set_xticks(x, labels)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

fig.suptitle("Tuned SGLang 0.5.22 vs. Tuned vLLM 0.19.1 on L4 (Compiled, FP8 KV, FlashInfer)")
fig.savefig(out / "metrics.png", dpi=160)
"""


def run_rematch(python, model_path, out, *, prompts_path, targets, engines, uncached_rates, prefix_rates,
                window_seconds, max_concurrency, vllm_mem_fraction, sglang_mem_fraction,
                sglang_attention_backend, sglang_kv_dtype, drive, relative):
    payloads = load_payloads(prompts_path)
    mixed_bodies = {profile: json.dumps(payload).encode("utf-8") for profile, payload in payloads.items()}
    prefix_bodies = build_pretokenized_prefix_bodies(payloads["long"]["prompt"])
    save_json(out / "benchmark_config.json", dict(
        model_id=MODEL_ID, revision=MODEL_REVISION, vllm=VLLM_VERSION, sglang=SGLANG_VERSION,
        endpoint=ENDPOINT, engines=engines, uncached_rates=uncached_rates, prefix_rates=prefix_rates,
        prefix_shared_tokens=SHARED_PREFIX_TOKENS, prefix_total_input_tokens=PREFIX_TOTAL_INPUT_TOKENS,
        prefix_output_tokens=PREFIX_OUTPUT_TOKENS,
        window_seconds=window_seconds, context_length=CONTEXT_LENGTH,
        max_concurrency=max_concurrency, vllm_mem_fraction=vllm_mem_fraction,
        sglang_mem_fraction=sglang_mem_fraction, sglang_attention_backend=sglang_attention_backend,
        sglang_kv_dtype=sglang_kv_dtype, targets=targets,
    ))

    results = []
    sgl_python = None

    for engine in engines:
        eng_dir = out / engine
        eng_dir.mkdir()
        if engine == "sglang":
            try:
                sgl_python = sglang_environment(eng_dir, out / "checkpoint_config.json")
            except Exception as error:
                save_json(eng_dir / "env_error.json", {"error": str(error), "traceback": traceback.format_exc()})
                for rate in uncached_rates:
                    results.append(failed_level_summary(engine, "uncached_mixed", rate, str(error), targets))
                for rate in prefix_rates:
                    results.append(failed_level_summary(engine, "shared_prefix_apc", rate, str(error), targets))
                save_rematch_outputs(out, results, targets)
                sync_to_drive(out, drive, relative)
                continue

        modes = []
        if uncached_rates:
            modes.append(("uncached_mixed", False, uncached_rates))
        if prefix_rates:
            modes.append(("shared_prefix_apc", True, prefix_rates))

        for mode, prefix_on, rates in modes:
            mode_dir = eng_dir / mode
            mode_dir.mkdir()
            print(f"\n=== {engine.upper()} · {mode} ({rates} req/min) ===", flush=True)
            try:
                if engine == "vllm":
                    server = serve_model(
                        python, model_path, mode_dir,
                        max_num_seqs=max_concurrency, max_model_len=CONTEXT_LENGTH,
                        gpu_memory_utilization=vllm_mem_fraction,
                        kv_cache_dtype="fp8", enforce_eager=False,
                        enable_prefix_caching=prefix_on,
                    )
                else:
                    server = serve_sglang_tuned(
                        sgl_python, model_path, mode_dir,
                        enable_radix_cache=prefix_on,
                        max_running_requests=max_concurrency,
                        mem_fraction_static=sglang_mem_fraction,
                        attention_backend=sglang_attention_backend,
                        kv_cache_dtype=sglang_kv_dtype,
                    )
                with server as (port, ready_seconds):
                    kv_tokens = parse_engine_kv_tokens(engine, mode_dir / "server.log")
                    save_json(mode_dir / "server_startup.json", dict(
                        engine=engine, mode=mode, server_ready_seconds=ready_seconds, kv_cache_tokens=kv_tokens,
                    ))
                    if mode == "uncached_mixed":
                        verify_engine(engine, port, model_path, mode_dir, mixed_bodies)
                        for rate in rates:
                            r_dir = mode_dir / f"rate_{rate}_rpm"
                            r_dir.mkdir()
                            trace = scaled_mixed_trace(rate, window_seconds)
                            save_json(r_dir / "trace.json", trace)
                            print(f"Running {engine} uncached {rate} rpm ({len(trace)} reqs)", flush=True)
                            records, _ = dispatch_trace(
                                trace, window_seconds,
                                lambda e, o: request_for_profile(
                                    e["request_index"], "measured", e["profile"], port, mixed_bodies[e["profile"]], o,
                                ),
                            )
                            res = summarize_engine_level(
                                r_dir, engine=engine, mode=mode, rate=rate, duration=window_seconds,
                                records=records, targets=targets, ready_seconds=ready_seconds,
                                kv_tokens=kv_tokens, extra_fields=TRACE_FIELDS,
                            )
                            results.append(res)
                            save_rematch_outputs(out, results, targets)
                            sync_to_drive(out, drive, relative)
                    else:
                        measure_prefix = partial(
                            measure_request,
                            expected_input_tokens=PREFIX_TOTAL_INPUT_TOKENS,
                            send_stream=partial(
                                stream_request, endpoint=ENDPOINT,
                                expected_output_tokens=PREFIX_OUTPUT_TOKENS,
                            ),
                        )
                        warmup_dir = mode_dir / "warmup"
                        warmup_dir.mkdir()
                        warmups = []
                        origin = time.perf_counter()
                        for idx in range(2):
                            row = measure_prefix(idx + 1, "warmup", port, prefix_bodies[idx], origin)
                            warmups.append(row)
                            if row["status"] != "ok":
                                save_request_records(warmup_dir, warmups)
                                raise RuntimeError(f"{engine} prefix warmup failed: {row['error']}")
                        save_request_records(warmup_dir, warmups)
                        for rate in rates:
                            r_dir = mode_dir / f"rate_{rate}_rpm"
                            r_dir.mkdir()
                            trace = scaled_prefix_trace(rate, window_seconds)
                            save_json(r_dir / "trace.json", trace)
                            print(f"Running {engine} shared-prefix {rate} rpm ({len(trace)} reqs)", flush=True)
                            records, _ = dispatch_trace(
                                trace, window_seconds,
                                lambda e, o: measure_prefix(
                                    e["request_index"], "measured", port, prefix_bodies[e["question_index"]], o,
                                ),
                            )
                            res = summarize_engine_level(
                                r_dir, engine=engine, mode=mode, rate=rate, duration=window_seconds,
                                records=records, targets=targets, ready_seconds=ready_seconds,
                                kv_tokens=kv_tokens,
                                extra_fields=("scheduled_offset_seconds", "dispatch_lag_ms", "meets_latency_target"),
                            )
                            results.append(res)
                            save_rematch_outputs(out, results, targets)
                            sync_to_drive(out, drive, relative)
            except Exception as error:
                print(f"{engine} {mode} failed: {error}", file=sys.stderr, flush=True)
                save_json(mode_dir / "error.json", {"error": str(error), "traceback": traceback.format_exc()})
                done_rates = {r["offered_requests_per_minute"] for r in results if r["engine"] == engine and r["mode"] == mode}
                for rate in rates:
                    if rate not in done_rates:
                        results.append(failed_level_summary(engine, mode, rate, str(error), targets))
                save_rematch_outputs(out, results, targets)
                sync_to_drive(out, drive, relative)

    save_rematch_outputs(out, results, targets)
    run_logged([str(python), "-c", PLOT_REMATCH, str(out)], out / "plot.log")
    sync_to_drive(out, drive, relative)
    if not any(r["status"] == "ok" and r["measurement_complete"] for r in results):
        raise RuntimeError("No engine rematch levels completed cleanly. See comparison.csv and server logs.")


def parse_csv_ints(raw):
    return tuple(int(p.strip()) for p in raw.split(",") if p.strip())


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--prompts", type=Path, required=True, help="Archived mixed_prompts.json.")
    parser.add_argument("--ttft-target-ms", type=float, default=2000)
    parser.add_argument("--e2e-target-ms", type=float, default=15000)
    parser.add_argument("--gpu-hourly-usd", type=float)
    parser.add_argument("--engines", default=",".join(ENGINES_DEFAULT))
    parser.add_argument("--uncached-rates", default=",".join(map(str, UNCACHED_RATES_DEFAULT)))
    parser.add_argument("--prefix-rates", default=",".join(map(str, PREFIX_RATES_DEFAULT)))
    parser.add_argument("--window-seconds", type=int, default=RATE_WINDOW_SECONDS_DEFAULT)
    parser.add_argument("--max-concurrency", type=int, default=MAX_CONCURRENCY_DEFAULT)
    parser.add_argument("--vllm-mem-fraction", type=float, default=VLLM_MEM_FRACTION_DEFAULT)
    parser.add_argument("--sglang-mem-fraction", type=float, default=SGLANG_MEM_FRACTION_DEFAULT)
    parser.add_argument("--sglang-attention-backend", default="flashinfer")
    parser.add_argument("--sglang-kv-dtype", default="fp8_e4m3")
    args = parse_experiment_args(parser)
    targets = dict(ttft_ms=args.ttft_target_ms, e2e_ms=args.e2e_target_ms, gpu_hourly_usd=args.gpu_hourly_usd)
    if not args.prompts.is_file():
        parser.error(f"Archived prompt IDs not found at {args.prompts}")
    if any(value is not None and (not isfinite(value) or value <= 0) for value in targets.values()):
        parser.error("Latency targets and any GPU hourly rate must be positive finite numbers.")
    engines = tuple(e.strip().lower() for e in args.engines.split(",") if e.strip())
    if not engines or any(e not in ("sglang", "vllm") for e in engines):
        parser.error("--engines must be a subset of sglang,vllm.")
    uncached_rates = parse_csv_ints(args.uncached_rates)
    prefix_rates = parse_csv_ints(args.prefix_rates)
    for r in (*uncached_rates, *prefix_rates):
        if r <= 0 or r % 30 != 0:
            parser.error(f"All offered rates must be positive multiples of 30 req/min (got {r}).")
    if args.window_seconds <= 0 or args.window_seconds % 10 != 0:
        parser.error("--window-seconds must be a positive multiple of 10.")

    def workload(python, model_path, out):
        relative = out.relative_to(ROOT)
        run_rematch(
            python, model_path, out,
            prompts_path=args.prompts.resolve(), targets=targets,
            engines=engines, uncached_rates=uncached_rates, prefix_rates=prefix_rates,
            window_seconds=args.window_seconds, max_concurrency=args.max_concurrency,
            vllm_mem_fraction=args.vllm_mem_fraction, sglang_mem_fraction=args.sglang_mem_fraction,
            sglang_attention_backend=args.sglang_attention_backend, sglang_kv_dtype=args.sglang_kv_dtype,
            drive=args.drive, relative=relative,
        )

    run_experiment(
        args, "tuned_engine_rematch", "tuned SGLang vs vLLM high-load rematch",
        workload,
        extra_sources=(
            Path(__file__), Path(__file__).with_name("stream_benchmark.py"),
            Path(__file__).with_name("arrival_benchmark.py"),
            Path(__file__).with_name("mixed_benchmark.py"),
            Path(__file__).with_name("output_length_benchmark.py"),
            Path(__file__).with_name("optimization_benchmark.py"),
            Path(__file__).with_name("capacity_benchmark.py"),
        ),
        expected_gpu="NVIDIA L4",
    )


if __name__ == "__main__":
    main()
