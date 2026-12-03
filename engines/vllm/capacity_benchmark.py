"""Measure L4 saturation capacity, SLO goodput ceiling, and cost curve on the winning compiled FP8-KV vLLM config."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from functools import partial
import json
from math import isfinite
from pathlib import Path
from statistics import mean
import sys
from threading import Event, Thread
import time

from arrival_benchmark import wait_until
from mixed_benchmark import CONTEXT_LENGTH, ENDPOINT, PROFILES, TRACE_FIELDS, load_payloads, request_for_profile, verify_engine
from optimization_benchmark import (
    PREFIX_FOLLOWUPS, PREFIX_OUTPUT_TOKENS, QUEUE_SAMPLE_SECONDS,
    build_shared_prefix_document, metric_delta, metrics_sample, parse_kv_cache_tokens,
    sample_vllm_metrics, save_metrics_samples, sync_to_drive,
)
from smoke_test import (
    MODEL_ID, MODEL_REVISION, ROOT, SERVED_MODEL, VLLM_VERSION,
    experiment_parser, parse_experiment_args, run_experiment, run_logged, save_json, serve_model,
)
from stream_benchmark import LATENCY_FIELDS, measure_request, save_request_records, stream_request, summarize_itl, summarize_latency


UNCACHED_RATES_DEFAULT = (60, 90, 120, 150)
PREFIX_RATES_DEFAULT = (60, 90, 120, 150, 180, 240)
RATE_WINDOW_SECONDS_DEFAULT = 120
SERVER_MAX_SEQS_DEFAULT = 64
GPU_MEMORY_UTIL_DEFAULT = 0.90
KV_CACHE_DTYPE_DEFAULT = "fp8"
EARLY_STOP_MIN_QUALIFYING_SHARE = 0.25
EARLY_STOP_MAX_FAILURE_SHARE = 0.20
TCO_HOURLY_RATES_USD = (0.70, 0.80, 1.00)
TCO_UTILIZATIONS = (0.10, 0.25, 0.50, 1.00)

ARCHIVED_30RPM_UNCACHED = {
    "mode": "uncached_mixed",
    "source": "archived_run_20261203_142347_149418",
    "offered_requests_per_minute": 30,
    "kv_cache_tokens": 85104,
    "measurement_complete": True,
    "scheduled_requests": 150,
    "succeeded_requests": 150,
    "failed_requests": 0,
    "qualifying_requests": 150,
    "qualifying_share": 1.0,
    "serving_seconds_including_drain": 300.0,
    "completed_requests_per_minute_in_window": 30.0,
    "output_tokens_per_second_including_drain": 76.8,
    "qualifying_requests_per_gpu_hour": 1800.0,
    "gpu_cost_per_qualifying_request_at_1_usd_per_hour": 1 / 1800.0,
    "prefix_cache_hit_rate": None,
    "peak_kv_cache_fraction": 0.13839789394509217,
    "waiting_peak": 3.0,
    "preemptions": 0.0,
    "p50_ttft_ms": 370.71622399992066,
    "p95_ttft_ms": 1234.8278145999755,
    "p50_tpot_ms": 19.56463760784305,
    "p95_tpot_ms": 39.78660748492108,
    "p50_e2e_ms": 3257.06063899986,
    "p95_e2e_ms": 6199.785329850021,
    "p50_itl_ms": 15.08004599998003,
    "p95_itl_ms": 29.070115600109148,
    "p99_itl_ms": 34.1397199900689,
    "max_itl_ms": 451.8195690000084,
}

ARCHIVED_30RPM_PREFIX = {
    "mode": "shared_prefix_apc",
    "source": "archived_run_20261203_142347_149418",
    "offered_requests_per_minute": 30,
    "kv_cache_tokens": 85104,
    "measurement_complete": True,
    "scheduled_requests": 60,
    "succeeded_requests": 60,
    "failed_requests": 0,
    "qualifying_requests": 60,
    "qualifying_share": 1.0,
    "serving_seconds_including_drain": 120.0,
    "completed_requests_per_minute_in_window": 30.0,
    "output_tokens_per_second_including_drain": 64.0,
    "qualifying_requests_per_gpu_hour": 1800.0,
    "gpu_cost_per_qualifying_request_at_1_usd_per_hour": 1 / 1800.0,
    "prefix_cache_hit_rate": 0.99445181932673,
    "peak_kv_cache_fraction": 0.03253102670176755,
    "waiting_peak": 0.0,
    "preemptions": 0.0,
    "p50_ttft_ms": 77.86176649983645,
    "p95_ttft_ms": 185.0703663003742,
    "p50_tpot_ms": 19.488607799211973,
    "p95_tpot_ms": 29.872064587402388,
    "p50_e2e_ms": 2563.8814659998843,
    "p95_e2e_ms": 3890.2656896000735,
    "p50_itl_ms": 15.12522099983471,
    "p95_itl_ms": 30.14502084972719,
    "p99_itl_ms": 31.199264820279495,
    "max_itl_ms": 38.441697000052955,
}


def scaled_mixed_trace(rate_per_minute, duration=RATE_WINDOW_SECONDS_DEFAULT):
    """Build a steady+burst mixed trace at any multiple of 30 req/min.

    At 30 req/min this matches mixed_benchmark.mixed_trace() exactly:
    even 10s blocks are evenly spaced; odd 10s blocks fire 5-request bursts.
    """
    if rate_per_minute <= 0 or rate_per_minute % 30 != 0:
        raise ValueError("rate_per_minute must be a positive multiple of 30.")
    if duration <= 0 or duration % 10 != 0:
        raise ValueError("duration must be a positive multiple of 10 seconds.")
    per_block = rate_per_minute // 6  # multiple of 5
    bursts_per_block = per_block // 5
    mix = ("short", "medium", "long", "short", "medium")
    trace = []
    for group, start in enumerate(range(0, duration, 10)):
        for pos in range(per_block):
            if group % 2 == 0:
                offset = start + pos * (10.0 / per_block)
            else:
                offset = start + (pos // 5) * (10.0 / bursts_per_block)
            trace.append(dict(
                request_index=len(trace) + 1,
                scheduled_offset_seconds=offset,
                profile=mix[(group + pos) % len(mix)],
            ))
    return trace


def scaled_prefix_trace(rate_per_minute, duration=RATE_WINDOW_SECONDS_DEFAULT):
    if rate_per_minute <= 0 or rate_per_minute % 30 != 0:
        raise ValueError("rate_per_minute must be a positive multiple of 30.")
    if duration <= 0 or duration % 10 != 0:
        raise ValueError("duration must be a positive multiple of 10 seconds.")
    per_block = rate_per_minute // 6
    bursts_per_block = per_block // 5
    trace = []
    for group, start in enumerate(range(0, duration, 10)):
        for pos in range(per_block):
            if group % 2 == 0:
                offset = start + pos * (10.0 / per_block)
            else:
                offset = start + (pos // 5) * (10.0 / bursts_per_block)
            trace.append(dict(
                request_index=len(trace) + 1,
                scheduled_offset_seconds=offset,
                question_index=len(trace) % len(PREFIX_FOLLOWUPS),
            ))
    return trace


def dispatch_trace(trace, duration, send_entry):
    origin = time.perf_counter()
    records = []

    def runner(entry):
        row = send_entry(entry, origin)
        row["scheduled_offset_seconds"] = entry["scheduled_offset_seconds"]
        row["dispatch_lag_ms"] = 1000 * (row["dispatch_offset_seconds"] - entry["scheduled_offset_seconds"])
        return row

    with ThreadPoolExecutor(max_workers=len(trace)) as executor:
        futures = []
        try:
            for entry in trace:
                wait_until(origin + entry["scheduled_offset_seconds"])
                futures.append(executor.submit(runner, entry))
            wait_until(origin + duration)
        finally:
            for future in as_completed(futures):
                records.append(future.result())
    return records, origin


def summarize_rate_level(out, *, mode, rate, duration, records, q_samples, targets, kv_tokens,
                         metrics_before, metrics_after, extra_fields):
    successes = [row for row in records if row["status"] == "ok"]
    for row in records:
        row["meets_latency_target"] = (
            row["status"] == "ok" and row["ttft_ms"] <= targets["ttft_ms"] and row["e2e_ms"] <= targets["e2e_ms"]
        )
    qualified = sum(row["meets_latency_target"] for row in records)
    expected = len(records)
    duration_with_drain = max(duration, max((row["completion_offset_seconds"] for row in records), default=0))
    completed_in_window = sum(row["completion_offset_seconds"] < duration for row in successes)
    completed_second_half = sum(
        duration / 2 <= row["completion_offset_seconds"] < duration for row in successes
    )
    output_tokens = sum(row["output_tokens"] for row in successes)
    norm_cost = duration_with_drain / (3600 * qualified) if qualified else None
    hourly = targets["gpu_hourly_usd"]
    hits = metric_delta(metrics_before, metrics_after, "prefix_cache_hits_total")
    queries = metric_delta(metrics_before, metrics_after, "prefix_cache_queries_total")
    q_summary = save_metrics_samples(out, q_samples, duration)
    summary = dict(
        mode=mode, source="in_session", offered_requests_per_minute=rate,
        kv_cache_tokens=kv_tokens,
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
        requests_completed_in_window=completed_in_window,
        completed_requests_per_minute_in_window=60 * completed_in_window / duration,
        completed_requests_per_minute_second_half=120 * completed_second_half / duration,
        input_tokens=sum(row["input_tokens"] for row in successes),
        output_tokens=output_tokens,
        output_tokens_per_second_including_drain=output_tokens / duration_with_drain,
        qualifying_requests_per_gpu_hour=3600 * qualified / duration_with_drain,
        gpu_cost_per_qualifying_request_at_1_usd_per_hour=norm_cost,
        gpu_cost_per_qualifying_request_usd=norm_cost * hourly if norm_cost is not None and hourly else None,
        gpu_cost_per_million_output_tokens_at_1_usd_per_hour=(
            1_000_000 / (3600 * (output_tokens / duration_with_drain)) if output_tokens else None
        ),
        max_dispatch_lag_ms=max((row["dispatch_lag_ms"] for row in records), default=None),
        prefix_cache_hits_delta=hits, prefix_cache_queries_delta=queries,
        prefix_cache_hit_rate=hits / queries if hits is not None and queries else None,
        preemptions=metric_delta(metrics_before, metrics_after, "preemptions_total"),
        **q_summary,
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


def should_stop_early(summary):
    attempted = summary["scheduled_requests"]
    if not attempted:
        return True
    failure_share = summary["failed_requests"] / attempted
    return (
        summary["qualifying_share"] < EARLY_STOP_MIN_QUALIFYING_SHARE
        or failure_share > EARLY_STOP_MAX_FAILURE_SHARE
    )


def csv_row(level, hourly_rate):
    if level.get("source", "").startswith("archived_"):
        row = dict(level)
        norm = row.get("gpu_cost_per_qualifying_request_at_1_usd_per_hour")
        row["gpu_cost_per_qualifying_request_usd"] = norm * hourly_rate if norm is not None and hourly_rate else None
        return row
    lat = level.get("latency") or {}
    itl = level.get("itl_ms") or {}
    return dict(
        mode=level["mode"], source=level["source"],
        offered_requests_per_minute=level["offered_requests_per_minute"],
        kv_cache_tokens=level["kv_cache_tokens"],
        measurement_complete=level["measurement_complete"],
        scheduled_requests=level["scheduled_requests"],
        succeeded_requests=level["succeeded_requests"],
        failed_requests=level["failed_requests"],
        qualifying_requests=level["qualifying_requests"],
        qualifying_share=level["qualifying_share"],
        serving_seconds_including_drain=level["serving_seconds_including_drain"],
        completed_requests_per_minute_in_window=level["completed_requests_per_minute_in_window"],
        output_tokens_per_second_including_drain=level["output_tokens_per_second_including_drain"],
        qualifying_requests_per_gpu_hour=level["qualifying_requests_per_gpu_hour"],
        gpu_cost_per_qualifying_request_at_1_usd_per_hour=level["gpu_cost_per_qualifying_request_at_1_usd_per_hour"],
        gpu_cost_per_qualifying_request_usd=level["gpu_cost_per_qualifying_request_usd"],
        prefix_cache_hit_rate=level.get("prefix_cache_hit_rate"),
        peak_kv_cache_fraction=level.get("peak_kv_cache_fraction"),
        waiting_peak=level.get("waiting_peak"),
        preemptions=level.get("preemptions"),
        p50_ttft_ms=lat.get("ttft_ms", {}).get("p50"), p95_ttft_ms=lat.get("ttft_ms", {}).get("p95"),
        p50_tpot_ms=lat.get("tpot_ms", {}).get("p50"), p95_tpot_ms=lat.get("tpot_ms", {}).get("p95"),
        p50_e2e_ms=lat.get("e2e_ms", {}).get("p50"), p95_e2e_ms=lat.get("e2e_ms", {}).get("p95"),
        p50_itl_ms=itl.get("p50"), p95_itl_ms=itl.get("p95"),
        p99_itl_ms=itl.get("p99"), max_itl_ms=itl.get("max"),
    )


def build_tco_summary(all_levels, custom_hourly_usd=None):
    """Derive pilot sizing & unit-cost sensitivity from measured peak sustainable goodput."""
    rates = sorted({*TCO_HOURLY_RATES_USD, *([custom_hourly_usd] if custom_hourly_usd else [])})
    by_mode = {}
    for mode, archived in (("uncached_mixed", ARCHIVED_30RPM_UNCACHED), ("shared_prefix_apc", ARCHIVED_30RPM_PREFIX)):
        measured = [l for l in all_levels if l["mode"] == mode and l.get("measurement_complete")]
        candidates = [archived, *measured]
        slo_95 = [c for c in candidates if (c.get("qualifying_share") or 0) >= 0.95]
        best_slo95 = max(slo_95, key=lambda c: c.get("qualifying_requests_per_gpu_hour") or 0.0, default=None)
        peak_goodput = max(candidates, key=lambda c: c.get("qualifying_requests_per_gpu_hour") or 0.0, default=None)
        if not best_slo95:
            continue
        q_per_hr = best_slo95["qualifying_requests_per_gpu_hour"]
        tok_s = best_slo95["output_tokens_per_second_including_drain"]
        grid = []
        for hourly in rates:
            for util in TCO_UTILIZATIONS:
                grid.append(dict(
                    gpu_hourly_usd=hourly,
                    utilization=util,
                    usd_per_1000_qualifying_requests=1000 * hourly / (q_per_hr * util),
                    usd_per_million_output_tokens=hourly * 1_000_000 / (3600 * tok_s * util) if tok_s else None,
                    monthly_gpu_usd_24x7=hourly * 730,
                    monthly_gpu_usd_workdays_10h=hourly * 220,
                ))
        by_mode[mode] = dict(
            max_rate_at_95pct_slo_rpm=best_slo95["offered_requests_per_minute"],
            qualifying_requests_per_gpu_hour_at_95pct_slo=q_per_hr,
            output_tokens_per_second_at_95pct_slo=tok_s,
            peak_qualifying_requests_per_gpu_hour=peak_goodput["qualifying_requests_per_gpu_hour"],
            peak_goodput_rate_rpm=peak_goodput["offered_requests_per_minute"],
            sensitivity=grid,
        )
    return dict(
        note="Derived from measured saturation throughput + configured GPU hourly rate and utilization assumptions.",
        modes=by_mode,
    )


def save_suite_outputs(out, levels, targets):
    rows = [
        csv_row(ARCHIVED_30RPM_UNCACHED, targets["gpu_hourly_usd"]),
        *[csv_row(l, targets["gpu_hourly_usd"]) for l in levels if l["mode"] == "uncached_mixed"],
        csv_row(ARCHIVED_30RPM_PREFIX, targets["gpu_hourly_usd"]),
        *[csv_row(l, targets["gpu_hourly_usd"]) for l in levels if l["mode"] == "shared_prefix_apc"],
    ]
    tco = build_tco_summary(levels, targets["gpu_hourly_usd"])
    save_json(out / "tco_summary.json", tco)
    save_json(out / "summary.json", dict(
        model_id=MODEL_ID, revision=MODEL_REVISION, gpu="NVIDIA L4", vllm=VLLM_VERSION,
        targets=targets, archived_references=[ARCHIVED_30RPM_UNCACHED, ARCHIVED_30RPM_PREFIX],
        levels=levels, tco=tco,
    ))
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


PLOT_SATURATION = """
import csv, os, sys
from pathlib import Path
os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt

out = Path(sys.argv[1])
with (out / "comparison.csv").open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

modes = (("uncached_mixed", "Uncached mixed bursts (APC OFF)"), ("shared_prefix_apc", "Shared-prefix bursts (APC ON)"))
fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")

def series(mode_rows, key, scale=1.0):
    return [float(r[key]) / scale if r.get(key) not in (None, "") else float("nan") for r in mode_rows]

for mode, label in modes:
    mrows = sorted([r for r in rows if r["mode"] == mode], key=lambda r: float(r["offered_requests_per_minute"]))
    if not mrows:
        continue
    rates = [float(r["offered_requests_per_minute"]) for r in mrows]
    axes[0, 0].plot(rates, series(mrows, "qualifying_requests_per_gpu_hour"), marker="o", label=label)
    axes[0, 1].plot(rates, series(mrows, "p95_ttft_ms", 1000.0), marker="o", label=label)
    axes[1, 0].plot(rates, series(mrows, "p95_e2e_ms", 1000.0), marker="o", label=label)
    axes[1, 1].plot(rates, series(mrows, "gpu_cost_per_qualifying_request_at_1_usd_per_hour", 0.001), marker="o", label=label)

axes[0, 0].set(ylabel="Qualifying reqs / GPU-hour", title="SLO Goodput Curve (TTFT <= 2s & E2E <= 15s)")
axes[0, 1].axhline(2.0, color="grey", linestyle="--", label="2 s target")
axes[0, 1].set(ylabel="p95 TTFT (s)", title="Time to First Token vs. Load")
axes[1, 0].axhline(15.0, color="grey", linestyle="--", label="15 s target")
axes[1, 0].set(ylabel="p95 E2E (s)", title="Completion Latency vs. Load")
axes[1, 1].set(ylabel="USD / 1,000 qual. reqs (@ $1/GPU-hr)", title="Normalized GPU Cost Curve")

for ax in axes.flat:
    ax.set_xlabel("Offered requests per minute")
    ax.grid(alpha=0.3)
    ax.legend()

fig.suptitle("NVIDIA L4 Capacity & Cost Saturation (vLLM 0.19.1, Compiled FP8 KV, max_num_seqs=64)")
fig.savefig(out / "metrics.png", dpi=160)
"""


def run_capacity_suite(python, model_path, out, *, prompts_path, targets, uncached_rates, prefix_rates,
                       window_seconds, max_num_seqs, gpu_memory_utilization, kv_cache_dtype,
                       skip_uncached, skip_prefix, drive, relative):
    payloads = load_payloads(prompts_path)
    mixed_bodies = {profile: json.dumps(payload).encode("utf-8") for profile, payload in payloads.items()}
    shared_doc = build_shared_prefix_document()
    prefix_bodies = [
        json.dumps(dict(
            model=SERVED_MODEL,
            messages=[{"role": "system", "content": shared_doc}, {"role": "user", "content": q}],
            max_tokens=PREFIX_OUTPUT_TOKENS, min_tokens=PREFIX_OUTPUT_TOKENS, ignore_eos=True,
            temperature=0, seed=0, stream=True, return_token_ids=True,
            stream_options={"include_usage": True}, chat_template_kwargs={"enable_thinking": False},
        )).encode("utf-8")
        for q in PREFIX_FOLLOWUPS
    ]
    save_json(out / "benchmark_config.json", dict(
        model_id=MODEL_ID, revision=MODEL_REVISION, vllm=VLLM_VERSION,
        context_length=CONTEXT_LENGTH, max_num_seqs=max_num_seqs,
        gpu_memory_utilization=gpu_memory_utilization, kv_cache_dtype=kv_cache_dtype,
        enforce_eager=False, window_seconds=window_seconds,
        uncached_rates=uncached_rates, prefix_rates=prefix_rates,
        targets=targets, early_stop_min_qualifying_share=EARLY_STOP_MIN_QUALIFYING_SHARE,
    ))

    levels = []

    if not skip_uncached and uncached_rates:
        mode_dir = out / "mode_a_uncached_mixed"
        mode_dir.mkdir()
        print(f"\n=== Mode A: Uncached Mixed Burst Saturation ({uncached_rates} req/min) ===", flush=True)
        with serve_model(
            python, model_path, mode_dir,
            max_num_seqs=max_num_seqs, max_model_len=CONTEXT_LENGTH,
            gpu_memory_utilization=gpu_memory_utilization,
            kv_cache_dtype=kv_cache_dtype, enforce_eager=False, enable_prefix_caching=False,
        ) as (port, ready_seconds):
            kv_tokens = parse_kv_cache_tokens(mode_dir / "server.log")
            save_json(mode_dir / "server_startup.json", dict(
                server_ready_seconds=ready_seconds, kv_cache_tokens=kv_tokens,
            ))
            verify_engine("vllm", port, model_path, mode_dir, mixed_bodies)
            for rate in uncached_rates:
                rate_dir = mode_dir / f"rate_{rate}_rpm"
                rate_dir.mkdir()
                trace = scaled_mixed_trace(rate, window_seconds)
                save_json(rate_dir / "trace.json", trace)
                print(f"\n--- Mode A: {rate} req/min ({len(trace)} requests over {window_seconds}s) ---", flush=True)
                metrics_before = metrics_sample(port, time.perf_counter())
                origin = time.perf_counter()
                q_samples = []
                stop = Event()
                sampler = Thread(
                    target=sample_vllm_metrics, args=(port, origin, stop, q_samples, QUEUE_SAMPLE_SECONDS), daemon=True,
                )
                sampler.start()
                try:
                    records, _ = dispatch_trace(
                        trace, window_seconds,
                        lambda e, o: request_for_profile(
                            e["request_index"], "measured", e["profile"], port, mixed_bodies[e["profile"]], o,
                        ),
                    )
                finally:
                    stop.set()
                    sampler.join()
                    q_samples.append(metrics_sample(port, origin))
                    metrics_after = q_samples[-1]
                summary = summarize_rate_level(
                    rate_dir, mode="uncached_mixed", rate=rate, duration=window_seconds,
                    records=records, q_samples=q_samples, targets=targets, kv_tokens=kv_tokens,
                    metrics_before=metrics_before, metrics_after=metrics_after, extra_fields=TRACE_FIELDS,
                )
                levels.append(summary)
                save_suite_outputs(out, levels, targets)
                sync_to_drive(out, drive, relative)
                print(
                    f"Mode A {rate} rpm: qual={summary['qualifying_requests']}/{summary['scheduled_requests']} "
                    f"({100 * summary['qualifying_share']:.1f}%), goodput={summary['qualifying_requests_per_gpu_hour']:.0f}/hr, "
                    f"p95_ttft={summary['latency'].get('ttft_ms', {}).get('p95', 0):.0f}ms, "
                    f"p95_e2e={summary['latency'].get('e2e_ms', {}).get('p95', 0)/1000:.2f}s",
                    flush=True,
                )
                if should_stop_early(summary):
                    print(f"Stopping Mode A early at {rate} req/min (saturated beyond SLO floor).", flush=True)
                    break

    if not skip_prefix and prefix_rates:
        mode_dir = out / "mode_b_shared_prefix_apc"
        mode_dir.mkdir()
        print(f"\n=== Mode B: Shared-Prefix APC Burst Saturation ({prefix_rates} req/min) ===", flush=True)
        with serve_model(
            python, model_path, mode_dir,
            max_num_seqs=max_num_seqs, max_model_len=CONTEXT_LENGTH,
            gpu_memory_utilization=gpu_memory_utilization,
            kv_cache_dtype=kv_cache_dtype, enforce_eager=False, enable_prefix_caching=True,
        ) as (port, ready_seconds):
            kv_tokens = parse_kv_cache_tokens(mode_dir / "server.log")
            save_json(mode_dir / "server_startup.json", dict(
                server_ready_seconds=ready_seconds, kv_cache_tokens=kv_tokens,
            ))
            measure_prefix = partial(
                measure_request,
                send_stream=partial(
                    stream_request, endpoint="/v1/chat/completions", expected_output_tokens=PREFIX_OUTPUT_TOKENS,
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
                    raise RuntimeError(f"Mode B warmup failed: {row['error']}")
            save_request_records(warmup_dir, warmups)

            for rate in prefix_rates:
                rate_dir = mode_dir / f"rate_{rate}_rpm"
                rate_dir.mkdir()
                trace = scaled_prefix_trace(rate, window_seconds)
                save_json(rate_dir / "trace.json", trace)
                print(f"\n--- Mode B: {rate} req/min ({len(trace)} requests over {window_seconds}s) ---", flush=True)
                metrics_before = metrics_sample(port, time.perf_counter())
                origin = time.perf_counter()
                q_samples = []
                stop = Event()
                sampler = Thread(
                    target=sample_vllm_metrics, args=(port, origin, stop, q_samples, QUEUE_SAMPLE_SECONDS), daemon=True,
                )
                sampler.start()
                try:
                    records, _ = dispatch_trace(
                        trace, window_seconds,
                        lambda e, o: measure_prefix(
                            e["request_index"], "measured", port, prefix_bodies[e["question_index"]], o,
                        ),
                    )
                finally:
                    stop.set()
                    sampler.join()
                    q_samples.append(metrics_sample(port, origin))
                    metrics_after = q_samples[-1]
                summary = summarize_rate_level(
                    rate_dir, mode="shared_prefix_apc", rate=rate, duration=window_seconds,
                    records=records, q_samples=q_samples, targets=targets, kv_tokens=kv_tokens,
                    metrics_before=metrics_before, metrics_after=metrics_after,
                    extra_fields=("scheduled_offset_seconds", "dispatch_lag_ms", "meets_latency_target"),
                )
                levels.append(summary)
                save_suite_outputs(out, levels, targets)
                sync_to_drive(out, drive, relative)
                print(
                    f"Mode B {rate} rpm: qual={summary['qualifying_requests']}/{summary['scheduled_requests']} "
                    f"({100 * summary['qualifying_share']:.1f}%), goodput={summary['qualifying_requests_per_gpu_hour']:.0f}/hr, "
                    f"p95_ttft={summary['latency'].get('ttft_ms', {}).get('p95', 0):.0f}ms, "
                    f"p95_e2e={summary['latency'].get('e2e_ms', {}).get('p95', 0)/1000:.2f}s",
                    flush=True,
                )
                if should_stop_early(summary):
                    print(f"Stopping Mode B early at {rate} req/min (saturated beyond SLO floor).", flush=True)
                    break

    if levels:
        save_suite_outputs(out, levels, targets)
        run_logged([str(python), "-c", PLOT_SATURATION, str(out)], out / "plot.log")
        sync_to_drive(out, drive, relative)
    else:
        raise RuntimeError("No capacity levels were executed.")


def parse_rates(raw):
    return tuple(int(part.strip()) for part in raw.split(",") if part.strip())


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--prompts", type=Path, required=True, help="Archived mixed_prompts.json from notebook 06.")
    parser.add_argument("--ttft-target-ms", type=float, default=2000)
    parser.add_argument("--e2e-target-ms", type=float, default=15000)
    parser.add_argument("--gpu-hourly-usd", type=float)
    parser.add_argument("--uncached-rates", default=",".join(map(str, UNCACHED_RATES_DEFAULT)))
    parser.add_argument("--prefix-rates", default=",".join(map(str, PREFIX_RATES_DEFAULT)))
    parser.add_argument("--window-seconds", type=int, default=RATE_WINDOW_SECONDS_DEFAULT)
    parser.add_argument("--max-num-seqs", type=int, default=SERVER_MAX_SEQS_DEFAULT)
    parser.add_argument("--gpu-memory-utilization", type=float, default=GPU_MEMORY_UTIL_DEFAULT)
    parser.add_argument("--kv-cache-dtype", default=KV_CACHE_DTYPE_DEFAULT)
    parser.add_argument("--skip-uncached", action="store_true")
    parser.add_argument("--skip-prefix", action="store_true")
    args = parse_experiment_args(parser)
    targets = dict(ttft_ms=args.ttft_target_ms, e2e_ms=args.e2e_target_ms, gpu_hourly_usd=args.gpu_hourly_usd)
    if not args.prompts.is_file():
        parser.error(f"Archived prompt IDs not found at {args.prompts}")
    if any(value is not None and (not isfinite(value) or value <= 0) for value in targets.values()):
        parser.error("Latency targets and any GPU hourly rate must be positive finite numbers.")
    if args.window_seconds <= 0 or args.window_seconds % 10 != 0:
        parser.error("--window-seconds must be a positive multiple of 10.")
    uncached_rates = parse_rates(args.uncached_rates)
    prefix_rates = parse_rates(args.prefix_rates)
    for r in (*uncached_rates, *prefix_rates):
        if r <= 0 or r % 30 != 0:
            parser.error(f"All offered rates must be positive multiples of 30 req/min (got {r}).")

    def workload(python, model_path, out):
        relative = out.relative_to(ROOT)
        run_capacity_suite(
            python, model_path, out,
            prompts_path=args.prompts.resolve(), targets=targets,
            uncached_rates=uncached_rates, prefix_rates=prefix_rates,
            window_seconds=args.window_seconds, max_num_seqs=args.max_num_seqs,
            gpu_memory_utilization=args.gpu_memory_utilization, kv_cache_dtype=args.kv_cache_dtype,
            skip_uncached=args.skip_uncached, skip_prefix=args.skip_prefix,
            drive=args.drive, relative=relative,
        )

    run_experiment(
        args, "capacity_saturation_sweep", "L4 capacity and cost saturation sweep",
        workload,
        extra_sources=(
            Path(__file__), Path(__file__).with_name("stream_benchmark.py"),
            Path(__file__).with_name("arrival_benchmark.py"),
            Path(__file__).with_name("mixed_benchmark.py"),
            Path(__file__).with_name("output_length_benchmark.py"),
            Path(__file__).with_name("optimization_benchmark.py"),
        ),
        expected_gpu="NVIDIA L4",
    )


if __name__ == "__main__":
    main()
