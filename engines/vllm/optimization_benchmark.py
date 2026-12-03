"""Run a controlled vLLM optimization ablation, quality gate, output-length sweep, and prefix-caching test on one L4."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from difflib import SequenceMatcher
from functools import partial
import json
from math import isfinite
from pathlib import Path
import re
import shutil
from statistics import mean, median
import sys
from threading import Event, Thread
import time
import traceback

from arrival_benchmark import collect_arrivals, wait_until, waiting_episodes
from mixed_benchmark import (
    ARRIVAL_SECONDS, CONTEXT_LENGTH, ENDPOINT, PROFILES, TRACE_FIELDS,
    collect_trace, load_payloads, mixed_trace, verify_engine,
)
from output_length_benchmark import (
    ARRIVAL_RATE, INPUT_TOKENS, OUTPUT_LENGTHS, PLOT as PLOT_STAGE3A, WARMUP_REQUESTS,
    request_payload as output_length_payload, sample_answers,
)
from smoke_test import (
    MODEL_ID, MODEL_REVISION, ROOT, SERVED_MODEL, VLLM_VERSION,
    experiment_parser, parse_experiment_args, read_json, request,
    run_experiment, run_logged, save_json, serve_model,
)
from stream_benchmark import (
    LATENCY_FIELDS, measure_request, save_request_records, stream_request,
    summarize_distribution, summarize_itl, summarize_latency,
)


QUEUE_SAMPLE_SECONDS = 0.5
PREFIX_REPLAY_SECONDS = 120
PREFIX_OUTPUT_TOKENS = 128
HIGH_GPU_MEMORY_DEFAULT = 0.90
TUNED_BATCHED_TOKENS_DEFAULT = 1024
TUNED_MAX_SEQS_DEFAULT = 32

ARCHIVED_EAGER_REFERENCE = {
    "arm": "archived_06_eager_mem85_fp16kv",
    "source": "archived_run_20261202_232344_002586",
    "status": "reference",
    "measurement_complete": True,
    "enforce_eager": True,
    "gpu_memory_utilization": 0.85,
    "kv_cache_dtype": "auto",
    "max_num_seqs": 16,
    "max_num_batched_tokens": None,
    "server_ready_seconds": 92.05167789200004,
    "kv_cache_tokens": 31024,
    "scheduled_requests": 150,
    "attempted_requests": 150,
    "succeeded_requests": 150,
    "failed_requests": 0,
    "qualifying_requests": 90,
    "qualifying_share": 0.6,
    "qualifying_requests_at_18s_e2e": 150,
    "serving_seconds_including_drain": 306.6223615430001,
    "output_tokens_per_second_including_drain": 75.14129068753165,
    "qualifying_requests_per_gpu_hour": 1056.674400293414,
    "gpu_cost_per_qualifying_request_at_1_usd_per_hour": 0.0009463653134043214,
    "p50_ttft_ms": 391.352817500092,
    "p95_ttft_ms": 1271.267271799934,
    "p50_tpot_ms": 62.68866576862784,
    "p95_tpot_ms": 72.05526719444353,
    "p50_e2e_ms": 8883.065844000157,
    "p95_e2e_ms": 17170.783873450066,
    "p50_itl_ms": None,
    "p95_itl_ms": None,
    "p99_itl_ms": None,
    "max_itl_ms": None,
    "peak_kv_cache_fraction": None,
    "waiting_peak": None,
    "preemptions": None,
}

REQUIRED_METRICS = {
    "vllm:num_requests_waiting": "waiting_requests",
    "vllm:num_requests_running": "running_requests",
    "vllm:kv_cache_usage_perc": "kv_cache_fraction",
}
OPTIONAL_METRICS = {
    "vllm:num_preemptions_total": "preemptions_total",
    "vllm:prefix_cache_hits_total": "prefix_cache_hits_total",
    "vllm:prefix_cache_queries_total": "prefix_cache_queries_total",
}

QUALITY_PROMPTS = (
    dict(
        id="math_mult", category="objective_math", expected="1591", thinking_probe=True,
        prompt="Compute 37 * 43. Reply with the exact integer and one short verification sentence.",
    ),
    dict(
        id="math_powers", category="objective_math", expected="781", thinking_probe=True,
        prompt="Compute 2^10 - 3^5. Reply with the exact integer and show both terms briefly.",
    ),
    dict(
        id="math_kv_bytes", category="objective_math", expected="98304",
        prompt="A transformer has 48 layers, 4 KV heads, head_dim 128, and 2-byte FP16 values for K and V. How many KV cache bytes per token is 2 * 48 * 4 * 128 * 2? Give the exact integer.",
    ),
    dict(
        id="math_mod", category="objective_math", expected="12",
        prompt="What is (17 * 29) mod 13? Give the exact integer answer.",
    ),
    dict(
        id="code_bug", category="objective_code", expected="None",
        prompt="In Python, if `values = [row.get('tpot_ms') for row in rows if row.get('tpot_ms') is not None]`, what Python literal value does that filter exclude? Answer concisely.",
    ),
    dict(
        id="code_http", category="objective_code", expected="429",
        prompt="Which standard HTTP status code signals rate limiting (Too Many Requests) on an inference API gateway? Include the 3-digit code.",
    ),
    dict(
        id="code_complexity", category="objective_code", expected="O(n",
        prompt="For autoregressive decoding with a KV cache of length n, what is the attention compute complexity of generating one new token (ignoring batch/heads)? Include Big-O notation.",
    ),
    dict(
        id="code_python_fn", category="objective_code", expected="def ",
        prompt="Write a 3-line Python function `tokens_per_second(tokens, seconds)` that raises ValueError if seconds <= 0 and otherwise returns tokens / seconds.",
    ),
    dict(
        id="research_prefill_decode", category="research_synthesis", expected=None,
        prompt="In 4 concise bullet points, explain the hardware bottleneck difference between LLM prefill and decode on a single GPU.",
    ),
    dict(
        id="research_kv_preemption", category="research_synthesis", expected=None,
        prompt="In 3 concise sentences, explain why long prompts arriving in bursts cause waiting queues and TTFT spikes when KV cache capacity is tight.",
    ),
    dict(
        id="research_fp8_kv", category="research_synthesis", expected=None,
        prompt="Summarize the main benefit and main risk of enabling FP8 KV cache on an Ada Lovelace GPU in 3 concise sentences.",
    ),
    dict(
        id="research_slo_cost", category="research_synthesis", expected=None,
        prompt="Give a 4-item checklist for comparing self-hosted GPU inference cost against pay-per-token API pricing for a 20-person team.",
    ),
)

PREFIX_FOLLOWUPS = (
    "List the top three failure modes in prepare_model.py when Google Drive disconnects mid-copy.",
    "Identify every place in smoke_test.py where a subprocess timeout could leave a zombie process.",
    "Explain how manifest verification prevents partial checkpoint shards from being served.",
    "Suggest two concrete optimizations to reduce cold-start time before the first health check passes.",
    "Audit error handling in architecture_analysis.py for unsupported hybrid or MLA model configs.",
    "Describe which files are backed up to Drive on a failed run and what could still be lost.",
    "Review the VRAM preflight calculation in smoke_test.py for a 24 GB GPU running a 16 GB checkpoint.",
    "Explain how run_logged prevents memory exhaustion when subprocess logs grow very large.",
    "Point out any subtle race conditions in available_port() when starting local servers.",
    "Summarize the exact contract between model_registry.json, manifest.json, and Hugging Face metadata.",
)


def build_arms(*, run_eager_baseline=False, high_gpu_mem=HIGH_GPU_MEMORY_DEFAULT,
               batched_tokens=TUNED_BATCHED_TOKENS_DEFAULT, tuned_max_seqs=TUNED_MAX_SEQS_DEFAULT,
               selected_names=None):
    mem_tag = f"mem{round(high_gpu_mem * 100)}"
    arms = []
    if run_eager_baseline:
        arms.append(dict(
            name="eager_mem85_fp16kv",
            label="Eager 0.85 FP16 KV (in-session)",
            enforce_eager=True, gpu_memory_utilization=0.85, kv_cache_dtype="auto",
            max_num_seqs=16, max_num_batched_tokens=None,
        ))
    arms.extend([
        dict(
            name="compiled_mem85_fp16kv",
            label="Compiled 0.85 FP16 KV",
            enforce_eager=False, gpu_memory_utilization=0.85, kv_cache_dtype="auto",
            max_num_seqs=16, max_num_batched_tokens=None,
        ),
        dict(
            name=f"compiled_{mem_tag}_fp16kv",
            label=f"Compiled {high_gpu_mem:.2f} FP16 KV",
            enforce_eager=False, gpu_memory_utilization=high_gpu_mem, kv_cache_dtype="auto",
            max_num_seqs=16, max_num_batched_tokens=None,
        ),
        dict(
            name=f"compiled_{mem_tag}_fp8kv",
            label=f"Compiled {high_gpu_mem:.2f} FP8 KV",
            enforce_eager=False, gpu_memory_utilization=high_gpu_mem, kv_cache_dtype="fp8",
            max_num_seqs=16, max_num_batched_tokens=None,
        ),
        dict(
            name=f"compiled_{mem_tag}_fp8kv_chunk{batched_tokens}",
            label=f"Compiled {high_gpu_mem:.2f} FP8 KV + chunk {batched_tokens}",
            enforce_eager=False, gpu_memory_utilization=high_gpu_mem, kv_cache_dtype="fp8",
            max_num_seqs=tuned_max_seqs, max_num_batched_tokens=batched_tokens,
        ),
    ])
    if selected_names:
        wanted = set(selected_names)
        unknown = wanted - {arm["name"] for arm in arms}
        if unknown:
            raise ValueError(f"Unknown arm names: {sorted(unknown)}")
        arms = [arm for arm in arms if arm["name"] in wanted]
    fp16_gate = next(
        (arm["name"] for arm in arms if arm["kv_cache_dtype"] == "auto" and not arm["enforce_eager"]
         and arm["gpu_memory_utilization"] == high_gpu_mem),
        next((arm["name"] for arm in arms if arm["kv_cache_dtype"] == "auto"), None),
    )
    fp8_gate = next(
        (arm["name"] for arm in arms if arm["kv_cache_dtype"] == "fp8" and arm["max_num_batched_tokens"] is None),
        next((arm["name"] for arm in arms if arm["kv_cache_dtype"] == "fp8"), None),
    )
    for arm in arms:
        arm["run_quality_gate"] = arm["name"] in (fp16_gate, fp8_gate)
    return arms


def read_vllm_metrics(port):
    status, body = request(port, "/metrics", timeout=5)
    if status != 200:
        raise RuntimeError(f"vLLM /metrics returned HTTP {status}.")
    values = {}
    all_metrics = {**REQUIRED_METRICS, **OPTIONAL_METRICS}
    for line in body.decode("utf-8", errors="replace").splitlines():
        if not line or line.startswith("#"):
            continue
        sample, *parts = line.split()
        if not parts:
            continue
        name = sample.split("{", 1)[0]
        if name in all_metrics:
            key = all_metrics[name]
            values[key] = values.get(key, 0.0) + float(parts[0])
    missing = set(REQUIRED_METRICS.values()) - values.keys()
    if missing:
        raise RuntimeError(f"Missing required vLLM /metrics gauges: {sorted(missing)}")
    for key in OPTIONAL_METRICS.values():
        values.setdefault(key, None)
    return values


def metrics_sample(port, origin):
    try:
        sample = read_vllm_metrics(port)
    except (OSError, ValueError, RuntimeError) as error:
        sample = {"error": str(error)}
    sample["offset_seconds"] = time.perf_counter() - origin
    return sample


def sample_vllm_metrics(port, origin, stop, samples, interval):
    while not stop.is_set():
        samples.append(metrics_sample(port, origin))
        stop.wait(interval)


def parse_kv_cache_tokens(server_log):
    if not server_log.is_file():
        return None
    text = server_log.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", text)
    return int(match.group(1).replace(",", "")) if match else None


def save_metrics_samples(out, samples, duration):
    fields = ("offset_seconds", *REQUIRED_METRICS.values(), *OPTIONAL_METRICS.values(), "error")
    with (out / "queue_samples.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(samples)
    episodes = waiting_episodes(samples, duration)
    save_json(out / "queue_episodes.json", episodes)
    valid = [s for s in samples if s["offset_seconds"] < duration and "error" not in s]
    return dict(
        peak_kv_cache_fraction=max((s["kv_cache_fraction"] for s in valid), default=None),
        waiting_peak=max((s["waiting_requests"] for s in valid), default=None),
        waiting_mean=mean(s["waiting_requests"] for s in valid) if valid else None,
        waiting_episodes_observed=len(episodes),
        longest_sampled_waiting_episode_seconds=max(
            (ep["seconds"] for ep in episodes if ep["seconds"] is not None), default=None,
        ),
        queue_samples_in_window=len(valid),
        queue_sample_errors=sum("error" in s for s in samples),
    )


def metric_delta(before, after, key):
    if not before or not after:
        return None
    if before.get(key) is None or after.get(key) is None:
        return None
    return max(0.0, after[key] - before[key])


def sync_to_drive(out, drive, relative):
    try:
        shutil.copytree(out, drive / relative, dirs_exist_ok=True)
    except OSError as error:
        print(f"Incremental Drive sync failed ({error}); will retry on final sync.", file=sys.stderr, flush=True)


def extract_stream_text(events):
    parts = []
    reasoning_parts = []
    for event in events[:-1]:
        chunk = json.loads(event["data"])
        for choice in chunk.get("choices", []):
            delta = choice.get("delta") or {}
            text = delta.get("content") if delta else choice.get("text")
            if text:
                parts.append(text)
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if reasoning:
                reasoning_parts.append(reasoning)
    return "".join(parts), "".join(reasoning_parts)


def has_repetition_loop(text, window=24, repeats=6):
    stripped = text.strip()
    if not stripped:
        return True
    if len(stripped) < window * repeats:
        return False
    tail = stripped[-min(len(stripped), 1200):]
    for step in range(0, len(tail) - window * repeats + 1, 4):
        chunk = tail[step:step + window]
        if chunk.strip() and tail.count(chunk) >= repeats:
            return True
    return False


def run_quality_gate(port, out, arm_name):
    print(f"Running Stage 2 quality & natural-EOS gate on {arm_name}", flush=True)
    results = []
    thinking_probes = []
    origin = time.perf_counter()
    for idx, item in enumerate(QUALITY_PROMPTS, 1):
        payload = dict(
            model=SERVED_MODEL,
            messages=[{"role": "user", "content": item["prompt"]}],
            max_tokens=512, temperature=0, seed=0, stream=True, return_token_ids=True,
            stream_options={"include_usage": True},
            chat_template_kwargs={"enable_thinking": False},
        )
        body = json.dumps(payload).encode("utf-8")
        row = measure_request(
            idx, "quality", port, body, origin,
            send_stream=partial(stream_request, endpoint="/v1/chat/completions", expected_output_tokens=None),
        )
        content, _ = extract_stream_text(row["events"]) if row["status"] == "ok" else ("", "")
        expected = item["expected"]
        objective_pass = None if expected is None else (row["status"] == "ok" and expected in content)
        degenerate = row["status"] != "ok" or has_repetition_loop(content)
        results.append(dict(
            id=item["id"], category=item["category"], status=row["status"], error=row.get("error"),
            input_tokens=row.get("input_tokens"), output_tokens=row.get("output_tokens"),
            finish_reason=row.get("finish_reason"), ttft_ms=row.get("ttft_ms"),
            tpot_ms=row.get("tpot_ms"), itl_p95_ms=row.get("itl_p95_ms"), e2e_ms=row.get("e2e_ms"),
            expected=expected, objective_pass=objective_pass, degenerate=degenerate, response=content,
        ))
        if item.get("thinking_probe"):
            think_payload = {
                **payload, "max_tokens": 1024, "chat_template_kwargs": {"enable_thinking": True},
            }
            trow = measure_request(
                idx, "quality_thinking", port, json.dumps(think_payload).encode("utf-8"), origin,
                send_stream=partial(stream_request, endpoint="/v1/chat/completions", expected_output_tokens=None),
            )
            tcontent, treasoning = extract_stream_text(trow["events"]) if trow["status"] == "ok" else ("", "")
            combined = f"{treasoning}\n{tcontent}" if treasoning else tcontent
            thinking_probes.append(dict(
                id=item["id"], status=trow["status"], error=trow.get("error"),
                non_thinking_output_tokens=row.get("output_tokens"),
                thinking_output_tokens=trow.get("output_tokens"),
                token_multiplier=(
                    trow["output_tokens"] / row["output_tokens"]
                    if trow["status"] == "ok" and row["status"] == "ok" and row.get("output_tokens") else None
                ),
                non_thinking_e2e_ms=row.get("e2e_ms"), thinking_e2e_ms=trow.get("e2e_ms"),
                e2e_multiplier=(
                    trow["e2e_ms"] / row["e2e_ms"]
                    if trow["status"] == "ok" and row["status"] == "ok" and row.get("e2e_ms") else None
                ),
                objective_pass=(trow["status"] == "ok" and expected in combined) if expected else None,
                finish_reason=trow.get("finish_reason"), response=tcontent, reasoning=treasoning,
            ))

    ok = [r for r in results if r["status"] == "ok"]
    objective = [r for r in results if r["objective_pass"] is not None]
    out_tokens = [r["output_tokens"] for r in ok if r["output_tokens"] is not None]
    token_mults = [p["token_multiplier"] for p in thinking_probes if p["token_multiplier"] is not None]
    e2e_mults = [p["e2e_multiplier"] for p in thinking_probes if p["e2e_multiplier"] is not None]
    summary = dict(
        arm=arm_name,
        prompts_total=len(results),
        prompts_succeeded=len(ok),
        objective_total=len(objective),
        objective_passed=sum(bool(r["objective_pass"]) for r in objective),
        degenerate_count=sum(bool(r["degenerate"]) for r in results),
        natural_eos_stop_count=sum(r["finish_reason"] == "stop" for r in ok),
        output_tokens_stats=summarize_distribution(out_tokens),
        latency=summarize_latency(ok),
        thinking_mode_mean_token_multiplier=mean(token_mults) if token_mults else None,
        thinking_mode_mean_e2e_multiplier=mean(e2e_mults) if e2e_mults else None,
        results=results,
        thinking_probes=thinking_probes,
    )
    save_json(out / "quality_gate.json", summary)
    return summary


def compare_quality_gates(fp16_gate, fp8_gate):
    if not fp16_gate or not fp8_gate:
        return None
    fp16_map = {r["id"]: r for r in fp16_gate["results"]}
    fp8_map = {r["id"]: r for r in fp8_gate["results"]}
    exact_matches = 0
    similarities = []
    diffs = []
    for prompt_id, ref in fp16_map.items():
        cand = fp8_map.get(prompt_id)
        if not cand:
            continue
        ratio = SequenceMatcher(None, ref["response"], cand["response"]).ratio()
        similarities.append(ratio)
        if ref["response"] == cand["response"]:
            exact_matches += 1
        elif ref["objective_pass"] != cand["objective_pass"] or ratio < 0.85:
            diffs.append(dict(
                id=prompt_id, similarity=ratio,
                fp16_pass=ref["objective_pass"], fp8_pass=cand["objective_pass"],
                fp16_tokens=ref["output_tokens"], fp8_tokens=cand["output_tokens"],
            ))
    fp8_passed_gate = (
        fp8_gate["prompts_succeeded"] == fp8_gate["prompts_total"]
        and fp8_gate["objective_passed"] >= fp16_gate["objective_passed"]
        and fp8_gate["degenerate_count"] <= fp16_gate["degenerate_count"]
    )
    return dict(
        fp16_arm=fp16_gate["arm"], fp8_arm=fp8_gate["arm"],
        fp16_objective_passed=fp16_gate["objective_passed"],
        fp8_objective_passed=fp8_gate["objective_passed"],
        objective_total=fp16_gate["objective_total"],
        fp16_degenerate_count=fp16_gate["degenerate_count"],
        fp8_degenerate_count=fp8_gate["degenerate_count"],
        exact_match_count=exact_matches,
        exact_match_rate=exact_matches / len(similarities) if similarities else None,
        mean_text_similarity=mean(similarities) if similarities else None,
        min_text_similarity=min(similarities) if similarities else None,
        fp8_passed_quality_gate=fp8_passed_gate,
        notable_differences=diffs,
    )


def summarize_arm_replay(out, arm, records, samples, expected_count, duration, targets,
                         ready_seconds, kv_tokens, metrics_before, metrics_after):
    successes = [row for row in records if row["status"] == "ok"]
    for row in records:
        row["meets_latency_target"] = (
            row["status"] == "ok" and row["ttft_ms"] <= targets["ttft_ms"] and row["e2e_ms"] <= targets["e2e_ms"]
        )
    qualified = sum(row["meets_latency_target"] for row in records)
    qualified_18s = sum(
        row["status"] == "ok" and row["ttft_ms"] <= targets["ttft_ms"] and row["e2e_ms"] <= 18000
        for row in records
    )
    duration_with_drain = max(duration, max((row["completion_offset_seconds"] for row in records), default=0))
    completed_in_window = sum(row["completion_offset_seconds"] < duration for row in successes)
    gpu_rate = targets["gpu_hourly_usd"]
    normalized_cost = duration_with_drain / (3600 * qualified) if qualified else None
    queue_summary = save_metrics_samples(out, samples, duration)
    latency = summarize_latency(successes)
    itl = summarize_itl(successes)
    summary = dict(
        arm=arm["name"], label=arm["label"], source="in_session", status="ok",
        enforce_eager=arm["enforce_eager"], gpu_memory_utilization=arm["gpu_memory_utilization"],
        kv_cache_dtype=arm["kv_cache_dtype"], max_num_seqs=arm["max_num_seqs"],
        max_num_batched_tokens=arm["max_num_batched_tokens"],
        server_ready_seconds=ready_seconds, kv_cache_tokens=kv_tokens,
        measurement_complete=(
            len(records) == expected_count
            and all(row["dispatch_offset_seconds"] < duration for row in records)
            and len(successes) == expected_count
        ),
        scheduled_requests=expected_count, attempted_requests=len(records),
        succeeded_requests=len(successes), failed_requests=len(records) - len(successes),
        qualifying_requests=qualified, qualifying_share=qualified / len(records) if records else None,
        qualifying_requests_at_18s_e2e=qualified_18s,
        arrival_window_seconds=duration, serving_seconds_including_drain=duration_with_drain,
        requests_completed_in_window=completed_in_window,
        completed_requests_per_minute_in_window=60 * completed_in_window / duration,
        input_tokens=sum(row["input_tokens"] for row in successes),
        output_tokens=sum(row["output_tokens"] for row in successes),
        output_tokens_per_second_including_drain=sum(row["output_tokens"] for row in successes) / duration_with_drain,
        qualifying_requests_per_gpu_hour=3600 * qualified / duration_with_drain,
        gpu_cost_per_qualifying_request_at_1_usd_per_hour=normalized_cost,
        gpu_cost_per_qualifying_request_usd=(
            normalized_cost * gpu_rate if normalized_cost is not None and gpu_rate is not None else None
        ),
        max_dispatch_lag_ms=max((row["dispatch_lag_ms"] for row in records), default=None),
        preemptions=metric_delta(metrics_before, metrics_after, "preemptions_total"),
        **queue_summary,
        targets=targets, latency=latency, itl_ms=itl, profiles={},
    )
    for profile in PROFILES:
        group = [row for row in records if row["profile"] == profile]
        group_ok = [row for row in group if row["status"] == "ok"]
        summary["profiles"][profile] = dict(
            attempted=len(group), qualifying=sum(row["meets_latency_target"] for row in group),
            latency=summarize_latency(group_ok), itl_ms=summarize_itl(group_ok),
        )
    save_request_records(out, records, extra_fields=TRACE_FIELDS)
    save_json(out / "summary.json", summary)
    return summary


def failed_arm_summary(arm, error_text, targets):
    return dict(
        arm=arm["name"], label=arm["label"], source="in_session", status="failed", error=error_text,
        enforce_eager=arm["enforce_eager"], gpu_memory_utilization=arm["gpu_memory_utilization"],
        kv_cache_dtype=arm["kv_cache_dtype"], max_num_seqs=arm["max_num_seqs"],
        max_num_batched_tokens=arm["max_num_batched_tokens"],
        server_ready_seconds=None, kv_cache_tokens=None, measurement_complete=False,
        scheduled_requests=150, attempted_requests=0, succeeded_requests=0, failed_requests=0,
        qualifying_requests=0, qualifying_share=0.0, qualifying_requests_at_18s_e2e=0,
        serving_seconds_including_drain=None, output_tokens_per_second_including_drain=None,
        qualifying_requests_per_gpu_hour=0.0,
        gpu_cost_per_qualifying_request_at_1_usd_per_hour=None,
        gpu_cost_per_qualifying_request_usd=None,
        peak_kv_cache_fraction=None, waiting_peak=None, preemptions=None,
        targets=targets, latency={}, itl_ms={}, profiles={},
    )


def select_winning_arm(arms, results, quality_comparison):
    arm_by_name = {arm["name"]: arm for arm in arms}
    fp8_blocked = bool(quality_comparison and not quality_comparison["fp8_passed_quality_gate"])
    eligible = []
    rejected = []
    for result in results:
        name = result["arm"]
        if result.get("status") != "ok" or not result.get("measurement_complete") or result.get("failed_requests"):
            rejected.append(dict(arm=name, reason=result.get("error") or "incomplete_or_failed"))
            continue
        if fp8_blocked and result.get("kv_cache_dtype") == "fp8":
            rejected.append(dict(arm=name, reason="fp8_failed_quality_gate"))
            continue
        eligible.append(result)
    if not eligible:
        return None, dict(winner=None, fp8_blocked=fp8_blocked, rejected=rejected)
    best_goodput = max(r.get("qualifying_requests_per_gpu_hour") or 0.0 for r in eligible)
    top_goodput = [r for r in eligible if (r.get("qualifying_requests_per_gpu_hour") or 0.0) >= 0.99 * best_goodput]
    best_e2e = min(r.get("latency", {}).get("e2e_ms", {}).get("p95") or float("inf") for r in top_goodput)
    e2e_band = best_e2e + max(150.0, 0.02 * best_e2e)
    finalists = [r for r in top_goodput if (r.get("latency", {}).get("e2e_ms", {}).get("p95") or float("inf")) <= e2e_band]
    best = max(
        finalists,
        key=lambda r: (
            r.get("kv_cache_tokens") or 0,
            -(r.get("latency", {}).get("ttft_ms", {}).get("p50") or float("inf")),
            -(r.get("latency", {}).get("e2e_ms", {}).get("p95") or float("inf")),
            -(r.get("itl_ms", {}).get("p95") or float("inf")),
        ),
    )
    return arm_by_name[best["arm"]], dict(
        winner=best["arm"],
        label=best["label"],
        fp8_blocked=fp8_blocked,
        qualifying_requests=best["qualifying_requests"],
        qualifying_requests_per_gpu_hour=best["qualifying_requests_per_gpu_hour"],
        p95_ttft_ms=best["latency"].get("ttft_ms", {}).get("p95"),
        p95_tpot_ms=best["latency"].get("tpot_ms", {}).get("p95"),
        p95_e2e_ms=best["latency"].get("e2e_ms", {}).get("p95"),
        p95_itl_ms=best["itl_ms"].get("p95"),
        config={
            k: arm_by_name[best["arm"]][k]
            for k in ("enforce_eager", "gpu_memory_utilization", "kv_cache_dtype", "max_num_seqs", "max_num_batched_tokens")
        },
        rejected=rejected,
    )


def arm_csv_row(result, hourly_rate):
    if result.get("source", "").startswith("archived_"):
        row = dict(result)
        norm = row.get("gpu_cost_per_qualifying_request_at_1_usd_per_hour")
        row["gpu_cost_per_qualifying_request_usd"] = norm * hourly_rate if norm is not None and hourly_rate else None
        return row
    lat = result.get("latency") or {}
    itl = result.get("itl_ms") or {}
    return dict(
        arm=result["arm"], source=result["source"], status=result["status"],
        measurement_complete=result["measurement_complete"],
        enforce_eager=result["enforce_eager"], gpu_memory_utilization=result["gpu_memory_utilization"],
        kv_cache_dtype=result["kv_cache_dtype"], max_num_seqs=result["max_num_seqs"],
        max_num_batched_tokens=result["max_num_batched_tokens"],
        server_ready_seconds=result["server_ready_seconds"], kv_cache_tokens=result["kv_cache_tokens"],
        scheduled_requests=result["scheduled_requests"], attempted_requests=result["attempted_requests"],
        succeeded_requests=result["succeeded_requests"], failed_requests=result["failed_requests"],
        qualifying_requests=result["qualifying_requests"], qualifying_share=result["qualifying_share"],
        qualifying_requests_at_18s_e2e=result["qualifying_requests_at_18s_e2e"],
        serving_seconds_including_drain=result["serving_seconds_including_drain"],
        output_tokens_per_second_including_drain=result["output_tokens_per_second_including_drain"],
        qualifying_requests_per_gpu_hour=result["qualifying_requests_per_gpu_hour"],
        gpu_cost_per_qualifying_request_at_1_usd_per_hour=result["gpu_cost_per_qualifying_request_at_1_usd_per_hour"],
        gpu_cost_per_qualifying_request_usd=result["gpu_cost_per_qualifying_request_usd"],
        p50_ttft_ms=lat.get("ttft_ms", {}).get("p50"), p95_ttft_ms=lat.get("ttft_ms", {}).get("p95"),
        p50_tpot_ms=lat.get("tpot_ms", {}).get("p50"), p95_tpot_ms=lat.get("tpot_ms", {}).get("p95"),
        p50_e2e_ms=lat.get("e2e_ms", {}).get("p50"), p95_e2e_ms=lat.get("e2e_ms", {}).get("p95"),
        p50_itl_ms=itl.get("p50"), p95_itl_ms=itl.get("p95"),
        p99_itl_ms=itl.get("p99"), max_itl_ms=itl.get("max"),
        peak_kv_cache_fraction=result.get("peak_kv_cache_fraction"),
        waiting_peak=result.get("waiting_peak"), preemptions=result.get("preemptions"),
    )


def save_stage1_comparison(out, results, targets, *, include_archived_reference=True, quality_comparison=None, winner_info=None):
    rows = []
    if include_archived_reference:
        rows.append(arm_csv_row(ARCHIVED_EAGER_REFERENCE, targets["gpu_hourly_usd"]))
    rows.extend(arm_csv_row(result, targets["gpu_hourly_usd"]) for result in results)
    save_json(out / "summary.json", dict(
        model_id=MODEL_ID, revision=MODEL_REVISION, gpu="NVIDIA L4", vllm=VLLM_VERSION,
        targets=targets, archived_reference=ARCHIVED_EAGER_REFERENCE if include_archived_reference else None,
        arms=results, quality_comparison=quality_comparison, winner=winner_info,
        measurement_complete=bool(results) and all(r["measurement_complete"] for r in results),
    ))
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run_output_length_stage(port, out, prompt_ids, targets, duration, kv_tokens):
    print(f"Running Stage 3a output-length sweep ({OUTPUT_LENGTHS} tokens, {duration}s/level)", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    payloads = {tokens: output_length_payload(prompt_ids, tokens) for tokens in OUTPUT_LENGTHS}
    save_json(out / "request_profiles.json", payloads)
    levels, samples_by_len = [], {}
    for tokens, payload in payloads.items():
        level_out = out / f"output_{tokens}"
        level_out.mkdir()
        warmup_out = level_out / "warmup"
        warmup_out.mkdir()
        body = json.dumps(payload).encode("utf-8")
        measure = partial(
            measure_request, expected_input_tokens=INPUT_TOKENS,
            send_stream=partial(stream_request, endpoint=ENDPOINT, expected_output_tokens=tokens),
        )
        warmups, records, q_samples = [], [], []
        metrics_before = metrics_after = None
        try:
            print(f"Warming up {tokens}-token output length", flush=True)
            origin = time.perf_counter()
            for idx in range(1, WARMUP_REQUESTS + 1):
                row = measure(idx, "warmup", port, body, origin)
                warmups.append(row)
                if row["status"] != "ok":
                    raise RuntimeError(f"{tokens}-token warmup failed: {row['error']}")
            metrics_before = metrics_sample(port, time.perf_counter())
            origin = time.perf_counter()
            stop = Event()
            sampler = Thread(target=sample_vllm_metrics, args=(port, origin, stop, q_samples, QUEUE_SAMPLE_SECONDS), daemon=True)
            sampler.start()
            try:
                print(f"Measuring {tokens} output tokens at {ARRIVAL_RATE} req/min for {duration}s", flush=True)
                collect_arrivals(records, port, body, origin, ARRIVAL_RATE, duration, measure=measure)
            finally:
                stop.set()
                sampler.join()
                q_samples.append(metrics_sample(port, origin))
                metrics_after = q_samples[-1]
        finally:
            save_request_records(warmup_out, warmups)
            successful = [row for row in records if row["status"] == "ok"]
            for row in records:
                row["meets_latency_target"] = (
                    row["status"] == "ok" and row["ttft_ms"] <= targets["ttft_ms"] and row["e2e_ms"] <= targets["e2e_ms"]
                )
            qualifying = sum(row["meets_latency_target"] for row in records)
            expected = round(ARRIVAL_RATE * duration / 60)
            serving_seconds = max(duration, max((row["completion_offset_seconds"] for row in records), default=0))
            norm_cost = serving_seconds / (3600 * qualifying) if qualifying else None
            hourly = targets["gpu_hourly_usd"]
            q_summary = save_metrics_samples(level_out, q_samples, duration)
            level_summary = dict(
                output_tokens_per_request=tokens, kv_cache_tokens=kv_tokens,
                measurement_complete=(
                    len(records) == expected and len(successful) == expected
                    and all(row["dispatch_offset_seconds"] < duration for row in records)
                ),
                scheduled_requests=expected, attempted_requests=len(records),
                succeeded_requests=len(successful), failed_requests=len(records) - len(successful),
                qualifying_requests=qualifying, qualifying_share=qualifying / len(records) if records else None,
                arrival_window_seconds=duration, serving_seconds_including_drain=serving_seconds,
                drain_seconds=serving_seconds - duration,
                output_tokens_per_second=sum(row["output_tokens"] for row in successful) / serving_seconds,
                qualifying_requests_per_gpu_hour=3600 * qualifying / serving_seconds,
                gpu_cost_per_qualifying_request_at_1_usd_per_hour=norm_cost,
                gpu_cost_per_qualifying_request_usd=norm_cost * hourly if norm_cost is not None and hourly else None,
                preemptions=metric_delta(metrics_before, metrics_after, "preemptions_total"),
                **q_summary,
                latency=summarize_latency(successful), itl_ms=summarize_itl(successful),
            )
            save_request_records(
                level_out, records, extra_fields=("scheduled_offset_seconds", "dispatch_lag_ms", "meets_latency_target"),
            )
            save_json(level_out / "summary.json", level_summary)
            levels.append(level_summary)
            samples_by_len[tokens] = sample_answers(successful)

    rows = []
    for level in levels:
        row = {k: v for k, v in level.items() if k not in ("latency", "itl_ms")}
        for metric in LATENCY_FIELDS:
            for pct in ("p50", "p95"):
                row[f"{pct}_{metric}"] = level["latency"].get(metric, {}).get(pct)
        for pct in ("p50", "p95", "p99", "max"):
            row[f"{pct}_itl_ms"] = level["itl_ms"].get(pct)
        rows.append(row)
    save_json(out / "summary.json", dict(
        targets=targets, levels=levels,
        measurement_complete=len(levels) == len(OUTPUT_LENGTHS) and all(l["measurement_complete"] for l in levels),
    ))
    save_json(out / "sample_answers.json", samples_by_len)
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return levels


def build_shared_prefix_document():
    sources = []
    for rel in ("scripts/prepare_model.py", "benchmarks/architecture_analysis.py", "engines/vllm/smoke_test.py"):
        path = ROOT / rel
        if path.is_file():
            sources.append(f"# {path.name}\n{path.read_text(encoding='utf-8')}")
    # ~7,500 chars ≈ ~2,000 tokens of shared codebase context for multi-turn / RAG prefix caching.
    text = "\n\n".join(sources)[:7500]
    return (
        "You are a senior inference systems reviewer. Read the shared repository excerpt below carefully "
        "and answer the specific engineering question concisely.\n\n" + text
    )


def prefix_trace(duration=PREFIX_REPLAY_SECONDS):
    trace = []
    for group, start in enumerate(range(0, duration, 10)):
        for pos in range(5):
            offset = start + (pos * 2 if group % 2 == 0 else 0)
            trace.append(dict(
                request_index=len(trace) + 1, scheduled_offset_seconds=offset,
                question_index=len(trace) % len(PREFIX_FOLLOWUPS),
            ))
    return trace


def run_prefix_mode(port, out, mode_name, trace, shared_doc, targets, duration, kv_tokens):
    print(f"Running Stage 3b shared-prefix replay ({mode_name}, {len(trace)} reqs over {duration}s)", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    bodies = []
    for question in PREFIX_FOLLOWUPS:
        payload = dict(
            model=SERVED_MODEL,
            messages=[
                {"role": "system", "content": shared_doc},
                {"role": "user", "content": question},
            ],
            max_tokens=PREFIX_OUTPUT_TOKENS, min_tokens=PREFIX_OUTPUT_TOKENS, ignore_eos=True,
            temperature=0, seed=0, stream=True, return_token_ids=True,
            stream_options={"include_usage": True}, chat_template_kwargs={"enable_thinking": False},
        )
        bodies.append(json.dumps(payload).encode("utf-8"))

    measure_fn = partial(
        measure_request,
        send_stream=partial(stream_request, endpoint="/v1/chat/completions", expected_output_tokens=PREFIX_OUTPUT_TOKENS),
    )
    warmup_dir = out / "warmup"
    warmup_dir.mkdir(exist_ok=True)
    warmups = []
    origin = time.perf_counter()
    for idx in range(2):
        row = measure_fn(idx + 1, "warmup", port, bodies[idx], origin)
        warmups.append(row)
        if row["status"] != "ok":
            save_request_records(warmup_dir, warmups)
            raise RuntimeError(f"Prefix warmup failed ({mode_name}): {row['error']}")
    save_request_records(warmup_dir, warmups)

    metrics_before = metrics_sample(port, time.perf_counter())
    origin = time.perf_counter()
    records, q_samples = [], []
    stop = Event()
    sampler = Thread(target=sample_vllm_metrics, args=(port, origin, stop, q_samples, QUEUE_SAMPLE_SECONDS), daemon=True)
    sampler.start()
    try:
        def send_one(entry):
            row = measure_fn(entry["request_index"], "measured", port, bodies[entry["question_index"]], origin)
            row["scheduled_offset_seconds"] = entry["scheduled_offset_seconds"]
            row["dispatch_lag_ms"] = 1000 * (row["dispatch_offset_seconds"] - entry["scheduled_offset_seconds"])
            return row

        with ThreadPoolExecutor(max_workers=len(trace)) as executor:
            futures = []
            try:
                for entry in trace:
                    wait_until(origin + entry["scheduled_offset_seconds"])
                    futures.append(executor.submit(send_one, entry))
                wait_until(origin + duration)
            finally:
                for future in as_completed(futures):
                    records.append(future.result())
    finally:
        stop.set()
        sampler.join()
        q_samples.append(metrics_sample(port, origin))
        metrics_after = q_samples[-1]

    successes = [row for row in records if row["status"] == "ok"]
    for row in records:
        row["meets_latency_target"] = (
            row["status"] == "ok" and row["ttft_ms"] <= targets["ttft_ms"] and row["e2e_ms"] <= targets["e2e_ms"]
        )
    qualified = sum(row["meets_latency_target"] for row in records)
    serving_seconds = max(duration, max((row["completion_offset_seconds"] for row in records), default=0))
    norm_cost = serving_seconds / (3600 * qualified) if qualified else None
    hourly = targets["gpu_hourly_usd"]
    hits = metric_delta(metrics_before, metrics_after, "prefix_cache_hits_total")
    queries = metric_delta(metrics_before, metrics_after, "prefix_cache_queries_total")
    q_summary = save_metrics_samples(out, q_samples, duration)
    summary = dict(
        mode=mode_name, kv_cache_tokens=kv_tokens,
        measurement_complete=len(records) == len(trace) and len(successes) == len(trace),
        scheduled_requests=len(trace), succeeded_requests=len(successes),
        failed_requests=len(records) - len(successes),
        qualifying_requests=qualified, qualifying_share=qualified / len(records) if records else None,
        serving_seconds_including_drain=serving_seconds,
        mean_input_tokens=mean(r["input_tokens"] for r in successes) if successes else None,
        output_tokens_per_second_including_drain=sum(r["output_tokens"] for r in successes) / serving_seconds,
        qualifying_requests_per_gpu_hour=3600 * qualified / serving_seconds,
        gpu_cost_per_qualifying_request_at_1_usd_per_hour=norm_cost,
        gpu_cost_per_qualifying_request_usd=norm_cost * hourly if norm_cost is not None and hourly else None,
        prefix_cache_hits_delta=hits, prefix_cache_queries_delta=queries,
        prefix_cache_hit_rate=hits / queries if hits is not None and queries else None,
        preemptions=metric_delta(metrics_before, metrics_after, "preemptions_total"),
        **q_summary,
        latency=summarize_latency(successes), itl_ms=summarize_itl(successes),
    )
    save_request_records(
        out, records, extra_fields=("scheduled_offset_seconds", "dispatch_lag_ms", "meets_latency_target"),
    )
    save_json(out / "summary.json", summary)
    return summary


PLOT_STAGE1 = """
import csv, os, sys
from pathlib import Path
os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt

out = Path(sys.argv[1])
with (out / "comparison.csv").open(newline="", encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f) if r["status"] in ("ok", "reference")]
if not rows:
    raise SystemExit(0)
names = [r["arm"].replace("archived_06_", "ref:").replace("compiled_", "") for r in rows]
x = range(len(names))

def vals(key, scale=1.0):
    return [float(r[key]) / scale if r.get(key) not in (None, "") else float("nan") for r in rows]

fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
axes[0, 0].bar([i - 0.18 for i in x], vals("p95_ttft_ms", 1000), width=0.35, label="p95 TTFT (s)")
axes[0, 0].bar([i + 0.18 for i in x], vals("p95_e2e_ms", 1000), width=0.35, label="p95 E2E (s)")
axes[0, 0].axhline(15.0, color="grey", linestyle="--", label="15 s E2E target")
axes[0, 0].set_ylabel("Seconds"); axes[0, 0].legend(); axes[0, 0].set_title("Latency vs. E2E target")

axes[0, 1].bar([i - 0.18 for i in x], vals("p95_tpot_ms"), width=0.35, label="p95 TPOT (ms)")
axes[0, 1].bar([i + 0.18 for i in x], vals("p95_itl_ms"), width=0.35, label="p95 ITL (ms)")
axes[0, 1].set_ylabel("Milliseconds"); axes[0, 1].legend(); axes[0, 1].set_title("Decode speed & mid-stream stalls")

axes[1, 0].bar(x, vals("qualifying_requests_per_gpu_hour"), width=0.55)
axes[1, 0].set_ylabel("Qualifying reqs / GPU-hour"); axes[1, 0].set_title("Goodput (TTFT <= 2s & E2E <= 15s)")

cost_key = "gpu_cost_per_qualifying_request_usd"
cost_label = "USD / 1,000 qualifying reqs"
if all(r.get(cost_key) in (None, "") for r in rows):
    cost_key = "gpu_cost_per_qualifying_request_at_1_usd_per_hour"
    cost_label = "USD / 1,000 qualifying reqs (@ $1/hr)"
axes[1, 1].bar(x, vals(cost_key, 0.001), width=0.55)
axes[1, 1].set_ylabel(cost_label); axes[1, 1].set_title("Normalized GPU cost")

for ax in axes.flat:
    ax.set_xticks(list(x), names, rotation=18, ha="right")
    ax.grid(axis="y", alpha=0.3)
fig.suptitle("vLLM Optimization Ablation on L4 (exact 06 mixed replay trace)")
fig.savefig(out / "metrics.png", dpi=160)
"""

PLOT_STAGE3B = """
import csv, os, sys
from pathlib import Path
os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt

out = Path(sys.argv[1])
with (out / "comparison.csv").open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
if not rows:
    raise SystemExit(0)
labels = [r["mode"].replace("prefix_cache_", "APC ").upper() for r in rows]
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), layout="constrained")
for ax, key, ylabel, scale in (
    (axes[0], "p95_ttft_ms", "p95 TTFT (s)", 1000.0),
    (axes[1], "p95_e2e_ms", "p95 E2E (s)", 1000.0),
    (axes[2], "qualifying_requests_per_gpu_hour", "Qualifying reqs / GPU-hour", 1.0),
):
    vals = [float(r[key]) / scale if r.get(key) not in (None, "") else float("nan") for r in rows]
    ax.bar(labels, vals, width=0.5)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
fig.suptitle("Shared-Prefix Burst Replay: Prefix Caching OFF vs. ON")
fig.savefig(out / "metrics.png", dpi=160)
"""


def run_suite(python, model_path, out, *, prompts_path, targets, arms, run_eager_baseline,
              skip_quality_gate, skip_output_sweep, skip_prefix_caching,
              output_sweep_seconds, prefix_replay_seconds, drive, relative):
    payloads = load_payloads(prompts_path)
    bodies = {profile: json.dumps(payload).encode("utf-8") for profile, payload in payloads.items()}
    trace = mixed_trace()
    save_json(out / "request_profiles.json", payloads)
    save_json(out / "trace.json", trace)
    save_json(out / "benchmark_config.json", dict(
        endpoint=ENDPOINT, arrival_window_seconds=ARRIVAL_SECONDS, mean_offered_requests_per_minute=30,
        context_length=CONTEXT_LENGTH, vllm=VLLM_VERSION, targets=targets, arms=arms,
        run_eager_baseline=run_eager_baseline, skip_quality_gate=skip_quality_gate,
        skip_output_sweep=skip_output_sweep, skip_prefix_caching=skip_prefix_caching,
        output_sweep_seconds=output_sweep_seconds, prefix_replay_seconds=prefix_replay_seconds,
    ))

    results = []
    quality_gates = {}
    stage1_dir = out / "stage1_ablation"
    stage1_dir.mkdir()

    for arm in arms:
        arm_out = stage1_dir / arm["name"]
        arm_out.mkdir()
        save_json(arm_out / "arm_config.json", arm)
        print(f"\n=== Stage 1 Arm: {arm['name']} ({arm['label']}) ===", flush=True)
        try:
            with serve_model(
                python, model_path, arm_out,
                max_num_seqs=arm["max_num_seqs"], max_model_len=CONTEXT_LENGTH,
                gpu_memory_utilization=arm["gpu_memory_utilization"],
                kv_cache_dtype=arm["kv_cache_dtype"],
                enforce_eager=arm["enforce_eager"],
                enable_prefix_caching=False,
                max_num_batched_tokens=arm["max_num_batched_tokens"],
            ) as (port, ready_seconds):
                kv_tokens = parse_kv_cache_tokens(arm_out / "server.log")
                save_json(arm_out / "server_startup.json", dict(
                    server_ready_seconds=ready_seconds, kv_cache_tokens=kv_tokens,
                ))
                verify_engine("vllm", port, model_path, arm_out, bodies)
                metrics_before = metrics_sample(port, time.perf_counter())
                origin = time.perf_counter()
                records, q_samples = [], []
                stop = Event()
                sampler = Thread(
                    target=sample_vllm_metrics, args=(port, origin, stop, q_samples, QUEUE_SAMPLE_SECONDS), daemon=True,
                )
                sampler.start()
                try:
                    collect_trace(records, port, bodies, trace, ARRIVAL_SECONDS)
                finally:
                    stop.set()
                    sampler.join()
                    q_samples.append(metrics_sample(port, origin))
                    metrics_after = q_samples[-1]
                summary = summarize_arm_replay(
                    arm_out, arm, records, q_samples, len(trace), ARRIVAL_SECONDS, targets,
                    ready_seconds, kv_tokens, metrics_before, metrics_after,
                )
                results.append(summary)
                if arm["run_quality_gate"] and not skip_quality_gate:
                    gate = run_quality_gate(port, arm_out, arm["name"])
                    quality_gates[arm["kv_cache_dtype"]] = gate
        except Exception as error:
            print(f"Arm {arm['name']} failed: {error}", file=sys.stderr, flush=True)
            save_json(arm_out / "error.json", {"error": str(error), "traceback": traceback.format_exc()})
            results.append(failed_arm_summary(arm, str(error), targets))
        finally:
            q_comp = compare_quality_gates(quality_gates.get("auto"), quality_gates.get("fp8"))
            if q_comp:
                save_json(out / "quality_comparison.json", q_comp)
            _, w_info = select_winning_arm(arms, results, q_comp)
            save_stage1_comparison(
                out, results, targets,
                include_archived_reference=not run_eager_baseline,
                quality_comparison=q_comp, winner_info=w_info,
            )
            sync_to_drive(out, drive, relative)

    quality_comparison = compare_quality_gates(quality_gates.get("auto"), quality_gates.get("fp8"))
    if quality_comparison:
        save_json(out / "quality_comparison.json", quality_comparison)
    winner_arm, winner_info = select_winning_arm(arms, results, quality_comparison)
    save_json(out / "winner.json", winner_info)
    save_stage1_comparison(
        out, results, targets,
        include_archived_reference=not run_eager_baseline,
        quality_comparison=quality_comparison, winner_info=winner_info,
    )
    run_logged([str(python), "-c", PLOT_STAGE1, str(out)], out / "plot_stage1.log")
    sync_to_drive(out, drive, relative)

    if winner_arm is None:
        raise RuntimeError("No Stage 1 optimization arm completed cleanly. See comparison.csv and arm logs.")

    if not skip_output_sweep or not skip_prefix_caching:
        shared_doc = build_shared_prefix_document()
        p_trace = prefix_trace(prefix_replay_seconds)
        prefix_results = []
        s3_off_dir = out / "stage3_winner_server_prefix_off"
        s3_off_dir.mkdir()
        print(f"\n=== Stage 3 on Winning Config: {winner_arm['name']} ===", flush=True)
        with serve_model(
            python, model_path, s3_off_dir,
            max_num_seqs=winner_arm["max_num_seqs"], max_model_len=CONTEXT_LENGTH,
            gpu_memory_utilization=winner_arm["gpu_memory_utilization"],
            kv_cache_dtype=winner_arm["kv_cache_dtype"],
            enforce_eager=winner_arm["enforce_eager"],
            enable_prefix_caching=False,
            max_num_batched_tokens=winner_arm["max_num_batched_tokens"],
        ) as (port, ready_seconds):
            kv_tokens = parse_kv_cache_tokens(s3_off_dir / "server.log")
            save_json(s3_off_dir / "server_startup.json", dict(
                winner=winner_arm["name"], server_ready_seconds=ready_seconds, kv_cache_tokens=kv_tokens,
            ))
            if not skip_output_sweep:
                s3a_dir = out / "stage3a_output_length_sweep"
                run_output_length_stage(
                    port, s3a_dir, payloads["medium"]["prompt"],
                    targets, output_sweep_seconds, kv_tokens,
                )
                run_logged([str(python), "-c", PLOT_STAGE3A, str(s3a_dir)], s3a_dir / "plot.log")
                sync_to_drive(out, drive, relative)
            if not skip_prefix_caching:
                s3b_dir = out / "stage3b_prefix_caching"
                s3b_dir.mkdir(exist_ok=True)
                save_json(s3b_dir / "trace.json", p_trace)
                prefix_results.append(run_prefix_mode(
                    port, s3b_dir / "prefix_cache_off", "prefix_cache_off",
                    p_trace, shared_doc, targets, prefix_replay_seconds, kv_tokens,
                ))
                sync_to_drive(out, drive, relative)

        if not skip_prefix_caching:
            s3_on_dir = out / "stage3_winner_server_prefix_on"
            s3_on_dir.mkdir()
            with serve_model(
                python, model_path, s3_on_dir,
                max_num_seqs=winner_arm["max_num_seqs"], max_model_len=CONTEXT_LENGTH,
                gpu_memory_utilization=winner_arm["gpu_memory_utilization"],
                kv_cache_dtype=winner_arm["kv_cache_dtype"],
                enforce_eager=winner_arm["enforce_eager"],
                enable_prefix_caching=True,
                max_num_batched_tokens=winner_arm["max_num_batched_tokens"],
            ) as (port, ready_seconds):
                kv_tokens = parse_kv_cache_tokens(s3_on_dir / "server.log")
                save_json(s3_on_dir / "server_startup.json", dict(
                    winner=winner_arm["name"], server_ready_seconds=ready_seconds, kv_cache_tokens=kv_tokens,
                ))
                s3b_dir = out / "stage3b_prefix_caching"
                prefix_results.append(run_prefix_mode(
                    port, s3b_dir / "prefix_cache_on", "prefix_cache_on",
                    p_trace, shared_doc, targets, prefix_replay_seconds, kv_tokens,
                ))
            p_rows = []
            for item in prefix_results:
                row = {k: v for k, v in item.items() if k not in ("latency", "itl_ms")}
                for metric in LATENCY_FIELDS:
                    for pct in ("p50", "p95"):
                        row[f"{pct}_{metric}"] = item["latency"].get(metric, {}).get(pct)
                for pct in ("p50", "p95", "p99", "max"):
                    row[f"{pct}_itl_ms"] = item["itl_ms"].get(pct)
                p_rows.append(row)
            save_json(s3b_dir / "summary.json", dict(winner=winner_arm["name"], modes=prefix_results))
            with (s3b_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=p_rows[0].keys())
                writer.writeheader()
                writer.writerows(p_rows)
            run_logged([str(python), "-c", PLOT_STAGE3B, str(s3b_dir)], s3b_dir / "plot.log")
            sync_to_drive(out, drive, relative)


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--prompts", type=Path, required=True, help="Archived mixed_prompts.json from notebook 06.")
    parser.add_argument("--ttft-target-ms", type=float, default=2000)
    parser.add_argument("--e2e-target-ms", type=float, default=15000)
    parser.add_argument("--gpu-hourly-usd", type=float)
    parser.add_argument("--run-eager-baseline", action="store_true", help="Also run eager 0.85 FP16 KV in-session.")
    parser.add_argument("--high-gpu-mem", type=float, default=HIGH_GPU_MEMORY_DEFAULT)
    parser.add_argument("--batched-tokens", type=int, default=TUNED_BATCHED_TOKENS_DEFAULT)
    parser.add_argument("--tuned-max-seqs", type=int, default=TUNED_MAX_SEQS_DEFAULT)
    parser.add_argument("--arms", help="Optional comma-separated subset of arm names to run.")
    parser.add_argument("--skip-quality-gate", action="store_true")
    parser.add_argument("--skip-output-sweep", action="store_true")
    parser.add_argument("--skip-prefix-caching", action="store_true")
    parser.add_argument("--output-sweep-seconds", type=int, default=ARRIVAL_SECONDS)
    parser.add_argument("--prefix-replay-seconds", type=int, default=PREFIX_REPLAY_SECONDS)
    args = parse_experiment_args(parser)
    targets = dict(ttft_ms=args.ttft_target_ms, e2e_ms=args.e2e_target_ms, gpu_hourly_usd=args.gpu_hourly_usd)
    if not args.prompts.is_file():
        parser.error(f"Archived prompt IDs not found at {args.prompts}")
    if any(value is not None and (not isfinite(value) or value <= 0) for value in targets.values()):
        parser.error("Latency targets and any GPU hourly rate must be positive finite numbers.")
    if not 0.5 <= args.high_gpu_mem <= 0.96:
        parser.error("--high-gpu-mem must be between 0.50 and 0.96.")
    if args.output_sweep_seconds <= 0 or args.output_sweep_seconds % 2 != 0:
        parser.error("--output-sweep-seconds must be a positive even integer.")
    if args.prefix_replay_seconds <= 0 or args.prefix_replay_seconds % 10 != 0:
        parser.error("--prefix-replay-seconds must be a positive multiple of 10.")
    selected = [s.strip() for s in args.arms.split(",") if s.strip()] if args.arms else None
    arms = build_arms(
        run_eager_baseline=args.run_eager_baseline,
        high_gpu_mem=args.high_gpu_mem,
        batched_tokens=args.batched_tokens,
        tuned_max_seqs=args.tuned_max_seqs,
        selected_names=selected,
    )

    def workload(python, model_path, out):
        relative = out.relative_to(ROOT)
        run_suite(
            python, model_path, out,
            prompts_path=args.prompts.resolve(), targets=targets, arms=arms,
            run_eager_baseline=args.run_eager_baseline,
            skip_quality_gate=args.skip_quality_gate,
            skip_output_sweep=args.skip_output_sweep,
            skip_prefix_caching=args.skip_prefix_caching,
            output_sweep_seconds=args.output_sweep_seconds,
            prefix_replay_seconds=args.prefix_replay_seconds,
            drive=args.drive, relative=relative,
        )

    run_experiment(
        args, "vllm_optimization_suite", "vLLM optimization ablation and winner validation",
        workload,
        extra_sources=(
            Path(__file__), Path(__file__).with_name("stream_benchmark.py"),
            Path(__file__).with_name("arrival_benchmark.py"),
            Path(__file__).with_name("mixed_benchmark.py"),
            Path(__file__).with_name("output_length_benchmark.py"),
        ),
        expected_gpu="NVIDIA L4",
    )


if __name__ == "__main__":
    main()
