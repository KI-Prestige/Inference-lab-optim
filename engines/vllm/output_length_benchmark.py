"""Measure how output length affects latency and GPU cost on one Colab L4."""

import csv
from functools import partial
import json
from math import isfinite
from pathlib import Path
import time

from arrival_benchmark import collect_arrivals
from smoke_test import (
    MODEL_ID, MODEL_REVISION, SERVED_MODEL, VLLM_VERSION, experiment_parser,
    parse_experiment_args, read_json, run_experiment, run_logged, save_json, serve_model,
)
from stream_benchmark import (
    LATENCY_FIELDS, measure_request, save_request_records, stream_request, summarize_latency,
)


INPUT_TOKENS = 1024
OUTPUT_LENGTHS = (128, 192, 256)
ARRIVAL_RATE = 30
ARRIVAL_SECONDS = 300
WARMUP_REQUESTS = 2
CONTEXT_LENGTH = 4352
SEQUENCE_LIMIT = 16
ENDPOINT = "/v1/completions"


def request_payload(prompt_ids, tokens):
    return dict(
        model=SERVED_MODEL, prompt=prompt_ids, max_tokens=tokens, min_tokens=tokens,
        ignore_eos=True, temperature=0, seed=0, stream=True, return_token_ids=True,
        stream_options={"include_usage": True},
    )


def sample_answers(successful):
    if not successful:
        return []
    ordered = sorted(successful, key=lambda row: row["request_index"])
    positions = sorted({0, len(ordered) // 2, len(ordered) - 1})
    samples = []
    for position in positions:
        row = ordered[position]
        text = "".join(
            choice.get("text") or ""
            for event in row["events"][:-1]
            for choice in json.loads(event["data"]).get("choices", [])
        )
        samples.append(dict(
            request_index=row["request_index"], output_tokens=row["output_tokens"],
            finish_reason=row["finish_reason"], meets_latency_target=row["meets_latency_target"],
            text=text,
        ))
    return samples


def save_level(out, records, output_tokens, targets):
    successful = [row for row in records if row["status"] == "ok"]
    for row in records:
        row["meets_latency_target"] = (
            row["status"] == "ok" and row["ttft_ms"] <= targets["ttft_ms"]
            and row["e2e_ms"] <= targets["e2e_ms"]
        )
    qualifying = sum(row["meets_latency_target"] for row in records)
    expected = round(ARRIVAL_RATE * ARRIVAL_SECONDS / 60)
    drain_end = max((row["completion_offset_seconds"] for row in records), default=0)
    serving_seconds = max(ARRIVAL_SECONDS, drain_end)
    normalized_cost = serving_seconds / (3600 * qualifying) if qualifying else None
    hourly_rate = targets["gpu_hourly_usd"]
    summary = dict(
        output_tokens_per_request=output_tokens,
        measurement_complete=(
            len(records) == expected
            and all(row["dispatch_offset_seconds"] < ARRIVAL_SECONDS for row in records)
        ),
        scheduled_requests=expected, attempted_requests=len(records),
        succeeded_requests=len(successful), failed_requests=len(records) - len(successful),
        qualifying_requests=qualifying, qualifying_share=qualifying / len(records) if records else None,
        arrival_window_seconds=ARRIVAL_SECONDS, serving_seconds_including_drain=serving_seconds,
        drain_seconds=serving_seconds - ARRIVAL_SECONDS,
        max_dispatch_lag_ms=max((row["dispatch_lag_ms"] for row in records), default=None),
        output_tokens_per_second=sum(row["output_tokens"] for row in successful) / serving_seconds,
        qualifying_requests_per_gpu_hour=qualifying * 3600 / serving_seconds,
        gpu_cost_per_qualifying_request_at_1_usd_per_hour=normalized_cost,
        gpu_cost_per_qualifying_request_usd=(
            normalized_cost * hourly_rate if normalized_cost is not None and hourly_rate is not None else None
        ),
        latency=summarize_latency(successful),
    )
    save_request_records(
        out, records, extra_fields=("scheduled_offset_seconds", "dispatch_lag_ms", "meets_latency_target"),
    )
    save_json(out / "summary.json", summary)
    return summary, sample_answers(successful)


def save_comparison(out, levels, targets):
    save_json(out / "summary.json", dict(
        model_id=MODEL_ID, revision=MODEL_REVISION, gpu="NVIDIA L4", vllm=VLLM_VERSION,
        targets=targets, levels=levels,
        measurement_complete=len(levels) == len(OUTPUT_LENGTHS) and all(
            level["measurement_complete"] and level["succeeded_requests"] for level in levels
        ),
    ))
    rows = []
    for level in levels:
        row = {key: value for key, value in level.items() if key != "latency"}
        for metric in LATENCY_FIELDS:
            for percentile in ("p50", "p95"):
                row[f"{percentile}_{metric}"] = level["latency"].get(metric, {}).get(percentile)
        rows.append(row)
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


PLOT = """
import json
import os
from pathlib import Path
import sys

os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt

out = Path(sys.argv[1])
summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
levels = summary["levels"]
targets = summary["targets"]
lengths = [level["output_tokens_per_request"] for level in levels]
fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
for ax, metric, label, scale in zip(
    axes.flat, ("ttft_ms", "tpot_ms", "e2e_ms"),
    ("Time to first token (s)", "Time per output token (ms)", "Completion latency (s)"),
    (1000, 1, 1000),
):
    for percentile in ("p50", "p95"):
        values = [level["latency"].get(metric, {}).get(percentile, float("nan")) / scale for level in levels]
        ax.plot(lengths, values, marker="o", label=percentile)
    if metric in targets:
        ax.axhline(targets[metric] / scale, color="grey", linestyle="--", label="Target")
    ax.set_ylabel(label)
    ax.legend()
cost_key = "gpu_cost_per_qualifying_request_usd"
cost_label = "GPU cost per qualifying request (USD)"
if targets["gpu_hourly_usd"] is None:
    cost_key = "gpu_cost_per_qualifying_request_at_1_usd_per_hour"
    cost_label = "GPU cost per qualifying request at $1/GPU-hour"
cost_ax = axes.flat[-1]
costs = [level[cost_key] if level[cost_key] is not None else float("nan") for level in levels]
cost_ax.plot(lengths, costs, marker="o")
cost_ax.set_ylabel(cost_label)
for ax in axes.flat:
    ax.set(xlabel="Output tokens per request", xticks=lengths)
    ax.grid(axis="y", alpha=0.3)
fig.savefig(out / "metrics.png", dpi=160)
"""


def run_sweep(python, model_path, out, *, prompt_path, targets):
    prompt = read_json(prompt_path)
    ids = prompt["token_ids"]
    if len(ids) != INPUT_TOKENS or any(type(token) is not int or token < 0 for token in ids):
        raise RuntimeError(f"Expected {INPUT_TOKENS} valid pretokenized prompt IDs.")
    payloads = {tokens: request_payload(ids, tokens) for tokens in OUTPUT_LENGTHS}
    save_json(out / "request_profiles.json", payloads)
    save_json(out / "benchmark_config.json", dict(
        endpoint=ENDPOINT, input_tokens=INPUT_TOKENS, output_lengths=OUTPUT_LENGTHS,
        prompt_source_run=prompt["source_run"], offered_requests_per_minute=ARRIVAL_RATE,
        arrival_interval_seconds=60 / ARRIVAL_RATE, arrival_window_seconds=ARRIVAL_SECONDS,
        warmup_requests_per_length=WARMUP_REQUESTS, context_length=CONTEXT_LENGTH,
        sequence_limit=SEQUENCE_LIMIT, targets=targets,
    ))

    levels, samples = [], {}
    try:
        with serve_model(
            python, model_path, out, max_num_seqs=SEQUENCE_LIMIT, max_model_len=CONTEXT_LENGTH,
        ) as (port, ready_seconds):
            save_json(out / "server_startup.json", {"server_ready_seconds": ready_seconds})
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
                warmups, records = [], []
                try:
                    print(f"Warming up the {tokens}-output-token workload", flush=True)
                    origin = time.perf_counter()
                    for index in range(1, WARMUP_REQUESTS + 1):
                        row = measure(index, "warmup", port, body, origin)
                        warmups.append(row)
                        if row["status"] != "ok":
                            raise RuntimeError(f"{tokens}-token warmup failed: {row['error']}")
                    print(f"Measuring {tokens} output tokens at {ARRIVAL_RATE} requests per minute", flush=True)
                    collect_arrivals(
                        records, port, body, time.perf_counter(), ARRIVAL_RATE, ARRIVAL_SECONDS, measure=measure,
                    )
                finally:
                    save_request_records(warmup_out, warmups)
                    summary, answers = save_level(level_out, records, tokens, targets)
                    levels.append(summary)
                    samples[tokens] = answers
    finally:
        if levels:
            save_comparison(out, levels, targets)
            save_json(out / "sample_answers.json", samples)
    run_logged([str(python), "-c", PLOT, str(out)], out / "plot.log")
    if not all(level["measurement_complete"] and level["succeeded_requests"] for level in levels):
        raise RuntimeError("Some levels have incomplete arrivals or no successful requests. See comparison.csv.")


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--prompt", type=Path, required=True, help="Archived 1,024-token prompt IDs.")
    parser.add_argument("--ttft-target-ms", type=float, default=2000)
    parser.add_argument("--e2e-target-ms", type=float, default=15000)
    parser.add_argument("--gpu-hourly-usd", type=float)
    args = parse_experiment_args(parser)
    targets = dict(ttft_ms=args.ttft_target_ms, e2e_ms=args.e2e_target_ms, gpu_hourly_usd=args.gpu_hourly_usd)
    if not args.prompt.is_file():
        parser.error(f"Archived prompt IDs not found at {args.prompt}")
    if any(value is not None and (not isfinite(value) or value <= 0) for value in targets.values()):
        parser.error("Latency targets and any GPU hourly rate must be positive finite numbers.")
    run_experiment(
        args, "output_length_benchmark", "vLLM output-length sweep",
        partial(run_sweep, prompt_path=args.prompt.resolve(), targets=targets),
        extra_sources=(
            Path(__file__), Path(__file__).with_name("stream_benchmark.py"),
            Path(__file__).with_name("arrival_benchmark.py"),
        ),
        expected_gpu="NVIDIA L4",
    )


if __name__ == "__main__":
    main()
