"""Measure open-loop serving capacity for the archived 4,096-token workload on an L4."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from functools import partial
import json
from pathlib import Path
from statistics import mean
from threading import Event, Thread
import time

from smoke_test import (
    MAX_OUTPUT_TOKENS, MODEL_ID, MODEL_REVISION, VLLM_VERSION, experiment_parser,
    parse_experiment_args, read_json, request, run_experiment, run_logged, save_json, serve_model,
)
from stream_benchmark import (
    LONG_PROMPT_TOKENS, benchmark_payload, collect_requests, measure_request, save_request_records,
    summarize_latency, tokenize_chat,
)


ARRIVAL_RATES = (18, 24, 30, 33)
ARRIVAL_SECONDS = 120
BURST_PROFILES = (("even", 30, 1), ("bursts_of_5", 30, 5))
BURST_ARRIVAL_SECONDS = 300
BURST_QUEUE_SAMPLE_SECONDS = 0.5
WARMUP_REQUESTS = 8
WARMUP_CONCURRENCY = 4
SERVER_MAX_SEQUENCES = 16
QUEUE_SAMPLE_SECONDS = 2
GAUGES = {
    "vllm:num_requests_waiting": "waiting_requests",
    "vllm:num_requests_running": "running_requests",
    "vllm:kv_cache_usage_perc": "kv_cache_fraction",
}


def read_queue(port):
    status, body = request(port, "/metrics", timeout=5)
    if status != 200:
        raise RuntimeError(f"vLLM /metrics returned HTTP {status}.")
    values = {}
    for line in body.decode("utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        sample, *parts = line.split()
        name = sample.split("{", 1)[0]
        if name in GAUGES:
            values[GAUGES[name]] = float(parts[0])
    if values.keys() != set(GAUGES.values()):
        raise RuntimeError("The vLLM running, waiting, and KV cache gauges were not all present.")
    return values


def queue_sample(port, origin):
    try:
        sample = read_queue(port)
    except (OSError, ValueError, RuntimeError) as error:
        sample = {"error": str(error)}
    sample["offset_seconds"] = time.perf_counter() - origin
    return sample


def sample_queue(port, origin, stop, samples, interval):
    while not stop.is_set():
        samples.append(queue_sample(port, origin))
        stop.wait(interval)


def wait_until(target):
    remaining = target - time.perf_counter()
    if remaining > 0:
        time.sleep(remaining)


def collect_arrivals(records, port, body, origin, rate, duration, *, burst_size=1, measure=None):
    count = round(rate * duration / 60)
    if count % burst_size:
        raise ValueError("The request count must divide into complete arrival groups.")
    spacing = 60 * burst_size / rate
    first_index = len(records) + 1
    measure = measure or partial(measure_request, expected_input_tokens=LONG_PROMPT_TOKENS)

    def measure_arrival(index, offset):
        row = measure(index, "measured", port, body, origin)
        row["scheduled_offset_seconds"] = offset
        row["dispatch_lag_ms"] = 1000 * (row["dispatch_offset_seconds"] - offset)
        return row

    # Give every scheduled arrival a worker so the client cannot impose a concurrency cap.
    with ThreadPoolExecutor(max_workers=count) as executor:
        futures = []
        try:
            for ordinal in range(count):
                offset = (ordinal // burst_size) * spacing
                wait_until(origin + offset)
                futures.append(executor.submit(measure_arrival, first_index + ordinal, offset))
            wait_until(origin + duration)
        finally:
            for future in as_completed(futures):
                records.append(future.result())


def waiting_episodes(samples, duration):
    episodes = []
    start = None
    for sample in samples:
        if "error" in sample:
            continue
        offset = sample["offset_seconds"]
        if sample["waiting_requests"] > 0:
            if start is None and offset < duration:
                start = offset
        elif start is not None:
            episodes.append(dict(start_offset_seconds=start, clear_offset_seconds=offset, seconds=offset - start))
            start = None
    if start is not None:
        episodes.append(dict(start_offset_seconds=start, clear_offset_seconds=None, seconds=None))
    return episodes


def save_rate(out, records, samples, rate, duration, *, profile=None, burst_size=1):
    save_request_records(out, records, extra_fields=("scheduled_offset_seconds", "dispatch_lag_ms"))
    with (out / "queue_samples.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("offset_seconds", *GAUGES.values(), "error"))
        writer.writeheader()
        writer.writerows(samples)

    measured = [row for row in records if row["phase"] == "measured"]
    successful = [row for row in measured if row["status"] == "ok"]
    expected_count = round(rate * duration / 60)
    warmup_ok = sum(row["phase"] == "warmup" and row["status"] == "ok" for row in records)
    dispatched_in_window = sum(row["dispatch_offset_seconds"] < duration for row in measured)
    completed_in_window = [row for row in successful if row["completion_offset_seconds"] < duration]
    completed_in_second_half = sum(row["completion_offset_seconds"] >= duration / 2 for row in completed_in_window)
    valid_samples = [sample for sample in samples if sample["offset_seconds"] < duration and "error" not in sample]
    waiting_first = [sample["waiting_requests"] for sample in valid_samples if sample["offset_seconds"] < duration / 2]
    waiting_second = [sample["waiting_requests"] for sample in valid_samples if sample["offset_seconds"] >= duration / 2]

    tokens_in_window = 0
    for row in successful:
        for event in row["events"][:-1]:
            if row["dispatch_offset_seconds"] + event["elapsed_seconds"] < duration:
                chunk = json.loads(event["data"])
                tokens_in_window += sum(len(choice.get("token_ids") or []) for choice in chunk.get("choices", []))

    first_mean = mean(waiting_first) if waiting_first else None
    second_mean = mean(waiting_second) if waiting_second else None
    summary = dict(
        offered_requests_per_minute=rate, arrival_window_seconds=duration, requests_scheduled=expected_count,
        warmup_requests_succeeded=warmup_ok, requests_dispatched=len(measured),
        dispatched_per_minute_in_window=60 * dispatched_in_window / duration if measured else None,
        requests_succeeded=len(successful), requests_failed=len(measured) - len(successful),
        requests_completed_in_window=len(completed_in_window),
        completed_per_minute_in_window=60 * len(completed_in_window) / duration if measured else None,
        completed_per_minute_second_half=120 * completed_in_second_half / duration if measured else None,
        requests_completed_after_cutoff=len(successful) - len(completed_in_window),
        in_flight_at_cutoff=sum(row["dispatch_offset_seconds"] < duration <= row["completion_offset_seconds"] for row in measured),
        drain_seconds=max(0, max((row["completion_offset_seconds"] for row in measured), default=0) - duration),
        output_tokens_per_second_in_window=tokens_in_window / duration if measured else None,
        input_tokens_completed=sum(row["input_tokens"] for row in successful),
        output_tokens_completed=sum(row["output_tokens"] for row in successful),
        waiting_first_half_mean=first_mean, waiting_second_half_mean=second_mean,
        waiting_mean_change=second_mean - first_mean if waiting_first and waiting_second else None,
        waiting_peak=max((sample["waiting_requests"] for sample in valid_samples), default=None),
        peak_kv_cache_fraction=max((sample["kv_cache_fraction"] for sample in valid_samples), default=None),
        queue_samples_in_window=len(valid_samples),
        queue_sample_errors=sum("error" in sample for sample in samples),
        max_dispatch_lag_ms=max((row["dispatch_lag_ms"] for row in measured), default=None),
        measurement_complete=(
            warmup_ok == WARMUP_REQUESTS and len(successful) == expected_count == dispatched_in_window
            and bool(waiting_first) and bool(waiting_second)
        ),
        latency=summarize_latency(successful),
    )
    if profile is not None:
        episodes = waiting_episodes(samples, duration)
        save_json(out / "queue_episodes.json", episodes)
        summary.update(
            arrival_profile=profile, requests_per_arrival=burst_size,
            waiting_episodes_observed=len(episodes),
            waiting_episodes_cleared=sum(episode["seconds"] is not None for episode in episodes),
            longest_sampled_waiting_episode_seconds=max(
                (episode["seconds"] for episode in episodes if episode["seconds"] is not None), default=None,
            ),
        )
    save_json(out / "summary.json", summary)
    return summary


def save_comparison(out, rates, *, burst_comparison=False):
    expected_profiles = len(BURST_PROFILES) if burst_comparison else len(ARRIVAL_RATES)
    rows = []
    for level in rates:
        row = {key: value for key, value in level.items() if key != "latency"}
        for metric in ("ttft_ms", "tpot_ms", "e2e_ms"):
            for percentile in ("p50", "p95"):
                row[f"{percentile}_{metric}"] = level["latency"].get(metric, {}).get(percentile)
        rows.append(row)
    summary = dict(
        model_id=MODEL_ID, revision=MODEL_REVISION, vllm=VLLM_VERSION, gpu="NVIDIA L4",
        measurement_complete=len(rates) == expected_profiles and all(level["measurement_complete"] for level in rates),
    )
    summary["profiles" if burst_comparison else "rates"] = rates
    save_json(out / "summary.json", summary)
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


PLOT_METRICS = """
import csv
import os
from pathlib import Path
import sys

os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt

out = Path(sys.argv[1])
with (out / "comparison.csv").open(newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))
rates = [int(row["offered_requests_per_minute"]) for row in rows]

def values(field, scale=1):
    return [float(row[field]) / scale if row[field] else None for row in rows]

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
axes[0].plot(rates, rates, linestyle="--", label="Offered")
axes[0].plot(rates, values("completed_per_minute_second_half"), marker="o", label="Completed")
axes[0].set(ylabel="Requests per minute")
axes[0].legend()
axes[1].plot(rates, values("p95_ttft_ms", 1000), marker="o")
axes[1].set(ylabel="p95 TTFT (s)")
axes[2].plot(rates, values("waiting_first_half_mean"), marker="o", label="First half")
axes[2].plot(rates, values("waiting_second_half_mean"), marker="o", label="Second half")
axes[2].set(ylabel="Mean waiting requests")
axes[2].legend()
for ax in axes:
    ax.set(xlabel="Offered requests per minute", xticks=rates)
    ax.grid(axis="y", alpha=0.3)
fig.suptitle("Qwen3 AWQ on L4 · 4,096 input / 128 output tokens")
fig.savefig(out / "metrics.png", dpi=160)
"""


PLOT_BURST_METRICS = """
import csv
import os
from pathlib import Path
import sys

os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt

out = Path(sys.argv[1])
with (out / "comparison.csv").open(newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))
labels = {"even": "Evenly spaced", "bursts_of_5": "Bursts of five"}
fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
for ax, field, label in zip(axes[:2], ("p95_ttft_ms", "p95_e2e_ms"), ("p95 TTFT (s)", "p95 end-to-end (s)")):
    for row in rows:
        if row[field]:
            ax.bar(labels[row["arrival_profile"]], float(row[field]) / 1000)
    ax.set(ylabel=label)
    ax.grid(axis="y", alpha=0.3)
for row in rows:
    profile = row["arrival_profile"]
    with (out / profile / "queue_samples.csv").open(newline="", encoding="utf-8") as file:
        samples = [sample for sample in csv.DictReader(file) if not sample["error"]]
    axes[2].step(
        [float(sample["offset_seconds"]) for sample in samples],
        [float(sample["waiting_requests"]) for sample in samples],
        where="post", label=labels[profile],
    )
axes[2].set(xlabel="Seconds from first arrival", ylabel="Sampled waiting requests")
axes[2].legend()
axes[2].grid(axis="y", alpha=0.3)
fig.suptitle("Qwen3 AWQ on L4 · 30 offered requests per minute")
fig.savefig(out / "metrics.png", dpi=160)
"""


def serve_open_loop(python, model_path, out, *, request_path, burst_comparison=False):
    payload = read_json(request_path)
    expected = {**benchmark_payload(), "messages": payload["messages"]}
    if payload != expected:
        raise RuntimeError("The archived request generation settings differ from the verified benchmark.")
    profiles = BURST_PROFILES if burst_comparison else tuple((f"rate_{rate}_per_minute", rate, 1) for rate in ARRIVAL_RATES)
    duration = BURST_ARRIVAL_SECONDS if burst_comparison else ARRIVAL_SECONDS
    sample_interval = BURST_QUEUE_SAMPLE_SECONDS if burst_comparison else QUEUE_SAMPLE_SECONDS
    save_json(out / "request.json", payload)
    config = dict(
        offered_requests_per_minute=tuple(rate for _, rate, _ in profiles),
        arrival_window_seconds=duration,
        warmup_requests_per_rate=WARMUP_REQUESTS, warmup_concurrency=WARMUP_CONCURRENCY,
        max_num_seqs=SERVER_MAX_SEQUENCES, schedule="fixed inter-arrival intervals",
        queue_sample_seconds=sample_interval, expected_input_tokens=LONG_PROMPT_TOKENS,
        expected_output_tokens=MAX_OUTPUT_TOKENS,
    )
    if burst_comparison:
        config["arrival_profiles"] = [
            dict(name=name, offered_requests_per_minute=rate, requests_per_arrival=size, interval_seconds=60 * size / rate)
            for name, rate, size in profiles
        ]
    save_json(out / "benchmark_config.json", config)
    body = json.dumps(payload).encode("utf-8")
    rates = []
    try:
        with serve_model(
            python, model_path, out, max_num_seqs=SERVER_MAX_SEQUENCES,
            max_model_len=LONG_PROMPT_TOKENS + MAX_OUTPUT_TOKENS,
        ) as (port, ready_seconds):
            tokenization = tokenize_chat(port, payload["messages"], payload["chat_template_kwargs"])
            save_json(out / "prompt_tokenization.json", tokenization)
            if tokenization["count"] != LONG_PROMPT_TOKENS:
                raise RuntimeError(f"Expected {LONG_PROMPT_TOKENS} prompt tokens, got {tokenization['count']}.")
            save_json(out / "server_startup.json", {"server_ready_seconds": ready_seconds})
            for profile, rate, burst_size in profiles:
                rate_out = out / profile
                rate_out.mkdir()
                records, samples = [], []
                try:
                    print(f"Setting up {rate} requests per minute in groups of {burst_size}", flush=True)
                    warmup_started = time.perf_counter()
                    collect_requests(
                        records, port, body, warmup_started, WARMUP_CONCURRENCY, "warmup", WARMUP_REQUESTS,
                        expected_input_tokens=LONG_PROMPT_TOKENS,
                    )
                    if all(row["status"] == "ok" for row in records):
                        origin = time.perf_counter()
                        for row in records:
                            for field in ("dispatch_offset_seconds", "completion_offset_seconds"):
                                row[field] -= origin - warmup_started
                        stop = Event()
                        sampler = Thread(target=sample_queue, args=(port, origin, stop, samples, sample_interval), daemon=True)
                        sampler.start()
                        try:
                            print(f"Sending {rate} requests per minute for {duration:g} seconds", flush=True)
                            collect_arrivals(records, port, body, origin, rate, duration, burst_size=burst_size)
                        finally:
                            stop.set()
                            sampler.join()
                            if burst_comparison:
                                samples.append(queue_sample(port, origin))
                finally:
                    summary = save_rate(
                        rate_out, records, samples, rate, duration,
                        profile=profile if burst_comparison else None, burst_size=burst_size,
                    )
                    rates.append(summary)
    finally:
        if rates:
            save_comparison(out, rates, burst_comparison=burst_comparison)
    plot = PLOT_BURST_METRICS if burst_comparison else PLOT_METRICS
    run_logged([str(python), "-c", plot, str(out)], out / "plot.log")
    incomplete = [
        level.get("arrival_profile", level["offered_requests_per_minute"])
        for level in rates if not level["measurement_complete"]
    ]
    if incomplete:
        raise RuntimeError(f"Incomplete measurements for {incomplete}. See comparison.csv and the request logs.")


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--request", type=Path, required=True, help="Archived long-prompt request.json.")
    parser.add_argument("--burst-comparison", action="store_true", help="Compare evenly spaced and five-request arrivals.")
    args = parse_experiment_args(parser)
    if not args.request.is_file():
        parser.error(f"Archived request file not found at {args.request}")
    run_experiment(
        args, "burst_benchmark" if args.burst_comparison else "open_loop_benchmark",
        "bursty arrivals" if args.burst_comparison else "fixed arrival rates",
        partial(serve_open_loop, request_path=args.request.resolve(), burst_comparison=args.burst_comparison),
        extra_sources=(Path(__file__), Path(__file__).with_name("stream_benchmark.py")), expected_gpu="NVIDIA L4",
    )


if __name__ == "__main__":
    main()
