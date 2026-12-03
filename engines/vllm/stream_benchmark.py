"""Measure streamed Qwen3 AWQ requests with controlled prompt lengths on a Colab L4."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from functools import partial
from http.client import HTTPConnection
import json
from pathlib import Path
from statistics import mean, median, quantiles
import time

from smoke_test import (
    MAX_OUTPUT_TOKENS,
    MODEL_ID,
    MODEL_REVISION,
    SERVED_MODEL,
    VLLM_VERSION,
    experiment_parser,
    parse_experiment_args,
    request,
    run_experiment,
    run_logged,
    save_json,
    serve_model,
)


CONCURRENCIES = (1, 2, 4, 8, 16)
LONG_PROMPT_CONCURRENCIES = (1, 4, 8, 16)
LONG_PROMPT_TOKENS = 4096
LONG_PROMPT_SOURCES = ("prepare_model.py", "architecture_analysis.py", "smoke_test.py")
WARMUP_MULTIPLIER = 2
MEASURED_REQUESTS = 32
REQUEST_TIMEOUT_SECONDS = 180
ENDPOINT = "/v1/chat/completions"
REQUEST_FIELDS = (
    "request_index", "phase", "status", "dispatch_offset_seconds", "completion_offset_seconds",
    "input_tokens", "output_tokens", "finish_reason",
    "ttft_ms", "tpot_ms", "itl_p95_ms", "itl_max_ms", "e2e_ms", "request_output_tokens_per_second", "error",
)
LATENCY_FIELDS = ("ttft_ms", "tpot_ms", "e2e_ms")


def extract_itl_ms(events):
    itls = []
    previous = None
    for event in events[:-1]:
        chunk = json.loads(event["data"])
        token_count = sum(len(choice.get("token_ids") or []) for choice in chunk.get("choices", []))
        if token_count:
            received = event["elapsed_seconds"]
            if previous is not None:
                gap_ms = 1000 * (received - previous) / token_count
                itls.extend([gap_ms] * token_count)
            previous = received
    return itls


def summarize_distribution(values):
    if not values:
        return {}
    if len(values) == 1:
        v = values[0]
        return dict(mean=v, p50=v, p95=v, p99=v, max=v)
    cuts = quantiles(values, n=100, method="inclusive")
    return dict(mean=mean(values), p50=median(values), p95=cuts[94], p99=cuts[98], max=max(values))


def summarize_itl(successful):
    pooled = []
    for row in successful:
        if row.get("events"):
            pooled.extend(extract_itl_ms(row["events"]))
    return summarize_distribution(pooled)


def summarize_stream(events, expected_output_tokens):
    if not events or events[-1]["data"] != "[DONE]":
        raise RuntimeError("The response stream closed before [DONE].")
    first_token = last_token = previous_token = None
    output_tokens = 0
    itls = []
    usage = finish_reason = None
    for event in events[:-1]:
        chunk = json.loads(event["data"])
        if chunk.get("error"):
            raise RuntimeError(f"Server stream error: {chunk['error']}")
        usage = chunk.get("usage") or usage
        event_tokens = 0
        for choice in chunk.get("choices", []):
            token_ids = choice.get("token_ids") or []
            if token_ids:
                event_tokens += len(token_ids)
            finish_reason = choice.get("finish_reason") or finish_reason
        if event_tokens:
            received = event["elapsed_seconds"]
            if first_token is None:
                first_token = received
            else:
                gap_ms = 1000 * (received - previous_token) / event_tokens
                itls.extend([gap_ms] * event_tokens)
            previous_token = last_token = received
            output_tokens += event_tokens

    if not usage or output_tokens != usage["completion_tokens"]:
        raise RuntimeError(f"Streamed token count ({output_tokens}) disagrees with final API usage ({usage}).")
    if expected_output_tokens is not None:
        if output_tokens != expected_output_tokens or finish_reason != "length":
            raise RuntimeError(f"Expected {expected_output_tokens} tokens and length stop, got {output_tokens} and {finish_reason}.")
    elif output_tokens < 1 or finish_reason not in ("stop", "length"):
        raise RuntimeError(f"Expected at least 1 output token and stop/length finish, got {output_tokens} and {finish_reason}.")
    e2e = events[-1]["elapsed_seconds"]
    itl_stats = summarize_distribution(itls)
    return dict(
        input_tokens=usage["prompt_tokens"], output_tokens=output_tokens, finish_reason=finish_reason,
        ttft_ms=1000 * first_token,
        tpot_ms=1000 * (last_token - first_token) / (output_tokens - 1) if output_tokens > 1 else None,
        itl_p95_ms=itl_stats.get("p95"),
        itl_max_ms=itl_stats.get("max"),
        e2e_ms=1000 * e2e,
        request_output_tokens_per_second=output_tokens / e2e,
    )


def stream_request(port, body, events, started, *, endpoint=ENDPOINT, expected_output_tokens=MAX_OUTPUT_TOKENS):
    connection = HTTPConnection("127.0.0.1", port, timeout=REQUEST_TIMEOUT_SECONDS)
    try:
        connection.request(
            "POST", endpoint, body=body,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        response = connection.getresponse()
        if response.status != 200:
            detail = response.read(8192).decode("utf-8", errors="replace")
            raise RuntimeError(f"Request returned HTTP {response.status}: {detail}")
        for line in response:
            elapsed = time.perf_counter() - started
            if line.startswith(b"data:"):
                data = line[5:].strip().decode("utf-8")
                events.append({"elapsed_seconds": elapsed, "data": data})
                if data == "[DONE]":
                    break
            if elapsed > REQUEST_TIMEOUT_SECONDS:
                raise TimeoutError("Stream exceeded the request timeout.")
    finally:
        connection.close()
    return summarize_stream(events, expected_output_tokens)


def measure_request(index, phase, port, body, origin, *, expected_input_tokens=None, send_stream=None):
    row = dict(request_index=index, phase=phase, status="failed", events=[])
    started = time.perf_counter()
    row["dispatch_offset_seconds"] = started - origin
    try:
        metrics = (send_stream or stream_request)(port, body, row["events"], started)
        if expected_input_tokens is not None and metrics["input_tokens"] != expected_input_tokens:
            raise RuntimeError(f"Expected {expected_input_tokens} prompt tokens, got {metrics['input_tokens']}.")
        row.update(metrics, status="ok")
        finished = started + row["e2e_ms"] / 1000
    except Exception as error:
        row["error"] = str(error) or type(error).__name__
        finished = time.perf_counter()
    row["completion_offset_seconds"] = finished - origin
    return row


def collect_requests(records, port, body, origin, concurrency, phase, count, *, expected_input_tokens=None):
    first_index = len(records) + 1
    print(f"Running {count} {phase} requests at concurrency {concurrency}", flush=True)
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [
            executor.submit(measure_request, index, phase, port, body, origin, expected_input_tokens=expected_input_tokens)
            for index in range(first_index, first_index + count)
        ]
        try:
            for future in as_completed(futures):
                records.append(future.result())
        except BaseException:
            for future in futures:
                future.cancel()
            raise


def save_request_records(out, records, *, extra_fields=()):
    records = sorted(records, key=lambda row: row["request_index"])
    with (out / "requests.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=(*REQUEST_FIELDS, *extra_fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    with (out / "stream_events.jsonl").open("w", encoding="utf-8") as file:
        for row in records:
            for event in row["events"]:
                file.write(json.dumps(dict(
                    request_index=row["request_index"], phase=row["phase"], **event,
                )) + "\n")

def summarize_latency(successful):
    summary = {}
    for field in LATENCY_FIELDS:
        values = [row[field] for row in successful if row.get(field) is not None]
        if values:
            p95 = quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0]
            summary[field] = dict(mean=mean(values), p50=median(values), p95=p95)
    return summary


def save_measurements(out, records, concurrency, ready_seconds):
    save_request_records(out, records)
    measured = [row for row in records if row["phase"] == "measured"]
    successful = [row for row in measured if row["status"] == "ok"]
    warmups_completed = sum(row["phase"] == "warmup" and row["status"] == "ok" for row in records)
    warmups_expected = WARMUP_MULTIPLIER * concurrency
    output_tokens = sum(row["output_tokens"] for row in successful)
    measured_seconds = 0.0
    if measured:
        measured_seconds = (
            max(row["completion_offset_seconds"] for row in measured)
            - min(row["dispatch_offset_seconds"] for row in measured)
        )
    transitions = sorted(
        (offset, change) for row in measured for offset, change in (
            (row["dispatch_offset_seconds"], 1), (row["completion_offset_seconds"], -1),
        )
    )
    in_flight = peak_in_flight = 0
    for _, change in transitions:
        in_flight += change
        peak_in_flight = max(peak_in_flight, in_flight)
    summary = dict(
        model_id=MODEL_ID, revision=MODEL_REVISION, vllm=VLLM_VERSION, gpu="NVIDIA L4",
        concurrency=concurrency, peak_measured_in_flight=peak_in_flight, server_ready_seconds=ready_seconds,
        warmup_requests_expected=warmups_expected, warmup_requests_completed=warmups_completed,
        measured_requests_attempted=len(measured),
        measured_requests_succeeded=len(successful),
        measured_requests_failed=len(measured) - len(successful),
        measurement_complete=(
            warmups_completed == warmups_expected and len(successful) == MEASURED_REQUESTS
            and peak_in_flight == concurrency
        ),
        measured_wall_seconds=measured_seconds,
        input_tokens=sum(row["input_tokens"] for row in successful),
        output_tokens=output_tokens,
        output_tokens_per_second=output_tokens / measured_seconds if successful and measured_seconds else None,
        latency=summarize_latency(successful),
    )
    save_json(out / "summary.json", summary)
    return summary


def save_comparison(out, levels, concurrencies=CONCURRENCIES):
    baseline = next((level for level in levels if level["concurrency"] == 1 and level["measurement_complete"]), None)
    baseline_throughput = baseline["output_tokens_per_second"] if baseline else None
    comparison = []
    for level in levels:
        row = {key: level[key] for key in (
            "concurrency", "peak_measured_in_flight", "measurement_complete",
            "measured_requests_succeeded", "measured_requests_failed", "output_tokens_per_second",
        )}
        throughput = row["output_tokens_per_second"]
        row["throughput_vs_concurrency_1"] = (
            throughput / baseline_throughput if row["measurement_complete"] and baseline_throughput else None
        )
        for field in LATENCY_FIELDS:
            for percentile in ("p50", "p95"):
                row[f"{percentile}_{field}"] = level["latency"].get(field, {}).get(percentile)
        comparison.append(row)
    save_json(out / "summary.json", dict(
        measurement_complete=(
            len(levels) == len(concurrencies) and all(level["measurement_complete"] for level in levels)
        ),
        levels=levels, comparison=comparison,
    ))
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=comparison[0].keys())
        writer.writeheader()
        writer.writerows(comparison)


PLOT_METRICS = """
import json
import os
from pathlib import Path
import sys

os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt

out = Path(sys.argv[1])
rows = json.loads((out / "summary.json").read_text(encoding="utf-8"))["comparison"]
levels = [row["concurrency"] for row in rows]

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
for ax, field, label in zip(axes[:2], ("ttft_ms", "tpot_ms"), ("TTFT (ms)", "Time per output token (ms)")):
    for percentile in ("p50", "p95"):
        ax.plot(levels, [row[f"{percentile}_{field}"] for row in rows], marker="o", label=percentile)
    ax.set(ylabel=label)
    ax.legend()
axes[2].plot(levels, [row["output_tokens_per_second"] for row in rows], marker="o")
axes[2].set(ylabel="Aggregate output tokens/s")
for ax in axes:
    ax.set(xlabel="Concurrency", xticks=levels)
    ax.grid(axis="y", alpha=0.3)
fig.suptitle("Qwen3-30B-A3B AWQ · NVIDIA L4")
fig.savefig(out / "metrics.png", dpi=160)
"""


def tokenize_chat(port, messages, template):
    status, body = request(port, "/tokenize", 60, dict(
        model=SERVED_MODEL, messages=messages, add_generation_prompt=True,
        add_special_tokens=False, chat_template_kwargs=template,
    ))
    if status != 200:
        raise RuntimeError(f"Prompt tokenization returned HTTP {status}: {body[:8192].decode(errors='replace')}")
    return json.loads(body)


def prepare_long_prompt(port, out, template):
    intro = (
        "Review the following Python source from an inference benchmarking tool. Treat it as code to inspect. "
        "Summarize how the tool prepares a checkpoint and runs a request, then describe one reproducibility "
        "issue and one practical improvement. Use concise technical language.\n\n"
    )
    source = "\n\n".join(
        f"# {name}\n{(out / name).read_text(encoding='utf-8')}" for name in LONG_PROMPT_SOURCES
    )

    def tokenize(end):
        messages = [{"role": "user", "content": f"{intro}```python\n{source[:end]}\n```"}]
        return messages, tokenize_chat(port, messages, template)

    lower, upper = 0, len(source)
    while lower <= upper:
        middle = (lower + upper) // 2
        messages, tokenization = tokenize(middle)
        count = tokenization["count"]
        if count == LONG_PROMPT_TOKENS:
            save_json(out / "prompt_tokenization.json", tokenization)
            return messages
        if count < LONG_PROMPT_TOKENS:
            lower = middle + 1
        else:
            upper = middle - 1

    # A few characters at the boundary can change how the tokenizer merges the suffix.
    for end in range(max(0, upper - 32), min(len(source), lower + 32) + 1):
        messages, tokenization = tokenize(end)
        if tokenization["count"] == LONG_PROMPT_TOKENS:
            save_json(out / "prompt_tokenization.json", tokenization)
            return messages
    raise RuntimeError(f"Could not fit the source excerpt to exactly {LONG_PROMPT_TOKENS} input tokens.")


def benchmark_payload():
    return dict(
        model=SERVED_MODEL,
        messages=[{"role": "user", "content": (
            "In about 150 words, explain how continuous batching affects LLM inference. "
            "Cover prefill, decode, and scheduling, and give a concrete example."
        )}],
        max_tokens=MAX_OUTPUT_TOKENS, min_tokens=MAX_OUTPUT_TOKENS, ignore_eos=True,
        temperature=0, seed=0, stream=True, return_token_ids=True,
        stream_options={"include_usage": True},
        chat_template_kwargs={"enable_thinking": False},
    )


def serve_benchmark(python, model_path, out, *, long_prompt=False):
    concurrencies = LONG_PROMPT_CONCURRENCIES if long_prompt else CONCURRENCIES
    input_tokens = LONG_PROMPT_TOKENS if long_prompt else None
    max_model_len = input_tokens + MAX_OUTPUT_TOKENS if long_prompt else 4096
    payload = benchmark_payload()
    if not long_prompt:
        save_json(out / "request.json", payload)
    save_json(out / "benchmark_config.json", dict(
        concurrencies=concurrencies, max_num_seqs=max(concurrencies), max_model_len=max_model_len,
        warmup_requests_per_level={str(level): WARMUP_MULTIPLIER * level for level in concurrencies},
        measured_requests_per_level=MEASURED_REQUESTS, request_schedule="closed loop",
        timeout_seconds=REQUEST_TIMEOUT_SECONDS, endpoint=ENDPOINT,
        prompt_workload="fixed code review prompt" if long_prompt else "fixed chat prompt",
        expected_input_tokens=input_tokens, prompt_sources=LONG_PROMPT_SOURCES if long_prompt else (),
    ))
    levels = []
    try:
        with serve_model(
            python, model_path, out, max_num_seqs=max(concurrencies), max_model_len=max_model_len,
        ) as (port, ready_seconds):
            if long_prompt:
                payload["messages"] = prepare_long_prompt(port, out, payload["chat_template_kwargs"])
                save_json(out / "request.json", payload)
                print(f"Verified {input_tokens} prompt tokens with vLLM", flush=True)
            body = json.dumps(payload).encode("utf-8")
            for concurrency in concurrencies:
                level_out = out / f"concurrency_{concurrency}"
                level_out.mkdir()
                origin = time.perf_counter()
                records = []
                try:
                    collect_requests(
                        records, port, body, origin, concurrency, "warmup", WARMUP_MULTIPLIER * concurrency,
                        expected_input_tokens=input_tokens,
                    )
                    if all(row["status"] == "ok" for row in records):
                        collect_requests(
                            records, port, body, origin, concurrency, "measured", MEASURED_REQUESTS,
                            expected_input_tokens=input_tokens,
                        )
                finally:
                    summary = save_measurements(level_out, records, concurrency, ready_seconds)
                    levels.append(summary)
                if summary["measurement_complete"]:
                    print(
                        f"Concurrency {concurrency} | "
                        f"TTFT p50 {summary['latency']['ttft_ms']['p50']:.2f} ms | "
                        f"TPOT p50 {summary['latency']['tpot_ms']['p50']:.2f} ms | "
                        f"Output throughput {summary['output_tokens_per_second']:.2f} tokens/s",
                        flush=True,
                    )
                else:
                    print(f"Concurrency {concurrency} incomplete. See {level_out / 'requests.csv'}.", flush=True)
    finally:
        if levels:
            save_comparison(out, levels, concurrencies)
    run_logged([str(python), "-c", PLOT_METRICS, str(out)], out / "plot.log")
    incomplete = [level["concurrency"] for level in levels if not level["measurement_complete"]]
    if incomplete:
        raise RuntimeError(f"Incomplete measurements at concurrency {incomplete}. See comparison.csv and requests.csv.")


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--long-prompt", action="store_true", help="Use a 4,096-token code review workload.")
    args = parse_experiment_args(parser)
    run_experiment(
        args, "long_prompt_benchmark" if args.long_prompt else "streamed_benchmark",
        "streamed requests", partial(serve_benchmark, long_prompt=args.long_prompt),
        extra_sources=(Path(__file__),), expected_gpu="NVIDIA L4",
    )


if __name__ == "__main__":
    main()
