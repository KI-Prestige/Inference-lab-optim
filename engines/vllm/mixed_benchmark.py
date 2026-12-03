"""Compare vLLM and SGLang on matched mixed arrivals and latency-qualified GPU cost."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from functools import partial
import json
from math import isfinite
import os
from pathlib import Path
import shutil
import time

from arrival_benchmark import wait_until
from smoke_test import (
    MODEL_ID, MODEL_REVISION, ROOT, SERVED_MODEL, VLLM_VERSION,
    available_port, experiment_parser, parse_experiment_args, read_json, request,
    run_experiment, run_logged, save_json, serve_command, serve_model,
)
from stream_benchmark import measure_request, save_request_records, stream_request, summarize_latency


SGLANG_VERSION = "0.5.22"
CONTEXT_LENGTH = 4352
SEQUENCE_LIMIT = 16
ARRIVAL_SECONDS = 300
ENDPOINT = "/v1/completions"
PROFILES = {"short": (44, 64), "medium": (1024, 256), "long": (4096, 128)}
TRACE_FIELDS = ("profile", "scheduled_offset_seconds", "dispatch_lag_ms", "meets_latency_target")


def sglang_subprocess_env(python):
    # SGLang launches Ninja by name, so using the isolated Python alone is insufficient.
    return {"PATH": os.pathsep.join((str(python.parent), os.environ.get("PATH", os.defpath)))}


def sglang_environment(out, checkpoint_config):
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("The SGLang comparison requires uv in the Colab runtime.")
    env_dir = ROOT / ".venv-sglang"
    python = env_dir / "bin" / "python"
    print(f"Local free disk before SGLang setup is {shutil.disk_usage(ROOT).free / 2**30:.1f} GiB", flush=True)
    if not python.is_file():
        run_logged([uv, "venv", "--python", "3.12", str(env_dir)], out / "venv.log")
    env = sglang_subprocess_env(python)
    command = [
        uv, "pip", "install", "--python", str(python), "--prerelease=allow",
        "--extra-index-url", "https://download.pytorch.org/whl/cu130",
        "--index-strategy", "unsafe-best-match", f"sglang=={SGLANG_VERSION}", "torch==2.14.1+cu130",
    ]
    if shutil.which("ninja", path=env["PATH"]) is None:
        command.append("ninja")
    save_json(out / "install_command.json", command)
    run_logged(command, out / "install.log")
    run_logged([uv, "pip", "freeze", "--python", str(python)], out / "requirements.txt")
    probe = """
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys

import sgl_kernel
import torch
from sglang.srt.layers.quantization.awq.awq import AWQMarlinConfig

ninja = shutil.which("ninja")
assert ninja, "SGLang AWQ Marlin requires Ninja on PATH"
ninja_version = subprocess.check_output([ninja, "--version"], text=True).strip()
assert torch.cuda.is_available() and torch.cuda.device_count() == 1, "SGLang requires one CUDA device"
gpu = torch.cuda.get_device_name()
capability = torch.cuda.get_device_capability()
assert gpu == "NVIDIA L4" and capability == (8, 9), f"Expected NVIDIA L4, got {gpu} {capability}"
config = json.loads(Path(sys.argv[1]).read_text())["quantization_config"]
assert AWQMarlinConfig.is_awq_marlin_compatible(config), "SGlang rejected the pinned AWQ Marlin config"
torch.ones(1, device="cuda", dtype=torch.float16).add_(1)
torch.cuda.synchronize()
print(json.dumps(dict(gpu=gpu, capability=capability, torch=torch.__version__,
                      cuda=torch.version.cuda, python=sys.version,
                      sglang=importlib.metadata.version("sglang"),
                      ninja=ninja, ninja_version=ninja_version)), flush=True)
"""
    run_logged(
        [str(python), "-c", probe, str(checkpoint_config)],
        out / "cuda_awq_probe.log", env_overrides=env,
    )
    runtime = json.loads((out / "cuda_awq_probe.log").read_text(encoding="utf-8").splitlines()[-1])
    save_json(out / "runtime.json", runtime)

    # Prime SGLang's on-disk cache before the scheduler's watchdog starts.
    # This checkpoint uses FP16 activations, one expert rank, and no expert bias.
    precompile = """
import time

import torch
from sglang.kernels.ops.moe.moe_wna16_marlin import _jit_moe_wna16_marlin_module

started = time.perf_counter()
_jit_moe_wna16_marlin_module(torch.float16, is_ep=False, has_bias=False)
print(f"FP16 Marlin MoE kernel ready after {time.perf_counter() - started:.2f} s", flush=True)
"""
    print("Preparing the SGLang Marlin MoE kernel. A cold build can take several minutes.", flush=True)
    run_logged([str(python), "-c", precompile], out / "marlin_precompile.log", env_overrides=env)
    return python


def serve_sglang(python, model_path, out):
    port = available_port()
    command = [
        str(python), "-m", "sglang.launch_server", "--model-path", str(model_path),
        "--host", "127.0.0.1", "--port", str(port), "--served-model-name", SERVED_MODEL,
        "--dtype", "float16", "--kv-cache-dtype", "auto", "--load-format", "safetensors",
        "--quantization", "awq_marlin", "--attention-backend", "triton",
        "--context-length", str(CONTEXT_LENGTH), "--max-running-requests", str(SEQUENCE_LIMIT),
        "--max-total-tokens", "31008", "--mem-fraction-static", "0.85",
        "--disable-radix-cache", "--cuda-graph-backend-decode", "disabled",
        "--cuda-graph-backend-prefill", "disabled", "--stream-interval", "1",
    ]
    return serve_command(
        command, port, out, engine="SGLang", health_path="/ready",
        env_overrides=sglang_subprocess_env(python),
    )


def load_payloads(path):
    prompts = read_json(path)
    payloads = {}
    for name, (input_tokens, output_tokens) in PROFILES.items():
        ids = prompts[name]
        if len(ids) != input_tokens or any(type(token) is not int or token < 0 for token in ids):
            raise RuntimeError(f"The {name} profile requires {input_tokens} pretokenized input IDs.")
        payloads[name] = dict(
            model=SERVED_MODEL, prompt=ids, max_tokens=output_tokens, min_tokens=output_tokens,
            ignore_eos=True, temperature=0, seed=0, stream=True, return_token_ids=True,
            stream_options={"include_usage": True},
        )
    return payloads


def mixed_trace(duration=ARRIVAL_SECONDS):
    mix = ("short", "medium", "long", "short", "medium")
    trace = []
    for group, start in enumerate(range(0, duration, 10)):
        for position in range(len(mix)):
            offset = start + (position * 2 if group % 2 == 0 else 0)
            trace.append(dict(
                request_index=len(trace) + 1, scheduled_offset_seconds=offset,
                profile=mix[(group + position) % len(mix)],
            ))
    return trace


def request_for_profile(index, phase, profile, port, body, origin):
    input_tokens, output_tokens = PROFILES[profile]
    row = measure_request(
        index, phase, port, body, origin, expected_input_tokens=input_tokens,
        send_stream=partial(stream_request, endpoint=ENDPOINT, expected_output_tokens=output_tokens),
    )
    row["profile"] = profile
    return row


def verify_engine(engine, port, model_path, out, bodies):
    if engine == "sglang":
        status, body = request(port, "/model_info", timeout=10)
        if status != 200:
            raise RuntimeError(f"SGLang model info returned HTTP {status}.")
        info = json.loads(body)
        save_json(out / "model_info.json", info)
        if (info.get("model_path") != str(model_path)
                or "Qwen3MoeForCausalLM" not in (info.get("architectures") or [])):
            raise RuntimeError("SGLang did not report the pinned local Qwen3 MoE checkpoint.")
    smoke_out = out / "smoke"
    smoke_out.mkdir()
    smoke = []
    samples = {}
    try:
        # Two requests per profile verify lengths and warm up both engines in the same order.
        for index, profile in enumerate(tuple(PROFILES) * 2, 1):
            row = request_for_profile(index, "warmup", profile, port, bodies[profile], time.perf_counter())
            smoke.append(row)
            if row["status"] != "ok":
                raise RuntimeError(f"{engine} {profile} smoke failed: {row['error']}")
            text = "".join(
                choice.get("text") or ""
                for event in row["events"][:-1]
                for choice in json.loads(event["data"]).get("choices", [])
            )
            if not text.strip():
                raise RuntimeError(f"{engine} {profile} smoke returned empty text.")
            samples.setdefault(profile, text)
        save_json(out / "verification.json", dict(status="passed", model_id=MODEL_ID, revision=MODEL_REVISION))
    finally:
        save_request_records(smoke_out, smoke, extra_fields=("profile",))
        save_json(smoke_out / "sample_text.json", samples)


def collect_trace(records, port, bodies, trace, duration):
    origin = time.perf_counter()

    def measure(entry):
        row = request_for_profile(entry["request_index"], "measured", entry["profile"], port, bodies[entry["profile"]], origin)
        row["scheduled_offset_seconds"] = entry["scheduled_offset_seconds"]
        row["dispatch_lag_ms"] = 1000 * (row["dispatch_offset_seconds"] - entry["scheduled_offset_seconds"])
        return row

    with ThreadPoolExecutor(max_workers=len(trace)) as executor:
        futures = []
        try:
            for entry in trace:
                wait_until(origin + entry["scheduled_offset_seconds"])
                futures.append(executor.submit(measure, entry))
            wait_until(origin + duration)
        finally:
            for future in as_completed(futures):
                records.append(future.result())


def summarize_replay(out, records, expected_count, duration, targets, engine, ready_seconds):
    successes = [row for row in records if row["status"] == "ok"]
    for row in records:
        row["meets_latency_target"] = (
            row["status"] == "ok" and row["ttft_ms"] <= targets["ttft_ms"] and row["e2e_ms"] <= targets["e2e_ms"]
        )
    qualified = sum(row["meets_latency_target"] for row in records)
    duration_with_drain = max(duration, max((row["completion_offset_seconds"] for row in records), default=0))
    completed_in_window = sum(row["completion_offset_seconds"] < duration for row in successes)
    gpu_rate = targets["gpu_hourly_usd"]
    normalized_cost = duration_with_drain / (3600 * qualified) if qualified else None
    summary = dict(
        engine=engine, server_ready_seconds=ready_seconds,
        measurement_complete=len(records) == expected_count and all(row["dispatch_offset_seconds"] < duration for row in records),
        scheduled_requests=expected_count, attempted_requests=len(records), succeeded_requests=len(successes),
        failed_requests=len(records) - len(successes), qualifying_requests=qualified,
        qualifying_share=qualified / len(records) if records else None,
        arrival_window_seconds=duration, serving_seconds_including_drain=duration_with_drain,
        requests_completed_in_window=completed_in_window, completed_requests_per_minute_in_window=60 * completed_in_window / duration,
        input_tokens=sum(row["input_tokens"] for row in successes), output_tokens=sum(row["output_tokens"] for row in successes),
        output_tokens_per_second_including_drain=sum(row["output_tokens"] for row in successes) / duration_with_drain,
        qualifying_requests_per_gpu_hour=3600 * qualified / duration_with_drain,
        gpu_cost_per_qualifying_request_at_1_usd_per_hour=normalized_cost,
        gpu_cost_per_qualifying_request_usd=normalized_cost * gpu_rate if normalized_cost is not None and gpu_rate is not None else None,
        max_dispatch_lag_ms=max((row["dispatch_lag_ms"] for row in records), default=None),
        targets=targets, latency=summarize_latency(successes), profiles={},
    )
    for profile in PROFILES:
        group = [row for row in records if row["profile"] == profile]
        summary["profiles"][profile] = dict(
            attempted=len(group), qualifying=sum(row["meets_latency_target"] for row in group),
            latency=summarize_latency([row for row in group if row["status"] == "ok"]),
        )
    save_request_records(out, records, extra_fields=TRACE_FIELDS)
    save_json(out / "summary.json", summary)
    return summary


def save_comparison(out, results):
    rows = []
    for result in results:
        row = {key: value for key, value in result.items() if key not in ("targets", "latency", "profiles")}
        for metric in ("ttft_ms", "tpot_ms", "e2e_ms"):
            for percentile in ("p50", "p95"):
                row[f"{percentile}_{metric}"] = result["latency"].get(metric, {}).get(percentile)
        rows.append(row)
    save_json(out / "summary.json", dict(
        model_id=MODEL_ID, revision=MODEL_REVISION, gpu="NVIDIA L4", engines=results,
        measurement_complete=len(results) == 2 and all(result["measurement_complete"] for result in results),
    ))
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


PLOT = """
import csv
import os
from pathlib import Path
import sys

os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt

out = Path(sys.argv[1])
with (out / "comparison.csv").open(newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))
fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), layout="constrained")
for ax, field, label, scale in zip(
    axes, ("p95_ttft_ms", "p95_e2e_ms", "qualifying_requests_per_gpu_hour"),
    ("p95 TTFT (s)", "p95 end-to-end latency (s)", "Qualifying requests per GPU-hour"),
    (1000, 1000, 1),
):
    for row in rows:
        if row[field]:
            ax.bar(row["engine"], float(row[field]) / scale)
    ax.set_ylabel(label)
    ax.grid(axis="y", alpha=0.3)
fig.savefig(out / "metrics.png", dpi=160)
"""


def compare_engines(python, model_path, out, *, prompts_path, targets):
    payloads = load_payloads(prompts_path)
    bodies = {profile: json.dumps(payload).encode("utf-8") for profile, payload in payloads.items()}
    trace = mixed_trace()
    save_json(out / "request_profiles.json", payloads)
    save_json(out / "trace.json", trace)
    save_json(out / "benchmark_config.json", dict(
        endpoint=ENDPOINT, arrival_window_seconds=ARRIVAL_SECONDS, mean_offered_requests_per_minute=30,
        context_length=CONTEXT_LENGTH, sequence_limit=SEQUENCE_LIMIT,
        vllm=VLLM_VERSION, sglang=SGLANG_VERSION, targets=targets,
    ))
    results = []
    try:
        for engine in ("sglang", "vllm"):
            engine_out = out / engine
            engine_out.mkdir()
            if engine == "sglang":
                sgl_python = sglang_environment(engine_out, out / "checkpoint_config.json")
                server = serve_sglang(sgl_python, model_path, engine_out)
            else:
                server = serve_model(python, model_path, engine_out, max_num_seqs=SEQUENCE_LIMIT, max_model_len=CONTEXT_LENGTH)
            with server as (port, ready_seconds):
                print(f"Verifying {engine} with real streamed completions", flush=True)
                verify_engine(engine, port, model_path, engine_out, bodies)
                print(f"Replaying {len(trace)} measured arrivals on {engine}", flush=True)
                records = []
                try:
                    collect_trace(records, port, bodies, trace, ARRIVAL_SECONDS)
                finally:
                    results.append(summarize_replay(engine_out, records, len(trace), ARRIVAL_SECONDS, targets, engine, ready_seconds))
    finally:
        if results:
            save_comparison(out, results)
    run_logged([str(python), "-c", PLOT, str(out)], out / "plot.log")
    if not all(result["measurement_complete"] for result in results):
        raise RuntimeError("Some arrivals were not dispatched inside the measurement window. See comparison.csv.")


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--prompts", type=Path, required=True, help="Archived prompt IDs for the three workload profiles.")
    parser.add_argument("--ttft-target-ms", type=float, default=2000)
    parser.add_argument("--e2e-target-ms", type=float, default=15000)
    parser.add_argument("--gpu-hourly-usd", type=float)
    args = parse_experiment_args(parser)
    targets = dict(ttft_ms=args.ttft_target_ms, e2e_ms=args.e2e_target_ms, gpu_hourly_usd=args.gpu_hourly_usd)
    if not args.prompts.is_file():
        parser.error(f"Archived prompt IDs not found at {args.prompts}")
    if any(value is not None and (not isfinite(value) or value <= 0) for value in targets.values()):
        parser.error("Latency targets and any GPU hourly rate must be positive finite numbers.")
    run_experiment(
        args, "mixed_engine_comparison", "engine verification and mixed replay",
        partial(compare_engines, prompts_path=args.prompts.resolve(), targets=targets),
        extra_sources=(
            Path(__file__), Path(__file__).with_name("stream_benchmark.py"),
            Path(__file__).with_name("arrival_benchmark.py"),
        ),
        expected_gpu="NVIDIA L4",
    )


if __name__ == "__main__":
    main()
