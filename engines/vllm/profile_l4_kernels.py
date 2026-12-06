"""Profile L4 CUDA kernels and benchmark low-level vLLM backend toggles on Colab L4."""

from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
import gzip
import json
from pathlib import Path
import re
from statistics import mean, median
import sys
import time
import traceback

from optimization_benchmark import parse_kv_cache_tokens, sync_to_drive
from smoke_test import (
    MODEL_ID, MODEL_REVISION, ROOT, SERVED_MODEL, VLLM_VERSION,
    experiment_parser, parse_experiment_args, request, run_experiment,
    run_logged, save_json, serve_model,
)
from stream_benchmark import (
    measure_request, save_request_records, stream_request, summarize_itl, summarize_latency,
)


CONTEXT_LENGTH = 4352
MAX_NUM_SEQS = 64
GPU_MEMORY_UTIL = 0.90

PROFILE_DECODE_TOKENS = 64
PROFILE_PREFILL_TOKENS = 4
ABLATION_OUTPUT_TOKENS = 192
ABLATION_CONCURRENCY = 8

SHORT_PROMPTS = (
    "Explain why Mixture-of-Experts decode on an NVIDIA L4 is memory-bandwidth-bound in two paragraphs.",
    "Derive the FP8 KV cache bytes per token for 48 layers, 4 KV heads, and head_dim 128.",
    "Write a concise Python function computing p50, p95, and p99 percentiles without external libraries.",
    "Compare FlashInfer paged decode attention against FlashAttention-2 prefill on Ada Lovelace GPUs.",
    "Explain how CUDA graphs reduce CPU kernel-launch overhead during autoregressive decoding.",
    "Describe why AWQ Marlin INT4 weights dequantize in registers to FP16 on Tensor Cores.",
    "List four telemetry gauges an inference SRE should alert on before KV cache preemption starts.",
    "Outline a thread-safe token bucket rate limiter in Python for an internal OpenAI-compatible gateway.",
)


KERNEL_CATEGORY_RULES = (
    ("memcpy_memset_comm", (
        "memcpy", "memset", "nccl", "allreduce", "all_reduce", "allgather", "p2p",
    )),
    ("moe_awq_marlin_gemm", (
        "moe_wna16_marlin", "fused_moe", "moe_marlin", "marlin_moe", "grouped_gemm",
        "awq_moe", "triton_moe", "fused_experts", "moe_kernel",
    )),
    ("attention_kv_cache", (
        "flashinfer", "flash_fwd", "flash_attn", "paged_attention", "pagedattention",
        "batchdecodewithpagedkvcache", "batchprefillwithpagedkvcache",
        "singledecodewithkvcache", "singleprefillwithkvcache",
        "triton_attn", "unified_attention", "reshape_and_cache", "copy_blocks", "swap_blocks",
    )),
    ("moe_routing_permute", (
        "moe_align_block_size", "moe_sum", "topk", "grouped_topk", "fused_topk",
        "softmax", "radixsort", "cub::devicesegmentedradixsort", "scatter", "gather",
        "permute", "unpermute", "index_select", "argsort",
    )),
    ("dense_linear_gemm", (
        "marlin", "gemm", "gemv", "cublas", "cutlass", "ampere_fp16", "ada_fp16",
        "splitk", "nvjet", "xmma", "wgmma", "matmul", "bmm",
    )),
    ("norm_rope_elementwise", (
        "rms_norm", "rmsnorm", "layer_norm", "layernorm", "rotary", "rope",
        "silu", "act_and_mul", "gelu", "fp8", "scaled_fp8", "quant",
        "elementwise", "vectorized_elementwise", "unrolled_elementwise", "reduce_kernel",
        "catarray", "fill_functor", "copy_kernel",
    )),
)


def classify_kernel(name: str, category: str = "") -> str:
    """Classify a CUDA Kineto trace event name into a high-level inference bucket."""
    low_cat = (category or "").lower()
    low_name = (name or "").lower()
    if "memcpy" in low_cat or "memset" in low_cat:
        return "memcpy_memset_comm"
    for bucket, tokens in KERNEL_CATEGORY_RULES:
        if any(tok in low_name for tok in tokens):
            return bucket
    return "other_cuda_kernels"


def _load_trace_json(trace_path: Path) -> dict:
    if trace_path.suffix == ".gz" or trace_path.name.endswith(".json.gz"):
        with gzip.open(trace_path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(trace_path.read_text(encoding="utf-8"))


def parse_kineto_trace(trace_path: Path, *, generated_tokens: int | None = None) -> dict:
    """Parse a PyTorch Kineto Chrome trace (.json or .json.gz) into GPU kernel breakdowns."""
    data = _load_trace_json(trace_path)
    events = data.get("traceEvents", []) if isinstance(data, dict) else []

    gpu_events = []
    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        dur = ev.get("dur")
        ts = ev.get("ts")
        if dur is None or ts is None or dur <= 0:
            continue
        if cat in ("kernel", "gpu_memcpy", "gpu_memset", "cuda_runtime_kernel") or "gpu" in cat and "memcpy" in cat:
            gpu_events.append((float(ts), float(dur), str(ev.get("name", "")), cat))

    if not gpu_events:
        return dict(
            trace_file=trace_path.name,
            kernel_events=0,
            total_gpu_kernel_ms=0.0,
            trace_wall_span_ms=0.0,
            gpu_active_ratio=None,
            generated_tokens=generated_tokens,
            gpu_kernel_ms_per_token=None,
            categories=[],
            top_kernels=[],
        )

    min_ts = min(ts for ts, _, _, _ in gpu_events)
    max_end = max(ts + dur for ts, dur, _, _ in gpu_events)
    span_us = max(max_end - min_ts, 1.0)
    total_us = sum(dur for _, dur, _, _ in gpu_events)

    by_category: dict[str, dict] = {}
    by_kernel: dict[str, dict] = {}
    for _, dur, name, cat in gpu_events:
        bucket = classify_kernel(name, cat)
        c_row = by_category.setdefault(bucket, dict(category=bucket, count=0, total_us=0.0))
        c_row["count"] += 1
        c_row["total_us"] += dur

        k_row = by_kernel.setdefault(name, dict(name=name, category=bucket, count=0, total_us=0.0))
        k_row["count"] += 1
        k_row["total_us"] += dur

    categories = []
    for row in sorted(by_category.values(), key=lambda r: r["total_us"], reverse=True):
        categories.append(dict(
            category=row["category"],
            count=row["count"],
            total_ms=round(row["total_us"] / 1000.0, 4),
            share_pct=round(100.0 * row["total_us"] / total_us, 2),
            mean_us=round(row["total_us"] / row["count"], 2),
        ))

    top_kernels = []
    for row in sorted(by_kernel.values(), key=lambda r: r["total_us"], reverse=True)[:25]:
        top_kernels.append(dict(
            name=row["name"][:180],
            category=row["category"],
            count=row["count"],
            total_ms=round(row["total_us"] / 1000.0, 4),
            share_pct=round(100.0 * row["total_us"] / total_us, 2),
            mean_us=round(row["total_us"] / row["count"], 2),
        ))

    total_ms = total_us / 1000.0
    span_ms = span_us / 1000.0
    ms_per_tok = (total_ms / generated_tokens) if generated_tokens and generated_tokens > 0 else None
    return dict(
        trace_file=trace_path.name,
        kernel_events=len(gpu_events),
        total_gpu_kernel_ms=round(total_ms, 3),
        trace_wall_span_ms=round(span_ms, 3),
        gpu_active_ratio=round(min(total_us / span_us, 1.0), 4),
        generated_tokens=generated_tokens,
        gpu_kernel_ms_per_token=round(ms_per_tok, 4) if ms_per_tok is not None else None,
        categories=categories,
        top_kernels=top_kernels,
    )


def parse_server_diagnostics(log_path: Path) -> dict:
    """Extract attention backend, MoE config warnings, CUDA graph info, and KV capacity from server.log."""
    if not log_path.is_file():
        return {}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    def _matches(pattern: str, limit: int = 8) -> list[str]:
        rx = re.compile(pattern, re.IGNORECASE)
        found = [line.strip() for line in lines if rx.search(line)]
        return found[:limit]

    default_moe_warning = any("using default moe config" in line.lower() for line in lines)
    return dict(
        kv_cache_tokens=parse_kv_cache_tokens(log_path),
        default_moe_config_fallback=default_moe_warning,
        attention_backend_lines=_matches(r"(attention backend|using flashinfer|using flash_attn|using triton_attn|flashinfer|triton_attn)"),
        moe_kernel_lines=_matches(r"(moe config|fused_moe|marlin.*moe|moe.*marlin|using configuration from.*E=)"),
        cudagraph_lines=_matches(r"(cudagraph|cuda graph|graph capturing|compilation)"),
    )


def build_long_prefill_prompt(nonce: str = "profile-0") -> str:
    """Build a realistic ~3,800-4,000 token code review prompt with a unique nonce to force cold prefill."""
    parts = [
        f"Run nonce: {nonce}. Summarize the architecture and error handling across the source excerpts below in one short sentence.\n\n"
    ]
    source_paths = (
        ROOT / "engines/vllm/smoke_test.py",
        ROOT / "engines/vllm/stream_benchmark.py",
        ROOT / "scripts/prepare_model.py",
        ROOT / "benchmarks/architecture_analysis.py",
    )
    chunks = []
    for path in source_paths:
        if path.is_file():
            chunks.append(f"# File: {path.name}\n{path.read_text(encoding='utf-8')}\n")
    corpus = "\n".join(chunks)
    # ~4 chars/token -> ~15,200 chars targets ~3,800-4,000 tokens safely under CONTEXT_LENGTH=4352.
    while len(corpus) < 15200:
        corpus = corpus + "\n" + corpus
    parts.append(corpus[:15200])
    return "".join(parts)


def make_chat_payload(prompt: str, *, max_tokens: int, ignore_eos: bool = True) -> dict:
    return dict(
        model=SERVED_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0,
        seed=0,
        stream=True,
        return_token_ids=True,
        stream_options={"include_usage": True},
        ignore_eos=ignore_eos,
        chat_template_kwargs={"enable_thinking": False},
    )


def run_batch(port: int, payloads: list[dict], *, concurrency: int, phase: str = "measured", timeout: int = 300):
    started_wall = time.perf_counter()

    def _one(idx: int, payload: dict):
        expected = payload["max_tokens"] if payload.get("ignore_eos") else None
        body = json.dumps(payload).encode("utf-8")
        return measure_request(
            idx + 1, phase, port, body, started_wall,
            send_stream=partial(stream_request, endpoint="/v1/chat/completions", expected_output_tokens=expected),
        )

    if concurrency <= 1:
        records = [_one(i, p) for i, p in enumerate(payloads)]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_one, i, p) for i, p in enumerate(payloads)]
            records = [f.result() for f in futs]
    wall_s = time.perf_counter() - started_wall
    return records, wall_s


def summarize_records(records: list[dict], wall_s: float) -> dict:
    ok = [r for r in records if r["status"] == "ok"]
    per_user = [1000.0 / r["tpot_ms"] for r in ok if r.get("tpot_ms") and r["tpot_ms"] > 0]
    out_tokens = sum(r["output_tokens"] or 0 for r in ok)
    in_tokens = sum(r["input_tokens"] or 0 for r in ok)
    lat = summarize_latency(ok)
    return dict(
        requests=len(records),
        succeeded=len(ok),
        failed=len(records) - len(ok),
        wall_seconds=round(wall_s, 4),
        total_input_tokens=in_tokens,
        total_output_tokens=out_tokens,
        aggregate_output_tok_s=round(out_tokens / wall_s, 2) if wall_s > 0 else 0.0,
        mean_per_user_decode_tok_s=round(mean(per_user), 2) if per_user else None,
        p50_per_user_decode_tok_s=round(median(per_user), 2) if per_user else None,
        ttft_ms=lat.get("ttft_ms", {}),
        tpot_ms=lat.get("tpot_ms", {}),
        e2e_ms=lat.get("e2e_ms", {}),
        itl_ms=summarize_itl(ok),
    )


def build_ablation_arms(selected_names=None) -> list[dict]:
    """Define single-variable low-level vLLM backend/graph arms for NVIDIA L4 (SM 8.9)."""
    arms = [
        dict(
            name="baseline_fp8_default",
            label="Default FP8 KV (FlashInfer)",
            kv_cache_dtype="fp8",
            max_num_batched_tokens=None,
            extra_args=(),
        ),
        dict(
            name="attn_triton_fp8",
            label="FP8 KV + TRITON_ATTN",
            kv_cache_dtype="fp8",
            max_num_batched_tokens=None,
            extra_args=("--attention-config", json.dumps({"backend": "TRITON_ATTN"})),
        ),
        dict(
            name="cudagraph_full_piecewise",
            label="FP8 KV + FULL_AND_PIECEWISE",
            kv_cache_dtype="fp8",
            max_num_batched_tokens=None,
            extra_args=("--compilation-config", json.dumps({"cudagraph_mode": "FULL_AND_PIECEWISE"})),
        ),
        dict(
            name="chunk_batched_2048",
            label="FP8 KV + batched_tokens=2048",
            kv_cache_dtype="fp8",
            max_num_batched_tokens=2048,
            extra_args=(),
        ),
        dict(
            name="fp16_kv_flash_attn",
            label="FP16 KV + FLASH_ATTN (control)",
            kv_cache_dtype="auto",
            max_num_batched_tokens=None,
            extra_args=("--attention-config", json.dumps({"backend": "FLASH_ATTN"})),
        ),
    ]
    if selected_names:
        wanted = set(selected_names)
        arms = [a for a in arms if a["name"] in wanted]
    return arms


def _find_new_traces(trace_dir: Path, before_names: set[str], wait_seconds: float = 15.0) -> list[Path]:
    deadline = time.perf_counter() + wait_seconds
    while time.perf_counter() < deadline:
        found = sorted(
            p for p in trace_dir.rglob("*")
            if p.is_file()
            and (p.name.endswith(".json") or p.name.endswith(".json.gz"))
            and str(p) not in before_names
            and p.stat().st_size > 0
        )
        if found:
            # Brief settle so writer flushes trailing bytes.
            time.sleep(1.0)
            return found
        time.sleep(0.5)
    return []


def _write_category_csv(path: Path, profile_summaries: list[dict]):
    fields = ["workload", "category", "count", "total_ms", "share_pct", "mean_us"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for prof in profile_summaries:
            for row in prof.get("categories", []):
                writer.writerow({"workload": prof["workload"], **row})


def _write_top_kernels_csv(path: Path, profile_summaries: list[dict]):
    fields = ["workload", "rank", "category", "count", "total_ms", "share_pct", "mean_us", "name"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for prof in profile_summaries:
            for rank, row in enumerate(prof.get("top_kernels", []), start=1):
                writer.writerow({"workload": prof["workload"], "rank": rank, **row})


def run_profiling_stage(python, model_path, out: Path, *, drive: Path, relative: Path) -> dict:
    """Capture PyTorch Kineto CUDA traces for solo decode, c=8 batched decode, and 4k prefill."""
    stage_dir = out / "stage1_kineto_profile"
    trace_dir = stage_dir / "traces"
    trace_dir.mkdir(parents=True)

    profiler_cfg = {
        "profiler": "torch",
        "torch_profiler_dir": str(trace_dir),
        "torch_profiler_with_stack": False,
        "torch_profiler_record_shapes": False,
        "torch_profiler_with_memory": False,
    }
    extra_args = ("--profiler-config", json.dumps(profiler_cfg))
    print("\n=== Stage 1: L4 PyTorch Kineto Kernel Profiling ===", flush=True)

    workloads = [
        dict(
            name="solo_decode_c1",
            label="Solo Decode (c=1, 64 tok)",
            concurrency=1,
            payloads=[make_chat_payload(SHORT_PROMPTS[0], max_tokens=PROFILE_DECODE_TOKENS, ignore_eos=True)],
        ),
        dict(
            name="batched_decode_c8",
            label="Batched Decode (c=8, 64 tok)",
            concurrency=8,
            payloads=[make_chat_payload(p, max_tokens=PROFILE_DECODE_TOKENS, ignore_eos=True) for p in SHORT_PROMPTS[:8]],
        ),
        dict(
            name="prefill_4096_c1",
            label="Cold ~4k Prefill (c=1, 4 tok)",
            concurrency=1,
            payloads=[make_chat_payload(build_long_prefill_prompt("cold-prefill-profile-1"), max_tokens=PROFILE_PREFILL_TOKENS, ignore_eos=True)],
        ),
    ]

    profile_results = []
    with serve_model(
        python, model_path, stage_dir,
        max_num_seqs=MAX_NUM_SEQS, max_model_len=CONTEXT_LENGTH,
        gpu_memory_utilization=GPU_MEMORY_UTIL, kv_cache_dtype="fp8",
        enforce_eager=False, enable_prefix_caching=True, extra_args=extra_args,
    ) as (port, ready_seconds):
        diagnostics = parse_server_diagnostics(stage_dir / "server.log")
        diagnostics["server_ready_seconds"] = round(ready_seconds, 2)
        save_json(stage_dir / "server_diagnostics.json", diagnostics)
        print(
            f"  Server ready in {ready_seconds:.1f}s | KV tokens={diagnostics.get('kv_cache_tokens')} "
            f"| default_moe_fallback={diagnostics.get('default_moe_config_fallback')}",
            flush=True,
        )

        # Warmup before profiling so JIT/graphs are hot.
        warm_recs, _ = run_batch(
            port,
            [make_chat_payload(SHORT_PROMPTS[1], max_tokens=16, ignore_eos=True)],
            concurrency=1, phase="warmup",
        )
        if any(r["status"] != "ok" for r in warm_recs):
            raise RuntimeError(f"Profiler warmup failed: {warm_recs}")

        for wl in workloads:
            wl_dir = stage_dir / wl["name"]
            wl_dir.mkdir()
            before_files = {str(p) for p in trace_dir.rglob("*") if p.is_file()}
            status_start, body_start = request(port, "/start_profile", timeout=60, payload={})
            if status_start >= 400:
                raise RuntimeError(f"/start_profile failed with HTTP {status_start}: {body_start.decode(errors='replace')}")
            try:
                recs, wall_s = run_batch(port, wl["payloads"], concurrency=wl["concurrency"])
            finally:
                status_stop, body_stop = request(port, "/stop_profile", timeout=120, payload={})
                if status_stop >= 400:
                    print(f"Warning: /stop_profile returned HTTP {status_stop}: {body_stop.decode(errors='replace')}", file=sys.stderr, flush=True)

            save_request_records(wl_dir, recs)
            req_summary = summarize_records(recs, wall_s)
            new_traces = _find_new_traces(trace_dir, before_files)

            # Pick the largest trace file (worker GPU trace rather than tiny metadata file if multiple).
            parsed = None
            if new_traces:
                primary_trace = max(new_traces, key=lambda p: p.stat().st_size)
                parsed = parse_kineto_trace(
                    primary_trace,
                    generated_tokens=req_summary["total_output_tokens"] if wl["name"] != "prefill_4096_c1" else None,
                )
                compressed_names = []
                for tp in new_traces:
                    if tp.suffix == ".json":
                        gz_path = tp.with_name(tp.name + ".gz")
                        with tp.open("rb") as src_f, gzip.open(gz_path, "wb", compresslevel=6) as dst_f:
                            dst_f.write(src_f.read())
                        tp.unlink()
                        compressed_names.append(gz_path.name)
                    else:
                        compressed_names.append(tp.name)
                parsed["all_trace_files"] = compressed_names
            else:
                parsed = dict(
                    trace_file=None, kernel_events=0, total_gpu_kernel_ms=0.0,
                    trace_wall_span_ms=0.0, gpu_active_ratio=None, categories=[], top_kernels=[],
                    warning="No trace JSON emitted by vLLM profiler.",
                )

            entry = dict(
                workload=wl["name"],
                label=wl["label"],
                concurrency=wl["concurrency"],
                request_summary=req_summary,
                **parsed,
            )
            save_json(wl_dir / "profile_summary.json", entry)
            profile_results.append(entry)
            top_cat = entry["categories"][0] if entry["categories"] else {}
            print(
                f"  [{wl['name']}] wall={wall_s*1000:.1f}ms | gpu_kernel={entry['total_gpu_kernel_ms']:.1f}ms "
                f"| active={entry['gpu_active_ratio']} | top={top_cat.get('category')} ({top_cat.get('share_pct')}%)",
                flush=True,
            )
            sync_to_drive(out, drive, relative)

    summary = dict(server_diagnostics=diagnostics, workloads=profile_results)
    save_json(stage_dir / "summary.json", summary)
    _write_category_csv(stage_dir / "kernel_categories.csv", profile_results)
    _write_top_kernels_csv(stage_dir / "top_kernels.csv", profile_results)
    sync_to_drive(out, drive, relative)
    return summary


def run_ablation_stage(python, model_path, out: Path, *, arms: list[dict], drive: Path, relative: Path) -> list[dict]:
    """Benchmark low-level L4 attention/graph/chunking toggles one variable at a time."""
    stage_dir = out / "stage2_backend_ablation"
    stage_dir.mkdir(parents=True)
    print("\n=== Stage 2: L4 Low-Level Backend & Graph Ablation ===", flush=True)

    solo_payloads = [make_chat_payload(p, max_tokens=ABLATION_OUTPUT_TOKENS, ignore_eos=True) for p in SHORT_PROMPTS[:4]]
    batched_payloads = [make_chat_payload(p, max_tokens=ABLATION_OUTPUT_TOKENS, ignore_eos=True) for p in SHORT_PROMPTS[:ABLATION_CONCURRENCY]]

    results = []
    for arm in arms:
        arm_dir = stage_dir / arm["name"]
        arm_dir.mkdir()
        save_json(arm_dir / "arm_config.json", arm)
        print(f"\n--- Ablation Arm: {arm['name']} ({arm['label']}) ---", flush=True)
        try:
            with serve_model(
                python, model_path, arm_dir,
                max_num_seqs=MAX_NUM_SEQS, max_model_len=CONTEXT_LENGTH,
                gpu_memory_utilization=GPU_MEMORY_UTIL,
                kv_cache_dtype=arm["kv_cache_dtype"],
                enforce_eager=False,
                enable_prefix_caching=True,
                max_num_batched_tokens=arm["max_num_batched_tokens"],
                extra_args=arm["extra_args"],
            ) as (port, ready_seconds):
                diag = parse_server_diagnostics(arm_dir / "server.log")
                diag["server_ready_seconds"] = round(ready_seconds, 2)
                save_json(arm_dir / "server_diagnostics.json", diag)

                warm_recs, _ = run_batch(
                    port,
                    [make_chat_payload(SHORT_PROMPTS[0], max_tokens=32, ignore_eos=True)],
                    concurrency=1, phase="warmup",
                )
                if any(r["status"] != "ok" for r in warm_recs):
                    raise RuntimeError("Warmup failed in ablation arm.")

                solo_recs, solo_wall = run_batch(port, solo_payloads, concurrency=1)
                (arm_dir / "solo_c1").mkdir()
                save_request_records(arm_dir / "solo_c1", solo_recs)
                solo_sum = summarize_records(solo_recs, solo_wall)

                # Cold 4k prefill latency check (2 unique prompts).
                prefill_payloads = [
                    make_chat_payload(build_long_prefill_prompt(f"{arm['name']}-prefill-{i}"), max_tokens=32, ignore_eos=True)
                    for i in range(2)
                ]
                (arm_dir / "prefill_4k").mkdir()
                pre_recs, pre_wall = run_batch(port, prefill_payloads, concurrency=1)
                save_request_records(arm_dir / "prefill_4k", pre_recs)
                pre_sum = summarize_records(pre_recs, pre_wall)

                # Batched decode c=8.
                (arm_dir / f"batched_c{ABLATION_CONCURRENCY}").mkdir()
                bat_recs, bat_wall = run_batch(port, batched_payloads, concurrency=ABLATION_CONCURRENCY)
                save_request_records(arm_dir / f"batched_c{ABLATION_CONCURRENCY}", bat_recs)
                bat_sum = summarize_records(bat_recs, bat_wall)

                row = dict(
                    arm=arm["name"],
                    label=arm["label"],
                    status="ok",
                    kv_cache_dtype=arm["kv_cache_dtype"],
                    kv_cache_tokens=diag.get("kv_cache_tokens"),
                    server_ready_seconds=round(ready_seconds, 2),
                    default_moe_config_fallback=diag.get("default_moe_config_fallback"),
                    solo_c1=solo_sum,
                    prefill_4k=pre_sum,
                    batched_c8=bat_sum,
                )
                save_json(arm_dir / "summary.json", row)
                results.append(row)
                print(
                    f"  {arm['name']}: solo={solo_sum['mean_per_user_decode_tok_s']} tok/s | "
                    f"4k_TTFT={pre_sum['ttft_ms'].get('p50')} ms | "
                    f"c8_agg={bat_sum['aggregate_output_tok_s']} tok/s (p95 ITL={bat_sum['itl_ms'].get('p95')} ms)",
                    flush=True,
                )
        except Exception as error:
            print(f"Ablation arm {arm['name']} failed: {error}", file=sys.stderr, flush=True)
            save_json(arm_dir / "error.json", {"error": str(error), "traceback": traceback.format_exc()})
            results.append(dict(arm=arm["name"], label=arm["label"], status="failed", error=str(error)))
        finally:
            save_ablation_comparison(stage_dir, results)
            sync_to_drive(out, drive, relative)

    return results


def save_ablation_comparison(stage_dir: Path, results: list[dict]):
    save_json(stage_dir / "summary.json", {"arms": results})
    fields = [
        "arm", "label", "status", "kv_cache_dtype", "kv_cache_tokens", "server_ready_seconds",
        "solo_decode_tok_s", "solo_tpot_p50_ms", "solo_itl_p95_ms",
        "prefill_4k_ttft_p50_ms", "c8_agg_tok_s", "c8_per_user_tok_s", "c8_itl_p95_ms", "error",
    ]
    with (stage_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in results:
            if row["status"] != "ok":
                writer.writerow(dict(arm=row["arm"], label=row["label"], status="failed", error=row.get("error", "")))
                continue
            writer.writerow(dict(
                arm=row["arm"],
                label=row["label"],
                status="ok",
                kv_cache_dtype=row["kv_cache_dtype"],
                kv_cache_tokens=row["kv_cache_tokens"],
                server_ready_seconds=row["server_ready_seconds"],
                solo_decode_tok_s=row["solo_c1"]["mean_per_user_decode_tok_s"],
                solo_tpot_p50_ms=row["solo_c1"]["tpot_ms"].get("p50"),
                solo_itl_p95_ms=row["solo_c1"]["itl_ms"].get("p95"),
                prefill_4k_ttft_p50_ms=row["prefill_4k"]["ttft_ms"].get("p50"),
                c8_agg_tok_s=row["batched_c8"]["aggregate_output_tok_s"],
                c8_per_user_tok_s=row["batched_c8"]["mean_per_user_decode_tok_s"],
                c8_itl_p95_ms=row["batched_c8"]["itl_ms"].get("p95"),
                error="",
            ))


PLOT_SCRIPT = """
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(sys.argv[1])
prof_path = out / "stage1_kineto_profile" / "summary.json"
abl_path = out / "stage2_backend_ablation" / "summary.json"

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# Left: stacked kernel category share (%)
ax0 = axes[0]
if prof_path.is_file():
    prof = json.loads(prof_path.read_text(encoding="utf-8"))
    wls = prof.get("workloads", [])
    cats = [
        "moe_awq_marlin_gemm", "dense_linear_gemm", "attention_kv_cache",
        "moe_routing_permute", "norm_rope_elementwise", "memcpy_memset_comm", "other_cuda_kernels",
    ]
    labels = [w["label"] for w in wls]
    bottom = [0.0] * len(wls)
    for cat in cats:
        vals = []
        for w in wls:
            match = next((c["share_pct"] for c in w.get("categories", []) if c["category"] == cat), 0.0)
            vals.append(match)
        if any(v > 0 for v in vals):
            ax0.bar(labels, vals, bottom=bottom, label=cat)
            bottom = [b + v for b, v in zip(bottom, vals)]
    ax0.set_ylabel("Share of GPU Kernel Time (%)")
    ax0.set_title("L4 CUDA Kernel Time Breakdown (Kineto)")
    ax0.set_ylim(0, 105)
    ax0.tick_params(axis="x", rotation=12)
    ax0.legend(fontsize=7.5, loc="upper right")
else:
    ax0.text(0.5, 0.5, "Profiling skipped", ha="center", va="center")

# Right: ablation solo tok/s and c=8 aggregate tok/s
ax1 = axes[1]
if abl_path.is_file():
    abl = [a for a in json.loads(abl_path.read_text(encoding="utf-8")).get("arms", []) if a.get("status") == "ok"]
    if abl:
        x = list(range(len(abl)))
        solo = [a["solo_c1"]["mean_per_user_decode_tok_s"] or 0.0 for a in abl]
        c8 = [a["batched_c8"]["aggregate_output_tok_s"] or 0.0 for a in abl]
        ax1.bar([i - 0.18 for i in x], solo, width=0.35, label="Solo decode (tok/s)")
        ax1.bar([i + 0.18 for i in x], c8, width=0.35, label="Batched c=8 agg (tok/s)")
        ax1.set_xticks(x)
        ax1.set_xticklabels([a["arm"] for a in abl], rotation=18, ha="right", fontsize=8.5)
        ax1.set_ylabel("Output Tokens / Second")
        ax1.set_title("L4 Backend & Graph Ablation")
        ax1.legend()
    else:
        ax1.text(0.5, 0.5, "No ablation arms succeeded", ha="center", va="center")
else:
    ax1.text(0.5, 0.5, "Ablation skipped", ha="center", va="center")

fig.tight_layout()
fig.savefig(out / "metrics.png", dpi=150)
"""


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--arms", help="Optional comma-separated ablation arm names.")
    parser.add_argument("--skip-profiling", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    args = parse_experiment_args(parser)
    selected = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else None

    def workload(python, model_path, out):
        relative = out.relative_to(ROOT)
        arms = build_ablation_arms(selected)
        save_json(out / "benchmark_config.json", dict(
            model_id=MODEL_ID, revision=MODEL_REVISION, vllm=VLLM_VERSION,
            context_length=CONTEXT_LENGTH, max_num_seqs=MAX_NUM_SEQS,
            gpu_memory_utilization=GPU_MEMORY_UTIL,
            skip_profiling=args.skip_profiling, skip_ablation=args.skip_ablation,
            ablation_arms=arms,
        ))
        prof_summary = None
        abl_results = None
        if not args.skip_profiling:
            prof_summary = run_profiling_stage(python, model_path, out, drive=args.drive, relative=relative)
        if not args.skip_ablation:
            abl_results = run_ablation_stage(python, model_path, out, arms=arms, drive=args.drive, relative=relative)
        save_json(out / "summary.json", dict(
            stage1_kineto_profile=prof_summary,
            stage2_backend_ablation=abl_results,
        ))
        run_logged(
            [str(python), "-c", PLOT_SCRIPT, str(out)],
            out / "plot.log",
            env_overrides={"MPLBACKEND": "Agg"},
        )
        sync_to_drive(out, args.drive, relative)

    run_experiment(
        args, "kernel_profiler_l4", "L4 kernel profiling and backend ablation",
        workload,
        extra_sources=(
            Path(__file__),
            Path(__file__).with_name("stream_benchmark.py"),
            Path(__file__).with_name("arrival_benchmark.py"),
            Path(__file__).with_name("mixed_benchmark.py"),
            Path(__file__).with_name("output_length_benchmark.py"),
            Path(__file__).with_name("optimization_benchmark.py"),
        ),
        expected_gpu="NVIDIA L4",
    )


if __name__ == "__main__":
    main()
