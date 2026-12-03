"""Benchmark lossless speculative decoding methods (ngram, suffix, EAGLE-3) on one Colab L4."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from difflib import SequenceMatcher
from functools import partial
import json
from pathlib import Path
import shutil
from statistics import mean, median
import sys
import time
import traceback

from optimization_benchmark import extract_stream_text, parse_kv_cache_tokens, sync_to_drive
from smoke_test import (
    MODEL_ID, MODEL_REVISION, ROOT, SERVED_MODEL, VLLM_VERSION,
    experiment_parser, fetch_json, parse_experiment_args, request,
    run_experiment, run_logged, save_json, serve_model,
)
from stream_benchmark import measure_request, save_request_records, stream_request, summarize_itl, summarize_latency


EAGLE3_MODEL_ID = "AngelSlim/Qwen3-a3B_eagle3"
EAGLE3_REVISION = "266a50ea8c9dbedb729d7c18a98dd79f5b39b5c2"
CONTEXT_LENGTH = 4352
MAX_NUM_SEQS = 64
GPU_MEMORY_UTIL = 0.90
CONCURRENCIES_DEFAULT = (1, 2, 4, 8)
MAX_OUTPUT_TOKENS = 256

SPEC_METRICS = {
    "vllm:spec_decode_num_drafts_total": "drafts",
    "vllm:spec_decode_num_draft_tokens_total": "draft_tokens",
    "vllm:spec_decode_num_accepted_tokens_total": "accepted_tokens",
}

GENERAL_PROMPTS = (
    dict(
        id="gen_prefill_decode",
        prompt="Explain in clear technical detail why LLM prefill is compute-bound while decode is memory-bandwidth-bound on a single NVIDIA L4 GPU. Include concrete roofline reasoning.",
    ),
    dict(
        id="gen_kv_cache_math",
        prompt="Derive the per-token KV cache memory formula for a grouped-query attention transformer (48 layers, 4 KV heads, head_dim 128) in FP16 vs. FP8, and compute how many 4,096-token requests fit in 8 GiB.",
    ),
    dict(
        id="gen_spec_decode",
        prompt="Explain how speculative decoding preserves the exact target token distribution mathematically, and why verifying too many draft tokens can hurt latency on a Mixture-of-Experts model.",
    ),
    dict(
        id="gen_python_limiter",
        prompt="Write a thread-safe Python class `SlidingWindowLimiter` using only the standard library that enforces per-user requests-per-minute limits and returns the retry delay in seconds.",
    ),
    dict(
        id="gen_async_batching",
        prompt="Compare static batching, continuous iteration-level batching, and chunked prefill in modern LLM serving engines. Explain how each affects TTFT and inter-token latency.",
    ),
    dict(
        id="gen_sql_ledger",
        prompt="Write a SQLite schema and two SQL queries to track per-user API token usage, 24-hour cost totals, and p95 latency SLO compliance for an internal LLM gateway.",
    ),
    dict(
        id="gen_prefix_cache",
        prompt="Describe how Automatic Prefix Caching (paged KV block hashing) works in vLLM, when it achieves high hit rates, and what eviction issues occur under bursty multi-tenant traffic.",
    ),
    dict(
        id="gen_tco_analysis",
        prompt="Outline a step-by-step cost model comparing a dedicated rented L4 GPU ($0.75/hour) against pay-per-token API pricing for a 20-person research team across 10%, 25%, and 50% utilization.",
    ),
)


def build_grounded_prompts():
    """Build grounded code-editing and structured extraction prompts with real prompt-span overlap."""
    prepare_src = (ROOT / "scripts/prepare_model.py").read_text(encoding="utf-8")[:2600]
    arch_src = (ROOT / "benchmarks/architecture_analysis.py").read_text(encoding="utf-8")[:2600]
    smoke_src = (ROOT / "engines/vllm/smoke_test.py").read_text(encoding="utf-8")[:2800]
    return (
        dict(
            id="code_edit_prepare",
            prompt=(
                "Refactor `copy_checkpoint(src, dst)` from the code below to add a `dry_run: bool = False` "
                "parameter that returns the list of files that would be copied without modifying disk. "
                "Output the complete updated function verbatim with minimal edits.\n\n```python\n"
                + prepare_src + "\n```"
            ),
        ),
        dict(
            id="code_edit_manifest",
            prompt=(
                "Update `valid(directory)` in the code below so it returns `(bool, str)` with a human-readable "
                "failure reason instead of a bare bool. Preserve the existing logic and variable names.\n\n```python\n"
                + prepare_src + "\n```"
            ),
        ),
        dict(
            id="code_edit_arch",
            prompt=(
                "Modify `analyze(config, element_bytes=2)` below to also compute `fp8_kv_cache_bytes_per_token` "
                "and include `32768` in `contexts`. Return the full updated function.\n\n```python\n"
                + arch_src + "\n```"
            ),
        ),
        dict(
            id="code_edit_log_tail",
            prompt=(
                "Rewrite `log_tail` and `run_logged` from the code below to add type annotations while keeping "
                "every statement, default value, and error message identical.\n\n```python\n"
                + smoke_src + "\n```"
            ),
        ),
        dict(
            id="rag_extract_prepare",
            prompt=(
                "Extract a strict JSON summary of every function in the file below with keys `name`, `signature`, "
                "`raises`, and `files_touched`. Use exact names from the source.\n\n```python\n"
                + prepare_src + "\n```"
            ),
        ),
        dict(
            id="rag_extract_smoke",
            prompt=(
                "List every constant and function defined in the excerpt below in exact source order, quoting "
                "the exact constant values and function signatures.\n\n```python\n"
                + smoke_src + "\n```"
            ),
        ),
    )


def build_arms(*, eagle3_local_path=None, selected_names=None):
    arms = [
        dict(name="baseline", label="Baseline (no spec decode)", spec_config=None),
        dict(
            name="ngram_k3", label="N-gram lookup (k=3)",
            spec_config={"method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_max": 4},
        ),
        dict(
            name="ngram_k5", label="N-gram lookup (k=5)",
            spec_config={"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4},
        ),
        dict(
            name="suffix", label="Suffix decoding",
            spec_config={"method": "suffix"},
        ),
    ]
    if eagle3_local_path is not None:
        for k in (2, 3, 4):
            arms.append(dict(
                name=f"eagle3_k{k}",
                label=f"EAGLE-3 (k={k})",
                spec_config={
                    "method": "eagle3",
                    "model": str(eagle3_local_path),
                    "num_speculative_tokens": k,
                    "draft_tensor_parallel_size": 1,
                },
            ))
    if selected_names:
        wanted = set(selected_names)
        unknown = wanted - {arm["name"] for arm in arms}
        if unknown:
            raise ValueError(f"Unknown arm names: {sorted(unknown)}")
        arms = [arm for arm in arms if arm["name"] in wanted]
    return arms


def prepare_eagle3_checkpoint(python, drive, out, *, model_id=EAGLE3_MODEL_ID, revision=EAGLE3_REVISION):
    """Verify and cache the Apache-2.0 EAGLE-3 safetensors draft model locally and on Drive."""
    hub = "https://huggingface.co"
    info = fetch_json(f"{hub}/api/models/{model_id}/revision/{revision}?blobs=true")
    cfg = fetch_json(f"{hub}/{model_id}/resolve/{revision}/config.json")
    save_json(out / "eagle3_metadata.json", info)
    save_json(out / "eagle3_config.json", cfg)
    if info["sha"] != revision or "LlamaForCausalLMEagle3" not in cfg.get("architectures", []):
        raise RuntimeError(f"EAGLE-3 checkpoint {model_id}@{revision} does not match verified architecture.")
    if cfg.get("hidden_size") != 2048 or cfg.get("vocab_size") != 151936:
        raise RuntimeError("EAGLE-3 draft config hidden_size/vocab_size does not match Qwen3-30B-A3B.")

    dir_name = model_id.replace("/", "--")
    local_dir = ROOT / "models" / dir_name / revision
    drive_dir = drive / "checkpoints" / dir_name / revision
    if not (local_dir / "model.safetensors").is_file() or not (local_dir / "config.json").is_file():
        if (drive_dir / "model.safetensors").is_file() and (drive_dir / "config.json").is_file():
            shutil.copytree(drive_dir, local_dir, dirs_exist_ok=True)
        else:
            local_dir.mkdir(parents=True, exist_ok=True)
            dl_code = (
                "import sys; from huggingface_hub import snapshot_download; "
                "snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])"
            )
            run_logged([str(python), "-c", dl_code, model_id, revision, str(local_dir)], out / "eagle3_download.log")
            drive_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(local_dir, drive_dir, dirs_exist_ok=True)
    return local_dir


def read_spec_metrics(port):
    try:
        status, body = request(port, "/metrics", timeout=5)
        if status != 200:
            return {}
    except OSError:
        return {}
    totals = {}
    for line in body.decode("utf-8", errors="replace").splitlines():
        if not line or line.startswith("#"):
            continue
        sample, *parts = line.split()
        if not parts:
            continue
        name = sample.split("{", 1)[0]
        if name in SPEC_METRICS:
            key = SPEC_METRICS[name]
            totals[key] = totals.get(key, 0.0) + float(parts[0])
    return totals


def spec_stats_delta(before, after):
    drafts = max(0.0, after.get("drafts", 0.0) - before.get("drafts", 0.0)) if "drafts" in after else None
    draft_tokens = max(0.0, after.get("draft_tokens", 0.0) - before.get("draft_tokens", 0.0)) if "draft_tokens" in after else None
    accepted = max(0.0, after.get("accepted_tokens", 0.0) - before.get("accepted_tokens", 0.0)) if "accepted_tokens" in after else None
    return dict(
        drafts=drafts,
        draft_tokens=draft_tokens,
        accepted_tokens=accepted,
        acceptance_rate=(accepted / draft_tokens) if accepted is not None and draft_tokens else None,
        mean_accepted_tokens_per_step=(1.0 + accepted / drafts) if accepted is not None and drafts else None,
    )


def chat_body(prompt_text):
    return json.dumps(dict(
        model=SERVED_MODEL,
        messages=[{"role": "user", "content": prompt_text}],
        max_tokens=MAX_OUTPUT_TOKENS, temperature=0, seed=0, stream=True, return_token_ids=True,
        stream_options={"include_usage": True}, chat_template_kwargs={"enable_thinking": False},
    )).encode("utf-8")


def run_prompt_batch(port, prompts, concurrency, *, phase="measured"):
    measure_fn = partial(
        measure_request,
        send_stream=partial(stream_request, endpoint="/v1/chat/completions", expected_output_tokens=None),
    )
    origin = time.perf_counter()
    records = []
    if concurrency == 1:
        for idx, item in enumerate(prompts, 1):
            row = measure_fn(idx, phase, port, chat_body(item["prompt"]), origin)
            row["prompt_id"] = item["id"]
            row["workload"] = item["workload"]
            records.append(row)
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = []
            for idx, item in enumerate(prompts, 1):
                futs.append((item, pool.submit(measure_fn, idx, phase, port, chat_body(item["prompt"]), origin)))
            for item, fut in futs:
                row = fut.result()
                row["prompt_id"] = item["id"]
                row["workload"] = item["workload"]
                records.append(row)
    wall = max((r["completion_offset_seconds"] for r in records), default=0.0) - min((r["dispatch_offset_seconds"] for r in records), default=0.0)
    return records, max(wall, 1e-6)


def decode_tps_list(successful):
    return [1000.0 / r["tpot_ms"] for r in successful if r.get("tpot_ms") and r["tpot_ms"] > 0]


def summarize_slice(records, wall_seconds, spec_delta):
    ok = [r for r in records if r["status"] == "ok"]
    per_user_dec = decode_tps_list(ok)
    per_user_e2e = [r["request_output_tokens_per_second"] for r in ok if r.get("request_output_tokens_per_second")]
    total_out = sum(r["output_tokens"] for r in ok)
    return dict(
        attempted=len(records), succeeded=len(ok), failed=len(records) - len(ok),
        total_output_tokens=total_out, wall_seconds=wall_seconds,
        aggregate_output_tokens_per_second=total_out / wall_seconds if ok else 0.0,
        mean_per_user_decode_tok_s=mean(per_user_dec) if per_user_dec else None,
        median_per_user_decode_tok_s=median(per_user_dec) if per_user_dec else None,
        mean_per_user_e2e_tok_s=mean(per_user_e2e) if per_user_e2e else None,
        latency=summarize_latency(ok), itl_ms=summarize_itl(ok),
        spec_decode=spec_delta,
    )


def compare_lossless_texts(reference_texts, candidate_texts):
    if not reference_texts or not candidate_texts:
        return dict(compared=0, exact_matches=0, exact_match_rate=None, mean_similarity=None)
    sims = []
    exact = 0
    for pid, ref in reference_texts.items():
        cand = candidate_texts.get(pid)
        if cand is None:
            continue
        if cand == ref:
            exact += 1
        sims.append(SequenceMatcher(None, ref, cand).ratio())
    return dict(
        compared=len(sims), exact_matches=exact,
        exact_match_rate=exact / len(sims) if sims else None,
        mean_similarity=mean(sims) if sims else None,
    )


def save_comparison_outputs(out, arm_results):
    base_solo_gen = next(
        (a["solo_general"]["mean_per_user_decode_tok_s"] for a in arm_results if a["arm"] == "baseline" and a["status"] == "ok"),
        None,
    )
    base_solo_code = next(
        (a["solo_grounded"]["mean_per_user_decode_tok_s"] for a in arm_results if a["arm"] == "baseline" and a["status"] == "ok"),
        None,
    )
    rows = []
    for a in arm_results:
        sg = a.get("solo_general") or {}
        sc = a.get("solo_grounded") or {}
        c4 = (a.get("concurrencies") or {}).get("4") or {}
        c8 = (a.get("concurrencies") or {}).get("8") or {}
        loss = a.get("lossless_vs_baseline") or {}
        rows.append(dict(
            arm=a["arm"], label=a["label"], status=a["status"],
            server_ready_seconds=a.get("server_ready_seconds"),
            kv_cache_tokens=a.get("kv_cache_tokens"),
            solo_general_decode_tok_s=sg.get("mean_per_user_decode_tok_s"),
            solo_general_speedup=(
                sg["mean_per_user_decode_tok_s"] / base_solo_gen
                if base_solo_gen and sg.get("mean_per_user_decode_tok_s") else None
            ),
            solo_general_accept_len=(sg.get("spec_decode") or {}).get("mean_accepted_tokens_per_step"),
            solo_grounded_decode_tok_s=sc.get("mean_per_user_decode_tok_s"),
            solo_grounded_speedup=(
                sc["mean_per_user_decode_tok_s"] / base_solo_code
                if base_solo_code and sc.get("mean_per_user_decode_tok_s") else None
            ),
            solo_grounded_accept_len=(sc.get("spec_decode") or {}).get("mean_accepted_tokens_per_step"),
            c4_per_user_decode_tok_s=c4.get("mean_per_user_decode_tok_s"),
            c4_aggregate_tok_s=c4.get("aggregate_output_tokens_per_second"),
            c8_per_user_decode_tok_s=c8.get("mean_per_user_decode_tok_s"),
            c8_aggregate_tok_s=c8.get("aggregate_output_tokens_per_second"),
            lossless_exact_match_rate=loss.get("exact_match_rate"),
            lossless_mean_similarity=loss.get("mean_similarity"),
        ))
    save_json(out / "summary.json", dict(
        model_id=MODEL_ID, revision=MODEL_REVISION, gpu="NVIDIA L4", vllm=VLLM_VERSION,
        eagle3_model_id=EAGLE3_MODEL_ID, eagle3_revision=EAGLE3_REVISION,
        arms=arm_results,
    ))
    if rows:
        with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


PLOT_SPEC = """
import csv, os, sys
from pathlib import Path
os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt

out = Path(sys.argv[1])
with (out / "comparison.csv").open(newline="", encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]
if not rows:
    raise SystemExit(0)

names = [r["arm"] for r in rows]
x = list(range(len(names)))
def vals(k):
    return [float(r[k]) if r.get(k) not in (None, "") else float("nan") for r in rows]

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), layout="constrained")
axes[0].bar([i - 0.18 for i in x], vals("solo_general_decode_tok_s"), width=0.35, label="General math/tech")
axes[0].bar([i + 0.18 for i in x], vals("solo_grounded_decode_tok_s"), width=0.35, label="Grounded code-edit")
axes[0].axhline(200.0, color="grey", linestyle="--", label="200 tok/s target")
axes[0].set(ylabel="Solo per-user decode (tok/s)", title="Concurrency 1 (Per-User Speed)")

axes[1].bar([i - 0.18 for i in x], vals("c4_per_user_decode_tok_s"), width=0.35, label="Concurrency 4")
axes[1].bar([i + 0.18 for i in x], vals("c8_per_user_decode_tok_s"), width=0.35, label="Concurrency 8")
axes[1].set(ylabel="Per-user decode (tok/s)", title="Multi-User Per-User Speed")

axes[2].bar([i - 0.18 for i in x], vals("c4_aggregate_tok_s"), width=0.35, label="Concurrency 4")
axes[2].bar([i + 0.18 for i in x], vals("c8_aggregate_tok_s"), width=0.35, label="Concurrency 8")
axes[2].set(ylabel="Aggregate output (tok/s)", title="Multi-User Aggregate Throughput")

for ax in axes:
    ax.set_xticks(x, names, rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

fig.suptitle("Lossless Speculative Decoding on NVIDIA L4 (vLLM 0.19.1, Qwen3-30B-A3B-AWQ)")
fig.savefig(out / "metrics.png", dpi=160)
"""


def run_speculative_suite(python, model_path, out, *, arms, concurrencies, drive, relative):
    general = [{**p, "workload": "general"} for p in GENERAL_PROMPTS]
    grounded = [{**p, "workload": "grounded"} for p in build_grounded_prompts()]
    mixed_batch = (general[:8] + grounded[:6] + grounded[:2])[:16]
    save_json(out / "benchmark_config.json", dict(
        model_id=MODEL_ID, revision=MODEL_REVISION, vllm=VLLM_VERSION,
        eagle3_model_id=EAGLE3_MODEL_ID, eagle3_revision=EAGLE3_REVISION,
        context_length=CONTEXT_LENGTH, max_num_seqs=MAX_NUM_SEQS,
        gpu_memory_utilization=GPU_MEMORY_UTIL, kv_cache_dtype="fp8",
        enable_prefix_caching=True, concurrencies=concurrencies,
        max_output_tokens=MAX_OUTPUT_TOKENS, arms=arms,
    ))

    baseline_texts = {}
    arm_results = []

    for arm in arms:
        arm_dir = out / arm["name"]
        arm_dir.mkdir()
        save_json(arm_dir / "arm_config.json", arm)
        print(f"\n=== Speculative Arm: {arm['name']} ({arm['label']}) ===", flush=True)
        extra_args = ("--speculative-config", json.dumps(arm["spec_config"])) if arm["spec_config"] else ()
        try:
            with serve_model(
                python, model_path, arm_dir,
                max_num_seqs=MAX_NUM_SEQS, max_model_len=CONTEXT_LENGTH,
                gpu_memory_utilization=GPU_MEMORY_UTIL, kv_cache_dtype="fp8",
                enforce_eager=False, enable_prefix_caching=True, extra_args=extra_args,
            ) as (port, ready_seconds):
                kv_tokens = parse_kv_cache_tokens(arm_dir / "server.log")
                save_json(arm_dir / "server_startup.json", dict(
                    server_ready_seconds=ready_seconds, kv_cache_tokens=kv_tokens,
                ))
                # Warm up both workloads (2 reqs) so prefix/graph caches settle before timing.
                warm_recs, _ = run_prompt_batch(port, [general[0], grounded[0]], concurrency=1, phase="warmup")
                if any(r["status"] != "ok" for r in warm_recs):
                    raise RuntimeError(f"Warmup failed: {[r.get('error') for r in warm_recs if r['status'] != 'ok']}")

                # Solo general workload
                m0 = read_spec_metrics(port)
                gen_recs, gen_wall = run_prompt_batch(port, general, concurrency=1)
                m1 = read_spec_metrics(port)
                solo_gen = summarize_slice(gen_recs, gen_wall, spec_stats_delta(m0, m1))

                # Solo grounded code-edit workload
                m2 = read_spec_metrics(port)
                code_recs, code_wall = run_prompt_batch(port, grounded, concurrency=1)
                m3 = read_spec_metrics(port)
                solo_code = summarize_slice(code_recs, code_wall, spec_stats_delta(m2, m3))

                solo_texts = {}
                for row in (*gen_recs, *code_recs):
                    if row["status"] == "ok":
                        txt, _ = extract_stream_text(row["events"])
                        solo_texts[row["prompt_id"]] = txt
                save_json(arm_dir / "solo_answers.json", solo_texts)
                if arm["name"] == "baseline":
                    baseline_texts = solo_texts
                lossless = compare_lossless_texts(baseline_texts, solo_texts) if baseline_texts else None

                save_request_records(arm_dir, [*gen_recs, *code_recs], extra_fields=("prompt_id", "workload"))

                conc_summaries = {}
                for conc in concurrencies:
                    if conc == 1:
                        continue
                    c_dir = arm_dir / f"concurrency_{conc}"
                    c_dir.mkdir()
                    mc0 = read_spec_metrics(port)
                    c_recs, c_wall = run_prompt_batch(port, mixed_batch, concurrency=conc)
                    mc1 = read_spec_metrics(port)
                    c_sum = summarize_slice(c_recs, c_wall, spec_stats_delta(mc0, mc1))
                    save_request_records(c_dir, c_recs, extra_fields=("prompt_id", "workload"))
                    save_json(c_dir / "summary.json", c_sum)
                    conc_summaries[str(conc)] = c_sum

                result = dict(
                    arm=arm["name"], label=arm["label"], status="ok",
                    spec_config=arm["spec_config"],
                    server_ready_seconds=ready_seconds, kv_cache_tokens=kv_tokens,
                    solo_general=solo_gen, solo_grounded=solo_code,
                    concurrencies=conc_summaries, lossless_vs_baseline=lossless,
                )
                if solo_gen["succeeded"] == 0 or solo_code["succeeded"] == 0:
                    raise RuntimeError(
                        f"All requests failed in solo workload (general={solo_gen['succeeded']}, grounded={solo_code['succeeded']})."
                    )
                save_json(arm_dir / "summary.json", result)
                arm_results.append(result)
                print(
                    f"  {arm['name']}: solo_general={(solo_gen['mean_per_user_decode_tok_s'] or 0.0):.1f} tok/s "
                    f"(accept={solo_gen['spec_decode']['mean_accepted_tokens_per_step']}), "
                    f"solo_grounded={(solo_code['mean_per_user_decode_tok_s'] or 0.0):.1f} tok/s "
                    f"(accept={solo_code['spec_decode']['mean_accepted_tokens_per_step']})",
                    flush=True,
                )
        except Exception as error:
            print(f"Arm {arm['name']} failed: {error}", file=sys.stderr, flush=True)
            save_json(arm_dir / "error.json", {"error": str(error), "traceback": traceback.format_exc()})
            arm_results.append(dict(arm=arm["name"], label=arm["label"], status="failed", error=str(error)))
        finally:
            save_comparison_outputs(out, arm_results)
            sync_to_drive(out, drive, relative)

    run_logged([str(python), "-c", PLOT_SPEC, str(out)], out / "plot.log")
    sync_to_drive(out, drive, relative)
    if not any(a["status"] == "ok" for a in arm_results):
        raise RuntimeError("No speculative decoding arm succeeded. See arm logs.")


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--arms", help="Optional comma-separated arm names.")
    parser.add_argument("--concurrencies", default="1,2,4,8")
    parser.add_argument("--skip-eagle3", action="store_true")
    args = parse_experiment_args(parser)
    concurrencies = tuple(int(x.strip()) for x in args.concurrencies.split(",") if x.strip())
    selected = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else None

    def workload(python, model_path, out):
        relative = out.relative_to(ROOT)
        eagle3_path = None
        if not args.skip_eagle3:
            try:
                eagle3_path = prepare_eagle3_checkpoint(python, args.drive, out)
            except Exception as error:
                print(f"EAGLE-3 checkpoint prep failed ({error}); running draft-free arms only.", file=sys.stderr, flush=True)
                save_json(out / "eagle3_prep_error.json", {"error": str(error)})
        arms = build_arms(eagle3_local_path=eagle3_path, selected_names=selected)
        run_speculative_suite(
            python, model_path, out, arms=arms, concurrencies=concurrencies,
            drive=args.drive, relative=relative,
        )

    run_experiment(
        args, "speculative_decoding_l4", "L4 lossless speculative decoding benchmark",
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
