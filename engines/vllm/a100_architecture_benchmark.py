"""Phase 6 Colab A100 benchmark: Qwen3-30B-A3B-AWQ (MoE + EAGLE-3) vs Dense Qwen3-32B-AWQ."""

from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil
from statistics import mean, median
import sys
import time
import traceback

from long_context_quality_benchmark import (
    CODE_TASKS, JSON_TASKS, MATH_TASKS,
    grade_code_task, grade_json_task, grade_math_task,
)
from optimization_benchmark import extract_stream_text, parse_kv_cache_tokens, sync_to_drive
from smoke_test import (
    MODEL_ID, MODEL_REVISION, ROOT, SERVED_MODEL, VLLM_VERSION,
    check_storage, experiment_parser, fetch_json, parse_experiment_args,
    read_json, request, run_experiment, run_logged, save_json, serve_model,
)
from speculative_benchmark import (
    EAGLE3_MODEL_ID, EAGLE3_REVISION, GENERAL_PROMPTS,
    build_grounded_prompts, compare_lossless_texts, prepare_eagle3_checkpoint,
    read_spec_metrics, spec_stats_delta,
)
from stream_benchmark import (
    measure_request, save_request_records, stream_request, summarize_itl, summarize_latency,
)


# Verified Hugging Face metadata for official Apache-2.0 Dense Qwen3-32B-AWQ.
DENSE_MODEL_ID = "Qwen/Qwen3-32B-AWQ"
DENSE_MODEL_REVISION = "0499c3ac83fdef8810b907a23894ba91e95eddd8"
DENSE_SERVED_MODEL = "qwen3-32b-awq"
DENSE_EXPECTED_SHARDS = 4

# A100 (SM 8.0 Ampere) has NO native FP8 Tensor Cores; use FP16 KV cache (--kv-cache-dtype auto).
A100_KV_CACHE_DTYPE = "auto"
CONTEXT_LENGTH = 4352
MAX_NUM_SEQS = 64
GPU_MEMORY_UTIL = 0.90
MAX_OUTPUT_TOKENS = 256
CONCURRENCIES_DEFAULT = (1, 2, 4, 8, 16)

# Archived measured L4 reference points (Notebook 08 & 11) for L4 vs A100 unit-cost comparison.
L4_MEASURED_REFERENCE = dict(
    gpu="NVIDIA L4 (24 GB)",
    hourly_usd_default=0.75,
    solo_general_tok_s=93.2,
    c8_baseline_agg_tok_s=274.3,
    c8_eagle3_agg_tok_s=323.9,
    apc_240rpm_agg_tok_s=495.1,
)
A100_HOURLY_USD_RATES = (1.80, 2.20, 2.50)


def verify_dense_checkpoint_metadata(out: Path) -> tuple[dict, list[str]]:
    """Verify Qwen/Qwen3-32B-AWQ revision, license, architecture, AWQ config, and published shard SHA-256s."""
    hub = "https://huggingface.co"
    info = fetch_json(f"{hub}/api/models/{DENSE_MODEL_ID}/revision/{DENSE_MODEL_REVISION}?blobs=true")
    config = fetch_json(f"{hub}/{DENSE_MODEL_ID}/resolve/{DENSE_MODEL_REVISION}/config.json")
    save_json(out / "dense_checkpoint_metadata.json", info)
    save_json(out / "dense_checkpoint_config.json", config)
    if (
        info.get("sha") != DENSE_MODEL_REVISION
        or info.get("cardData", {}).get("license") != "apache-2.0"
        or config.get("model_type") != "qwen3"
        or "Qwen3ForCausalLM" not in config.get("architectures", [])
    ):
        raise RuntimeError("Qwen3-32B-AWQ revision, license, or architecture differs from verified metadata.")
    quant = config.get("quantization_config", {})
    expected_q = dict(quant_method="awq", bits=4, group_size=128, version="gemm", zero_point=True)
    if any(quant.get(k) != v for k, v in expected_q.items()):
        raise RuntimeError(f"Qwen3-32B-AWQ quantization_config differs from verified metadata: {quant}")
    files = {entry["rfilename"]: entry for entry in info["siblings"]}
    shards = sorted(name for name in files if name.endswith(".safetensors"))
    if len(shards) != DENSE_EXPECTED_SHARDS or "model.safetensors.index.json" not in files:
        raise RuntimeError(f"Expected {DENSE_EXPECTED_SHARDS} SafeTensors shards and index for Qwen3-32B-AWQ.")
    if any(not files[name].get("lfs", {}).get("sha256") for name in shards):
        raise RuntimeError("Missing published LFS SHA-256 checksums for Qwen3-32B-AWQ.")
    return files, shards


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_dense_checkpoint(python: Path, drive: Path, out: Path) -> Path:
    """Download/restore Qwen/Qwen3-32B-AWQ@0499c3a with SHA-256 verification (caches to Drive only if space allows)."""
    files, shards = verify_dense_checkpoint_metadata(out)
    total_bytes = sum(files[name]["size"] for name in shards)
    model_dir_name = DENSE_MODEL_ID.replace("/", "--")
    local_dir = ROOT / "models" / model_dir_name / DENSE_MODEL_REVISION
    drive_dir = drive / "checkpoints" / model_dir_name / DENSE_MODEL_REVISION
    local_dir.parent.mkdir(parents=True, exist_ok=True)
    check_storage(local_dir, files)

    # Check if already cached on Drive or local; download via huggingface_hub if missing.
    def _valid_dir(d: Path) -> bool:
        if not (d / "config.json").is_file():
            return False
        return all((d / s).is_file() and (d / s).stat().st_size == files[s]["size"] for s in shards)

    if not _valid_dir(local_dir):
        if _valid_dir(drive_dir):
            print(f"Restoring {DENSE_MODEL_ID} from Drive cache...", flush=True)
            shutil.copytree(drive_dir, local_dir, dirs_exist_ok=True)
        else:
            print(f"Downloading {DENSE_MODEL_ID}@{DENSE_MODEL_REVISION[:7]} ({total_bytes/1e9:.2f} GB)...", flush=True)
            dl_code = (
                "from huggingface_hub import snapshot_download; import sys; "
                "snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])"
            )
            run_logged([str(python), "-c", dl_code, DENSE_MODEL_ID, DENSE_MODEL_REVISION, str(local_dir)], out / "download_dense.log")
            # Backup to Drive only if Drive has >= total_bytes + 4 GB headroom.
            if shutil.disk_usage(drive).free >= total_bytes + 4 * 1024**3:
                print("Backing up Qwen3-32B-AWQ to Drive cache...", flush=True)
                shutil.copytree(local_dir, drive_dir, dirs_exist_ok=True)
            else:
                print("Drive free space is tight; keeping Qwen3-32B-AWQ on local Colab SSD only.", flush=True)

    # Verify shard sizes & SHA-256 checksums.
    manifest = {}
    for shard in shards:
        p = local_dir / shard
        actual_size = p.stat().st_size
        actual_sha = _sha256_file(p)
        expected_size = files[shard]["size"]
        expected_sha = files[shard]["lfs"]["sha256"]
        if actual_size != expected_size or actual_sha != expected_sha:
            raise RuntimeError(f"Checksum mismatch for {shard}: got {actual_sha}, expected {expected_sha}")
        manifest[shard] = dict(size=actual_size, sha256=actual_sha)
    save_json(out / "dense_checkpoint_manifest.json", manifest)
    return local_dir


def build_a100_arms(*, moe_path: Path, eagle3_path: Path | None = None, dense_path: Path | None = None, selected_names=None) -> list[dict]:
    arms = [
        dict(
            name="moe_baseline",
            label="MoE Qwen3-30B-A3B-AWQ (FP16 KV)",
            architecture="MoE (30.5B / 3.3B active)",
            model_path=str(moe_path),
            served_model=SERVED_MODEL,
            spec_config=None,
            run_quality=True,
        )
    ]
    if eagle3_path is not None:
        for k in (2, 3, 4):
            arms.append(dict(
                name=f"moe_eagle3_k{k}",
                label=f"MoE + EAGLE-3 (k={k}, FP16 KV)",
                architecture="MoE + EAGLE-3",
                model_path=str(moe_path),
                served_model=SERVED_MODEL,
                spec_config={
                    "method": "eagle3",
                    "model": str(eagle3_path),
                    "num_speculative_tokens": k,
                    "draft_tensor_parallel_size": 1,
                },
                run_quality=False,
            ))
    if dense_path is not None:
        arms.append(dict(
            name="dense_qwen3_32b_awq",
            label="Dense Qwen3-32B-AWQ (FP16 KV)",
            architecture="Dense (32.8B active)",
            model_path=str(dense_path),
            served_model=DENSE_SERVED_MODEL,
            spec_config=None,
            run_quality=True,
        ))
    if selected_names:
        wanted = set(selected_names)
        arms = [a for a in arms if a["name"] in wanted]
    return arms


def make_payload(served_model: str, prompt: str, *, max_tokens: int = MAX_OUTPUT_TOKENS, ignore_eos: bool = False) -> dict:
    return dict(
        model=served_model,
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


def run_prompt_batch(port: int, served_model: str, items: list[dict], *, concurrency: int, phase: str = "measured", timeout: int = 300):
    started_wall = time.perf_counter()

    def _one(idx: int, item: dict):
        payload = make_payload(served_model, item["prompt"], max_tokens=MAX_OUTPUT_TOKENS, ignore_eos=False)
        body = json.dumps(payload).encode("utf-8")
        rec = measure_request(
            idx + 1, phase, port, body, started_wall,
            send_stream=partial(stream_request, endpoint="/v1/chat/completions", expected_output_tokens=None),
        )
        rec["prompt_id"] = item["id"]
        rec["workload"] = item.get("workload", "general")
        return rec

    if concurrency <= 1:
        records = [_one(i, it) for i, it in enumerate(items)]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_one, i, it) for i, it in enumerate(items)]
            records = [f.result() for f in futs]
    return records, time.perf_counter() - started_wall


def summarize_slice(records: list[dict], wall_s: float, spec_delta: dict | None = None) -> dict:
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
        spec_decode=spec_delta,
    )


def evaluate_core_quality(port: int, served_model: str, *, python_exe: str | None = None) -> dict:
    """Run the 20-task deterministic coding (8) + math (8) + JSON (4) quality comparison (MoE vs Dense)."""
    rows = []
    by_cat = {}
    for cat, tasks in (("code", CODE_TASKS), ("math", MATH_TASKS), ("json", JSON_TASKS)):
        passed = 0
        for idx, task in enumerate(tasks, 1):
            max_toks = 384 if cat in ("code", "math") else 128
            payload = make_payload(served_model, task["prompt"], max_tokens=max_toks, ignore_eos=False)
            body = json.dumps(payload).encode("utf-8")
            rec = measure_request(
                idx, f"quality_{cat}", port, body, time.perf_counter(),
                send_stream=partial(stream_request, endpoint="/v1/chat/completions", expected_output_tokens=None),
            )
            if rec["status"] != "ok":
                ok_flag, detail, txt = False, f"error: {rec.get('error')}", ""
            else:
                txt, _ = extract_stream_text(rec["events"])
                if cat == "code":
                    ok_flag, detail = grade_code_task(txt, task["tests"], python_exe=python_exe)
                elif cat == "math":
                    ok_flag, detail = grade_math_task(txt, task["expected"])
                else:
                    ok_flag, detail = grade_json_task(txt, task["expected"])
            if ok_flag:
                passed += 1
            rows.append(dict(id=task["id"], category=cat, passed=ok_flag, detail=detail, preview=txt[:200]))
        by_cat[cat] = dict(passed=passed, total=len(tasks), pass_rate=round(passed / len(tasks), 4))
    total_ok = sum(1 for r in rows if r["passed"])
    return dict(
        passed=total_ok, total=len(rows),
        pass_rate=round(total_ok / len(rows), 4) if rows else 0.0,
        by_category=by_cat, tasks=rows,
    )


def compute_unit_cost_comparison(arm_results: list[dict]) -> list[dict]:
    """Compute $/1M output tokens at c=1, c=8, c=16 across A100 hourly rates vs archived L4 baseline."""
    rows = []
    # L4 archived reference rows
    for point_label, tok_s in (
        ("L4_solo_general", L4_MEASURED_REFERENCE["solo_general_tok_s"]),
        ("L4_c8_baseline", L4_MEASURED_REFERENCE["c8_baseline_agg_tok_s"]),
        ("L4_c8_eagle3", L4_MEASURED_REFERENCE["c8_eagle3_agg_tok_s"]),
        ("L4_apc_240rpm", L4_MEASURED_REFERENCE["apc_240rpm_agg_tok_s"]),
    ):
        rate = L4_MEASURED_REFERENCE["hourly_usd_default"]
        usd_per_1m = (rate / (tok_s * 3600.0)) * 1_000_000.0
        rows.append(dict(
            hardware="NVIDIA L4 (archived)",
            arm=point_label,
            hourly_usd=rate,
            agg_output_tok_s=tok_s,
            usd_per_1m_output_tokens_at_100pct_util=round(usd_per_1m, 4),
            usd_per_1m_output_tokens_at_25pct_util=round(usd_per_1m * 4.0, 4),
        ))

    for arm in arm_results:
        if arm.get("status") != "ok":
            continue
        slices = [("solo_general", arm["solo_general"]["mean_per_user_decode_tok_s"])]
        for c_key in ("8", "16"):
            if c_key in arm.get("concurrencies", {}):
                slices.append((f"c{c_key}_agg", arm["concurrencies"][c_key]["aggregate_output_tok_s"]))
        for slice_name, tok_s in slices:
            if not tok_s or tok_s <= 0:
                continue
            for rate in A100_HOURLY_USD_RATES:
                usd_per_1m = (rate / (tok_s * 3600.0)) * 1_000_000.0
                rows.append(dict(
                    hardware="NVIDIA A100 40GB (measured)",
                    arm=f"{arm['arm']}_{slice_name}",
                    hourly_usd=rate,
                    agg_output_tok_s=tok_s,
                    usd_per_1m_output_tokens_at_100pct_util=round(usd_per_1m, 4),
                    usd_per_1m_output_tokens_at_25pct_util=round(usd_per_1m * 4.0, 4),
                ))
    return rows


def save_comparison_outputs(out: Path, arm_results: list[dict]):
    cost_rows = compute_unit_cost_comparison(arm_results)
    save_json(out / "summary.json", dict(arms=arm_results, unit_cost_comparison=cost_rows))
    save_json(out / "unit_cost_comparison.json", cost_rows)

    fields = [
        "arm", "label", "architecture", "status", "kv_cache_tokens", "server_ready_seconds",
        "solo_gen_tok_s", "solo_gen_tpot_p50_ms", "solo_gen_accept_len",
        "solo_grounded_tok_s", "c4_user_tok_s", "c4_agg_tok_s",
        "c8_user_tok_s", "c8_agg_tok_s", "c16_user_tok_s", "c16_agg_tok_s",
        "quality_passed", "quality_total", "lossless_exact_match_rate", "error",
    ]
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for a in arm_results:
            if a["status"] != "ok":
                w.writerow(dict(arm=a["arm"], label=a["label"], architecture=a.get("architecture", ""), status="failed", error=a.get("error", "")))
                continue
            c4 = a["concurrencies"].get("4", {})
            c8 = a["concurrencies"].get("8", {})
            c16 = a["concurrencies"].get("16", {})
            q = a.get("quality") or {}
            lossless = a.get("lossless_vs_moe_baseline") or {}
            w.writerow(dict(
                arm=a["arm"], label=a["label"], architecture=a["architecture"], status="ok",
                kv_cache_tokens=a["kv_cache_tokens"], server_ready_seconds=round(a["server_ready_seconds"], 2),
                solo_gen_tok_s=a["solo_general"]["mean_per_user_decode_tok_s"],
                solo_gen_tpot_p50_ms=a["solo_general"]["tpot_ms"].get("p50"),
                solo_gen_accept_len=(a["solo_general"].get("spec_decode") or {}).get("mean_accepted_tokens_per_step"),
                solo_grounded_tok_s=a["solo_grounded"]["mean_per_user_decode_tok_s"],
                c4_user_tok_s=c4.get("mean_per_user_decode_tok_s"),
                c4_agg_tok_s=c4.get("aggregate_output_tok_s"),
                c8_user_tok_s=c8.get("mean_per_user_decode_tok_s"),
                c8_agg_tok_s=c8.get("aggregate_output_tok_s"),
                c16_user_tok_s=c16.get("mean_per_user_decode_tok_s"),
                c16_agg_tok_s=c16.get("aggregate_output_tok_s"),
                quality_passed=q.get("passed"),
                quality_total=q.get("total"),
                lossless_exact_match_rate=lossless.get("exact_match_rate"),
                error="",
            ))


PLOT_SCRIPT = """
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(sys.argv[1])
data = json.loads((out / "summary.json").read_text(encoding="utf-8"))
arms = [a for a in data.get("arms", []) if a.get("status") == "ok"]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# 1. Solo General vs Grounded tok/s (with 200 tok/s target line & L4 93.2 baseline line)
ax0 = axes[0]
if arms:
    x = list(range(len(arms)))
    gen = [a["solo_general"]["mean_per_user_decode_tok_s"] or 0 for a in arms]
    grd = [a["solo_grounded"]["mean_per_user_decode_tok_s"] or 0 for a in arms]
    ax0.bar([i - 0.18 for i in x], gen, width=0.35, label="Solo General (tok/s)")
    ax0.bar([i + 0.18 for i in x], grd, width=0.35, label="Solo Grounded (tok/s)")
    ax0.axhline(200.0, linestyle="--", color="green", linewidth=1.2, label="200 tok/s target")
    ax0.axhline(93.2, linestyle=":", color="gray", linewidth=1.2, label="L4 MoE baseline (93.2)")
    ax0.set_xticks(x)
    ax0.set_xticklabels([a["arm"] for a in arms], rotation=20, ha="right", fontsize=8.5)
    ax0.set_ylabel("Per-User Output tok/s")
    ax0.set_title("A100 Solo Decode Speed")
    ax0.legend(fontsize=7.5)

# 2. Aggregate tok/s scaling across concurrency (1, 2, 4, 8, 16)
ax1 = axes[1]
for a in arms:
    cs = [1]
    vals = [a["solo_general"]["aggregate_output_tok_s"] or 0]
    for ck in ("2", "4", "8", "16"):
        if ck in a.get("concurrencies", {}):
            cs.append(int(ck))
            vals.append(a["concurrencies"][ck]["aggregate_output_tok_s"] or 0)
    ax1.plot(cs, vals, marker="o", label=a["arm"])
ax1.set_xlabel("Concurrency")
ax1.set_ylabel("Aggregate Output tok/s")
ax1.set_title("A100 Aggregate Throughput Scaling")
ax1.grid(alpha=0.3)
ax1.legend(fontsize=8)

# 3. MoE vs Dense Quality Pass Rate (%)
ax2 = axes[2]
q_arms = [a for a in arms if a.get("quality")]
if q_arms:
    cats = ["code", "math", "json"]
    x = list(range(len(cats)))
    width = 0.35
    for idx, a in enumerate(q_arms):
        offset = (idx - (len(q_arms) - 1) / 2) * width
        rates = [100.0 * a["quality"]["by_category"][c]["pass_rate"] for c in cats]
        ax2.bar([i + offset for i in x], rates, width=width, label=f"{a['arm']} ({a['quality']['passed']}/{a['quality']['total']})")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("Pass Rate (%)")
    ax2.set_title("20-Task Deterministic Quality (MoE vs Dense)")
    ax2.legend(fontsize=8)
else:
    ax2.text(0.5, 0.5, "Quality suite skipped", ha="center", va="center")

fig.tight_layout()
fig.savefig(out / "metrics.png", dpi=150)
"""


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--arms", help="Optional comma-separated arm names.")
    parser.add_argument("--concurrencies", default="1,2,4,8,16")
    parser.add_argument("--skip-eagle3", action="store_true")
    parser.add_argument("--skip-dense", action="store_true")
    parser.add_argument("--allow-non-a100", action="store_true", help="Allow running on another >=40GB GPU if needed.")
    args = parse_experiment_args(parser)
    concurrencies = tuple(int(x.strip()) for x in args.concurrencies.split(",") if x.strip())
    selected = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else None

    def workload(python, moe_path, out):
        relative = out.relative_to(ROOT)
        runtime = read_json(out / "runtime.json")
        gpu_name = runtime.get("gpu", "")
        if not args.allow_non_a100 and "A100" not in gpu_name.upper():
            raise RuntimeError(f"Notebook 14 requires an NVIDIA A100 runtime (40GB/80GB). Colab assigned: {gpu_name}")

        eagle3_path = None
        if not args.skip_eagle3:
            try:
                eagle3_path = prepare_eagle3_checkpoint(python, args.drive, out)
            except Exception as error:
                print(f"EAGLE-3 prep failed ({error}); continuing without EAGLE-3 arms.", file=sys.stderr, flush=True)
                save_json(out / "eagle3_prep_error.json", {"error": str(error)})

        dense_path = None
        if not args.skip_dense:
            try:
                dense_path = prepare_dense_checkpoint(python, args.drive, out)
            except Exception as error:
                print(f"Dense Qwen3-32B-AWQ prep failed ({error}); continuing with MoE arms only.", file=sys.stderr, flush=True)
                save_json(out / "dense_prep_error.json", {"error": str(error)})

        arms = build_a100_arms(
            moe_path=moe_path, eagle3_path=eagle3_path, dense_path=dense_path, selected_names=selected,
        )
        general = [{**p, "workload": "general"} for p in GENERAL_PROMPTS]
        grounded = [{**p, "workload": "grounded"} for p in build_grounded_prompts()]
        mixed_16 = (general[:8] + grounded[:6] + general[:2])[:16]

        save_json(out / "benchmark_config.json", dict(
            gpu=gpu_name, moe_model_id=MODEL_ID, moe_revision=MODEL_REVISION,
            eagle3_model_id=EAGLE3_MODEL_ID, eagle3_revision=EAGLE3_REVISION,
            dense_model_id=DENSE_MODEL_ID, dense_revision=DENSE_MODEL_REVISION,
            vllm=VLLM_VERSION, kv_cache_dtype=A100_KV_CACHE_DTYPE,
            context_length=CONTEXT_LENGTH, max_num_seqs=MAX_NUM_SEQS,
            gpu_memory_utilization=GPU_MEMORY_UTIL, concurrencies=concurrencies,
            max_output_tokens=MAX_OUTPUT_TOKENS, arms=arms,
        ))

        moe_baseline_texts = {}
        arm_results = []

        for arm in arms:
            arm_dir = out / arm["name"]
            arm_dir.mkdir()
            save_json(arm_dir / "arm_config.json", arm)
            print(f"\n=== A100 Arm: {arm['name']} ({arm['label']}) ===", flush=True)
            extra_args = []
            # smoke_test.serve_model() exposes every checkpoint under SERVED_MODEL; arm_config.json records exact model_path/architecture.
            served_name = SERVED_MODEL
            if arm["spec_config"]:
                extra_args.extend(["--speculative-config", json.dumps(arm["spec_config"])])

            try:
                with serve_model(
                    python, Path(arm["model_path"]), arm_dir,
                    max_num_seqs=MAX_NUM_SEQS, max_model_len=CONTEXT_LENGTH,
                    gpu_memory_utilization=GPU_MEMORY_UTIL, kv_cache_dtype=A100_KV_CACHE_DTYPE,
                    enforce_eager=False, enable_prefix_caching=True, extra_args=tuple(extra_args),
                ) as (port, ready_seconds):
                    kv_tokens = parse_kv_cache_tokens(arm_dir / "server.log")
                    save_json(arm_dir / "server_startup.json", dict(
                        server_ready_seconds=ready_seconds, kv_cache_tokens=kv_tokens,
                    ))
                    warm_recs, _ = run_prompt_batch(port, served_name, [general[0], grounded[0]], concurrency=1, phase="warmup")
                    if any(r["status"] != "ok" for r in warm_recs):
                        raise RuntimeError(f"Warmup failed: {[r.get('error') for r in warm_recs if r['status'] != 'ok']}")

                    m0 = read_spec_metrics(port)
                    gen_recs, gen_wall = run_prompt_batch(port, served_name, general, concurrency=1)
                    m1 = read_spec_metrics(port)
                    solo_gen = summarize_slice(gen_recs, gen_wall, spec_stats_delta(m0, m1))

                    m2 = read_spec_metrics(port)
                    grd_recs, grd_wall = run_prompt_batch(port, served_name, grounded, concurrency=1)
                    m3 = read_spec_metrics(port)
                    solo_grd = summarize_slice(grd_recs, grd_wall, spec_stats_delta(m2, m3))

                    solo_texts = {}
                    for r in (*gen_recs, *grd_recs):
                        if r["status"] == "ok":
                            txt, _ = extract_stream_text(r["events"])
                            solo_texts[r["prompt_id"]] = txt
                    save_json(arm_dir / "solo_answers.json", solo_texts)
                    if arm["name"] == "moe_baseline":
                        moe_baseline_texts = solo_texts
                    lossless = (
                        compare_lossless_texts(moe_baseline_texts, solo_texts)
                        if (moe_baseline_texts and arm["name"].startswith("moe_"))
                        else None
                    )
                    save_request_records(arm_dir, [*gen_recs, *grd_recs], extra_fields=("prompt_id", "workload"))

                    conc_summaries = {}
                    for conc in concurrencies:
                        if conc == 1:
                            continue
                        c_dir = arm_dir / f"concurrency_{conc}"
                        c_dir.mkdir()
                        batch = mixed_16 if conc <= 16 else (mixed_16 * 2)[:conc]
                        mc0 = read_spec_metrics(port)
                        c_recs, c_wall = run_prompt_batch(port, served_name, batch, concurrency=conc)
                        mc1 = read_spec_metrics(port)
                        c_sum = summarize_slice(c_recs, c_wall, spec_stats_delta(mc0, mc1))
                        save_request_records(c_dir, c_recs, extra_fields=("prompt_id", "workload"))
                        save_json(c_dir / "summary.json", c_sum)
                        conc_summaries[str(conc)] = c_sum

                    quality = None
                    if arm.get("run_quality"):
                        quality = evaluate_core_quality(port, served_name, python_exe=str(python))
                        save_json(arm_dir / "quality_20tasks.json", quality)

                    result = dict(
                        arm=arm["name"], label=arm["label"], architecture=arm["architecture"],
                        status="ok", spec_config=arm["spec_config"],
                        server_ready_seconds=ready_seconds, kv_cache_tokens=kv_tokens,
                        solo_general=solo_gen, solo_grounded=solo_grd,
                        concurrencies=conc_summaries, quality=quality,
                        lossless_vs_moe_baseline=lossless,
                    )
                    save_json(arm_dir / "summary.json", result)
                    arm_results.append(result)
                    print(
                        f"  {arm['name']}: solo_gen={solo_gen['mean_per_user_decode_tok_s']} tok/s | "
                        f"solo_grd={solo_grd['mean_per_user_decode_tok_s']} tok/s | "
                        f"c8_agg={conc_summaries.get('8', {}).get('aggregate_output_tok_s')} tok/s | "
                        f"c16_agg={conc_summaries.get('16', {}).get('aggregate_output_tok_s')} tok/s"
                        + (f" | quality={quality['passed']}/{quality['total']}" if quality else ""),
                        flush=True,
                    )
            except Exception as error:
                print(f"A100 arm {arm['name']} failed: {error}", file=sys.stderr, flush=True)
                save_json(arm_dir / "error.json", {"error": str(error), "traceback": traceback.format_exc()})
                arm_results.append(dict(
                    arm=arm["name"], label=arm["label"], architecture=arm["architecture"],
                    status="failed", error=str(error),
                ))
            finally:
                save_comparison_outputs(out, arm_results)
                sync_to_drive(out, args.drive, relative)

        run_logged(
            [str(python), "-c", PLOT_SCRIPT, str(out)],
            out / "plot.log",
            env_overrides={"MPLBACKEND": "Agg"},
        )
        sync_to_drive(out, args.drive, relative)
        if not any(a["status"] == "ok" for a in arm_results):
            raise RuntimeError("No A100 benchmark arm succeeded.")

    run_experiment(
        args, "a100_architecture_benchmark", "A100 MoE vs EAGLE-3 vs Dense benchmark",
        workload,
        extra_sources=(
            Path(__file__),
            Path(__file__).with_name("stream_benchmark.py"),
            Path(__file__).with_name("arrival_benchmark.py"),
            Path(__file__).with_name("mixed_benchmark.py"),
            Path(__file__).with_name("output_length_benchmark.py"),
            Path(__file__).with_name("optimization_benchmark.py"),
            Path(__file__).with_name("speculative_benchmark.py"),
            Path(__file__).with_name("long_context_quality_benchmark.py"),
        ),
        expected_gpu=None,
    )


if __name__ == "__main__":
    main()
