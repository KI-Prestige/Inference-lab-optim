"""Head-to-head L4 benchmark: Qwen4-35B-A3B (GGUF + PLE CPU offload + MTP) vs archived Qwen3-30B-A3B-AWQ."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import shutil
import signal
import socket
from statistics import mean, median, quantiles
import subprocess
import sys
import tarfile
import time
import traceback
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[2]
VLLM_DIR = ROOT / "engines" / "vllm"
if str(VLLM_DIR) not in sys.path:
    sys.path.insert(0, str(VLLM_DIR))

from long_context_quality_benchmark import (  # noqa: E402
    CODE_TASKS, JSON_TASKS, MATH_TASKS,
    build_haystack_document, build_niah_quality_tasks,
    grade_code_task, grade_json_task, grade_math_task, grade_niah_task,
)
from optimization_benchmark import sync_to_drive  # noqa: E402
from smoke_test import (  # noqa: E402
    fetch_json, log_tail, request, run_logged, save_json,
)
from speculative_benchmark import GENERAL_PROMPTS, build_grounded_prompts  # noqa: E402


# Verified Hugging Face checkpoint & llama.cpp release (Dec 4, 2026)
QWEN4_REPO_ID = "unsloth/Qwen4-35B-A3B-GGUF"
QWEN4_REVISION = "85a51187d937d87d799be9a10fa30732ee31432c"
QWEN4_LICENSE = "apache-2.0"

QUANT_SHARDS = {
    "UD-IQ4_XS": (
        "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
    ),
    "UD-Q3_K_XL": (
        "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf",
        "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf",
    ),
}

# Prebuilt ggml-org/llama.cpp v1.1.1 (b12977) Ubuntu x64 CUDA 12.8 binaries (includes PR #33626 Qwen4 + PLE + MTP).
LLAMA_CPP_TAG = "b12977"
LLAMA_CPP_BASE_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}"
LLAMA_CPP_ASSETS = (
    f"llama-{LLAMA_CPP_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz",
    f"cudart-llama-{LLAMA_CPP_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz",
)

SERVED_ALIAS = "qwen4-35b-a3b"
CTX_SIZE_TOTAL = 32768  # Shared across --parallel slots (8 slots -> 4,096 tok/slot; 1 slot -> 32,768 tok)
MAX_OUTPUT_TOKENS = 256
CONCURRENCIES_DEFAULT = (1, 2, 4, 8)
REQUEST_TIMEOUT_SECONDS = 300

# Archived measured NVIDIA L4 reference points for Qwen3-30B-A3B-AWQ (Notebooks 07, 08, 11).
QWEN3_L4_BASELINE = dict(
    model="ELVISIO/Qwen3-30B-A3B-AWQ (vLLM 0.19.1, FP8 KV, APC)",
    solo_general_tok_s=93.2,
    solo_grounded_tok_s=91.3,
    solo_grounded_ngram_tok_s=130.3,
    c2_agg_tok_s=163.9,
    c4_agg_tok_s=219.2,
    c8_baseline_agg_tok_s=274.2,
    c8_eagle3_agg_tok_s=323.9,
    apc_240rpm_agg_tok_s=498.8,
)


def available_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_qwen4_metadata(out: Path, quants: tuple[str, ...]) -> dict[str, dict]:
    """Fetch and verify Hugging Face metadata, license, and LFS SHA-256s for selected Qwen4 GGUF quants."""
    hub = "https://huggingface.co"
    info = fetch_json(f"{hub}/api/models/{QWEN4_REPO_ID}/revision/{QWEN4_REVISION}?blobs=true")
    save_json(out / "qwen4_hf_metadata.json", info)
    if info.get("sha") != QWEN4_REVISION:
        raise RuntimeError(f"Expected {QWEN4_REPO_ID} revision {QWEN4_REVISION}, got {info.get('sha')}.")
    if info.get("cardData", {}).get("license") != QWEN4_LICENSE:
        raise RuntimeError(f"Unexpected license for {QWEN4_REPO_ID}: {info.get('cardData', {}).get('license')}")
    siblings = {entry["rfilename"]: entry for entry in info.get("siblings", [])}
    selected: dict[str, dict] = {}
    for q in quants:
        if q not in QUANT_SHARDS:
            raise ValueError(f"Unsupported quant '{q}'. Choose from: {sorted(QUANT_SHARDS)}")
        for rel in QUANT_SHARDS[q]:
            if rel not in siblings:
                raise RuntimeError(f"Missing expected shard in HF metadata: {rel}")
            entry = siblings[rel]
            if not entry.get("lfs", {}).get("sha256") or not entry.get("size"):
                raise RuntimeError(f"Missing published LFS SHA-256 or size for {rel}")
            selected[rel] = entry
    return selected


def install_llama_cpp(out: Path) -> tuple[Path, Path]:
    """Download and extract prebuilt llama.cpp b12977 CUDA 12.8 binaries into an isolated local directory."""
    install_dir = ROOT / f".llama-cpp-{LLAMA_CPP_TAG}"
    install_dir.mkdir(parents=True, exist_ok=True)

    def _find_server() -> Path | None:
        for cand in install_dir.rglob("llama-server"):
            if cand.is_file():
                return cand
        return None

    server_bin = _find_server()
    if server_bin is None:
        dl_dir = install_dir / "archives"
        dl_dir.mkdir(exist_ok=True)
        for asset in LLAMA_CPP_ASSETS:
            archive = dl_dir / asset
            if not archive.is_file() or archive.stat().st_size == 0:
                url = f"{LLAMA_CPP_BASE_URL}/{asset}"
                print(f"Downloading {asset}...", flush=True)
                urlretrieve(url, archive)
            print(f"Extracting {asset}...", flush=True)
            with tarfile.open(archive, "r:gz") as tf:
                tf.extractall(install_dir)
        server_bin = _find_server()
        if server_bin is None:
            raise RuntimeError(f"llama-server binary not found after extracting {LLAMA_CPP_ASSETS}.")
        server_bin.chmod(server_bin.stat().st_mode | 0o111)

    # Collect every directory containing .so shared libraries (llama + cudart).
    lib_dirs = sorted({str(p.parent) for p in install_dir.rglob("*.so*") if p.is_file()})
    lib_path = os.pathsep.join([*lib_dirs, os.environ.get("LD_LIBRARY_PATH", "")])
    run_logged(
        [str(server_bin), "--version"],
        out / "llama_server_version.log",
        env_overrides={"LD_LIBRARY_PATH": lib_path},
    )
    save_json(out / "llama_cpp_runtime.json", dict(
        tag=LLAMA_CPP_TAG, server_bin=str(server_bin), lib_dirs=lib_dirs,
    ))
    return server_bin, Path(lib_dirs[0]) if lib_dirs else server_bin.parent


def _llama_env(install_dir: Path) -> dict[str, str]:
    lib_dirs = sorted({str(p.parent) for p in install_dir.rglob("*.so*") if p.is_file()})
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    joined = os.pathsep.join([*lib_dirs, *([existing] if existing else [])])
    return {"LD_LIBRARY_PATH": joined}


def prepare_qwen4_shards(drive: Path, out: Path, files_meta: dict[str, dict]) -> Path:
    """Download/restore only the required Qwen4 GGUF shards and verify exact SHA-256 checksums."""
    local_root = ROOT / "models" / QWEN4_REPO_ID.replace("/", "--") / QWEN4_REVISION
    drive_root = drive / "checkpoints" / QWEN4_REPO_ID.replace("/", "--") / QWEN4_REVISION
    local_root.mkdir(parents=True, exist_ok=True)

    # Deduplicate shard 2 (same PLE SHA-256 across quants) by symlinking if already verified locally!
    verified_by_sha: dict[str, Path] = {}
    manifest = {}

    for rel, meta in files_meta.items():
        expected_size = meta["size"]
        expected_sha = meta["lfs"]["sha256"]
        target = local_root / rel
        drive_src = drive_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)

        if target.is_file() and target.stat().st_size == expected_size:
            pass
        elif expected_sha in verified_by_sha:
            shutil.copy2(verified_by_sha[expected_sha], target) if os.name == "nt" else target.symlink_to(verified_by_sha[expected_sha])
        elif drive_src.is_file() and drive_src.stat().st_size == expected_size:
            print(f"Restoring {rel} ({expected_size/1e9:.2f} GB) from Drive...", flush=True)
            shutil.copy2(drive_src, target)
        else:
            free = shutil.disk_usage(local_root).free
            if free < expected_size + 2 * 1024**3:
                raise RuntimeError(f"Insufficient local disk for {rel}: need {expected_size/1e9:.1f} GB, free {free/1e9:.1f} GB.")
            url = f"https://huggingface.co/{QWEN4_REPO_ID}/resolve/{QWEN4_REVISION}/{rel}"
            print(f"Downloading {rel} ({expected_size/1e9:.2f} GB) from Hugging Face...", flush=True)
            # Prefer curl/aria2c/wget if available for resilient multi-GB downloads, fallback to urlretrieve.
            curl = shutil.which("curl")
            if curl:
                run_logged(
                    [curl, "-fL", "--retry", "5", "--retry-delay", "5", "-C", "-", "-o", str(target), url],
                    out / f"download_{target.name}.log",
                )
            else:
                urlretrieve(url, target)

        actual_size = target.stat().st_size
        if actual_size != expected_size:
            raise RuntimeError(f"Size mismatch for {rel}: got {actual_size}, expected {expected_size}")
        print(f"Verifying SHA-256 for {rel}...", flush=True)
        actual_sha = _sha256_file(target)
        if actual_sha != expected_sha:
            raise RuntimeError(f"SHA-256 mismatch for {rel}: got {actual_sha}, expected {expected_sha}")
        verified_by_sha[actual_sha] = target
        manifest[rel] = dict(size=actual_size, sha256=actual_sha)

        # Back up to Drive only if Drive has generous free space (>= file size + 8 GB headroom).
        if not drive_src.is_file() and shutil.disk_usage(drive).free >= expected_size + 8 * 1024**3:
            drive_src.parent.mkdir(parents=True, exist_ok=True)
            print(f"Caching {rel} to Drive...", flush=True)
            shutil.copy2(target, drive_src)

    save_json(out / "qwen4_manifest.json", manifest)
    return local_root


def build_qwen4_arms(*, local_model_root: Path, include_q3: bool = False, selected_names=None) -> list[dict]:
    """Build controlled Qwen4-35B-A3B L4 arms: baseline (no MTP) vs built-in MTP (k=2, k=4)."""
    iq4_shard1 = str(local_model_root / QUANT_SHARDS["UD-IQ4_XS"][0])
    arms = [
        dict(
            name="qwen4_iq4xs_base",
            label="Qwen4-35B-A3B UD-IQ4_XS (PLE->CPU, no MTP)",
            quant="UD-IQ4_XS",
            model_file=iq4_shard1,
            mtp_n_max=0,
            parallel=8,
            ctx_size=CTX_SIZE_TOTAL,
            run_quality=False,
        ),
        dict(
            name="qwen4_iq4xs_mtp2",
            label="Qwen4-35B-A3B UD-IQ4_XS (PLE->CPU, MTP k=2)",
            quant="UD-IQ4_XS",
            model_file=iq4_shard1,
            mtp_n_max=2,
            parallel=8,
            ctx_size=CTX_SIZE_TOTAL,
            run_quality=True,
        ),
        dict(
            name="qwen4_iq4xs_mtp4",
            label="Qwen4-35B-A3B UD-IQ4_XS (PLE->CPU, MTP k=4)",
            quant="UD-IQ4_XS",
            model_file=iq4_shard1,
            mtp_n_max=4,
            parallel=8,
            ctx_size=CTX_SIZE_TOTAL,
            run_quality=False,
        ),
    ]
    if include_q3:
        q3_shard1 = str(local_model_root / QUANT_SHARDS["UD-Q3_K_XL"][0])
        arms.append(dict(
            name="qwen4_q3kxl_mtp2",
            label="Qwen4-35B-A3B UD-Q3_K_XL (PLE->CPU, MTP k=2)",
            quant="UD-Q3_K_XL",
            model_file=q3_shard1,
            mtp_n_max=2,
            parallel=8,
            ctx_size=CTX_SIZE_TOTAL,
            run_quality=True,
        ))
    if selected_names:
        wanted = set(selected_names)
        arms = [a for a in arms if a["name"] in wanted]
    return arms


def build_llama_server_command(server_bin: Path, arm: dict, port: int, *, ctx_size: int | None = None, parallel: int | None = None) -> list[str]:
    """Construct exact llama-server command with PLE CPU offloading and optional built-in MTP."""
    cmd = [
        str(server_bin),
        "-m", str(arm["model_file"]),
        "--alias", SERVED_ALIAS,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--n-gpu-layers", "99",
        "-ot", "per_layer_token_embd=CPU",
        "--load-mode", "mmap",
        "--lazy-mode", arm.get("lazy_mode", "off"),
        "--flash-attn", "on",
        "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0",
        "--ctx-size", str(ctx_size if ctx_size is not None else arm["ctx_size"]),
        "--parallel", str(parallel if parallel is not None else arm["parallel"]),
        "--jinja",
        "--chat-template-kwargs", json.dumps({"enable_thinking": False}),
        "--metrics",
    ]
    if arm.get("mtp_n_max", 0) > 0:
        cmd.extend([
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", str(arm["mtp_n_max"]),
        ])
    return cmd


@contextmanager
def serve_llama_server(server_bin: Path, install_dir: Path, arm: dict, out_dir: Path, *, ctx_size: int | None = None, parallel: int | None = None):
    port = available_port()
    cmd = build_llama_server_command(server_bin, arm, port, ctx_size=ctx_size, parallel=parallel)
    save_json(out_dir / "server_command.json", cmd)
    server_log = out_dir / "server.log"
    print(f"Starting llama-server on port {port}. Log: {server_log}", flush=True)
    with server_log.open("wb") as log:
        started = time.perf_counter()
        proc = subprocess.Popen(
            cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            env={**os.environ, **_llama_env(install_dir)},
        )
        try:
            while time.perf_counter() - started < 600:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"llama-server exited with code {proc.returncode}. Tail of {server_log.name}:\n"
                        f"{log_tail(server_log, max_lines=50, max_bytes=24576)}"
                    )
                try:
                    status, _ = request(port, "/health", timeout=2)
                    if status == 200:
                        break
                except OSError:
                    pass
                time.sleep(2)
            else:
                raise TimeoutError(f"llama-server startup exceeded 10 minutes. Log: {server_log}")
            ready_s = time.perf_counter() - started
            run_logged(["nvidia-smi"], out_dir / "nvidia_smi_ready.txt")
            yield port, ready_s
            run_logged(["nvidia-smi"], out_dir / "nvidia_smi_after.txt")
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def summarize_distribution(values: list[float]) -> dict:
    if not values:
        return {}
    if len(values) == 1:
        v = round(values[0], 3)
        return dict(mean=v, p50=v, p95=v, p99=v, max=v)
    cuts = quantiles(values, n=100, method="inclusive")
    return dict(
        mean=round(mean(values), 3),
        p50=round(median(values), 3),
        p95=round(cuts[94], 3),
        p99=round(cuts[98], 3),
        max=round(max(values), 3),
    )


def parse_openai_sse_events(events: list[dict]) -> dict:
    """Parse llama-server OpenAI-compatible SSE chunks into exact TTFT, TPOT, ITL, E2E, and MTP stats."""
    if not events or events[-1]["data"] != "[DONE]":
        raise RuntimeError("SSE stream terminated before [DONE].")
    first_ts = last_ts = prev_ts = None
    itls: list[float] = []
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    chunk_count = 0
    usage = None
    timings = None
    finish_reason = None

    for ev in events[:-1]:
        chunk = json.loads(ev["data"])
        if chunk.get("error"):
            raise RuntimeError(f"llama-server stream error: {chunk['error']}")
        if chunk.get("usage"):
            usage = chunk["usage"]
        if chunk.get("timings"):
            timings = chunk["timings"]
        emitted = False
        for ch in chunk.get("choices", []):
            delta = ch.get("delta") or {}
            content = delta.get("content")
            reasoning = delta.get("reasoning_content")
            if content:
                text_parts.append(content)
                emitted = True
            if reasoning:
                reasoning_parts.append(reasoning)
                emitted = True
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
        if emitted:
            ts = ev["elapsed_seconds"]
            if first_ts is None:
                first_ts = ts
            else:
                itls.append(1000.0 * (ts - prev_ts))
            prev_ts = last_ts = ts
            chunk_count += 1

    e2e_s = events[-1]["elapsed_seconds"]
    out_tokens = (usage or {}).get("completion_tokens") or (timings or {}).get("predicted_n") or chunk_count
    in_tokens = (usage or {}).get("prompt_tokens") or (timings or {}).get("prompt_n") or 0
    if out_tokens < 1 or first_ts is None:
        raise RuntimeError(f"Empty generation (out_tokens={out_tokens}, finish_reason={finish_reason}).")

    decode_span = max((last_ts - first_ts), 1e-6) if (last_ts and first_ts and out_tokens > 1) else None
    tpot_ms = (1000.0 * decode_span / (out_tokens - 1)) if decode_span else None
    decode_tok_s = ((out_tokens - 1) / decode_span) if decode_span else None
    itl_stats = summarize_distribution(itls)

    draft_n = (timings or {}).get("draft_n")
    draft_acc = (timings or {}).get("draft_n_accepted")
    server_tok_s = (timings or {}).get("predicted_per_second")

    return dict(
        input_tokens=int(in_tokens),
        output_tokens=int(out_tokens),
        finish_reason=finish_reason,
        ttft_ms=round(1000.0 * first_ts, 3),
        tpot_ms=round(tpot_ms, 3) if tpot_ms is not None else None,
        decode_tokens_per_second=round(decode_tok_s, 2) if decode_tok_s is not None else None,
        server_predicted_tok_s=round(float(server_tok_s), 2) if server_tok_s is not None else None,
        itl_ms_list=itls,
        itl_p95_ms=itl_stats.get("p95"),
        itl_max_ms=itl_stats.get("max"),
        e2e_ms=round(1000.0 * e2e_s, 3),
        draft_n=draft_n,
        draft_n_accepted=draft_acc,
        text="".join(text_parts),
        reasoning_text="".join(reasoning_parts),
    )


def stream_llama_chat(port: int, payload: dict, *, timeout: int = REQUEST_TIMEOUT_SECONDS) -> dict:
    body = json.dumps(payload)
    started = time.perf_counter()
    events: list[dict] = []
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(
            "POST", "/v1/chat/completions", body=body,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            detail = resp.read(4096).decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {resp.status}: {detail}")
        for line in resp:
            elapsed = time.perf_counter() - started
            if line.startswith(b"data:"):
                data = line[5:].strip().decode("utf-8")
                events.append({"elapsed_seconds": elapsed, "data": data})
    finally:
        conn.close()
    return parse_openai_sse_events(events)


def make_qwen4_payload(prompt: str, *, max_tokens: int = MAX_OUTPUT_TOKENS) -> dict:
    return dict(
        model=SERVED_ALIAS,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0.0,
        seed=0,
        stream=True,
        stream_options={"include_usage": True},
        chat_template_kwargs={"enable_thinking": False},
    )


def run_prompt_batch(port: int, items: list[dict], *, concurrency: int, max_tokens: int = MAX_OUTPUT_TOKENS) -> tuple[list[dict], float]:
    started_wall = time.perf_counter()

    def _one(idx: int, item: dict) -> dict:
        t0 = time.perf_counter() - started_wall
        try:
            res = stream_llama_chat(port, make_qwen4_payload(item["prompt"], max_tokens=max_tokens))
            return dict(
                request_index=idx, prompt_id=item["id"], workload=item.get("workload", "general"),
                status="ok", dispatch_offset_s=round(t0, 4),
                completion_offset_s=round(time.perf_counter() - started_wall, 4),
                error="", **res,
            )
        except Exception as exc:
            return dict(
                request_index=idx, prompt_id=item["id"], workload=item.get("workload", "general"),
                status="failed", dispatch_offset_s=round(t0, 4),
                completion_offset_s=round(time.perf_counter() - started_wall, 4),
                error=str(exc),
            )

    if concurrency <= 1:
        records = [_one(i, it) for i, it in enumerate(items)]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_one, i, it) for i, it in enumerate(items)]
            records = [f.result() for f in futs]
    return records, time.perf_counter() - started_wall


def summarize_slice(records: list[dict], wall_s: float) -> dict:
    ok = [r for r in records if r["status"] == "ok"]
    per_user = [r["decode_tokens_per_second"] for r in ok if r.get("decode_tokens_per_second")]
    srv_tok_s = [r["server_predicted_tok_s"] for r in ok if r.get("server_predicted_tok_s")]
    pooled_itl = [v for r in ok for v in (r.get("itl_ms_list") or [])]
    out_tokens = sum(r["output_tokens"] for r in ok)
    in_tokens = sum(r["input_tokens"] for r in ok)
    draft_n = sum(r["draft_n"] or 0 for r in ok)
    draft_acc = sum(r["draft_n_accepted"] or 0 for r in ok)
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
        mean_server_predicted_tok_s=round(mean(srv_tok_s), 2) if srv_tok_s else None,
        ttft_ms=summarize_distribution([r["ttft_ms"] for r in ok if r.get("ttft_ms") is not None]),
        tpot_ms=summarize_distribution([r["tpot_ms"] for r in ok if r.get("tpot_ms") is not None]),
        e2e_ms=summarize_distribution([r["e2e_ms"] for r in ok if r.get("e2e_ms") is not None]),
        itl_ms=summarize_distribution(pooled_itl),
        mtp_draft_tokens=draft_n,
        mtp_accepted_tokens=draft_acc,
        mtp_acceptance_rate=round(draft_acc / draft_n, 4) if draft_n > 0 else None,
    )


def save_slim_records_csv(path: Path, records: list[dict]):
    fields = [
        "request_index", "prompt_id", "workload", "status", "input_tokens", "output_tokens",
        "finish_reason", "ttft_ms", "tpot_ms", "decode_tokens_per_second",
        "server_predicted_tok_s", "itl_p95_ms", "itl_max_ms", "e2e_ms",
        "draft_n", "draft_n_accepted", "error",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in records:
            w.writerow(r)


def evaluate_qwen4_quality_suite(port: int, *, include_niah: bool = True) -> dict:
    """Run the 24-task deterministic quality suite (8 code, 8 math, 4 JSON, optional 4 8k/16k NIAH)."""
    groups = [("code", CODE_TASKS), ("math", MATH_TASKS), ("json", JSON_TASKS)]
    if include_niah:
        groups.append(("niah", build_niah_quality_tasks()))
    rows = []
    by_cat = {}
    for cat, tasks in groups:
        passed = 0
        for task in tasks:
            max_toks = 384 if cat in ("code", "math") else 128
            try:
                res = stream_llama_chat(port, make_qwen4_payload(task["prompt"], max_tokens=max_toks))
                txt = res["text"]
                if cat == "code":
                    ok_flag, detail = grade_code_task(txt, task["tests"])
                elif cat == "math":
                    ok_flag, detail = grade_math_task(txt, task["expected"])
                elif cat == "json":
                    ok_flag, detail = grade_json_task(txt, task["expected"])
                else:
                    ok_flag, detail = grade_niah_task(txt, task["expected"])
                in_tok, out_tok, ttft = res["input_tokens"], res["output_tokens"], res["ttft_ms"]
            except Exception as exc:
                ok_flag, detail, txt, in_tok, out_tok, ttft = False, f"error: {exc}", "", None, None, None
            if ok_flag:
                passed += 1
            rows.append(dict(
                id=task["id"], category=cat, passed=ok_flag, detail=detail,
                input_tokens=in_tok, output_tokens=out_tok, ttft_ms=ttft, preview=txt[:220],
            ))
        by_cat[cat] = dict(passed=passed, total=len(tasks), pass_rate=round(passed / len(tasks), 4))
    total_ok = sum(1 for r in rows if r["passed"])
    return dict(
        passed=total_ok, total=len(rows),
        pass_rate=round(total_ok / len(rows), 4) if rows else 0.0,
        by_category=by_cat, tasks=rows,
    )


def save_comparison_outputs(out: Path, arm_results: list[dict]):
    save_json(out / "summary.json", dict(qwen3_l4_reference=QWEN3_L4_BASELINE, arms=arm_results))
    fields = [
        "arm", "label", "quant", "mtp_n_max", "status", "server_ready_seconds",
        "solo_gen_tok_s", "solo_gen_tpot_p50_ms", "solo_gen_mtp_accept_rate",
        "solo_grounded_tok_s", "c2_agg_tok_s", "c4_agg_tok_s", "c8_user_tok_s", "c8_agg_tok_s",
        "long_8k_ttft_ms", "long_8k_tok_s", "long_16k_ttft_ms", "long_16k_tok_s",
        "quality_passed", "quality_total", "error",
    ]
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        # Write archived Qwen3-30B-A3B-AWQ reference row first for instant comparison.
        w.writerow(dict(
            arm="qwen3_30b_a3b_awq_ref",
            label=QWEN3_L4_BASELINE["model"],
            quant="AWQ-INT4",
            mtp_n_max=0,
            status="archived_ref",
            solo_gen_tok_s=QWEN3_L4_BASELINE["solo_general_tok_s"],
            solo_grounded_tok_s=QWEN3_L4_BASELINE["solo_grounded_tok_s"],
            c2_agg_tok_s=QWEN3_L4_BASELINE["c2_agg_tok_s"],
            c4_agg_tok_s=QWEN3_L4_BASELINE["c4_agg_tok_s"],
            c8_agg_tok_s=QWEN3_L4_BASELINE["c8_baseline_agg_tok_s"],
        ))
        for a in arm_results:
            if a["status"] != "ok":
                w.writerow(dict(arm=a["arm"], label=a["label"], quant=a["quant"], mtp_n_max=a["mtp_n_max"], status="failed", error=a.get("error", "")))
                continue
            concs = a.get("concurrencies", {})
            lc = a.get("long_context", {})
            q = a.get("quality") or {}
            w.writerow(dict(
                arm=a["arm"], label=a["label"], quant=a["quant"], mtp_n_max=a["mtp_n_max"], status="ok",
                server_ready_seconds=round(a["server_ready_seconds"], 2),
                solo_gen_tok_s=a["solo_general"]["mean_per_user_decode_tok_s"],
                solo_gen_tpot_p50_ms=a["solo_general"]["tpot_ms"].get("p50"),
                solo_gen_mtp_accept_rate=a["solo_general"]["mtp_acceptance_rate"],
                solo_grounded_tok_s=a["solo_grounded"]["mean_per_user_decode_tok_s"],
                c2_agg_tok_s=concs.get("2", {}).get("aggregate_output_tok_s"),
                c4_agg_tok_s=concs.get("4", {}).get("aggregate_output_tok_s"),
                c8_user_tok_s=concs.get("8", {}).get("mean_per_user_decode_tok_s"),
                c8_agg_tok_s=concs.get("8", {}).get("aggregate_output_tok_s"),
                long_8k_ttft_ms=(lc.get("ctx_8k") or {}).get("ttft_ms", {}).get("p50"),
                long_8k_tok_s=(lc.get("ctx_8k") or {}).get("mean_per_user_decode_tok_s"),
                long_16k_ttft_ms=(lc.get("ctx_16k") or {}).get("ttft_ms", {}).get("p50"),
                long_16k_tok_s=(lc.get("ctx_16k") or {}).get("mean_per_user_decode_tok_s"),
                quality_passed=q.get("passed"),
                quality_total=q.get("total"),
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
ref = data["qwen3_l4_reference"]
arms = [a for a in data.get("arms", []) if a.get("status") == "ok"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# Left: Solo General & Grounded tok/s vs Qwen3-30B-A3B L4 baseline
ax0 = axes[0]
labels = ["Qwen3-30B-A3B\\n(vLLM L4 ref)"] + [a["arm"] for a in arms]
gen = [ref["solo_general_tok_s"]] + [a["solo_general"]["mean_per_user_decode_tok_s"] or 0 for a in arms]
grd = [ref["solo_grounded_tok_s"]] + [a["solo_grounded"]["mean_per_user_decode_tok_s"] or 0 for a in arms]
x = list(range(len(labels)))
ax0.bar([i - 0.18 for i in x], gen, width=0.35, label="Solo General (tok/s)")
ax0.bar([i + 0.18 for i in x], grd, width=0.35, label="Solo Grounded (tok/s)")
ax0.set_xticks(x)
ax0.set_xticklabels(labels, rotation=16, ha="right", fontsize=8.5)
ax0.set_ylabel("Per-User Output tok/s")
ax0.set_title("L4 Solo Decode: Qwen4-35B-A3B vs Qwen3-30B-A3B")
ax0.legend(fontsize=8)

# Right: Aggregate tok/s scaling (c=1, 2, 4, 8)
ax1 = axes[1]
ax1.plot([1, 2, 4, 8], [ref["solo_general_tok_s"], ref["c2_agg_tok_s"], ref["c4_agg_tok_s"], ref["c8_baseline_agg_tok_s"]],
         marker="s", linestyle="--", color="black", label="Qwen3-30B-A3B vLLM (ref)")
ax1.scatter([8], [ref["c8_eagle3_agg_tok_s"]], color="red", zorder=5, label="Qwen3 + EAGLE-3 c=8 (323.9)")
for a in arms:
    cs = [1]
    vals = [a["solo_general"]["aggregate_output_tok_s"] or 0]
    for ck in ("2", "4", "8"):
        if ck in a.get("concurrencies", {}):
            cs.append(int(ck))
            vals.append(a["concurrencies"][ck]["aggregate_output_tok_s"] or 0)
    ax1.plot(cs, vals, marker="o", label=a["arm"])
ax1.set_xlabel("Concurrency")
ax1.set_ylabel("Aggregate Output tok/s")
ax1.set_title("L4 Multi-User Scaling: Qwen4 (llama.cpp) vs Qwen3 (vLLM)")
ax1.grid(alpha=0.3)
ax1.legend(fontsize=8)

fig.tight_layout()
fig.savefig(out / "metrics.png", dpi=150)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True, help="Experiment root on mounted Google Drive.")
    parser.add_argument("--notebook-config", type=Path)
    parser.add_argument("--arms", help="Optional comma-separated arm names.")
    parser.add_argument("--concurrencies", default="1,2,4,8")
    parser.add_argument("--include-q3", action="store_true", help="Also download & test UD-Q3_K_XL (19.36 GB backbone).")
    parser.add_argument("--skip-long-context", action="store_true")
    parser.add_argument("--skip-quality", action="store_true")
    args = parser.parse_args()
    args.drive = args.drive.resolve()
    if not args.drive.is_dir():
        parser.error("Mount Google Drive and create the experiment root before running.")

    concurrencies = tuple(int(x.strip()) for x in args.concurrencies.split(",") if x.strip())
    selected = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else None
    quants = ("UD-IQ4_XS", "UD-Q3_K_XL") if args.include_q3 else ("UD-IQ4_XS",)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    relative = Path("results") / "qwen4_35b_a3b_l4" / run_id
    out = ROOT / relative
    out.mkdir(parents=True)
    print(f"Local artifacts: {out}", flush=True)
    phase = "initializing"

    try:
        for src in (Path(__file__), VLLM_DIR / "long_context_quality_benchmark.py", VLLM_DIR / "speculative_benchmark.py"):
            if src.is_file():
                shutil.copy2(src, out / src.name)
        if args.notebook_config and args.notebook_config.is_file():
            shutil.copy2(args.notebook_config, out / "notebook_command.json")

        phase = "GPU & metadata preflight"
        run_logged(["nvidia-smi"], out / "nvidia_smi_before.txt")
        gpu_query = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
        ).strip()
        save_json(out / "runtime.json", dict(gpu=gpu_query, python=sys.version, llama_cpp_tag=LLAMA_CPP_TAG))
        print("Detected GPU:", gpu_query, flush=True)

        files_meta = verify_qwen4_metadata(out, quants)
        phase = "installing llama.cpp b12977"
        server_bin, _ = install_llama_cpp(out)
        install_dir = ROOT / f".llama-cpp-{LLAMA_CPP_TAG}"

        phase = "preparing verified Qwen4 GGUF shards"
        local_model_root = prepare_qwen4_shards(args.drive, out, files_meta)

        arms = build_qwen4_arms(local_model_root=local_model_root, include_q3=args.include_q3, selected_names=selected)
        general = [{**p, "workload": "general"} for p in GENERAL_PROMPTS]
        grounded = [{**p, "workload": "grounded"} for p in build_grounded_prompts()]
        mixed_16 = (general[:8] + grounded[:6] + general[:2])[:16]

        save_json(out / "benchmark_config.json", dict(
            repo_id=QWEN4_REPO_ID, revision=QWEN4_REVISION, license=QWEN4_LICENSE,
            llama_cpp_tag=LLAMA_CPP_TAG, ctx_size_total=CTX_SIZE_TOTAL,
            concurrencies=concurrencies, max_output_tokens=MAX_OUTPUT_TOKENS, arms=arms,
        ))

        phase = "benchmarking Qwen4 arms"
        arm_results = []
        for arm in arms:
            arm_dir = out / arm["name"]
            arm_dir.mkdir()
            save_json(arm_dir / "arm_config.json", arm)
            print(f"\n=== Qwen4 L4 Arm: {arm['name']} ({arm['label']}) ===", flush=True)
            try:
                # 1) Multi-user serving instance (--parallel 8, --ctx-size 32768 -> 4,096 tok/slot)
                with serve_llama_server(server_bin, install_dir, arm, arm_dir) as (port, ready_s):
                    # Warmup
                    w_recs, _ = run_prompt_batch(port, [general[0]], concurrency=1, max_tokens=24)
                    if any(r["status"] != "ok" for r in w_recs):
                        raise RuntimeError(f"Warmup failed: {w_recs}")

                    gen_recs, gen_wall = run_prompt_batch(port, general, concurrency=1)
                    solo_gen = summarize_slice(gen_recs, gen_wall)
                    grd_recs, grd_wall = run_prompt_batch(port, grounded, concurrency=1)
                    solo_grd = summarize_slice(grd_recs, grd_wall)
                    save_slim_records_csv(arm_dir / "solo_requests.csv", [*gen_recs, *grd_recs])
                    save_json(arm_dir / "solo_answers.json", {
                        r["prompt_id"]: r["text"] for r in (*gen_recs, *grd_recs) if r["status"] == "ok"
                    })

                    conc_summaries = {}
                    for conc in concurrencies:
                        if conc == 1:
                            continue
                        c_dir = arm_dir / f"concurrency_{conc}"
                        c_dir.mkdir()
                        c_recs, c_wall = run_prompt_batch(port, mixed_16, concurrency=conc)
                        c_sum = summarize_slice(c_recs, c_wall)
                        save_slim_records_csv(c_dir / "requests.csv", c_recs)
                        save_json(c_dir / "summary.json", c_sum)
                        conc_summaries[str(conc)] = c_sum

                # 2) Optional 8k/16k long-context + 24-task quality on single-slot 20k-ctx instance (clean 16k headroom!)
                long_ctx_res = {}
                quality_res = None
                if (not args.skip_long_context) or (arm.get("run_quality") and not args.skip_quality):
                    lc_dir = arm_dir / "long_ctx_and_quality"
                    lc_dir.mkdir()
                    with serve_llama_server(server_bin, install_dir, arm, lc_dir, ctx_size=20480, parallel=1) as (port, _):
                        run_prompt_batch(port, [general[0]], concurrency=1, max_tokens=16)
                        if not args.skip_long_context:
                            for lbl, tgt in (("ctx_8k", 8000), ("ctx_16k", 15600)):
                                doc = build_haystack_document(doc_id=f"q4_{lbl}", target_tokens=tgt, needle_code=f"QWEN4-{lbl.upper()}", needle_depth=0.5)
                                item = dict(id=lbl, workload="long_context", prompt=f"{doc}\n\nState the exact verification token for q4_{lbl} and summarize the architecture in 3 bullets.")
                                l_recs, l_wall = run_prompt_batch(port, [item], concurrency=1, max_tokens=128)
                                long_ctx_res[lbl] = summarize_slice(l_recs, l_wall)
                        if arm.get("run_quality") and not args.skip_quality:
                            quality_res = evaluate_qwen4_quality_suite(port, include_niah=True)
                            save_json(arm_dir / "quality_24tasks.json", quality_res)

                entry = dict(
                    arm=arm["name"], label=arm["label"], quant=arm["quant"], mtp_n_max=arm["mtp_n_max"],
                    status="ok", server_ready_seconds=ready_s,
                    solo_general=solo_gen, solo_grounded=solo_grd,
                    concurrencies=conc_summaries, long_context=long_ctx_res, quality=quality_res,
                )
                save_json(arm_dir / "summary.json", entry)
                arm_results.append(entry)
                print(
                    f"  {arm['name']}: solo_gen={solo_gen['mean_per_user_decode_tok_s']} tok/s "
                    f"(MTP acc={solo_gen['mtp_acceptance_rate']}), solo_grd={solo_grd['mean_per_user_decode_tok_s']} tok/s, "
                    f"c8_agg={conc_summaries.get('8', {}).get('aggregate_output_tok_s')} tok/s"
                    + (f", quality={quality_res['passed']}/{quality_res['total']}" if quality_res else ""),
                    flush=True,
                )
            except Exception as exc:
                print(f"Arm {arm['name']} failed: {exc}", file=sys.stderr, flush=True)
                save_json(arm_dir / "error.json", {"error": str(exc), "traceback": traceback.format_exc()})
                arm_results.append(dict(
                    arm=arm["name"], label=arm["label"], quant=arm["quant"], mtp_n_max=arm["mtp_n_max"],
                    status="failed", error=str(exc),
                ))
            finally:
                save_comparison_outputs(out, arm_results)
                sync_to_drive(out, args.drive, relative)

        # Plot with system python if matplotlib exists, else skip gracefully.
        try:
            run_logged(
                [sys.executable, "-c", PLOT_SCRIPT, str(out)],
                out / "plot.log",
                env_overrides={"MPLBACKEND": "Agg"},
            )
        except Exception as plot_err:
            print(f"Plot generation skipped: {plot_err}", file=sys.stderr, flush=True)

        save_json(out / "status.json", {"status": "completed"})
        sync_to_drive(out, args.drive, relative)
        if not any(a["status"] == "ok" for a in arm_results):
            raise RuntimeError("No Qwen4-35B-A3B arm succeeded. Check server.log files.")
    except (Exception, KeyboardInterrupt) as exc:
        save_json(out / "status.json", {"status": "failed", "phase": phase, "error": traceback.format_exc()})
        print(f"Qwen4 benchmark failed during {phase}: {exc}", file=sys.stderr, flush=True)
        sync_to_drive(out, args.drive, relative)
        raise


if __name__ == "__main__":
    main()
