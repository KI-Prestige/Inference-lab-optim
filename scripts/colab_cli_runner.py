"""Colab CLI + Google Drive workflow runner for Inference Lab.

Enforces strict GPU selection (e.g., G4-only with no silent fallback),
verifies/mounts Google Drive for automatic per-arm checkpointing and result
persistence, syncs local repository sources to the remote VM, streams live
benchmark output, downloads finished artifacts back into local `results/`,
and optionally stops the session to prevent idle compute-unit burn.
"""

import argparse
import base64
import io
import json
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = "/content/inference-lab"
DEFAULT_DRIVE_MOUNT = "/content/drive"
DEFAULT_DRIVE_SUBDIR = "MyDrive/inference-lab"

STAGE_FILES = (
    "scripts/prepare_model.py",
    "scripts/quantize_qwen4_l4.py",
    "benchmarks/architecture_analysis.py",
    "engines/vllm/smoke_test.py",
    "engines/vllm/stream_benchmark.py",
    "engines/vllm/arrival_benchmark.py",
    "engines/vllm/mixed_benchmark.py",
    "engines/vllm/output_length_benchmark.py",
    "engines/vllm/optimization_benchmark.py",
    "engines/vllm/speculative_benchmark.py",
    "engines/vllm/long_context_quality_benchmark.py",
    "engines/vllm/qwen4_vllm_l4_benchmark.py",
)

GPU_EXPECTED_TOKENS = {
    "G4": ("RTX PRO 6000", "BLACKWELL", "B200", "B100", "G4"),
    "A100": ("A100",),
    "L4": ("L4",),
    "H100": ("H100",),
    "T4": ("T4",),
}


def find_colab_cli() -> str:
    exe = shutil.which("colab")
    if not exe:
        raise RuntimeError(
            "Colab CLI ('colab') was not found on PATH. Install it once via "
            "`uv tool install google-colab-cli`."
        )
    return exe


def assert_expected_gpu_name(gpu_name: str, expected_gpu: str) -> None:
    """Fail closed if Colab provisioned a different GPU than requested."""
    key = expected_gpu.strip().upper()
    tokens = GPU_EXPECTED_TOKENS.get(key)
    if not tokens:
        raise ValueError(f"Unsupported GPU selector: {expected_gpu!r}")
    upper = (gpu_name or "").upper()
    if not any(tok in upper for tok in tokens):
        raise RuntimeError(
            f"Requested GPU '{key}' (expected one of {tokens}), but Colab assigned '{gpu_name}'. "
            "Refusing silent fallback."
        )


def build_stage_archive_b64(root: Path = ROOT, files: tuple[str, ...] = STAGE_FILES) -> str:
    """Pack all required repository scripts into an in-memory base64 tar.gz."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in files:
            path = root / rel
            if not path.is_file():
                raise FileNotFoundError(f"Required repo file missing: {path}")
            tf.add(path, arcname=rel)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def colab_exec(session: str, code: str, *, stream: bool = False, timeout: float = 0.0) -> subprocess.CompletedProcess:
    cmd = [find_colab_cli(), "exec", "-s", session, "--timeout", str(timeout)]
    if stream:
        return subprocess.run(cmd, input=code, text=True, check=False)
    return subprocess.run(cmd, input=code, text=True, capture_output=True, check=False)


def parse_last_json_line(output: str) -> dict:
    for line in reversed((output or "").splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    raise RuntimeError(f"Expected JSON status line from remote Colab session, got:\n{output}")


def probe_remote_session(
    session: str,
    *,
    drive_mount: str = DEFAULT_DRIVE_MOUNT,
    drive_subdir: str = DEFAULT_DRIVE_SUBDIR,
) -> dict:
    """Inspect remote GPU, RAM, disk, Google Drive mount status, and cached Drive checkpoints."""
    code = f"""
import json, shutil, subprocess
from pathlib import Path

drive_root = Path({drive_mount!r}) / {drive_subdir!r}
mydrive = Path({drive_mount!r}) / "MyDrive"
mounted = mydrive.is_dir()
if mounted:
    drive_root.mkdir(parents=True, exist_ok=True)
ckpt_dir = drive_root / "checkpoints" / "custom--Qwen4-35B-A3B-L4-v2-lm8"
gpu_out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
    text=True,
).strip()
parts = [p.strip() for p in gpu_out.splitlines()[0].split(",")]
info = dict(
    gpu_name=parts[0] if len(parts) > 0 else "",
    gpu_memory=parts[1] if len(parts) > 1 else "",
    driver=parts[2] if len(parts) > 2 else "",
    local_free_gb=round(shutil.disk_usage("/content").free / 1e9, 1),
    drive_mounted=mounted,
    drive_root=str(drive_root),
    drive_free_gb=round(shutil.disk_usage(drive_root).free / 1e9, 1) if mounted else None,
    has_v2_lm8_checkpoint=(ckpt_dir / "model.safetensors.index.json").is_file() if mounted else False,
)
print(json.dumps(info), flush=True)
"""
    proc = colab_exec(session, code, stream=False, timeout=120.0)
    if proc.returncode != 0:
        raise RuntimeError(f"Remote probe failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    return parse_last_json_line(proc.stdout)


def provision_gpu_session(
    session: str,
    *,
    gpu: str = "G4",
    retries: int = 0,
    retry_delay_s: int = 60,
) -> dict:
    """Provision a Colab VM strictly for the requested GPU (never falls back)."""
    exe = find_colab_cli()
    gpu_upper = gpu.strip().upper()
    last_err = ""
    for attempt in range(1, retries + 2):
        print(f"[colab-runner] Provisioning '{session}' with --gpu {gpu_upper} (attempt {attempt}/{retries + 1})...", flush=True)
        proc = subprocess.run(
            [exe, "new", "-s", session, "--gpu", gpu_upper],
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0:
            info = probe_remote_session(session)
            try:
                assert_expected_gpu_name(info["gpu_name"], gpu_upper)
            except Exception:
                # Immediately release mismatched hardware so we never burn units on the wrong GPU.
                subprocess.run([exe, "stop", "-s", session], check=False)
                raise
            print(
                f"[colab-runner] Verified GPU: {info['gpu_name']} ({info['gpu_memory']}) | "
                f"Local free: {info['local_free_gb']} GB | Drive mounted: {info['drive_mounted']}",
                flush=True,
            )
            return info
        last_err = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if "Service Unavailable" in last_err and attempt <= retries:
            print(
                f"[colab-runner] {gpu_upper} capacity currently unavailable (HTTP 503). "
                f"Retrying in {retry_delay_s}s...",
                flush=True,
            )
            time.sleep(retry_delay_s)
            continue
        break
    raise RuntimeError(f"Failed to provision --gpu {gpu_upper} session '{session}':\n{last_err.strip()}")


def ensure_drive_mounted(
    session: str,
    *,
    drive_mount: str = DEFAULT_DRIVE_MOUNT,
    drive_subdir: str = DEFAULT_DRIVE_SUBDIR,
    interactive_tty: bool | None = None,
) -> dict:
    """Verify Google Drive is mounted on the Colab session, or run interactive `colab drivemount`."""
    info = probe_remote_session(session, drive_mount=drive_mount, drive_subdir=drive_subdir)
    if info["drive_mounted"]:
        print(
            f"[colab-runner] Google Drive mounted at {info['drive_root']} "
            f"({info['drive_free_gb']} GB free | v2-lm8 checkpoint cached: {info['has_v2_lm8_checkpoint']})",
            flush=True,
        )
        return info

    is_tty = sys.stdin.isatty() if interactive_tty is None else interactive_tty
    if not is_tty:
        raise RuntimeError(
            f"Google Drive is not mounted on session '{session}', and `colab drivemount` requires "
            "an interactive terminal for OAuth consent.\n"
            f"Run this once in PowerShell:\n  colab drivemount -s {session} {drive_mount}\n"
            "Then re-run this command."
        )

    print(f"[colab-runner] Launching interactive `colab drivemount -s {session} {drive_mount}`...", flush=True)
    proc = subprocess.run([find_colab_cli(), "drivemount", "-s", session, drive_mount], check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"colab drivemount failed with exit code {proc.returncode}")
    info = probe_remote_session(session, drive_mount=drive_mount, drive_subdir=drive_subdir)
    if not info["drive_mounted"]:
        raise RuntimeError(f"Drive still not visible at {drive_mount}/MyDrive after colab drivemount.")
    print(
        f"[colab-runner] Google Drive ready: {info['drive_root']} "
        f"({info['drive_free_gb']} GB free | v2-lm8 checkpoint cached: {info['has_v2_lm8_checkpoint']})",
        flush=True,
    )
    return info


def stage_repo_sources(session: str, root: Path = ROOT) -> dict:
    """Upload all required repo scripts cleanly into `/content/inference-lab` in one call."""
    b64 = build_stage_archive_b64(root=root)
    code = f"""
import base64, io, json, tarfile
from pathlib import Path

root = Path({REMOTE_ROOT!r})
root.mkdir(parents=True, exist_ok=True)
raw = base64.b64decode({b64!r})
with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
    tf.extractall(root)
files = sorted(str(p.relative_to(root)) for p in root.rglob("*.py"))
print(json.dumps({{"staged_count": len(files), "files": files}}), flush=True)
"""
    proc = colab_exec(session, code, stream=False, timeout=120.0)
    if proc.returncode != 0:
        raise RuntimeError(f"Source staging failed:\n{proc.stdout}\n{proc.stderr}")
    res = parse_last_json_line(proc.stdout)
    print(f"[colab-runner] Staged {res['staged_count']} Python files to {REMOTE_ROOT}", flush=True)
    return res


def build_remote_qwen4_command(
    *,
    mode: str = "path2_custom_g4_blackwell",
    drive_root: str = f"{DEFAULT_DRIVE_MOUNT}/{DEFAULT_DRIVE_SUBDIR}",
    concurrencies: str | None = "1,2,4,8,16",
    gpu_memory_utilization: float | None = 0.92,
    kv_cache_dtype: str = "fp8",
    mamba_ssm_cache_dtype: str = "bfloat16",
    arms: str | None = None,
    verify_mtp_ab: bool = False,
    skip_long_context: bool = False,
    skip_quality: bool = False,
) -> list[str]:
    cmd = [
        "python3",
        f"{REMOTE_ROOT}/engines/vllm/qwen4_vllm_l4_benchmark.py",
        "--drive", drive_root,
        "--mode", mode,
        "--kv-cache-dtype", kv_cache_dtype,
        "--mamba-ssm-cache-dtype", mamba_ssm_cache_dtype,
    ]
    if concurrencies:
        cmd.extend(["--concurrencies", concurrencies])
    if gpu_memory_utilization is not None:
        cmd.extend(["--gpu-memory-utilization", str(gpu_memory_utilization)])
    if verify_mtp_ab:
        cmd.append("--verify-mtp-ab")
    if skip_long_context:
        cmd.append("--skip-long-context")
    if skip_quality:
        cmd.append("--skip-quality")
    if arms and arms.strip():
        cmd.extend(["--arms", arms.strip()])
    return cmd


def pull_latest_run(session: str, *, mode: str, dest_root: Path = ROOT / "results") -> Path:
    """Archive the latest run on the remote VM and download + extract it locally."""
    pack_code = f"""
import json, shutil
from pathlib import Path

base = Path({REMOTE_ROOT!r}) / "results" / {f"qwen4_vllm_{mode}"!r}
runs = sorted(p for p in base.iterdir() if p.is_dir()) if base.is_dir() else []
if not runs:
    raise FileNotFoundError(f"No remote runs found under {{base}}")
latest = runs[-1]
zip_base = latest.parent / f"{{latest.parent.name}}_{{latest.name}}"
zip_path = shutil.make_archive(str(zip_base), "zip", root_dir=latest)
print(json.dumps({{"run_id": latest.name, "remote_zip": zip_path}}), flush=True)
"""
    proc = colab_exec(session, pack_code, stream=False, timeout=120.0)
    if proc.returncode != 0:
        raise RuntimeError(f"Remote archive creation failed:\n{proc.stdout}\n{proc.stderr}")
    info = parse_last_json_line(proc.stdout)
    remote_zip = info["remote_zip"]
    run_id = info["run_id"]

    local_dir = dest_root / f"qwen4_vllm_{mode}" / run_id
    local_dir.mkdir(parents=True, exist_ok=True)
    tmp_zip = dest_root / f"qwen4_vllm_{mode}_{run_id}.zip"

    dl = subprocess.run(
        [find_colab_cli(), "download", "-s", session, remote_zip, str(tmp_zip)],
        text=True,
        capture_output=True,
        check=False,
    )
    if dl.returncode != 0:
        raise RuntimeError(f"colab download failed:\n{dl.stdout}\n{dl.stderr}")

    with zipfile.ZipFile(tmp_zip) as zf:
        zf.extractall(local_dir)
    tmp_zip.unlink(missing_ok=True)
    print(f"[colab-runner] Downloaded & extracted run to {local_dir}", flush=True)
    return local_dir


def run_qwen4_on_session(args) -> int:
    info = ensure_drive_mounted(args.session, drive_mount=args.drive_mount, drive_subdir=args.drive_subdir)
    if args.require_gpu:
        assert_expected_gpu_name(info["gpu_name"], args.require_gpu)
    stage_repo_sources(args.session)

    remote_cmd = build_remote_qwen4_command(
        mode=args.mode,
        drive_root=info["drive_root"],
        concurrencies=args.concurrencies,
        gpu_memory_utilization=args.gpu_memory_utilization,
        kv_cache_dtype=args.kv_cache_dtype,
        mamba_ssm_cache_dtype=args.mamba_ssm_cache_dtype,
        arms=args.arms,
        verify_mtp_ab=args.verify_mtp_ab,
        skip_long_context=args.skip_long_context,
        skip_quality=args.skip_quality,
    )
    run_code = f"""
import json, subprocess
from pathlib import Path

root = Path({REMOTE_ROOT!r})
cmd = {remote_cmd!r}
cfg = root / "colab_cli_command.json"
cfg.write_text(json.dumps({{"command": cmd}}, indent=2) + "\\n", encoding="utf-8")
cmd = [*cmd, "--notebook-config", str(cfg)]
print("Launching on Colab:", " ".join(cmd), flush=True)
with subprocess.Popen(cmd, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
if rc != 0:
    raise SystemExit(rc)
"""
    rc = 0
    try:
        proc = colab_exec(args.session, run_code, stream=True)
        rc = proc.returncode
        if not args.no_pull:
            try:
                pull_latest_run(args.session, mode=args.mode)
            except Exception as pull_exc:
                print(f"[colab-runner] Warning: could not pull archive: {pull_exc}", file=sys.stderr, flush=True)
    finally:
        if args.force_stop_on_exit or (args.stop_on_exit and rc == 0):
            print(f"[colab-runner] Stopping session '{args.session}' (rc={rc}) to protect compute units...", flush=True)
            subprocess.run([find_colab_cli(), "stop", "-s", args.session], check=False)
        elif args.stop_on_exit and rc != 0:
            print(
                f"[colab-runner] Keeping session '{args.session}' ALIVE because run exited with rc={rc} "
                "(re-use it to debug/fix without losing GPU; stop manually with `colab stop -s "
                f"{args.session}` when done).",
                flush=True,
            )
    return rc


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_prov = sub.add_parser("provision", help="Provision a strict-GPU Colab session (no silent fallback).")
    p_prov.add_argument("--session", "-s", default="qwen4-g4")
    p_prov.add_argument("--gpu", default="G4", choices=("G4", "A100", "L4", "H100", "T4"))
    p_prov.add_argument("--retries", type=int, default=0, help="Retries on HTTP 503 Service Unavailable.")
    p_prov.add_argument("--retry-delay", type=int, default=60, help="Seconds between retries.")

    p_drv = sub.add_parser("mount-drive", help="Verify or interactively mount Google Drive on a Colab session.")
    p_drv.add_argument("--session", "-s", default="qwen4-g4")
    p_drv.add_argument("--drive-mount", default=DEFAULT_DRIVE_MOUNT)
    p_drv.add_argument("--drive-subdir", default=DEFAULT_DRIVE_SUBDIR)

    p_run = sub.add_parser("run-qwen4", help="Sync code, verify GPU + Drive, run Qwen4 benchmark, pull results.")
    p_run.add_argument("--session", "-s", default="qwen4-g4")
    p_run.add_argument("--require-gpu", default="G4", choices=("G4", "A100", "L4", "H100", "T4"))
    p_run.add_argument("--mode", default="path2_custom_g4_blackwell")
    p_run.add_argument("--drive-mount", default=DEFAULT_DRIVE_MOUNT)
    p_run.add_argument("--drive-subdir", default=DEFAULT_DRIVE_SUBDIR)
    p_run.add_argument("--concurrencies", default="1,2,4,8,16")
    p_run.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    p_run.add_argument("--kv-cache-dtype", default="fp8")
    p_run.add_argument("--mamba-ssm-cache-dtype", default="bfloat16")
    p_run.add_argument("--arms", default=None)
    p_run.add_argument("--verify-mtp-ab", action="store_true")
    p_run.add_argument("--skip-long-context", action="store_true")
    p_run.add_argument("--skip-quality", action="store_true")
    p_run.add_argument("--no-pull", action="store_true")
    p_run.add_argument("--stop-on-exit", action="store_true", help="Stop Colab VM automatically ONLY if the run succeeds (rc=0); keeps VM alive on failure for debugging.")
    p_run.add_argument("--force-stop-on-exit", action="store_true", help="Unconditionally stop Colab VM when finished (even on failure).")

    p_pull = sub.add_parser("pull", help="Download and extract the latest remote run into local results/.")
    p_pull.add_argument("--session", "-s", default="qwen4-g4")
    p_pull.add_argument("--mode", default="path2_custom_g4_blackwell")

    args = parser.parse_args(argv)
    if args.command == "provision":
        provision_gpu_session(args.session, gpu=args.gpu, retries=args.retries, retry_delay_s=args.retry_delay)
        return 0
    if args.command == "mount-drive":
        ensure_drive_mounted(args.session, drive_mount=args.drive_mount, drive_subdir=args.drive_subdir)
        return 0
    if args.command == "run-qwen4":
        return run_qwen4_on_session(args)
    if args.command == "pull":
        pull_latest_run(args.session, mode=args.mode)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
