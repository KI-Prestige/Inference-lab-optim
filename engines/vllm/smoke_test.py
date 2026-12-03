"""Run and archive one Qwen3 AWQ chat completion in a Colab GPU runtime."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "ELVISIO/Qwen3-30B-A3B-AWQ"
MODEL_REVISION = "834359b0faf39073052b60d5775f1134cd2ed494"
VLLM_VERSION = "0.19.1"
GPU_MEMORY_FRACTION = 0.85
MAX_OUTPUT_TOKENS = 128
SERVED_MODEL = "qwen3-30b-a3b-awq"


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fetch_json(url):
    with urlopen(url, timeout=60) as response:
        return json.load(response)


def log_tail(path, *, max_lines=25, max_bytes=8192):
    with path.open("rb") as log:
        size = log.seek(0, os.SEEK_END)
        log.seek(max(0, size - max_bytes))
        lines = log.read().decode("utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:]).strip() or "(no output)"


def server_failure_excerpt(path):
    tail = log_tail(path, max_lines=60, max_bytes=32768)
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return tail
    core_errors = [line for line in text.splitlines() if "EngineCore" in line and ("ERROR" in line or "Error:" in line or "Exception" in line)]
    if not core_errors:
        return tail
    return "EngineCore root-cause excerpt:\n" + "\n".join(core_errors[-35:]) + "\n\nTail of server.log:\n" + tail


def run_logged(command, log_path, *, env_overrides=None):
    print(f"Running {Path(command[0]).name}. Log: {log_path.name}", flush=True)
    try:
        with log_path.open("wb") as log:
            subprocess.run(
                command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
                env={**os.environ, **(env_overrides or {})},
            )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"{Path(command[0]).name} exited with code {error.returncode}. "
            f"Last lines of {log_path.name}:\n{log_tail(log_path)}"
        ) from error


def checkpoint_metadata(out):
    hub = "https://huggingface.co"
    info = fetch_json(f"{hub}/api/models/{MODEL_ID}/revision/{MODEL_REVISION}?blobs=true")
    config = fetch_json(f"{hub}/{MODEL_ID}/resolve/{MODEL_REVISION}/config.json")
    save_json(out / "checkpoint_metadata.json", info)
    save_json(out / "checkpoint_config.json", config)
    if (
        info["sha"] != MODEL_REVISION
        or info.get("cardData", {}).get("license") != "apache-2.0"
        or config.get("model_type") != "qwen3_moe"
        or "Qwen3MoeForCausalLM" not in config.get("architectures", [])
    ):
        raise RuntimeError("Checkpoint revision, license, or architecture differs from the reviewed model.")
    quantization = config["quantization_config"]
    expected = dict(quant_method="awq", bits=4, group_size=128, version="gemm", zero_point=True)
    if any(quantization.get(key) != value for key, value in expected.items()):
        raise RuntimeError("Checkpoint AWQ configuration differs from the reviewed model.")
    files = {entry["rfilename"]: entry for entry in info["siblings"]}
    weights = [name for name in files if name.endswith(".safetensors")]
    if len(weights) != 4 or "model.safetensors.index.json" not in files:
        raise RuntimeError("Expected four SafeTensors shards and their index.")
    if any(not files[name].get("lfs", {}).get("sha256") for name in weights):
        raise RuntimeError("Hugging Face metadata is missing published shard checksums.")
    return files, weights


def check_storage(path, files):
    required = 0
    for name, entry in files.items():
        target = path / name
        size = entry["size"]
        required += max(0, size - (target.stat().st_size if target.is_file() else 0))
    if shutil.disk_usage(path.parent).free < required:
        raise RuntimeError(f"{path.parent} reports insufficient free space. Need {required / 1e9:.1f} GB more.")


def engine_environment(out):
    if not (3, 11) <= sys.version_info[:2] <= (3, 13):
        raise RuntimeError("Select a Colab Python 3.11–3.13 runtime for vLLM 0.19.1.")
    env_dir = ROOT / ".venv-vllm"
    python = env_dir / "bin" / "python"
    uv = shutil.which("uv")
    if not python.is_file():
        create = [uv, "venv", "--python", sys.executable] if uv else [sys.executable, "-m", "venv"]
        run_logged(create + [str(env_dir)], out / "venv.log")
    requirements = [f"vllm=={VLLM_VERSION}", "matplotlib", "ninja"]
    if uv:
        install = [uv, "pip", "install", "--python", str(python), "--torch-backend=cu129"]
    else:
        install = [
            str(python), "-m", "pip", "install", "--extra-index-url",
            "https://download.pytorch.org/whl/cu129",
        ]
    save_json(out / "install_command.json", install + requirements)
    run_logged(install + requirements, out / "install.log")
    freeze = [uv, "pip", "freeze", "--python", str(python)] if uv else [str(python), "-m", "pip", "freeze"]
    run_logged(freeze, out / "requirements.txt")
    probe = (
        "import json, shutil, sys, torch, vllm, vllm._C; "
        "assert torch.cuda.is_available(), 'CUDA unavailable in the vLLM environment'; "
        "assert torch.cuda.device_count() == 1, 'Select a single GPU runtime'; "
        "ninja = shutil.which('ninja'); "
        "assert ninja, 'ninja not found on PATH for FlashInfer JIT'; "
        "torch.ones(1, device='cuda', dtype=torch.float16).add_(1); torch.cuda.synchronize(); "
        "print(json.dumps(dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda, "
        "vllm=vllm.__version__, gpu=torch.cuda.get_device_name(), ninja=ninja, "
        "compute_capability=torch.cuda.get_device_capability(), memory=torch.cuda.mem_get_info())), flush=True)"
    )
    run_logged([str(python), "-c", probe], out / "cuda_probe.log", env_overrides=vllm_subprocess_env(python))
    runtime = json.loads((out / "cuda_probe.log").read_text(encoding="utf-8").splitlines()[-1])
    save_json(out / "runtime.json", runtime)
    return python, runtime


def request(port, route, timeout, payload=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request(
            "GET" if payload is None else "POST", route,
            body=None if payload is None else json.dumps(payload),
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def available_port():
    with socket.socket() as port_probe:
        port_probe.bind(("127.0.0.1", 0))
        return port_probe.getsockname()[1]


def vllm_subprocess_env(python):
    # FlashInfer JIT (used for FP8 KV cache on SM 8.9) invokes Ninja by name on PATH.
    return {"PATH": os.pathsep.join((str(python.parent), os.environ.get("PATH", os.defpath)))}


def serve_model(
    python, model_path, out, *,
    max_num_seqs=1, max_model_len=4096,
    gpu_memory_utilization=GPU_MEMORY_FRACTION,
    kv_cache_dtype="auto",
    enforce_eager=True,
    enable_prefix_caching=False,
    max_num_batched_tokens=None,
    extra_args=(),
):
    port = available_port()
    command = [
        str(python.parent / "vllm"), "serve", str(model_path),
        "--host", "127.0.0.1", "--port", str(port),
        "--served-model-name", SERVED_MODEL, "--model-impl", "vllm",
        "--dtype", "float16", "--kv-cache-dtype", str(kv_cache_dtype), "--load-format", "safetensors",
        "--max-model-len", str(max_model_len), "--max-num-seqs", str(max_num_seqs),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
    ]
    if enforce_eager:
        command.append("--enforce-eager")
    command.append("--enable-prefix-caching" if enable_prefix_caching else "--no-enable-prefix-caching")
    if max_num_batched_tokens is not None:
        command.extend(["--max-num-batched-tokens", str(max_num_batched_tokens)])
    command.extend(["--generation-config", "vllm", *map(str, extra_args)])
    return serve_command(command, port, out, engine="vLLM", env_overrides=vllm_subprocess_env(python))


@contextmanager
def serve_command(command, port, out, *, engine, health_path="/health", env_overrides=None):
    save_json(out / "server_command.json", command)
    server_log = out / "server.log"
    print(f"Starting the local {engine} server. Log file is {server_log}", flush=True)
    with server_log.open("wb") as log:
        started = time.perf_counter()
        server = subprocess.Popen(
            command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            env={
                **os.environ,
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                # The vLLM CLI imports Matplotlib before it starts serving.
                "MPLBACKEND": "Agg",
                **(env_overrides or {}),
            },
        )
        try:
            while time.perf_counter() - started < 900:
                if server.poll() is not None:
                    raise RuntimeError(
                        f"{engine} exited with code {server.returncode}. Full log: {server_log}\n"
                        f"{server_failure_excerpt(server_log)}"
                    )
                try:
                    status, _ = request(port, health_path, timeout=2)
                    if status == 200:
                        break
                except OSError:
                    pass
                time.sleep(2)
            else:
                raise TimeoutError(
                    f"{engine} startup exceeded 15 minutes. Full log: {server_log}\n"
                    f"{log_tail(server_log, max_lines=120, max_bytes=65536)}"
                )
            ready_seconds = time.perf_counter() - started
            run_logged(["nvidia-smi"], out / "nvidia_smi_ready.txt")
            yield port, ready_seconds
            run_logged(["nvidia-smi"], out / "nvidia_smi_after.txt")
        finally:
            try:
                os.killpg(server.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()


def serve_once(python, model_path, out):
    payload = dict(
        model=SERVED_MODEL,
        messages=[{"role": "user", "content": "In one sentence, explain why batching can improve LLM inference throughput."}],
        max_tokens=MAX_OUTPUT_TOKENS, temperature=0, seed=0, stream=False,
        chat_template_kwargs={"enable_thinking": False},
    )
    save_json(out / "request.json", payload)
    with serve_model(python, model_path, out) as (port, ready_seconds):
        sent = time.perf_counter()
        status, body = request(port, "/v1/chat/completions", timeout=180, payload=payload)
        elapsed = time.perf_counter() - sent
        (out / "response.json").write_bytes(body)
        save_json(out / "http_status.json", {"status": status})
        if status != 200:
            raise RuntimeError(
                f"Chat request returned HTTP {status}. Response:\n{log_tail(out / 'response.json')}"
            )
        result = json.loads(body)
        choice = result["choices"][0]
        usage = result["usage"]
        response_text = choice["message"]["content"]
        if not response_text or not response_text.strip() or not 0 < usage["completion_tokens"] <= MAX_OUTPUT_TOKENS:
            raise RuntimeError("Chat response had no text or invalid output token usage. See response.json.")
        save_json(out / "results.json", dict(
            server_ready_seconds=ready_seconds, request_seconds=elapsed,
            input_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"],
            finish_reason=choice["finish_reason"], response=response_text,
            model_id=MODEL_ID, revision=MODEL_REVISION, vllm=VLLM_VERSION,
        ))
    print(response_text, flush=True)


def experiment_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--drive", type=Path, required=True, help="Experiment root on the mounted Drive.")
    parser.add_argument("--notebook-config", type=Path, help="Exact notebook command used for the run.")
    return parser


def parse_experiment_args(parser):
    args = parser.parse_args()
    args.drive = args.drive.resolve()
    if not args.drive.is_dir():
        parser.error("Mount Drive and create the experiment root before running the experiment.")
    return args


def run_experiment(args, name, workload_phase, workload, *, extra_sources=(), expected_gpu=None):
    drive = args.drive
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    relative = Path("results") / name / run_id
    out = ROOT / relative
    out.mkdir(parents=True)
    print(f"Local artifacts: {out}", flush=True)
    phase = "initializing"
    try:
        for path in (
            Path(__file__), ROOT / "scripts/prepare_model.py", ROOT / "benchmarks/architecture_analysis.py",
            *extra_sources,
        ):
            shutil.copy2(path, out / path.name)
        if args.notebook_config:
            shutil.copy2(args.notebook_config, out / "notebook_command.json")
        phase = "checkpoint preflight"
        run_logged(["nvidia-smi"], out / "nvidia_smi_before.txt")
        files, weights = checkpoint_metadata(out)
        checkpoint_bytes = sum(files[name]["size"] for name in weights)
        print(f"Verified {MODEL_ID}@{MODEL_REVISION}. Weights: {checkpoint_bytes / 1e9:.2f} GB.", flush=True)
        model_dir_name = MODEL_ID.replace("/", "--")
        local_path = ROOT / "models" / model_dir_name / MODEL_REVISION
        persistent_path = drive / "checkpoints" / model_dir_name / MODEL_REVISION
        for checkpoint_path in (local_path, persistent_path):
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            check_storage(checkpoint_path, files)
        phase = "engine setup and CUDA preflight"
        python, runtime = engine_environment(out)
        if expected_gpu and runtime["gpu"] != expected_gpu:
            raise RuntimeError(f"{name} requires {expected_gpu}. Colab assigned {runtime['gpu']}.")
        free, total = runtime["memory"]
        if runtime["compute_capability"][0] < 8 or min(free, total * GPU_MEMORY_FRACTION) < checkpoint_bytes + 2**31:
            raise RuntimeError("Select an Ampere-or-newer GPU with sufficient free VRAM for this checkpoint, preferably A100 40 GB.")
        check_storage(local_path, files)
        phase = "checkpoint preparation"
        run_logged([
            str(python), str(ROOT / "scripts/prepare_model.py"),
            "--model", MODEL_ID, "--revision", MODEL_REVISION, "--drive", str(drive),
        ], out / "prepare_model.log")
        registry = read_json(ROOT / "model_registry.json")
        save_json(out / "model_registry.json", registry)
        restored_config = read_json(local_path / "config.json")
        manifest = read_json(local_path / "manifest.json")
        if registry["revision"] != MODEL_REVISION or restored_config != read_json(out / "checkpoint_config.json"):
            raise RuntimeError("Prepared checkpoint metadata differs from the pinned revision.")
        for weight in weights:
            expected = files[weight]
            actual = manifest[weight]
            if actual["size"] != expected["size"] or actual["sha256"] != expected["lfs"]["sha256"]:
                raise RuntimeError(f"Checkpoint shard does not match Hugging Face metadata: {weight}")
        shutil.copy2(local_path / "manifest.json", out / "checkpoint_manifest.json")
        phase = "architecture analysis"
        run_logged([
            str(python), str(ROOT / "benchmarks/architecture_analysis.py"), "--drive", str(drive),
        ], out / "architecture_analysis.log")
        phase = workload_phase
        workload(python, local_path, out)
        save_json(out / "status.json", {"status": "completed"})
    except (Exception, KeyboardInterrupt) as error:
        save_json(out / "status.json", {"status": "failed", "phase": phase, "error": traceback.format_exc()})
        label = "Smoke test" if name == "model_inference_smoke" else name.replace("_", " ").capitalize()
        print(f"{label} failed during {phase}.\n{error}", file=sys.stderr, flush=True)
        raise
    finally:
        run_failed = sys.exc_info()[0] is not None
        try:
            shutil.copytree(out, drive / relative, dirs_exist_ok=True)
            print(f"Drive artifacts: {drive / relative}", flush=True)
        except OSError:
            print(f"Drive sync failed. Local artifacts: {out}", file=sys.stderr, flush=True)
            if not run_failed:
                raise


def main():
    args = parse_experiment_args(experiment_parser(__doc__))
    run_experiment(args, "model_inference_smoke", "first request", serve_once)


if __name__ == "__main__":
    main()
