import torch
import json
import csv
import time
import shutil
import platform
import subprocess
import logging
import sys
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime, timezone

# ==========================================
# 1. EXPERIMENT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

TIMESTAMP = datetime.now(timezone.utc).strftime(
    "%Y%m%d_%H%M%S_%f"
)

OUTPUT = ROOT / "results" / "hardware_baseline" / TIMESTAMP
OUTPUT.mkdir(parents=True, exist_ok=False)

N = 8192
ITERATIONS = 50
WARMUP = 10
BUFFER_ELEMENTS = 256 * 1024 * 1024

THEORETICAL_BANDWIDTH = 1555

THEORETICAL_COMPUTE = {
    "FP32": 19.5,
    "FP16": 312,
    "BF16": 312
}

# Disable TF32 for the FP32 baseline
torch.set_float32_matmul_precision("highest")

# Save exact experiment source code
shutil.copy2(__file__, OUTPUT / "experiment.py")

# ==========================================
# 2. LOGGING
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(OUTPUT / "execution.log"),
        logging.StreamHandler(sys.stdout)
    ]
)

log = logging.getLogger("inference-lab")

assert torch.cuda.is_available(), "CUDA unavailable"

gpu = torch.cuda.get_device_properties(0)

if "A100" not in gpu.name or not (
    38 < gpu.total_memory / 1024**3 < 42
):
    raise RuntimeError(
        "Theoretical reference values are configured "
        "specifically for the A100 40GB."
    )

log.info("Starting hardware baseline experiment")

# ==========================================
# 3. HARDWARE AND ENVIRONMENT
# ==========================================

hardware = {
    "timestamp_utc": TIMESTAMP,
    "gpu": gpu.name,
    "vram_gib": gpu.total_memory / 1024**3,
    "compute_capability": list(
        torch.cuda.get_device_capability()
    ),
    "multiprocessors": gpu.multi_processor_count,
    "python": platform.python_version(),
    "pytorch": torch.__version__,
    "cuda": torch.version.cuda,
    "platform": platform.platform(),
    "bf16_supported": torch.cuda.is_bf16_supported(),
    "fp8_dtype_available": hasattr(
        torch, "float8_e4m3fn"
    ),
    "matmul_precision": (
        torch.get_float32_matmul_precision()
    )
}

with open(OUTPUT / "hardware.json", "w") as f:
    json.dump(hardware, f, indent=4)

def save_command(command, filename):
    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    (OUTPUT / filename).write_text(
        result.stdout + result.stderr
    )

save_command(["nvidia-smi", "-q"], "nvidia_smi.txt")
save_command(
    [sys.executable, "-m", "pip", "freeze"],
    "environment.txt"
)

save_command(["lscpu"], "cpu.txt")
save_command(["free", "-h"], "system_memory.txt")

# ==========================================
# 4. COMPUTATIONAL THROUGHPUT
# ==========================================

compute_results = []

precisions = {
    "FP32": torch.float32,
    "FP16": torch.float16,
    "BF16": torch.bfloat16
}

for name, dtype in precisions.items():

    log.info(f"Benchmarking {name}")

    a = torch.randn(N, N, device="cuda", dtype=dtype)
    b = torch.randn_like(a)
    c = torch.empty_like(a)

    for _ in range(WARMUP):
        torch.mm(a, b, out=c)

    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()

    for _ in range(ITERATIONS):
        torch.mm(a, b, out=c)

    end.record()
    torch.cuda.synchronize()

    elapsed = start.elapsed_time(end) / 1000
    latency = elapsed / ITERATIONS

    flops = 2 * N**3
    tflops = flops / latency / 1e12

    peak = THEORETICAL_COMPUTE[name]

    result = {
        "precision": name,
        "matrix_size": N,
        "iterations": ITERATIONS,
        "latency_ms": latency * 1000,
        "measured_tflops": tflops,
        "theoretical_tflops": peak,
        "efficiency_percent": tflops / peak * 100
    }

    compute_results.append(result)

    log.info(
        f"{name}: {tflops:.2f} TFLOPS | "
        f"{latency * 1000:.3f} ms | "
        f"Efficiency: {tflops / peak * 100:.2f}%"
    )

    del a, b, c
    torch.cuda.empty_cache()

# ==========================================
# 5. MEMORY BANDWIDTH
# ==========================================

log.info("Benchmarking GPU memory bandwidth")

a = torch.randn(
    BUFFER_ELEMENTS,
    device="cuda",
    dtype=torch.float32
)

b = torch.empty_like(a)

for _ in range(WARMUP):
    b.copy_(a)

torch.cuda.synchronize()

start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)

start.record()

for _ in range(ITERATIONS):
    b.copy_(a)

end.record()
torch.cuda.synchronize()

elapsed = start.elapsed_time(end) / 1000

bytes_transferred = (
    2 * a.numel() * a.element_size() * ITERATIONS
)

bandwidth = bytes_transferred / elapsed / 1e9

memory_results = {
    "buffer_size_gib": (
        a.numel() * a.element_size() / 1024**3
    ),
    "iterations": ITERATIONS,
    "elapsed_seconds": elapsed,
    "bytes_transferred": bytes_transferred,
    "measured_bandwidth_gbps": bandwidth,
    "theoretical_bandwidth_gbps": THEORETICAL_BANDWIDTH,
    "efficiency_percent": (
        bandwidth / THEORETICAL_BANDWIDTH * 100
    )
}

log.info(
    f"Memory bandwidth: {bandwidth:.2f} GB/s"
)

del a, b
torch.cuda.empty_cache()

# ==========================================
# 6. ROOFLINE PERFORMANCE MODEL
# ==========================================

fp16_compute = next(
    r["measured_tflops"]
    for r in compute_results
    if r["precision"] == "FP16"
)

ridge_point = (
    fp16_compute * 1e12 / (bandwidth * 1e9)
)

roofline_results = {
    "compute_tflops": fp16_compute,
    "bandwidth_gbps": bandwidth,
    "ridge_point_flops_per_byte": ridge_point
}

log.info(
    f"Roofline ridge point: "
    f"{ridge_point:.2f} FLOPs/byte"
)

# ==========================================
# 7. SAVE STRUCTURED RESULTS
# ==========================================

results = {
    "experiment": "hardware_baseline",
    "timestamp_utc": TIMESTAMP,
    "hardware": hardware,
    "configuration": {
        "matrix_size": N,
        "iterations": ITERATIONS,
        "warmup": WARMUP,
        "buffer_elements": BUFFER_ELEMENTS
    },
    "compute": compute_results,
    "memory": memory_results,
    "roofline": roofline_results
}

with open(OUTPUT / "results.json", "w") as f:
    json.dump(results, f, indent=4)

with open(OUTPUT / "results.csv", "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=compute_results[0].keys()
    )
    writer.writeheader()
    writer.writerows(compute_results)

with open(OUTPUT / "memory_bandwidth.csv", "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=memory_results.keys()
    )
    writer.writeheader()
    writer.writerow(memory_results)

# ==========================================
# 8. COMPUTE PERFORMANCE PLOT
# ==========================================

labels = [r["precision"] for r in compute_results]
measured = [r["measured_tflops"] for r in compute_results]
theoretical = [r["theoretical_tflops"] for r in compute_results]

x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(
    x - width / 2, measured, width,
    label="Measured"
)

ax.bar(
    x + width / 2, theoretical, width,
    label="Theoretical"
)

ax.set_xticks(x, labels)
ax.set_ylabel("Performance (TFLOPS)")
ax.set_title("A100 Computational Throughput")
ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(
    OUTPUT / "compute_performance.png",
    dpi=300
)

plt.close(fig)

# ==========================================
# 9. MEMORY BANDWIDTH PLOT
# ==========================================

fig, ax = plt.subplots(figsize=(8, 6))

bars = ax.bar(
    ["Measured", "Theoretical"],
    [bandwidth, THEORETICAL_BANDWIDTH]
)

ax.bar_label(bars, fmt="%.2f")
ax.set_ylabel("Bandwidth (GB/s)")
ax.set_title("A100 GPU Memory Bandwidth")
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(
    OUTPUT / "memory_bandwidth.png",
    dpi=300
)

plt.close(fig)

# ==========================================
# 10. ROOFLINE PLOT
# ==========================================

intensity = np.logspace(-1, 4, 500)

performance = np.minimum(
    fp16_compute,
    bandwidth / 1000 * intensity
)

fig, ax = plt.subplots(figsize=(10, 7))

ax.loglog(
    intensity,
    performance,
    linewidth=2,
    label="Empirical FP16 roofline"
)

ax.axvline(
    ridge_point,
    linestyle="--",
    label=f"Ridge point: {ridge_point:.2f}"
)

ax.axhline(
    fp16_compute,
    linestyle=":",
    label=f"Compute: {fp16_compute:.2f} TFLOPS"
)

ax.set_xlabel("Arithmetic intensity (FLOPs/byte)")
ax.set_ylabel("Performance (TFLOPS)")
ax.set_title("A100 Empirical Roofline Model")
ax.grid(True, which="both", alpha=0.2)
ax.legend()

fig.tight_layout()
fig.savefig(OUTPUT / "roofline.png", dpi=300)

plt.close(fig)

# ==========================================
# 11. FINAL SUMMARY
# ==========================================

save_command(
    ["nvidia-smi", "-q"],
    "nvidia_smi_after.txt"
)

log.info("Experiment completed successfully")
log.info(f"All artifacts saved to: {OUTPUT}")

print("\n" + "=" * 60)
print("EXPERIMENT COMPLETED")
print("=" * 60)

for file in sorted(OUTPUT.iterdir()):
    print(f"  {file.name}")

print(f"\nResults directory: {OUTPUT}")
