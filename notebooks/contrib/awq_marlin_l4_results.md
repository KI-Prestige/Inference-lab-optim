# Offline `awq_marlin` Optimization Results on NVIDIA L4

A practical, measured optimization result for the pinned lab checkpoint (`ELVISIO/Qwen3-30B-A3B-AWQ` @ revision `834359b0faf39073052b60d5775f1134cd2ed494`) on an **NVIDIA L4 (24 GB VRAM)**, obtained using the pure-Python `vllm.LLM` offline class (single-process, no subprocess server).

---

## Executive Summary

- **~2.4×–2.5× Solo Decode Speedup:** Switching from explicit `quantization="awq"` (`34.6 tok/s`) to `quantization="awq_marlin"` (`83.3–87.8 tok/s`) more than doubles single-stream generation throughput and cuts model load times by more than half (`173.4 s` → `67.0–85.6 s`).
- **Approaches Tuned Server Numbers:** With only the kernel change, pure-Python offline throughput (`87.8 tok/s`) approaches the lab's tuned serving numbers (`~93–96 tok/s`).
- **Clean Concurrency Scaling:** Scales smoothly up to **32 concurrent short sequences**, reaching **882.1 tok/s** aggregate output throughput without OOM errors.
- **FP8 KV Cache Trade-off:** Enabling `kv_cache_dtype="fp8"` alongside `awq_marlin` reduces solo decode speed (`83.3 tok/s` → `55.2 tok/s`) due to online dequantization/scaling overhead on small workloads, while keeping small-batch throughput nearly identical (`191.1 tok/s`).

---

## Environment & Test Setup

- **Hardware:** NVIDIA L4 (22.0 GB usable VRAM reported by PyTorch)
- **Model:** `ELVISIO/Qwen3-30B-A3B-AWQ`
- **Pinned Revision:** `834359b0faf39073052b60d5775f1134cd2ed494`
- **Engine Configuration:** `vllm.LLM` (pure Python), `dtype="float16"`, `gpu_memory_utilization=0.90`, `max_model_len=4096`, `enforce_eager=False`, `temperature=0.0`

---

## 1. Kernel & KV Cache Ablation (128 Output Tokens)

| Configuration | Quantization | KV Cache | Prefix Caching | Load Time (s) | Solo Time (s) | Solo Speed (tok/s) | Batch-4 Aggregate (tok/s) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline** | `awq` | `auto` (FP16) | `False` | 173.4 | 3.70 | 34.6 | 116.4 |
| **Marlin Kernel** | `awq_marlin` | `auto` (FP16) | `False` | 85.6 | 1.54 | **83.3** | **192.2** |
| **Marlin + FP8 KV** | `awq_marlin` | `fp8` | `False` | 129.8 | 2.32 | 55.2 | 191.1 |
| **Marlin + Prefix Cache** | `awq_marlin` | `auto` (FP16) | `True` | **67.0** | **1.46** | **87.8** | — |

---

## 2. Shared-Prefix Caching Workload

Evaluated across 4 queries sharing a repeated system instruction prefix (`max_tokens=64`, `awq_marlin`):

- **Cold Pass (uncached prefix):** `1.53 s`
- **Warm Pass (cached prefix):** `1.38 s`
- **Wall-Time Speedup:** **1.11×**

---

## 3. Concurrency Capacity Probe (`awq_marlin`)

Tested with `max_num_seqs=64`, `enable_prefix_caching=False`, generating `64` tokens per sequence across increasing batch concurrency:

| Concurrency | Total Tokens Generated | Wall Time (s) | Aggregate Throughput (tok/s) | Status |
| :---: | :---: | :---: | :---: | :---: |
| **1** | 64 | 0.79 | 80.9 | Success |
| **4** | 256 | 1.28 | 199.7 | Success |
| **8** | 512 | 1.58 | 324.2 | Success |
| **16** | 1,024 | 2.07 | 495.1 | Success |
| **32** | 2,048 | 2.32 | **882.1** | Success |

---

## Reproducibility

The standalone benchmark script used for the concurrency probe is committed alongside this summary at `notebooks/contrib/benchmark_awq_marlin.py`.
