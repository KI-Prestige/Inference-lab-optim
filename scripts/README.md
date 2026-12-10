# Inference-lab-optim

Targeted L4 inference optimization notes and experiments built on top of `ELVISIO/Qwen3-30B-A3B-AWQ` (`rev 834359b0faf39073052b60d5775f1134cd2ed494`) using vLLM (`v0.35.0`).

## Improvements
- **`awq_marlin` + `FLASHINFER` FP8 KV Cache (`dtype="float16"`) + `enable_thinking=False`:** Reached ~131.41 tok/s solo short-prompt generation on L4 (~23% above the `awq_marlin` baseline) while expanding KV cache capacity (29,696 to 47,104 tokens, ~1.59x) and preventing `<think>` token bloat when paired with a domain-anchored system prompt.
- **Batch Concurrency Scaling (`max_num_seqs=16`):** Reached ~941 tok/s aggregate throughput across 16 short prompts on L4 (near the ~952 tok/s plateau at `max_num_seqs=32`).
- **AWQ Metadata Entropy Signal (`qzeros` vs. `qweight`):** Sampled tensor entropy showed unpacked `qweight` near ~3.57–3.68 bits while `qzeros` sat lower (~1.70–2.09 bits), identifying quantization zero-points as a promising target for lossless packing/compression experiments.

Additive inference optimization experiments and benchmarks on **NVIDIA L4 (22.03 GiB usable VRAM)** using **vLLM (`v0.35.0`)** with the `ELVISIO/Qwen3-30B-A3B-AWQ` checkpoint (`rev 834359b0faf39073052b60d5775f1134cd2ed494`), focused on interactive research-assistant workloads.

## Hardware & Locked Baseline Stack
- **GPU:** NVIDIA L4 (24 GB GDDR6, ~22.03 GiB usable VRAM)
- **Model:** `ELVISIO/Qwen3-30B-A3B-AWQ` (`Qwen3MoeForCausalLM`, revision `834359b0faf39073052b60d5775f1134cd2ed494`)
- **Quantization & Kernels:** `quantization="awq_marlin"`, `dtype="float16"`, `kv_cache_dtype="fp8"`, `attention_backend="FLASHINFER"` (`FLASHINFER [kv_cache=fp8]`, `MarlinLinearKernel`, `MarlinExperts`)
- **Scheduling & Prompting:** `max_num_seqs=16`, `max_model_len=8192`, `gpu_memory_utilization=0.90`, `enable_thinking=False` via chat template, domain-anchored system prompt

## Latest Experiment: Automatic Prefix Caching (APC) TTFT & TPOT (`max_num_seqs=16`)
Measured in single-engine-per-process runs (`APC=OFF` vs. `APC=ON`) using `max_tokens=1` for batch TTFT and `max_tokens=128` to derive TPOT (`ms/tok`) and aggregate throughput (`tok/s`).

### Shared-Prefix Fan-Out (`batch=16`, `target=128 tok`)
| Phase | APC=OFF TTFT | APC=ON TTFT | TTFT Reduction | APC=OFF TPOT | APC=ON TPOT | APC=OFF Agg Tok/s | APC=ON Agg Tok/s |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Cold** | `0.1958 s` | `0.0174 s` | **-91.1%** (~11.3x) | `38.86 ms/t` | `35.33 ms/t` | `238.6 tok/s` | `427.3 tok/s` |
| **Warm** | `0.1976 s` | `0.0127 s` | **-93.6%** (~15.6x) | `38.72 ms/t` | `35.85 ms/t` | `238.4 tok/s` | `429.0 tok/s` |

### Multi-Turn Progression (`batch=16`, `target=128 tok`, Turns 1–4)
| Turn | APC=OFF TTFT | APC=ON TTFT | TTFT Reduction | APC=OFF TPOT | APC=ON TPOT | APC=OFF Agg Tok/s | APC=ON Agg Tok/s |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | `0.2000 s` | `0.0286 s` | **-85.7%** | `35.03 ms/t` | `27.61 ms/t` | `251.9 tok/s` | `510.1 tok/s` |
| **2** | `0.2122 s` | `0.0207 s` | **-90.2%** | `37.11 ms/t` | `32.62 ms/t` | `195.2 tok/s` | `439.9 tok/s` |
| **3** | `0.2245 s` | `0.0225 s` | **-90.0%** | `37.38 ms/t` | `33.02 ms/t` | `209.3 tok/s` | `434.8 tok/s` |
| **4** | `0.2335 s` | `0.0227 s` | **-90.3%** | `26.67 ms/t` | `21.61 ms/t` | `181.2 tok/s` | `589.0 tok/s` |

## Key Engineering & Diagnostic Notes
- **Single `LLM` per process on L4:** Spawning a second `LLM` (`EngineCore`) sequentially in the same process on 22.03 GiB L4 can fail engine startup; running one `APC_MODE` per process/runtime keeps runs isolated and clean.
- **Native MTP (`method="mtp"`) on `Qwen3-30B-A3B-AWQ` (`vLLM v0.35.0`):** Fails during draft model initialization with `ValueError: Duplicate layer name: model.layers.0.self_attn.attn` because `MtpSpeculator` falls back to loading a draft `Qwen3MoeForCausalLM` with colliding attention layer prefixes.
- **Prior Tensor Entropy Observation:** Unpacked `qweight` tensors sit near ~3.57–3.68 bits while `qzeros` tensors exhibit lower entropy (~1.70–2.09 bits), motivating future storage/packing experiments.


