# Inference-lab-optim

## Gemma 3 4B (`adapt-infer` on Tesla T4, 15,360 MiB, SM 7.5)
- **Script:** `scripts/run_gemma3_t4_baseline.sh` (flattens sparse `text_config` into symlinked staging dir, leaving pinned checkpoint untouched).
- **Verified Eager BF16 Baseline (`paged=false`, `cuda_graph=false`, `gpu_argmax=true`):**
  - Load + Capture Time: `39,783.24 ms`
  - VRAM Delta / Free: `7,724.00 MiB` (`7,718.78 MiB` ledger) / `6.91 GiB` free (`0.00 MiB` drift)
  - TTFT (Cold → Warm): `35.83 ms` → `35.83 ms`
  - Solo Decode Speed: `30.09 tok/s`
  - NVML Power / Energy: `54.4 W` | `1.812 J/tok`
  - MemoryLedger: `0 bytes remaining after GPU drop`

### Continuous Batched Serving Sweep (`bench-batch`, Paged + FlashDecoding + CUDA Graph)
- **Script:** `scripts/run_gemma3_t4_batch_bench.sh` (`cuda_graph=true`, `prefix_cache=true`, `kv_blocks=512`)
- **VRAM Used / Free:** `8,692.00 MiB` (`8,536.90 MiB` ledger) / `5.96 GiB` free | Drift: `0.00 MiB` | `MemoryLedger: 0 bytes remaining`
- **Solo `--cuda-graph` ablation verdict:** Discarded as a solo speed win (`30.19` vs `30.09 tok/s`, +0.3%, +412 MiB VRAM, +9.8% J/tok) because T4 BF16 solo decode is memory-bandwidth bound.
- **Batched concurrency results (amortizes weight reads across requests):**

| Concurrency | TTFT (ms) | ITL p50 (ms) | ITL p99 (ms) | Req tok/s | Agg tok/s | Power (W) | J/tok | Parity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 122.41 | 31.95 | 32.04 | 30.89 | 30.89 | 69.5 | 2.444 | 16/16 |
| 2 | 124.81 | 32.60 | 32.68 | 30.33 | 60.65 | 68.7 | 1.365 | 32/32 |
| 4 | 127.60 | 33.51 | 33.70 | 29.42 | 117.70 | 67.8 | 0.828 | 64/64 |
| 8 | 127.26 | 47.70 | 49.93 | 20.89 | 167.13 | 71.3 | 0.696 | 128/128 |
