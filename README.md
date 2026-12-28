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
