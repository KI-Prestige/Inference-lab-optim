# Inference Lab — L4 Pilot Engineering Report

**Updated:** 3 December 2026  
**Target workload:** Interactive research assistance  
**Production baseline:** `vLLM 0.19.1` serving `ELVISIO/Qwen3-30B-A3B-AWQ` (`834359b0faf39073052b60d5775f1134cd2ed494`) on **1× NVIDIA L4 (24 GB)** behind the custom Phase 7 OpenAI-compatible gateway (`gateway/`).

---

## 1. Executive Summary — What We Achieved

We took a 30.5B-parameter Mixture-of-Experts (MoE) model on a single low-cost **NVIDIA L4 (24 GB, 300 GB/s)** from an unoptimized out-of-the-box baseline (**17.5 tok/s solo, 60% SLO pass rate, \$0.946/1,000 requests**) to a **live-verified production pilot stack** delivering:

| Metric | Initial Eager Baseline (`02` / `06`) | Final Tuned L4 Pilot (`07`–`10`) | Improvement |
|---|---:|---:|---:|
| **Solo per-user decode speed** | 17.5 tok/s (56.6 ms TPOT) | **93–96 tok/s** (10.4–10.9 ms TPOT) | **5.5× faster** |
| **KV-cache capacity on 24 GB L4** | 31,024 tokens | **84,480–85,104 tokens** | **2.74× capacity** |
| **Mixed-burst SLO pass rate (30 rpm)** | 90 / 150 (60%) | **150 / 150 (100%)** | **+40 pts** |
| **Mixed-burst p95 completion time (30 rpm)** | 17.17 s | **6.20 s** | **2.77× faster** |
| **Worst-case uncached 100%-SLO ceiling** | <30 req/min | **60 req/min** (3,541 qual. reqs/GPU-hr) | **3.35× goodput** |
| **Shared-prefix 100%-SLO capacity (APC ON)** | Not enabled | **≥240 req/min** (**14,028 qual. reqs/GPU-hr**, **498.8 agg. tok/s**) | **13.3× goodput** |
| **Shared-prefix p95 TTFT (bursts)** | 1,778 ms (APC OFF) | **151–196 ms** (APC ON, 99.66% hit rate) | **9.6×–13.1× faster** |
| **Normalized GPU cost / 1,000 qual. reqs (@\$1/hr)** | \$0.946 | **\$0.282** (uncached 60 rpm) / **\$0.071** (shared-prefix 240 rpm) | **70%–92% cheaper** |
| **End-to-end pilot gateway (`gateway/`)** | None | **7/7 live checks passed** (auth, quotas, metering, `/metrics`) | Production-ready |

> **Important distinction:** Always separate **per-user decode speed** (**~93–96 tok/s solo**, **~24–49 tok/s per user** under multi-user load) from **aggregate GPU throughput** (**151–288 tok/s uncached**, **~498 tok/s with shared-prefix caching** across ~24 concurrent requests).

---

## 2. How Our L4 Performance Compares to What Is Out There

An NVIDIA L4 has **24 GB GDDR6** and **300 GB/s** peak memory bandwidth (~230–260 GB/s usable). Because autoregressive decode is memory-bandwidth bound, solo token speed depends primarily on how many gigabytes of **active weights** must be read per token:

| Typical Setup on 1× NVIDIA L4 (24 GB, 300 GB/s) | Active Weights / Token | Typical Solo Speed | Our Takeaway |
|---|---:|---:|---|
| 7B–8B dense (BF16 / FP16) | ~15–16 GB | ~14–18 tok/s | Bandwidth-bound, tight KV cache |
| 7B–8B dense (FP8) | ~8 GB | ~28–33 tok/s | Common mid-speed setup |
| 7B–8B dense (INT4 AWQ) | ~4.5 GB | ~45–60 tok/s | Common "fast L4" baseline |
| 14B dense (INT4 AWQ) | ~8 GB | ~25–32 tok/s | Slower decode, moderate KV cache |
| 32B dense (INT4 AWQ) | ~18–19 GB | ~11–14 tok/s | Barely fits 24 GB; tiny KV cache |
| 30B-A3B MoE (INT4 AWQ, eager / unoptimized) | ~2.0 GB | ~16–20 tok/s | What naive deployments get |
| **Tuned SGLang 0.5.22** *(our Notebook 09 rematch)* | ~2.0 GB | ~80–90 tok/s solo; 3,261/hr uncached @ 120 rpm | 29% lower high-load uncached goodput & 2.9× worse ITL stalls vs. vLLM |
| **Our tuned vLLM 0.19.1 pilot (`Qwen3-30B-A3B-AWQ`)** | **~2.0 GB** | **93–96 tok/s solo** *(measured)* | **1.6×–2× faster than a 4-bit 8B model & 7× faster than a 4-bit 32B model—with 30B-class quality** |

**What this means in plain English:**
1. **30B-class intelligence at faster-than-8B speed:** Our tuned L4 server delivers **93–96 tok/s solo** (~10× human reading speed of 6–10 tok/s) and **24–49 tok/s per user** under heavy team load (~3×–5× human reading speed) on one budget \$0.70–\$0.80/hr card.
2. **One L4 easily covers a 20-person team:** Even on the **worst-case uncached floor** (60 req/min = 3 requests/min continuously from all 20 researchers simultaneously), one L4 meets 100% of our 2 s TTFT / 15 s E2E SLOs. Under realistic shared-prefix research traffic (≥240 req/min), one L4 has >4× spare capacity.
3. **Compelling self-hosted economics + full data privacy:**
   - Dedicated 1× L4 GPU spend (at \$0.70–\$0.80/hr): **\$511–\$584/month** (24/7) or **\$154–\$176/month** (10 hr/day workdays, 220 hr/mo).
   - Derived effective cost at **25% average utilization** on shared-prefix traffic: **\$1.57–\$1.80 per 1M output tokens** (and **\$0.79–\$0.90 / 1M** at 50% utilization).
   - Defaulting `enable_thinking=False` at the gateway avoids a measured **14.1×–16.5× token explosion** on routine queries while preserving opt-in deep reasoning (`qwen3-30b-a3b-awq-thinking`).

---

## 3. Methodology — Controlled Engineering Progression

Every improvement was isolated one variable at a time on reproducible, version-pinned runs with raw logs, token counts, and plots archived to Google Drive:

1. **Phase 0–1 (Hardware & Checkpoint Verification):** Archived A100 hardware roofline (`imported_2026-11-29`), verified SHA-256 checksums, Apache-2.0 license, and AWQ Marlin compatibility for `ELVISIO/Qwen3-30B-A3B-AWQ@834359b`.
2. **Phase 2 (Single-Engine Eager Profiling — Notebooks `01`–`05`):** Established eager-mode concurrency scaling (`02`), exposed the 4,096-token KV-cache wall at 31,024 tokens (`03`), measured open-loop sustainable arrival rates (`04`), and quantified burst-induced TTFT spikes (`05`: 0.96 s → 6.70 s).
3. **Phase 3 (Baseline Engine Comparison — Notebook `06`):** Compared vLLM 0.19.1 vs. SGLang 0.5.22 on a matched 150-request steady+burst mixed trace (40% short 44/64, 40% medium 1024/256, 20% long 4096/128). vLLM won (`90/150` vs. `82/150` qualifying) and surfaced the two root bottlenecks: eager CPU launch overhead and tight FP16 KV capacity.
4. **Phase 4 (Controlled Optimization Ablation & Quality Gate — Notebook `07`):**
   - **CUDA graphs + `torch.compile`** (removing `--enforce-eager`): slashed p50 TPOT **62.7 ms → 20.8 ms** (3×), bringing SLO pass rate from **60% → 100%** and cutting p95 E2E from **17.17 s → 6.55 s**.
   - **Memory headroom (`--gpu-memory-utilization 0.85 → 0.90`):** expanded KV pool **+66%** (`25,584 → 42,512` tokens) and halved p50 TTFT (`747 → 390 ms`).
   - **Ada Lovelace native FP8 KV cache (`--kv-cache-dtype fp8`):** fixed FlashInfer JIT `PATH`/`ninja` discovery, expanding KV pool to **85,104 tokens (2.74× baseline)**, cutting peak KV usage to **13.8%**, and lowering p95 E2E to **6.20 s** while passing **12/12 quality gate prompts (8/8 objective math/code checks, 0 repetition loops, 12/12 natural EOS)**.
   - **Chunked-prefill trade-off (`--max-num-batched-tokens 1024`):** cut worst-case ITL stall (`452 → 285 ms`) at the cost of higher TTFT (`371 → 642 ms`), confirming vLLM's default chunking is better for balanced traffic.
   - **Automatic Prefix Caching (`--enable-prefix-caching`):** achieved **99.45% hit rate**, cutting burst p95 TTFT **9.6×–13.1×** (`1,778 → 185 ms`) and max ITL stall **9.7×** (`373 → 38 ms`).
5. **Phase 4b (Capacity Saturation & Tuned Engine Rematch — Notebooks `08`–`09`):**
   - Swept uncached mixed bursts (`60–150 rpm`, finding 100%-SLO floor at **60 rpm**, peak goodput **4,220/hr at 120 rpm**, and exact KV preemption wall at **150 rpm / 99.98% KV**) and shared-prefix bursts (**240 rpm at 100% SLO, 495–499 tok/s, 5.5% peak KV**).
   - Re-tested **tuned SGLang 0.5.22** (CUDA graphs, FlashInfer, `fp8_e4m3` KV, RadixAttention, 64 max seqs) head-to-head against **tuned vLLM 0.19.1** at 60/120 uncached and 120/240 shared-prefix rpm. **Tuned vLLM won every scenario** (+29.4% higher uncached goodput at 120 rpm, 1.74× faster p95 E2E and 2.9× smoother p95 ITL at 240 rpm shared-prefix, +12.6% more KV tokens, faster startup).
6. **Phase 4c (Lossless Speculative Decoding Investigation — Notebook `11`):**
   - Verified and benchmarked `ngram` (`k=3, 5`) and Apache-2.0 **EAGLE-3** (`AngelSlim/Qwen3-a3B_eagle3@266a50e`, `k=2, 3, 4`).
   - Proved the **MoE expert-activation trade-off on L4**: solo EAGLE-3 slowed general decode (`93.2 → 85.5 tok/s`) because verifying 4 tokens wakes ~3× more experts across 300 GB/s GDDR6, whereas at **concurrency 4–8** (where most experts are already active) `eagle3_k3` lifted speed by **+18%–23%** (`323.9 vs. 274.2 agg tok/s`). Zero-VRAM `ngram_k5` boosted verbatim code refactoring to **230.7 tok/s peak (130.3 tok/s avg, +43%)** while slowing open-ended chat by -21%.
   - **Decision:** Keep standard compiled FP8-KV + APC (`baseline`) as the general pilot default for maximum solo responsiveness (93–96 tok/s), with `eagle3_k3` or `ngram_k5` available as workload-specific options.
7. **Phase 7 (Pilot Service Stack & Live Verification — Notebook `10`):**
   - Built zero-dependency OpenAI-compatible gateway (`gateway/`), Prometheus + Grafana alerting (`monitoring/`), and Docker Compose / systemd deployment templates (`infrastructure/`).
   - Verified **7/7 automated checks live on Colab L4** (auth, readiness, default `enable_thinking=False`, SSE streaming + usage injection, `-thinking` opt-in, `429` RPM limiting + `403/200` RBAC, 16-request concurrent burst at 1.40 s p95 E2E, and exact SQLite ↔ Prometheus reconciliation).

---

## 4. First-Principles Theoretical Calculations

### A. KV-Cache Memory Formula (Why FP8 Doubled Capacity)

For a standard Grouped-Query Attention (GQA) transformer, each cached token stores one Key (`K`) and one Value (`V`) vector across every layer and KV head:

$$\text{Bytes per token} = 2 \times L \times H_{\text{kv}} \times d_{\text{head}} \times b$$

For `Qwen3-30B-A3B` ($L = 48$ layers, $H_{\text{kv}} = 4$ KV heads, $d_{\text{head}} = 128$):
- **FP16 KV cache ($b = 2$ bytes):**
  $$2 \times 48 \times 4 \times 128 \times 2 = 98,304\text{ bytes/token} = 93.75\text{ KiB/token}$$
  One 4,096-token sequence consumes $4,096 \times 93.75\text{ KiB} = 375\text{ MiB}$.
- **FP8 KV cache ($b = 1$ byte, native on Ada Lovelace SM 8.9):**
  $$2 \times 48 \times 4 \times 128 \times 1 = 49,152\text{ bytes/token} = 46.875\text{ KiB/token}$$
  One 4,096-token sequence consumes **$187.5\text{ MiB}$** (half the memory and half the KV read traffic!).

On an L4 (`22.03 GiB` total VRAM, `15.69 GiB` AWQ weights):
- At `0.85` utilization (eager): `~2.84 GiB` KV pool $\rightarrow \frac{2.84 \times 2^{30}}{98,304} \approx 31,024\text{ tokens}$ (**exact match** to measured `31,024`!). Only ~7 concurrent 4k-token requests fit.
- At `0.90` utilization + FP8 KV: `~3.89 GiB` KV pool $\rightarrow \frac{3.89 \times 2^{30}}{49,152} \approx 85,000\text{ tokens}$ (**matches measured `85,104` tokens!**). Fits ~20 concurrent 4k-token requests—eliminating burst preemptions up to >120 req/min.

### B. Memory-Bandwidth Roofline for Solo Decode (Why 93–96 tok/s Is Near L4's Physical Limit)

At batch size 1, decode does minimal math per byte loaded (arithmetic intensity $\approx 1$–$2\text{ FLOPs/byte}$, far below a GPU's compute ridge point), so step time is bounded by **memory bandwidth**:

$$t_{\text{step, min}} \approx \frac{\text{Active weights read per token}}{\text{Effective memory bandwidth}}$$

For `Qwen3-30B-A3B-AWQ` (~3.3B active parameters in INT4 = $3.3 \times 10^9 \times 0.5\text{ B} \approx 1.65\text{ GB}$, plus FP16 scales, norms, router, embeddings, and KV cache $\approx 1.9\text{–}2.1\text{ GB}$ per token) on NVIDIA L4 (`300 GB/s` peak, ~240–250 GB/s effective):

$$t_{\text{step, min}} \approx \frac{2.0\text{ GB}}{250\text{ GB/s}} = 8.0\text{ ms/token} \implies \text{Theoretical ceiling} \approx 125\text{ tok/s}$$

- **Eager baseline (`02`):** `56.6 ms/token` (**17.5 tok/s**, only ~14% of bandwidth ceiling—dominated by Python/CPU kernel launch overhead across 48 MoE layers).
- **Compiled CUDA graphs + FP8 KV (`07`–`10`):** `10.4–10.8 ms/token` (**93–96 tok/s**, **~75%–77% of L4's usable hardware bandwidth ceiling!**).
- **Why 200 tok/s solo requires higher-bandwidth hardware:** Reaching 200 tok/s (`5.0 ms/token`) on 2.0 GB active weights requires $>400\text{ GB/s}$ sustained effective bandwidth (e.g., L40S 864 GB/s, A100 1,555–2,039 GB/s, or H100 3,350 GB/s).

### C. Why MoE Speculative Decoding Behaves Differently at Batch 1 vs. Batch 8

On a dense model, verifying $k$ draft tokens reads the same weight matrix once (step time $\approx 1.0\times$). On a 128-expert MoE (8 active experts per token), $1 + k$ tokens route to distinct experts:

$$\mathbb{E}[\text{distinct active experts}] \approx 128 \left(1 - \left(1 - \frac{8}{128}\right)^{1+k}\right)$$

- At $k = 0$ (1 token): **8 experts** (~1.65 GB weights).
- At $k = 3$ (4 tokens): **~29 experts** (~3.6× more expert weights!).
- Therefore at batch 1, `eagle3_k3` accepted $2.26$ tokens/step while step time grew $\sim 2.47\times$ ($2.26 / 2.47 = 0.92\times \rightarrow$ slower solo).
- At batch 8, base decode already hits $\sim 128(1 - (1 - 8/128)^8) \approx 52$ experts per step, so verifying draft tokens adds far less marginal weight traffic—yielding our measured **+18%–23% speedup at concurrency 4–8**!

### D. Unit-Economics & TCO Formulas

$$\text{Cost per 1,000 qualifying requests} = \frac{1{,}000 \times R_{\text{GPU}}}{Q_{\text{hr}} \times U}$$

$$\text{Cost per 1M output tokens} = \frac{1{,}000{,}000 \times R_{\text{GPU}}}{3{,}600 \times T_{\text{agg}} \times U}$$

where $R_{\text{GPU}}$ is GPU hourly rental (USD/hr), $Q_{\text{hr}}$ is measured qualifying requests/GPU-hour, $T_{\text{agg}}$ is measured aggregate output tok/s, and $U \in (0, 1]$ is average team utilization.

Example at **$R_{\text{GPU}} = \$0.75/\text{hr}$** using our measured Notebook 08 saturation points:
- **Shared-prefix workload** ($Q_{\text{hr}} = 13{,}924$, $T_{\text{agg}} = 495.1\text{ tok/s}$):
  - At $U = 100\%$ active load: **\$0.054 / 1,000 reqs** | **\$0.42 / 1M output tokens**
  - At $U = 50\%$ utilization: **\$0.108 / 1,000 reqs** | **\$0.84 / 1M output tokens**
  - At $U = 25\%$ utilization: **\$0.215 / 1,000 reqs** | **\$1.68 / 1M output tokens**
- **Uncached worst-case floor** ($Q_{\text{hr}} = 3{,}541$, $T_{\text{agg}} = 151.1\text{ tok/s}$):
  - At $U = 100\%$ active load: **\$0.212 / 1,000 reqs** | **\$1.38 / 1M output tokens**
  - At $U = 25\%$ utilization: **\$0.847 / 1,000 reqs** | **\$5.52 / 1M output tokens**

---

## 5. Glossary of Abbreviations & Terms

| Term | Meaning | Plain-English Explanation |
|---|---|---|
| **LLM** | Large Language Model | Neural network that generates text one token (~0.75 English words) at a time. |
| **MoE** | Mixture of Experts | Architecture with many specialist sub-networks ("experts") where only a few activate per token (here: 30.5B total weights, 3.3B active = 8 of 128 experts). |
| **AWQ** | Activation-Aware Weight Quantization | 4-bit weight compression method that protects the ~1% most sensitive weight channels to preserve model accuracy. |
| **INT4 / FP8 / FP16 / BF16** | 4-bit Integer / 8-bit, 16-bit Floating Point | Numeric precision formats (0.5, 1, or 2 bytes per number). Lower bytes save VRAM and memory bandwidth. |
| **VRAM** | Video RAM (GPU Memory) | Fast memory on the GPU holding model weights and KV cache (24 GB GDDR6 on L4). |
| **KV Cache** | Key-Value Cache | Stored intermediate attention state for past prompt & generated tokens so the model doesn't recompute the entire conversation on every new token. |
| **Prefill vs. Decode** | Prompt Processing vs. Token Generation | **Prefill** processes all input tokens in parallel (compute-bound, governs TTFT). **Decode** generates output tokens one by one (memory-bandwidth bound, governs tok/s). |
| **TTFT** | Time to First Token | Latency from sending a request until the user sees the very first generated token. |
| **TPOT** | Time Per Output Token | Average time between consecutive generated tokens across a request (`1000 / TPOT_ms = per-user tok/s`). |
| **ITL** | Inter-Token Latency | Exact gap between *each* individual consecutive token. High p99/max ITL means visible mid-stream "stuttering" or freezes. |
| **E2E** | End-to-End Latency | Total wall-clock time from request dispatch to the final `[DONE]` token. |
| **p50 / p95 / p99** | 50th / 95th / 99th Percentile | p50 is the typical (median) user experience; p95/p99 capture worst-case tail latency. |
| **SLO** | Service-Level Objective | Target latency bar for a request to count as "qualifying" (here: **TTFT ≤ 2 s** and **E2E ≤ 15 s**). |
| **Goodput** | SLO-Qualifying Throughput | Useful completed requests per GPU-hour that **actually met the SLO** (excludes slow/failed requests). |
| **APC / RadixAttention** | Automatic Prefix Caching (vLLM) / Radix Tree Cache (SGLang) | Reuses cached KV blocks for shared system prompts, documents, and multi-turn history so repeated prefixes don't get recomputed. |
| **CUDA Graphs** | Recorded GPU Kernel Sequences | Captures an entire decode step's GPU kernel sequence once and replays it in one launch, eliminating Python/CPU launch overhead. |
| **GEMM** | General Matrix Multiplication | Core linear-algebra operation powering neural network layers (`AWQ Marlin` is an optimized INT4×FP16 GPU GEMM kernel). |
| **Roofline Model** | Hardware Performance Ceiling Analysis | Analytical upper bound comparing a workload's compute demand against a GPU's peak FLOPs and memory bandwidth. |
| **Preemption** | KV-Cache Eviction / Pause | When GPU KV memory fills up (100%), the scheduler pauses an active request and recomputes/swaps its KV cache later—causing latency spikes. |
| **EOS** | End of Sequence | Special stop token emitted when the model naturally finishes an answer. |
| **SSE** | Server-Sent Events | HTTP streaming protocol (`text/event-stream`) delivering generated tokens to clients in real time. |
| **EAGLE-3** | Extrapolation Algorithm for Greater Language-Model Efficiency (v3) | Lightweight neural draft head predicting multiple future tokens from hidden states for lossless speculative decoding. |
| **SM 8.9** | Streaming Multiprocessor Architecture 8.9 (Ada Lovelace) | NVIDIA L4 GPU architecture generation; supports native hardware FP8 (unlike A100 SM 8.0). |
| **RPM / RBAC / TCO** | Requests Per Minute / Role-Based Access Control / Total Cost of Ownership | Gateway rate-limiting unit, user-vs-admin permissions, and full monthly/unit operating cost including idle utilization. |
