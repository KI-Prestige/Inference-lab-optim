# Inference Lab

Research and development for a reliable, cost-efficient inference-as-a-service business. The first workload is interactive research assistance. Experiments run in Google Colab, with checkpoint and run archives in Google Drive and reproducible code and aggregate measurements in GitHub.

## Team report

Updated 3 December 2026. For the full technical write-up—including industry L4 comparisons, step-by-step methodology, first-principles KV-cache/bandwidth/MoE/TCO math, and a plain-English glossary of all abbreviations—see **[docs/PILOT_REPORT.md](docs/PILOT_REPORT.md)**.

**Final L4 pilot stack is live-verified and ready for deployment.** On one NVIDIA L4 (24 GB, 300 GB/s), moving `ELVISIO/Qwen3-30B-A3B-AWQ` from eager mode (`vLLM 0.19.1`) to compiled CUDA graphs + `--gpu-memory-utilization 0.90` + Ada-native `--kv-cache-dtype fp8` + `--enable-prefix-caching` + `--max-num-seqs 64` lifted solo decode speed **5.5×** (**17.5 → 93–96 tok/s**, ~77% of L4's hardware bandwidth ceiling—**1.6×–2× faster than typical 4-bit 8B dense models** on L4), expanded KV capacity **2.74×** (**31,024 → 85,104 tokens**), lifted worst-case uncached 100%-SLO capacity to **60 req/min (3,541 qual. reqs/GPU-hr; \$0.282/1k @ \$1/hr)**, and sustained **240 req/min (14,028 qual. reqs/GPU-hr; 498.8 agg. tok/s; \$0.071/1k @ \$1/hr; 151 ms p95 TTFT; 5.67 s p95 E2E)** on shared-prefix traffic. Tuned vLLM beat tuned SGLang 0.5.22 across all four high-load rematch points, and the Phase 7 OpenAI-compatible pilot gateway passed **7/7 live end-to-end checks** on Colab L4.

### Progression from initial baseline to verified L4 pilot

| Metric | Initial Eager vLLM (`02`/`06`) | Tuned SGLang 0.5.22 (`09`) | Final Tuned vLLM Pilot (`07`–`10`) |
|---|---:|---:|---:|
| Solo per-user decode speed | 17.5 tok/s | ~80–90 tok/s | **93–96 tok/s** |
| KV-cache capacity (24 GB L4) | 31,024 tokens | 75,012 tokens | **84,480–85,104 tokens** |
| Uncached mixed 60 rpm (qualifying / p95 E2E) | *overloaded* | 87.5% / 21.96 s | **100% / 10.08 s** |
| Uncached mixed 120 rpm (qual. reqs/hr / p99 ITL) | *overloaded* | 3,261 / 1,299 ms | **4,220 / 447 ms** |
| Shared-prefix 240 rpm (agg. tok/s / p95 E2E / p95 ITL) | *APC off* | 497.1 / 9.84 s / 148 ms | **498.8 / 5.67 s / 51 ms** |
| Normalized GPU cost / 1,000 qual. reqs (@\$1/hr) | \$0.946 (30 rpm) | \$0.323 (60 rpm) / \$0.072 (240 rpm) | **\$0.282 (60 rpm) / \$0.071 (240 rpm)** |

*Original Notebook 06 eager-mode comparison (`20261202_232344_002586`, 30 req/min mixed replay, 2 s TTFT / 15 s E2E target): vLLM qualified 90/150 (1,057/hr, \$0.946/1k, 17.17 s p95 E2E) vs. SGLang 82/150 (933/hr, \$1.072/1k, 29.72 s p95 E2E). [Mixed replay measurements](results/mixed_engine_comparison/20261202_232344_002586/summary.json)*

GPU cost divides arrival-window and drain time at the configured hourly rate by qualifying completions, excluding setup and warmup. Derived monthly spend for one rented L4 at \$0.70–\$0.80/hr is **\$511–\$584/month** (24/7) or **\$154–\$176/month** (workdays, 220 hr/mo); see [PILOT_REPORT.md](docs/PILOT_REPORT.md) for utilization sensitivity (\$1.57–\$1.80 / 1M output tokens at 25% shared-prefix utilization).

### What led to the engine comparison

| Experiment | Measured result |
|---|---|
| A100 hardware baseline | The archived SSH run covers FP16 GEMM, bandwidth, and roofline. [A100 results](https://github.com/Th3Samaritan/Inference-lab/blob/ed249051ee9c72cb503d27ef4b72628956c14bdf/results/hardware_baseline/20261129_035204_105826/results.json) |
| L4 checkpoint smoke test | vLLM loaded the pinned AWQ checkpoint and returned a 29-token answer in 5.0 s. [Smoke test](results/model_inference_smoke/20261201_085454_014269/results.json) |
| L4 short-prompt concurrency | At 44 input tokens, aggregate throughput rose from 17.5 tokens/s at concurrency 1 to 265.3 at 16. [Sweep](results/streamed_benchmark/20261201_235144_742525/comparison.csv) |
| L4 long-prompt concurrency | At 4,096 input tokens, throughput stayed near 66 tokens/s from concurrency 8 to 16 while median first-token latency rose from 2.54 s to 15.88 s. [Sweep](results/long_prompt_benchmark/20261202_002638_210725/comparison.csv) |
| L4 steady arrivals | At 33 offered requests/min, the second half completed 33/min, with 0.96 s p95 first-token latency and zero waiting requests in the queue samples. [Rate sweep](results/open_loop_benchmark/20261202_010725_981301/comparison.csv) |
| L4 burst arrivals | At 30 requests/min, groups of five raised p95 first-token latency from 0.96 s to 6.70 s. The share starting within 2 s fell from 100% to 40%. [Burst replay](results/burst_benchmark/20261202_212512_933968/comparison.csv) |
| L4 vLLM compilation + FP8 KV | Removing `--enforce-eager`, setting `--gpu-memory-utilization 0.90`, and enabling `--kv-cache-dtype fp8` (FlashInfer on L4 SM 8.9) on the exact `06` mixed trace expanded KV capacity from 31,024 to **85,104 tokens (2.74×)**, cut p50 TPOT from 62.7 ms to **19.6 ms**, cut p95 E2E from 17.17 s to **6.20 s**, lowered peak KV usage to **13.8%**, and qualified **150/150 (100%)** requests (1,800/GPU-hr; \$0.556/1k at \$1/hr; p95/p99 ITL 29.1/34.1 ms). Adding `--max-num-batched-tokens 1024` + `--max-num-seqs 32` reduced max ITL stall from 452 ms to 285 ms at the cost of higher p95 TTFT (1,445 ms vs. 1,235 ms). [Optimization suite](results/vllm_optimization_suite/20261203_142347_149418/comparison.csv) |
| L4 FP16-KV vs. FP8-KV quality gate | Over `/v1/chat/completions` with natural EOS, both `compiled_mem90_fp16kv` and `compiled_mem90_fp8kv` passed 12/12 prompts (8/8 objective math/code checks, 0 repetition loops, 12/12 natural EOS stops; FP8 p50 TPOT 10.9 ms, p50 E2E 1.00 s). Enabling Qwen3 thinking mode increased output tokens by 14.1×–16.5× and E2E latency by 12.6×–14.8× on the two math probes without changing correctness. [Quality comparison](results/vllm_optimization_suite/20261203_142347_149418/quality_comparison.json) |
| L4 FP8-KV output-length sweep | On the winning `compiled_mem90_fp8kv` config at 30 req/min (1,024-token prompt), 128, 192, and 256 output tokens all passed 150/150 (100%) with p95 E2E of 1.61 s, 2.88 s, and 5.68 s, p99 ITL of 12.3–59.0 ms, and peak KV usage of only 1.35%–4.21%. [Length sweep](results/vllm_optimization_suite/20261203_142347_149418/stage3a_output_length_sweep/comparison.csv) |
| L4 FP8-KV shared-prefix caching | On 60 bursty `/v1/chat/completions` requests (~1,959 input tokens), `--enable-prefix-caching` achieved a 99.45% hit rate, cutting p95 TTFT from 1,778 ms to 185 ms (9.6×), p95 E2E from 5.61 s to 3.89 s, max ITL stall from 373 ms to 38.4 ms (9.7×), peak KV usage from 12.3% to 3.25%, and waiting episodes from 6 to 0. [Prefix caching](results/vllm_optimization_suite/20261203_142347_149418/stage3b_prefix_caching/comparison.csv) |
| L4 capacity saturation (uncached mixed) | On the winning compiled FP8-KV config (`--max-num-seqs 64`, APC OFF), **60 req/min** sustained 120/120 (100%) qualifying (**3,541 qual reqs/GPU-hr**, \$0.282/1k @ \$1/hr, 151 tok/s, p95 TTFT 1.30 s, p95 E2E 10.33 s, 20.3% peak KV). Peak raw goodput reached **4,220/hr at 120 req/min** (\$0.237/1k, 288 tok/s, 62.5% qualifying); at **150 req/min**, KV cache hit 99.98% with 20 preemptions and 10.73 s p95 TTFT. [Capacity sweep](results/capacity_saturation_sweep/20261203_155838_635385/comparison.csv) |
| L4 capacity saturation (shared-prefix APC) | With `--enable-prefix-caching` ON (99.66% hit rate), one L4 sustained **240 req/min** at **480/480 (100%) qualifying** (**13,924 qual reqs/GPU-hr**, \$0.072/1k @ \$1/hr, **495.1 output tok/s**, p95 TTFT 196 ms, p95 E2E 6.63 s, max ITL 77 ms, 5.49% peak KV, 0 waiting, 0 preemptions). [TCO summary](results/capacity_saturation_sweep/20261203_155838_635385/tco_summary.json) |
| L4 tuned engine rematch (vLLM vs. SGLang) | With both engines tuned (CUDA graphs, FlashInfer, FP8 KV, max concurrency 64, prefix caching ON/OFF), **vLLM 0.19.1 beat SGLang 0.5.22 across all four high-load points**: uncached 60 rpm (100% vs. 87.5% qualifying, p95 E2E 10.08 s vs. 21.96 s), uncached 120 rpm (**4,220 vs. 3,261 qual reqs/hr, +29.4%**, p99 ITL 447 ms vs. 1,299 ms), shared-prefix 120 rpm (p95 E2E 4.46 s vs. 5.01 s, p99 ITL 48 ms vs. 129 ms), and shared-prefix 240 rpm (both 480/480 qualifying at ~498 tok/s, vLLM **p95 E2E 5.67 s vs. 9.84 s**, **p95 ITL 51.5 ms vs. 147.7 ms**, **84,480 vs. 75,012 KV tokens**, and 78 s vs. 96 s warm / 176 s vs. 634 s cold startup). [Tuned rematch](results/tuned_engine_rematch/20261203_174943_291842/comparison.csv) |
| L4 Phase 7 pilot stack live test | Full pilot stack (`vLLM 0.19.1` winning config + `gateway.server`) passed **7/7 automated live checks** on Colab L4: Bearer SHA-256 auth (`401`/`200`), default `enable_thinking=False` (122 ms TTFT, 559 ms SSE E2E), explicit `-thinking` opt-in (768 tokens, 8.12 s E2E), RPM rate limiting (`[200, 200, 429]`) & admin RBAC (`403`/`200`), 16-request concurrent streaming burst (**16/16 succeeded in 1.41 s**, p50/p95 TTFT 204/1,083 ms, p50/p95 E2E 0.81/1.40 s, 191.4 tok/s), and exact token/cost reconciliation between SQLite (`usage.db`) and Prometheus `/metrics` (21/21 HTTP 200 requests SLO-qualifying). [Pilot verification](results/pilot_stack_test/20261203_190123_535462/pilot_verification.json) |
| L4 lossless speculative decoding | On `Qwen3-30B-A3B-AWQ` (128-expert MoE) on L4, verifying extra draft tokens activates more experts per step: **`eagle3_k2/3/4`** (`AngelSlim/Qwen3-a3B_eagle3@266a50e`, 2.03–3.07 accepted tokens/step) slowed solo general decode (**85.5 vs. 93.2 tok/s** at `k=3`), barely lifted solo grounded decode (**101.7 vs. 91.3 tok/s**), but **improved concurrency 4 & 8** (`eagle3_k3`: **+20.3% per-user at c=4** to 59.0 tok/s, **+18.1% aggregate at c=8** to 323.9 vs. 274.2 tok/s) where base batches already activate most experts. Zero-VRAM **`ngram_k5`** (4.86 accepted tokens/step grounded) boosted solo grounded code editing by **+42.8% (130.3 tok/s avg; 230.7 tok/s peak on verbatim refactoring)** and c=4 per-user speed by **+30.7% (64.1 vs. 49.0 tok/s)**, at the cost of -20.6% on open-ended general solo prompts (74.0 tok/s). (`suffix` skipped; requires optional `arctic-inference==0.1.1`.) [Speculative sweep](results/speculative_decoding_l4/20261203_200739_564553/comparison.csv) |

SGLang initially failed while compiling its Marlin MoE kernel during startup warmup. Moving compilation ahead of startup let it pass the smoke test and finish the replay. The preparatory build took 316.77 seconds on the successful run. In the first optimization suite run (`20261203_114004_895160`), the two FP8 KV-cache arms failed because FlashInfer invoked `ninja` without `.venv-vllm/bin` on `PATH`; prepending `.venv-vllm/bin` to `PATH` resolved it cleanly in `20261203_142347_149418`.

### Next milestone

The single-L4 internal pilot stack (`vLLM 0.19.1` + `gateway/` + `monitoring/` + `infrastructure/`) is end-to-end verified on live GPU hardware and ready to deploy onto a rented Linux L4 server (\$0.70–\$0.80/hr: \$511–\$584/mo 24/7 or \$154–\$176/mo workdays). Optional next research milestones: **Dense `Qwen3-32B-AWQ` vs. MoE `Qwen3-30B-A3B-AWQ`** comparison on Colab A100 40 GB, or higher-tier GPU economics (L40S / A100 / H100).

## Start here

1. Open the project and read [the project instructions](AGENTS.md) and [the handoff](docs/HANDOFF.md).
2. Open the [baseline notebook](notebooks/01_Model_Inference_Baseline.ipynb) in standard Colab, select an L4 to reproduce the reported smoke test, and run all cells. Authorize the native Drive mount and confirm it has room for the roughly 16.8 GB checkpoint.
3. The notebook verifies the pinned checkpoint, creates an isolated vLLM environment, saves an architecture report, and sends one chat request. Check `results/model_inference_smoke/<run_id>/status.json` under the Drive experiment root. A completed run saves the model response, token counts and timing. See `docs/NEXT_EXPERIMENT.md` for the serving benchmark after the smoke test.
4. Run [the streamed benchmark notebook](notebooks/02_Streamed_Benchmark_L4.ipynb) on a Colab L4. It compares TTFT, time per output token, and aggregate output throughput at concurrency 1, 2, 4, 8, and 16, with 32 measured requests per level. Results are archived to Drive.
5. Run [the long-prompt benchmark notebook](notebooks/03_Long_Prompt_Benchmark_L4.ipynb) on the same L4 and checkpoint. It uses a 4,096-token code review prompt, 128 forced output tokens, and 32 measured requests at concurrency 1, 4, 8, and 16.
6. Run [the fixed-arrival-rate benchmark](notebooks/04_Open_Loop_Benchmark_L4.ipynb) to measure completions, latency, and queue growth at 18, 24, 30, and 33 offered requests per minute.
7. Run [the burst-arrival benchmark](notebooks/05_Burst_Benchmark_L4.ipynb) to compare evenly spaced requests and bursts of five at the same 30 requests per minute.
8. Run [the mixed replay notebook](notebooks/06_Mixed_Engine_Comparison_L4.ipynb) to compare vLLM and SGLang on latency and GPU cost per request that meets the configured targets.
9. Run [the vLLM optimization suite](notebooks/07_vLLM_Optimization_Suite_L4.ipynb) for the controlled L4 optimization ablation (CUDA graphs/compile, `0.90` GPU memory utilization, FP8 KV cache, chunked-prefill tuning), FP16-KV vs. FP8-KV quality & natural-EOS gate, and winning-config output-length and prefix-caching tests.
10. Run [the L4 capacity & cost saturation sweep](notebooks/08_Capacity_Saturation_Sweep_L4.ipynb) to find the true saturation ceiling, SLO goodput peak, and pilot TCO curve across 60–240 req/min on the winning compiled FP8-KV config.
11. Run [the tuned SGLang vs. vLLM high-load rematch](notebooks/09_Tuned_Engine_Rematch_L4.ipynb) to compare tuned SGLang 0.5.22 (CUDA graphs, FlashInfer, `fp8_e4m3` KV, RadixAttention) against tuned vLLM 0.19.1 at 60/120 uncached and 120/240 shared-prefix req/min.
12. Run [the Phase 7 pilot stack end-to-end test](notebooks/10_Pilot_Stack_Colab_Test.ipynb) on Colab L4 to verify the OpenAI-compatible gateway (`gateway/`), auth, rate limits, `enable_thinking` policy, SQLite metering, and Prometheus `/metrics` live against the winning vLLM server before deploying via `infrastructure/`.
13. Run [the L4 lossless speculative decoding benchmark](notebooks/11_Speculative_Decoding_L4.ipynb) to test whether native vLLM 0.19.1 `ngram`, `suffix`, and Apache-2.0 EAGLE-3 (`AngelSlim/Qwen3-a3B_eagle3@266a50e`) push solo and multi-user decode speed toward 200 tok/s per user on L4 without quality loss.

The baseline notebook uses the documented third-party AWQ variant `ELVISIO/Qwen3-30B-A3B-AWQ`. See [the handoff](docs/HANDOFF.md) for the checkpoint selection.

## Layout

- `benchmarks/`: hardware benchmark and architecture analysis scripts.
- `scripts/`: checkpoint manager and optional experiment archiver.
- `results/`: imported hardware results and aggregate serving measurements by run ID.
- `notebooks/`: self-contained Colab experiments.
- `docs/`: handoff, roadmap, next experiment, theory, sources.
- `economics/`: cost calculator.
- `engines/vllm/`: serving benchmarks bundled with the Colab notebooks.
- `gateway/`: zero-dependency OpenAI-compatible pilot gateway (Bearer SHA-256 auth, RPM/concurrency/daily-token quotas, default `enable_thinking=False` policy, SQLite usage/cost ledger, `/metrics`, and Colab verifier).
- `monitoring/`: Prometheus scrape config, SLO/KV alert rules, and Grafana dashboard JSON.
- `infrastructure/`: Linux L4 launcher (`serve_vllm_l4.sh`), Docker Compose stack, gateway Dockerfile, and systemd units.
- `engines/sglang/`, `optimizations/`, `kernels/`, `distributed/`: reserved for future development.

## Local checks

`python -m unittest discover -s tests -v` (CPU-only; no model downloads). Python 3.11+ recommended for the project scripts; backend requirements must be checked separately. Install `requirements-research.txt` only in the research environment as needed. GPU execution is not tested on the packaging machine.
