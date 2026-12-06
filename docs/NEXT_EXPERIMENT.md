# First model request and serving benchmark

Run `notebooks/01_Model_Inference_Baseline.ipynb` in standard Colab with a GPU and native Drive mount. The notebook uses [ELVISIO's Apache-2.0 checkpoint at revision `834359b`](https://huggingface.co/ELVISIO/Qwen3-30B-A3B-AWQ/tree/834359b0faf39073052b60d5775f1134cd2ed494) and [vLLM 0.19.1](https://docs.vllm.ai/en/v0.19.1/getting_started/installation/gpu/) for the first request. The model card reports Transformers and vLLM compatibility, and vLLM documents an [AWQ path for fused MoE layers](https://docs.vllm.ai/en/v0.19.1/api/vllm/model_executor/layers/quantization/awq/). Use the smoke test's startup log to confirm the selected kernel on the actual GPU.

The December 1 smoke test succeeded in Colab on an NVIDIA L4 with vLLM 0.19.1, AWQ Marlin, FlashAttention 2, FP16 activations and KV cache, and a 4,096-token context limit. The server was ready after 90.05 seconds. The single eager-mode request took 4.998 seconds end to end and returned 29 output tokens from a 26-token prompt. The server reported 15.69 GiB for model loading and 2.84 GiB available for KV cache. The device reported 19,396 MiB in use at readiness. See the [smoke-test measurements](../results/model_inference_smoke/20261201_085454_014269/results.json).

## Serving benchmark

Run [`02_Streamed_Benchmark_L4.ipynb`](../notebooks/02_Streamed_Benchmark_L4.ipynb) on a Colab L4. It keeps the verified checkpoint, vLLM release, eager execution, 4,096-token context, and disabled prefix caching. One server with `--max-num-seqs 16` serves concurrency 1, 2, 4, 8, and 16. Use concurrency 1 from the same sweep for comparisons. The [earlier 1, 2, and 4 sweep](../results/streamed_benchmark/20261201_232726_110880/comparison.csv) used a four-sequence limit and 10 measured requests per level.

Each level uses the same fixed prompt and 128 forced output tokens. It runs twice as many warmup requests as concurrent slots, then 32 measured requests. A worker sends its next request when its current stream completes. All five concurrency levels divide 32 evenly, which reduces the effect of the final drain. Requests can still finish at different times.

The run saves `comparison.csv`, `summary.json`, and `metrics.png` under `MyDrive/inference-lab/results/streamed_benchmark/<run_id>/`, along with the exact server command, request payload, engine environment, revision, source, GPU snapshots, and logs. Each concurrency subfolder contains its own `summary.json`, `requests.csv`, and `stream_events.jsonl`. The request CSV includes dispatch and completion offsets for verifying overlap.

TTFT ends at the first streamed event with output token IDs. TPOT divides the time from first to last token arrival by the number of output tokens after the first. Aggregate throughput for each completed level divides its measured output tokens by the wall time from the first dispatch to the final stream completion, including the final requests as the queue drains. All three metrics exclude warmups. The comparison uses each level's recorded p50 and p95 for latency and reports the throughput ratio relative to concurrency 1.

## Long-prompt benchmark

Run [`03_Long_Prompt_Benchmark_L4.ipynb`](../notebooks/03_Long_Prompt_Benchmark_L4.ipynb) on a Colab L4. It uses the same checkpoint and a fixed code review task built from archived project source. vLLM counts the prompt after chat formatting. The benchmark requires 4,096 input tokens and 128 output tokens reported by the server on every measured request. It sets a 4,224-token context limit, uses concurrency 1, 4, 8, and 16, and keeps 32 measured requests per level. The run saves the same latency and throughput comparisons under `MyDrive/inference-lab/results/long_prompt_benchmark/<run_id>/`.

The [44-token sweep](../results/streamed_benchmark/20261201_235144_742525/comparison.csv) recorded a GPU KV cache capacity of 31,024 tokens. At that capacity, eight fully populated 4,224-token sequences would require 33,792 cache slots. The 8- and 16-request levels test how the scheduler handles that pressure. Compare observed TTFT, throughput, and any scheduler preemptions in the new run.

## Fixed-arrival-rate benchmark

Run [`04_Open_Loop_Benchmark_L4.ipynb`](../notebooks/04_Open_Loop_Benchmark_L4.ipynb) on a Colab L4. It sends the exact request from the [4,096-token benchmark](../results/long_prompt_benchmark/20261202_002638_210725/comparison.csv), with the same pinned checkpoint, 128 output tokens, and 16-sequence server cap. Each level runs eight warmups, drains them, and then schedules requests at 18, 24, 30, or 33 per minute for 120 seconds. Each arrival is scheduled independently of prior completions.

`comparison.csv` separates departures during the arrival window from requests that finish during drain. It includes completions per minute in the second half, p95 TTFT and time per output token, output tokens streamed during the arrival window, and the sampled change in mean waiting requests between halves. Latency summaries include all successfully completed measured requests, including those that finish during drain. Each rate folder has `queue_samples.csv`, request timings, and raw stream events. Results are saved under `MyDrive/inference-lab/results/open_loop_benchmark/<run_id>/`.

Use the measured departure rate and queue growth to identify sustainable traffic at each latency level. Apply the service's latency target and GPU pricing to those measurements when sizing and pricing capacity. The benchmark uses [vLLM 0.19.1 scheduler and KV-cache gauges](https://docs.vllm.ai/en/v0.19.1/usage/metrics/#general-metrics).

## Burst-arrival benchmark

Run [`05_Burst_Benchmark_L4.ipynb`](../notebooks/05_Burst_Benchmark_L4.ipynb) on the same L4. It replays the exact 4,096-input / 128-output-token request and compares one arrival every two seconds with five arrivals every ten seconds. Both profiles send 150 measured requests over five minutes with identical warmups and server settings. Archive the results under `MyDrive/inference-lab/results/burst_benchmark/<run_id>/`.

`comparison.csv` compares p95 TTFT, p95 end-to-end latency, completed requests per minute, and peak sampled scheduler queue depth. Queue samples are taken about every 0.5 seconds. A sampled waiting episode starts at the first positive sample and clears at the next zero sample, including during drain when necessary. Each profile exports those episodes in `queue_episodes.json`, with null clear times when clearance was unobserved.

## Mixed replay and engine comparison

Run [`06_Mixed_Engine_Comparison_L4.ipynb`](../notebooks/06_Mixed_Engine_Comparison_L4.ipynb) on one Colab L4. It first probes SGLang 0.5.22 with CUDA and the pinned AWQ Marlin config, then runs verification completions before measuring either engine. Both engines serve the same revision with FP16 activations and KV cache, prefix reuse disabled, eager execution, and a 16-sequence limit. The command and GPU snapshots record each engine's configuration. SGLang uses Triton attention and a KV pool capped to the 31,008-token capacity measured in the preceding vLLM run. The released code includes [Qwen3 MoE](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/models/qwen3_moe.py) and [AWQ Marlin for CUDA MoE](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/layers/quantization/awq/awq.py). Colab logs and smoke responses establish runtime compatibility.

The five-minute synthetic trace schedules 150 requests at 30 per minute on each engine. It alternates evenly spaced arrivals with five-request bursts. The mix is 40% 44-input / 64-output, 40% 1,024-input / 256-output, and 20% 4,096-input / 128-output. Both engines receive identical pretokenized prompts through `/v1/completions`, so timings exclude text input tokenization and chat formatting. Warmup samples save decoded text for review.

The editable example targets are 2 s to first token and 15 s to finish the request. A request qualifies when it succeeds and meets both. `comparison.csv` reports latency, the share that qualifies, qualifying requests per GPU-hour, and GPU cost per qualifying request. The cost formula divides the GPU hourly rate by qualifying requests per GPU-hour. The measured denominator includes drain, and excludes setup and warmup. With the hourly rate unset, the notebook reports a normalized cost at $1 per GPU-hour and leaves the configured-rate cost blank. Results go under `MyDrive/inference-lab/results/mixed_engine_comparison/<run_id>/`.

## vLLM optimization suite and winner validation

Run [`07_vLLM_Optimization_Suite_L4.ipynb`](../notebooks/07_vLLM_Optimization_Suite_L4.ipynb) on a Colab L4. It bundles four stages into one toggleable notebook (syncing to Drive after every arm and stage under `MyDrive/inference-lab/results/vllm_optimization_suite/<run_id>/`):

1. **Controlled vLLM ablation** on the exact 150-request, 5-minute mixed trace from `06`, changing one setting per arm: removing `--enforce-eager` (enabling CUDA graphs and `torch.compile`), raising `--gpu-memory-utilization` to `0.90`, enabling `--kv-cache-dtype fp8` (native on Ada Lovelace SM 8.9), and tuning `--max-num-batched-tokens 1024` with `--max-num-seqs 32`. Each arm captures TTFT, TPOT, pooled inter-token latency (p50/p95/p99/max ITL), KV cache token capacity, sampled queue/KV gauges, preemptions, and GPU cost vs. the archived `06` eager baseline (or an optional in-session eager baseline).
2. **Quality & natural-EOS gate** running inline on the FP16-KV and FP8-KV servers over `/v1/chat/completions` (`ignore_eos=False`, 12 math/coding/research prompts plus 2 `enable_thinking=True` probes) to verify FP8-KV output fidelity, check for repetition loops, and measure natural output lengths and thinking-mode cost multipliers.
3. **Output-length sweep (Stage 3a)** on the winning configuration: 128, 192, and 256 forced output tokens on the archived 1,024-token prompt at 30 requests/min, saving `comparison.csv`, `sample_answers.json`, and `metrics.png`.
4. **Shared-prefix caching test (Stage 3b)** on the winning configuration: 60 bursty `/v1/chat/completions` requests sharing a ~2k-token codebase review prefix with `--no-enable-prefix-caching` vs. `--enable-prefix-caching`, reporting TTFT, ITL, E2E, goodput, and prefix cache hit rate.

## High-load capacity & cost saturation sweep

Run [`08_Capacity_Saturation_Sweep_L4.ipynb`](../notebooks/08_Capacity_Saturation_Sweep_L4.ipynb) on a Colab L4 (~25–32 min total). It pins the winning compiled FP8-KV vLLM 0.19.1 configuration (`--gpu-memory-utilization 0.90`, `--kv-cache-dtype fp8`, `--max-num-seqs 64`) and measures two saturation curves (syncing to Drive after every rate under `MyDrive/inference-lab/results/capacity_saturation_sweep/<run_id>/`):

1. **Mode A — Uncached mixed bursts (`--no-enable-prefix-caching`):** sweeps **60, 90, 120, 150 req/min** (120 s/level; exact `06` 40/40/20 short/medium/long mix with 5-request bursts) to establish the worst-case capacity floor.
2. **Mode B — Shared-prefix bursts (`--enable-prefix-caching`):** sweeps **60, 90, 120, 150, 180, 240 req/min** (120 s/level; ~2k-token shared codebase context + 10 unique follow-up questions over `/v1/chat/completions`) to establish realistic research-team capacity with APC enabled.

Both modes stop early if qualifying share drops below 25% or request failures exceed 20%. Results include `comparison.csv`, `metrics.png`, and `tco_summary.json` (derived cost per 1,000 qualifying requests and per 1M output tokens across `$0.70`–`$1.00`/GPU-hr and 10%–100% team utilization).

## Tuned SGLang vs. vLLM high-load rematch

Run [`09_Tuned_Engine_Rematch_L4.ipynb`](../notebooks/09_Tuned_Engine_Rematch_L4.ipynb) on a Colab L4 (~35–42 min total). It compares tuned **SGLang 0.5.22** (CUDA graphs enabled, `--attention-backend flashinfer`, `--kv-cache-dtype fp8_e4m3`, `--mem-fraction-static 0.88`, `--max-running-requests 64`, RadixAttention) against tuned **vLLM 0.19.1** (compiled + CUDA graphs, `--kv-cache-dtype fp8`, `--gpu-memory-utilization 0.90`, `--max-num-seqs 64`, APC) at Notebook 08's high-load knees: **60 & 120 req/min** uncached mixed bursts and **120 & 240 req/min** shared-prefix bursts (10 pretokenized 2,250-token prompts with 91.0% shared prefix overlap over `/v1/completions`). Results save incrementally under `MyDrive/inference-lab/results/tuned_engine_rematch/<run_id>/`.

## Lossless speculative decoding on L4

Run [`11_Speculative_Decoding_L4.ipynb`](../notebooks/11_Speculative_Decoding_L4.ipynb) on a Colab L4 (~22–28 min total). On top of the winning compiled FP8-KV + APC vLLM 0.19.1 pilot server, it benchmarks `baseline`, `ngram` (`k=3, 5`), `suffix`, and Apache-2.0 **EAGLE-3** (`AngelSlim/Qwen3-a3B_eagle3@266a50ea8c9dbedb729d7c18a98dd79f5b39b5c2`, `k=2, 3, 4`) across both general math/tech prompts and grounded code-editing/extraction prompts at concurrency 1, 2, 4, and 8, recording per-user decode tok/s, aggregate tok/s, acceptance length from `/metrics`, and greedy lossless exact-match agreement against baseline. Results save under `MyDrive/inference-lab/results/speculative_decoding_l4/<run_id>/`.

## Phase 5: L4 CUDA kernel profiler & backend ablation (Track A)

Run [`12_Kernel_Profiler_L4.ipynb`](../notebooks/12_Kernel_Profiler_L4.ipynb) on a Colab L4 (~18–25 min total). Stage 1 launches the pinned compiled FP8-KV + APC server with `--profiler-config` (`torch`) and captures `/start_profile` / `/stop_profile` Kineto traces for solo decode (`c=1`), batched decode (`c=8`), and cold ~4k prefill, automatically parsing GPU kernel share by category (`moe_awq_marlin_gemm`, `dense_linear_gemm`, `attention_kv_cache`, `moe_routing_permute`, `norm_rope_elementwise`, `memcpy`) and inspecting `server.log` for default MoE config fallbacks. Stage 2 ablates `TRITON_ATTN` (FP8 KV), `FULL_AND_PIECEWISE` CUDA graphs, `max_num_batched_tokens=2048`, and `FLASH_ATTN` (FP16 KV control) one variable at a time. Results save under `MyDrive/inference-lab/results/kernel_profiler_l4/<run_id>/`.

## Long-context (8k/16k), native CPU KV offload & 24-task quality suite (Track C)

Run [`13_Long_Context_Quality_L4.ipynb`](../notebooks/13_Long_Context_Quality_L4.ipynb) on a Colab L4 (~25–35 min total) with `--max-model-len 16896`. Stage 1 measures cold prefill, APC warm hit, concurrent decode, and needle recall at 4k, 8k, and 16k tokens on the 85k FP8 KV pool. Stage 2 forces GPU KV eviction across 12 distinct ~8k documents (~96k tokens > 85k GPU pool) and compares re-query TTFT between GPU-only APC and native host-RAM KV offloading (`--kv-offloading-backend native --kv-offloading-size 8`). Stage 3 runs a 24-task deterministic quality suite (8 executable Python coding tests, 8 math/systems problems, 4 strict JSON schema checks, 4 8k/16k NIAH tests) on both FP8 KV and FP16 KV. Results save under `MyDrive/inference-lab/results/long_context_quality_l4/<run_id>/`.

## Phase 6: Colab A100 MoE + EAGLE-3 vs. Dense Qwen3-32B-AWQ (Track B)

Run [`14_A100_MoE_vs_Dense_Benchmark.ipynb`](../notebooks/14_A100_MoE_vs_Dense_Benchmark.ipynb) on a Colab **NVIDIA A100 (40 GB or 80 GB)** (~30–40 min total). Uses `--kv-cache-dtype auto` (FP16 KV cache, since Ampere SM 8.0 has no native FP8 Tensor Cores) to compare: (1) `ELVISIO/Qwen3-30B-A3B-AWQ@834359b` MoE baseline at concurrency 1/2/4/8/16, (2) MoE + Apache-2.0 EAGLE-3 (`AngelSlim/Qwen3-a3B_eagle3@266a50e`, `k=2, 3, 4`) on A100's 1,382 GB/s HBM2e, and (3) official Apache-2.0 Dense `Qwen/Qwen3-32B-AWQ@0499c3a` (4 shards, 18.0 GiB, AWQ INT4) across the same prompts and 20-task coding/math/JSON quality suite, plus L4 vs. A100 `$/1M output tokens` unit-cost comparison. Results save under `MyDrive/inference-lab/results/a100_architecture_benchmark/<run_id>/`.

## Qwen4-35B-A3B L4 head-to-head evaluation (PLE CPU offload + built-in MTP)

Run [`15_Qwen4_35B_A3B_L4_Benchmark.ipynb`](../notebooks/15_Qwen4_35B_A3B_L4_Benchmark.ipynb) on a Colab **NVIDIA L4 (24 GB)** (~20–30 min including download). Installs prebuilt official `ggml-org/llama.cpp` **`b12977` (v1.1.1)** CUDA 12.8 binaries into an isolated directory (leaving Colab PyTorch untouched), downloads & SHA-256-verifies only the two `UD-IQ4_XS` shards from `unsloth/Qwen4-35B-A3B-GGUF@85a51187d937d87d799be9a10fa30732ee31432c` (Apache-2.0: 20.52 GB MoE backbone in VRAM + 11.52 GB PLE/Engram table in host RAM via `-ot per_layer_token_embd=CPU`), and benchmarks `base` vs. built-in MTP (`k=2, 4`) on the exact Notebook 11 solo/grounded/c=2/4/8 workloads, 8k/16k long-context probes, and Notebook 13's 24-task deterministic quality suite. Results save under `MyDrive/inference-lab/results/qwen4_35b_a3b_l4/<run_id>/`.

## Custom vLLM Qwen4-35B-A3B on 1× L4 (Path 1 / Path 2 / Path 3)

Run [`16_Qwen4_35B_A3B_Custom_vLLM_L4.ipynb`](../notebooks/16_Qwen4_35B_A3B_Custom_vLLM_L4.ipynb) on a Colab **NVIDIA L4 (24 GB)** (`MODE = 'path1_custom_l4'`, default) or **A100 40 GB** (`MODE = 'path2_tech2wild_a100'`). Creates an isolated `.venv-vllm-qwen4` using today's `wheels.vllm.ai/nightly` build with Day-0 `Qwen4MoeForConditionalGeneration` support (keeping `.venv-vllm` and Colab PyTorch untouched). In Path 1, [`scripts/quantize_qwen4_l4.py`](../scripts/quantize_qwen4_l4.py) streams official `Qwen/Qwen4-35B-A3B-FP8@4d35041` one ~1.8 GB shard at a time into a ~18.74 GiB GPU W4A16-g128 (`compressed-tensors` `pack-quantized`) + 19.1 GiB FP8-PLE checkpoint, then benchmarks `vllm_qwen4_base`, `vllm_qwen4_mtp1`, and `vllm_qwen4_mtp2` with `--engram-config.disk_offload true`, `--kv-cache-dtype fp8`, `--enable-prefix-caching`, and `--language-model-only` on the exact Notebook 11/13/15 workloads. Results save under `MyDrive/inference-lab/results/qwen4_vllm_<mode>/<run_id>/`.

## Later concurrency sweeps

1. Start the loopback server with the reviewed model path and engine configuration from `server_command.json`. Set `MPLBACKEND=Agg` for the vLLM CLI in Colab's isolated environment. Use the served model name and port from the command when running the benchmark. Record any changes to the server's sequence limit.
2. Check the installed release's `vllm bench serve --help`. Example for a server on port 8000:

```sh
MPLBACKEND=Agg vllm bench serve --model "$MODEL_PATH" --served-model-name qwen3-30b-a3b-awq \
  --backend vllm --endpoint /v1/completions --host 127.0.0.1 --port 8000 \
  --dataset-name random --random-input-len 1024 --random-output-len 128 \
  --num-prompts 16 --max-concurrency 1 --request-rate inf --ignore-eos \
  --save-result --result-dir "$RUN_DIR"
```

This is a documented CLI example. Verify flags against the installed release. For later workloads, capture exact commands, server configuration, JSON, logs, env, and actual token counts. Use explicit warmups and repeated trials. For prefix caching, use a repeated-prefix workload.

3. Measure prefill via model forward instrumentation. Client TTFT includes scheduling and transport. Compute TPOT as (end-to-end time − TTFT)/(output tokens − 1) for outputs longer than one token, and report ITL per streamed token if identifiable. Report aggregate output throughput as all generated tokens divided by wall-clock benchmark duration. Record stop/EOS handling and thinking tokens.
4. Use the archived A100 hardware measurements for analytical comparisons. Measure quality, and report failed requests, SLO goodput, and costs.
