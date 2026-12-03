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

## vLLM output-length sweep

Run [`07_Output_Length_Sweep_L4.ipynb`](../notebooks/07_Output_Length_Sweep_L4.ipynb) on a Colab L4. It uses the exact 1,024-token prompt from the completed mixed replay and one vLLM 0.19.1 server. It serves 150 evenly spaced requests over five minutes per output length. Each level warms up with two requests and forces 128, 192, or 256 output tokens. The level finishes draining before the next one starts.

Results go to `MyDrive/inference-lab/results/output_length_benchmark/<run_id>/`. The comparison saves TTFT, TPOT, completion latency, throughput, and GPU cost per qualifying request. The default targets are 2 seconds to first token and 15 seconds to completion. Cost includes the arrival window and drain and excludes startup and warmup. Set the hourly rate in the notebook or use the normalized cost at $1 per GPU-hour. `sample_answers.json` saves the first, middle, and last successful measured answers at each length.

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
