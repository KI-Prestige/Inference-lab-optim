# Inference Lab

Research and development for a reliable, cost-efficient inference-as-a-service business. The first workload is interactive research assistance. Experiments run in Google Colab, with checkpoint and run archives in Google Drive and reproducible code and aggregate measurements in GitHub.

## Team report

Updated 3 December 2026.

**vLLM is the baseline for the L4 pilot.** vLLM 0.19.1 and SGLang 0.5.22 both served the pinned Qwen3-30B-A3B AWQ checkpoint on one NVIDIA L4 and completed 150 requests each. The five-minute replay mixed short, medium, and long prompts with steady arrivals and bursts at an average of 30 requests per minute. [Mixed replay measurements](results/mixed_engine_comparison/20261202_232344_002586/summary.json)

| Mixed replay metric | SGLang | vLLM |
|---|---:|---:|
| p95 time to first token | 1.38 s | 1.27 s |
| p95 time per output token | 120.7 ms | 72.1 ms |
| p95 completion latency | 29.72 s | 17.17 s |
| Aggregate output tokens per second | 72.8 | 75.1 |
| Requests meeting both latency targets | 82 of 150 | 90 of 150 |
| Qualifying requests per GPU-hour | 933 | 1,057 |
| GPU cost per 1,000 qualifying requests at $1/GPU-hour | $1.072 | $0.946 |

A request qualified if it started streaming within 2 seconds and finished within 15 seconds. vLLM delivered 13.3% more qualifying requests per GPU-hour at an 11.7% lower normalized cost per qualifying request. On vLLM, the 60 requests forced to generate 256 tokens took 16.1–17.3 seconds. The other 90 met both targets. Rescoring the same trace at an 18-second completion target qualifies all 150 vLLM requests and yields $0.568 per 1,000 at the same normalized rate.

GPU cost divides arrival-window and drain time at the configured hourly rate by qualifying completions. The benchmark excludes setup and warmup from that calculation. Use the actual provider rate, billable idle time, and infrastructure costs when evaluating a pilot. These measurements are from one synthetic replay per engine. Production capacity and answer quality still need validation on representative requests.

### What led to the engine comparison

| Experiment | Measured result |
|---|---|
| A100 hardware baseline | The archived SSH run covers FP16 GEMM, bandwidth, and roofline. [A100 results](https://github.com/Th3Samaritan/Inference-lab/blob/ed249051ee9c72cb503d27ef4b72628956c14bdf/results/hardware_baseline/20261129_035204_105826/results.json) |
| L4 checkpoint smoke test | vLLM loaded the pinned AWQ checkpoint and returned a 29-token answer in 5.0 s. [Smoke test](results/model_inference_smoke/20261201_085454_014269/results.json) |
| L4 short-prompt concurrency | At 44 input tokens, aggregate throughput rose from 17.5 tokens/s at concurrency 1 to 265.3 at 16. [Sweep](results/streamed_benchmark/20261201_235144_742525/comparison.csv) |
| L4 long-prompt concurrency | At 4,096 input tokens, throughput stayed near 66 tokens/s from concurrency 8 to 16 while median first-token latency rose from 2.54 s to 15.88 s. [Sweep](results/long_prompt_benchmark/20261202_002638_210725/comparison.csv) |
| L4 steady arrivals | At 33 offered requests/min, the second half completed 33/min, with 0.96 s p95 first-token latency and zero waiting requests in the queue samples. [Rate sweep](results/open_loop_benchmark/20261202_010725_981301/comparison.csv) |
| L4 burst arrivals | At 30 requests/min, groups of five raised p95 first-token latency from 0.96 s to 6.70 s. The share starting within 2 s fell from 100% to 40%. [Burst replay](results/burst_benchmark/20261202_212512_933968/comparison.csv) |

SGLang initially failed while compiling its Marlin MoE kernel during startup warmup. Moving compilation ahead of startup let it pass the smoke test and finish the replay. The preparatory build took 316.77 seconds on the successful run.

### Next measurement

Run the [vLLM output-length sweep](notebooks/07_Output_Length_Sweep_L4.ipynb). It tests 128, 192, and 256 output tokens on the exact same 1,024-token prompt, with 150 steadily paced requests per length at 30 requests/min. Compare the 2-second and 15-second pass rates, cost per qualifying request, and sample answers. The notebook passed local validation and awaits its Colab run. Use that result to select a pilot completion target and answer length, then replay representative traffic at increasing load.

## Start here

1. Open the project and read [the project instructions](AGENTS.md) and [the handoff](docs/HANDOFF.md).
2. Open the [baseline notebook](notebooks/01_Model_Inference_Baseline.ipynb) in standard Colab, select an L4 to reproduce the reported smoke test, and run all cells. Authorize the native Drive mount and confirm it has room for the roughly 16.8 GB checkpoint.
3. The notebook verifies the pinned checkpoint, creates an isolated vLLM environment, saves an architecture report, and sends one chat request. Check `results/model_inference_smoke/<run_id>/status.json` under the Drive experiment root. A completed run saves the model response, token counts and timing. See `docs/NEXT_EXPERIMENT.md` for the serving benchmark after the smoke test.
4. Run [the streamed benchmark notebook](notebooks/02_Streamed_Benchmark_L4.ipynb) on a Colab L4. It compares TTFT, time per output token, and aggregate output throughput at concurrency 1, 2, 4, 8, and 16, with 32 measured requests per level. Results are archived to Drive.
5. Run [the long-prompt benchmark notebook](notebooks/03_Long_Prompt_Benchmark_L4.ipynb) on the same L4 and checkpoint. It uses a 4,096-token code review prompt, 128 forced output tokens, and 32 measured requests at concurrency 1, 4, 8, and 16.
6. Run [the fixed-arrival-rate benchmark](notebooks/04_Open_Loop_Benchmark_L4.ipynb) to measure completions, latency, and queue growth at 18, 24, 30, and 33 offered requests per minute.
7. Run [the burst-arrival benchmark](notebooks/05_Burst_Benchmark_L4.ipynb) to compare evenly spaced requests and bursts of five at the same 30 requests per minute.
8. Run [the mixed replay notebook](notebooks/06_Mixed_Engine_Comparison_L4.ipynb) to compare vLLM and SGLang on latency and GPU cost per request that meets the configured targets.
9. Run [the vLLM output-length sweep](notebooks/07_Output_Length_Sweep_L4.ipynb) for 128, 192, and 256 output tokens at 30 requests per minute.

The baseline notebook uses the documented third-party AWQ variant `ELVISIO/Qwen3-30B-A3B-AWQ`. See [the handoff](docs/HANDOFF.md) for the checkpoint selection.

## Layout

- `benchmarks/`: hardware benchmark and architecture analysis scripts.
- `scripts/`: checkpoint manager and optional experiment archiver.
- `results/`: imported hardware results and aggregate serving measurements by run ID.
- `notebooks/`: self-contained Colab experiments.
- `docs/`: handoff, roadmap, next experiment, theory, sources.
- `economics/`: cost calculator.
- `engines/vllm/`: serving benchmarks bundled with the Colab notebooks.
- `engines/sglang/`, `optimizations/`, `kernels/`, `distributed/`, `gateway/`, `monitoring/`, `infrastructure/`: reserved for future development.

## Local checks

`python -m unittest discover -s tests -v` (CPU-only; no model downloads). Python 3.11+ recommended for the project scripts; backend requirements must be checked separately. Install `requirements-research.txt` only in the research environment as needed. GPU execution is not tested on the packaging machine.
