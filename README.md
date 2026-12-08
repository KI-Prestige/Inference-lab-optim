# Inference Lab

A self-hosted LLM inference pilot for research workloads. The stack combines vLLM, an OpenAI-compatible gateway, and Prometheus monitoring.

## At a glance

- **L4 pilot** — Tuned Qwen3 serving passed live checks for streaming, authentication, quotas, and metering.
- **GPU benchmarks** — Qwen4 was measured on the L4, A100-80GB, and G4 Blackwell.

## Team report

The [pilot report](docs/PILOT_REPORT.md) contains the benchmark tables, the MTP memory A/B check, the Humming SM120 vs. NVFP4 comparison, and the cost assumptions. [Archived measurements](results/) are grouped by experiment and run ID.

## Start here

| I want to… | Open |
|---|---|
| Find a benchmark notebook and its results | [Benchmark index](docs/PILOT_REPORT.md#benchmark-index) |
| Reproduce the first L4 model request | [Colab smoke test](notebooks/01_Model_Inference_Baseline.ipynb) |
| Set up the pilot service | [Deployment checklist](infrastructure/DEPLOY_CHECKLIST.md) and [gateway guide](gateway/README.md) |

For the smoke test, select an NVIDIA L4 in Colab and run all cells. Authorize the Google Drive mount for the checkpoint and run artifacts. See the [experiment guide](docs/NEXT_EXPERIMENT.md) for the serving benchmarks that follow.

## Local checks

Run the CPU-only tests with Python 3.11 or later.

```sh
python -m unittest discover -s tests -v
```
