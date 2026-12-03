# Handoff from ChatGPT to Codex — 30 November 2026

This handoff records the November 30 starting point. See the [team report](../README.md#team-report) for completed measurements and the next experiment.

## Context and intent

The project develops inference-as-a-service infrastructure for research workloads and compares API costs with self-hosted serving. They have already studied inference fundamentals (quantization, speculative decoding, parallelism, caching, model architectures) and want hands-on implementation. They have backend and distributed systems experience; do not spend time on elementary FastAPI/Kubernetes lessons. They want models large enough for realistic inference challenges, not a 1.5B toy baseline.

The agreed experimental family is Qwen3-30B-A3B (MoE, 30.5B total/3.3B active as planning figures), Qwen3-32B (dense), and eventually Qwen3.5-35B-A3B (hybrid MoE). Start with 30B-class INT4 AWQ on A100 40GB, FP16 activations/cache initially. Benchmark one model first; compare architectures later. Quantization and backend choices need verification. The original repo ID `Qwen/Qwen3-30B-A3B-AWQ` could not be verified during this handoff. A publicly documented candidate `ELVISIO/Qwen3-30B-A3B-AWQ` is used in updated scripts; it is third-party, based on Qwen3-30B-A3B and reports ms-swift AWQ quantization. Review its files/model card and confirm runtime support. No checkpoint has been downloaded or verified on this machine.

## Chronology / decisions

- Initially proposed a small model on a remote RTX 3060, then user selected paid Colab compute and requested bigger models. Moved to 30B-class AWQ.
- Colab CLI provisioned `Inference-Test` A100-SXM4-40GB. Driver 580.82.07, CUDA 13.0, PyTorch 2.14.1+cu130, Python 3.13.16, BF16 true, FP8 dtype exists but no native FP8 Tensor Core acceleration. `nvcc` missing; precompiled packages can work without local compiler. Do not downgrade working PyTorch casually.
- Successful FP32/FP16/BF16 matrix multiplication. 8192x8192 GEMM, 50 iterations, 10 warmups: FP32 19.14 TFLOPS / 57.440 ms, FP16 264.67 / 4.154 ms, BF16 272.06 / 4.041 ms. 1 GiB buffer copy, 50 iterations: 1382.01 GB/s, 88.88% of nominal 1555 GB/s. Hardware results are imported, not rerun. Recomputed roofline ridge 191.51 FLOPs/byte. No measured LLM token throughput yet.
- User wanted experiment source and results saved automatically, so introduced timestamped source snapshots, logs, JSON/CSV/plots. GitHub for code/results, Drive for weights, local disk for fast load, GPU for inference.
- CLI `google.colab.drive.mount()` failed with missing `TBE_EPHEM_CREDS_ADDR`; discussed rclone and Drive OAuth, but user decided standard browser Colab with native Drive mount instead. No need for custom Google API setup now. New notebook runtime may have a different GPU. Previous CLI files must be backed up before terminating if still available.
- User requested an actual `.ipynb` instead of copy/paste. Original file included; updated self-contained notebook is the intended entry point. User now moves project to Codex on Windows. No access to their PC or private repo was assumed.

## Immediate next action

Open updated notebook in Colab, mount Drive, verify GPU/quota, resolve/pin model revision, download or restore checkpoint and save architecture results. Then inspect engine compatibility and run a real single request. Do not repeat basic microbenchmarks unless comparing new hardware. See `NEXT_EXPERIMENT.md`.

## Open questions / blockers

- Whether current browser notebook has A100 40GB or a different GPU, and how much Drive quota is available.
- Whether existing CLI artifacts were pushed to GitHub; repository URL/auth not provided for this project.
- Exact model checkpoint revision and quantization config; AWQ MoE kernel compatibility in chosen engine.
- No GPU runtime validation of the packaged scripts, no model serving measurements, no quality/SLO thresholds, no real deployment rental pricing yet.
