# Engineering roadmap

Proposed order, not a fixed deadline.

| Phase | Work | Exit criteria |
|---|---|---|
| 0 Hardware | A100 GEMM/copy benchmark, empirical roofline | Existing measured values archived |
| 1 Checkpoint and architecture | Pin AWQ revision, Drive backup, config/KV cache analysis | Verified local checkpoint and saved architecture report |
| 2 Native/runtime baseline | AWQ-compatible Transformers if feasible; otherwise clearly labeled vLLM baseline; prefill/decode separation, TTFT/TPOT | Real single-request measurements and repeatable scripts |
| 3 Engine comparison | vLLM vs SGLang, same checkpoint and settings where supported | Matched workload, latency/throughput/VRAM and quality report |
| 4 Optimization | INT4/INT8/BF16 where hardware allows; batching, prefix caching, chunked prefill, graphs, speculative decoding | Individual controlled changes and quality/SLO validation |
| 5 Low-level | Profiling, memory traffic, attention/GEMM/MoE kernels, Triton, simplified runtime | Measured bottlenecks and reproducible profiles |
| 6 Distributed | Rent GPUs only if justified; tensor/data/expert/pipeline parallelism, disaggregation where useful | Measured scale efficiency and cost |
| 7 Service | OpenAI-compatible gateway, model registry, routing, auth, metering, observability, autoscaling, quotas | Internal MVP with reliability/latency/cost targets |

Experiment workload: input tokens 128/512/1024/2048/4096/8192 (extend as appropriate), output 128/256/512, concurrency 1/2/4/8/16/32 up to saturation. Start with a small smoke test, not the full Cartesian product. Benchmark open-loop arrival rate separately from fixed concurrency. Record TTFT, TPOT, ITL, E2E, aggregate output tok/s, input tok/s, req/s, goodput, percentiles, GPU memory, utilization, errors, costs and quality. Record warmup, seeds, model revision, software versions, actual tokens, prefix reuse, graph mode and cache dtype. Use real workloads as well as synthetic fixed-length tests. Do not present estimated numbers as benchmarks.

Architecture target: clients → authenticated OpenAI-compatible gateway (rate limits and usage) → model router/load balancer → engine replicas (vLLM/SGLang) → scheduler/cache/executor/kernels → GPU servers. Observability and cost accounting across layers. Colab is not a persistent production server.
