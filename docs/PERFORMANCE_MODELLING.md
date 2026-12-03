# Performance modelling notes

Weight-only ideal memory: P × bits / 8 bytes; conversion to GiB divides by 2^30. All MoE weights generally must reside somewhere, not only active experts. For 30.5B total and uniform INT4: 15.25 decimal GB, about 14.2 GiB, excluding metadata, unquantized layers, activations and cache. Actual checkpoint size matters.

Conventional GQA FP16 KV payload/token/sequence = 2 × layers × KV heads × head dimension × 2 bytes. Multiply by cached sequence lengths (including generated tokens). Excludes allocation overhead; not valid unchanged for hybrid recurrent attention or MLA.

Empirical FP16 roofline: min(264.67 TFLOPS, 1.38201 TB/s × arithmetic intensity). Ridge ≈191.51 FLOPs/byte. Large GEMM and copy microbenchmarks are proxies, not guaranteed model ceilings. Approximate compute work = 2 × active parameters per token, excluding attention and other operations; 3.3B gives 6.6 GFLOPs/token, compute-only reference ≈40,102 tokens/s. Idealized uniform INT4 active weight traffic 1.65 GB/token, giving ≈837.58 tokens/s from measured bandwidth; not a predicted or strict universal bound because actual kernels reuse weights, access metadata, and differ from these assumptions. Batch size and expert reuse change traffic.

Cost per million output tokens = hourly total GPU cost × 1e6 / (3600 × sustained aggregate output tokens/s). Adjust for actual billable idle time, workload and prompt mix. Include other infrastructure costs separately; compare API input/output charges and cache discounts, not just output price. Previous scenario used $6.72/hr cluster total (e.g. 30 tok/s ≈ $62.22/M, 1000 tok/s ≈ $1.87/M, 10000 tok/s ≈ $0.19/M); historical scenario, not a verified rental quote. At 600 tok/s cost ≈ $3.11/M before idle or other charges.
