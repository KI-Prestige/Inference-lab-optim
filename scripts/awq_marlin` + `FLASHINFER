# Inference-lab-optim

Targeted L4 inference optimization notes and experiments built on top of `ELVISIO/Qwen3-30B-A3B-AWQ` (`rev 834359b0faf39073052b60d5775f1134cd2ed494`) using vLLM (`v0.35.0`).

## Improvements
- **`awq_marlin` + `FLASHINFER` FP8 KV Cache (`dtype="float16"`) + `enable_thinking=False`:** Reached ~131.41 tok/s solo short-prompt generation on L4 (~23% above the `awq_marlin` baseline) while expanding KV cache capacity (29,696 to 47,104 tokens, ~1.59x) and preventing `<think>` token bloat when paired with a domain-anchored system prompt.
- **Batch Concurrency Scaling (`max_num_seqs=16`):** Reached ~941 tok/s aggregate throughput across 16 short prompts on L4 (near the ~952 tok/s plateau at `max_num_seqs=32`).
- **AWQ Metadata Entropy Signal (`qzeros` vs. `qweight`):** Sampled tensor entropy showed unpacked `qweight` near ~3.57–3.68 bits while `qzeros` sat lower (~1.70–2.09 bits), identifying quantization zero-points as a promising target for lossless packing/compression experiments.
