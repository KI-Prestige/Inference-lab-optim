# Locked Offline Baseline: awq_marlin + thinking disabled

**Additive only.** Safe for commit to KI-Prestige or follow-up PR.

**Checkpoint:** `ELVISIO/Qwen3-30B-A3B-AWQ` @ `834359b0faf39073052b60d5775f1134cd2ed494`
**Hardware:** NVIDIA L4
**Method:** Pure-Python vLLM offline `LLM` class

## Configuration

```python
quantization="awq_marlin"
# + tokenizer.apply_chat_template(..., enable_thinking=False)
```

## Results that matter

| What | Number | Compared against |
|------|--------|------------------|
| Solo speed | 83–88 tok/s | Explicit `awq` = 34.6 tok/s → **~2.4×** |
| Lab serving reference | Close | Lab tuned ~93–96 tok/s |
| Quality | Direct answers | Thinking mode → unusable `<think>` blocks |
| Short concurrency | ≥32 seqs, 882 tok/s agg | Capacity |
| Long context | ≥5158 input tokens, 0.97 s for 32 out tokens | Prefill scales, answers correct |

## Practical recommendation

Use `awq_marlin` + official chat template with `enable_thinking=False` as the offline baseline for this checkpoint on L4. It delivers a real kernel-level speedup that approaches the lab’s tuned serving numbers while producing usable research-assistant outputs and handling multi-thousand-token contexts.

Only these results are claimed. Earlier FP8 KV and short-prefix tests did not improve the offline case and are not included.