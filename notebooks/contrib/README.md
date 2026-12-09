# Offline LLM-class measurements (KI-Prestige)

Pure-Python vLLM.LLM measurements on Colab L4.

- Explicit AWQ baseline vs awq_marlin (~2.4× solo speedup)
- Capacity scaling
- Combined optimal config: awq_marlin + FP8 KV + prefix caching + FLASHINFER + max_model_len=8192
- Precise SYSTEM prompt defining TTFT/TPOT and forbidding invented acronym expansions
- enable_thinking=False

These complement the tuned serving benchmarks already in this repo.
