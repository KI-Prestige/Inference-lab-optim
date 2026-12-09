# Optimal offline config on L4
# awq_marlin + FP8 KV + prefix caching + FLASHINFER + max_model_len=8192
# + specific SYSTEM prompt + enable_thinking=False

import time
import json
import torch
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

MODEL_ID = "ELVISIO/Qwen3-30B-A3B-AWQ"
REVISION = "834359b0faf39073052b60d5775f1134cd2ed494"

print("=== GPU ===")
print(torch.cuda.get_device_name(0))

t0 = time.perf_counter()
llm = LLM(
    model=MODEL_ID,
    revision=REVISION,
    quantization="awq_marlin",
    dtype="float16",
    gpu_memory_utilization=0.90,
    max_model_len=8192,
    max_num_seqs=8,
    enable_prefix_caching=True,
    kv_cache_dtype="fp8",
    attention_backend="FLASHINFER",
    trust_remote_code=True,
)
print(f"Loaded in {time.perf_counter() - t0:.1f} s")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True)

SYSTEM = (
    "You are a precise research assistant specializing in LLM inference. "
    "TTFT means Time To First Token. TPOT means Time Per Output Token. "
    "Answer directly and concisely. Never invent expansions for standard inference acronyms."
)

def build_prompt(q):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )

prompts = [build_prompt("Explain prefill versus decode in two short paragraphs.")]
sampling = SamplingParams(temperature=0.0, max_tokens=128, stop=["<|im_end|>"])

t1 = time.perf_counter()
outputs = llm.generate(prompts, sampling)
gen_s = time.perf_counter() - t1
n = len(outputs[0].outputs[0].token_ids)
print(f"Solo: {n} tokens in {gen_s:.2f} s → {n/gen_s:.1f} tok/s")

summary = {
    "config": "awq_marlin + fp8 + prefix + FLASHINFER + 8192",
    "solo_tok_per_s": round(n/gen_s, 1),
    "gpu": torch.cuda.get_device_name(0),
}
print(json.dumps(summary, indent=2))
