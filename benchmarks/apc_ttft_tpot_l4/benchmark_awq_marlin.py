# benchmark_awq_marlin.py
# Recommended offline baseline: awq_marlin + thinking disabled
# Path: /content/drive/MyDrive/Agentic_AI/benchmark_awq_marlin.py

import time
import torch
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

MODEL_ID = "ELVISIO/Qwen3-30B-A3B-AWQ"
REVISION = "834359b0faf39073052b60d5775f1134cd2ed494"

def load():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True)
    llm = LLM(
        model=MODEL_ID,
        revision=REVISION,
        quantization="awq_marlin",
        dtype="float16",
        gpu_memory_utilization=0.90,
        max_model_len=4096,
        max_num_seqs=16,
        trust_remote_code=True,
    )
    return llm, tokenizer

def ask(llm, tokenizer, question: str, max_tokens: int = 80) -> str:
    messages = [
        {"role": "system", "content": "You are a precise research assistant. Answer directly and concisely."},
        {"role": "user", "content": question},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    out = llm.generate([prompt], sampling)
    return out[0].outputs[0].text.strip()

if __name__ == "__main__":
    print("GPU:", torch.cuda.get_device_name(0))
    t0 = time.perf_counter()
    llm, tokenizer = load()
    print(f"Loaded in {time.perf_counter() - t0:.1f} s")

    q = "Define TTFT and TPOT in LLM inference, one sentence each."
    t1 = time.perf_counter()
    answer = ask(llm, tokenizer, q)
    print(f"\nQ: {q}\nA: {answer}")
    print(f"Time: {time.perf_counter() - t1:.2f} s")
