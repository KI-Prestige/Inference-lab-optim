# awq_marlin, concurrent short sequences
import time
import json
import torch
from vllm import LLM, SamplingParams

MODEL_ID = "ELVISIO/Qwen3-30B-A3B-AWQ"
REVISION = "834359b0faf39073052b60d5775f1134cd2ed494"

print("GPU Check")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

print("\n Loading awq_marlin")
t0 = time.perf_counter()
llm = LLM(
    model=MODEL_ID,
    revision=REVISION,
    quantization="awq_marlin",
    dtype="float16",
    gpu_memory_utilization=0.90,
    max_model_len=4096,
    max_num_seqs=64,          
    enable_prefix_caching=False,
    enforce_eager=False,
    trust_remote_code=True,
)
print(f"Load time: {time.perf_counter() - t0:.1f} s")

sampling = SamplingParams(temperature=0.0, max_tokens=64)
base_prompt = "Answer in one short sentence: What is "

# increasing concurrency
concurrencies = [1, 4, 8, 16, 32]
results = []

for c in concurrencies:
    prompts = [base_prompt + f"topic {i}?" for i in range(c)]
    print(f"\n=== Concurrency {c} ===")
    t1 = time.perf_counter()
    try:
        outs = llm.generate(prompts, sampling)
        elapsed = time.perf_counter() - t1
        total_tokens = sum(len(o.outputs[0].token_ids) for o in outs)
        agg_tok_s = total_tokens / elapsed if elapsed > 0 else 0
        print(f"{c} seqs: {total_tokens} tokens in {elapsed:.2f} s → {agg_tok_s:.1f} tok/s aggregate")
        results.append({
            "concurrency": c,
            "tokens": total_tokens,
            "seconds": round(elapsed, 2),
            "agg_tok_s": round(agg_tok_s, 1),
            "success": True
        })
    except Exception as e:
        print(f"Failed at concurrency {c}: {e}")
        results.append({
            "concurrency": c,
            "success": False,
            "error": str(e)
        })
        break

print(json.dumps({
    "config": "awq_marlin",
    "gpu": torch.cuda.get_device_name(0),
    "capacity_probe": results
}, indent=2))
print(" END")
