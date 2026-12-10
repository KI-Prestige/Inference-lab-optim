import gc
import math
import time
from typing import Dict, List
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL_ID = "ELVISIO/Qwen3-30B-A3B-AWQ"
REVISION = "834359b0faf39073052b60d5775f1134cd2ed494"

SYSTEM_PROMPT = (
    "You are a precise research assistant specializing in LLM inference. "
    "TTFT means Time To First Token. TPOT means Time Per Output Token. "
    "Answer directly and concisely. Never invent expansions for standard inference acronyms."
)


def cleanup_llm(llm_instance) -> None:
    if llm_instance is not None:
        del llm_instance
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def build_llm(max_num_seqs: int = 16) -> LLM:
    return LLM(
        model=MODEL_ID,
        revision=REVISION,
        quantization="awq_marlin",
        kv_cache_dtype="fp8",
        attention_backend="FLASHINFER",
        gpu_memory_utilization=0.90,
        max_model_len=8192,
        max_num_seqs=max_num_seqs,
        dtype="float16",
        trust_remote_code=True,
    )


def format_prompt(tokenizer, question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


def bench_solo(llm: LLM, prompt: str, max_tokens: int = 80, n_runs: int = 3):
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    _ = llm.generate([prompt], params, use_tqdm=False)
    times = []
    outs = None
    for _ in range(n_runs):
        t0 = time.perf_counter()
        outs = llm.generate([prompt], params, use_tqdm=False)
        times.append(time.perf_counter() - t0)
    tok_s = max_tokens / min(times)
    text = outs[0].outputs[0].text.strip()
    return tok_s, text


def bench_batch(llm: LLM, prompts: List[str], max_tokens: int = 80) -> float:
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    _ = llm.generate(prompts[:2], params, use_tqdm=False)
    t0 = time.perf_counter()
    outs = llm.generate(prompts, params, use_tqdm=False)
    elapsed = time.perf_counter() - t0
    total_tokens = sum(len(o.outputs[0].token_ids) for o in outs)
    return total_tokens / max(elapsed, 1e-6)


def estimate_tensor_entropy_bits(tensor: torch.Tensor) -> float:
    flat = tensor.detach().flatten().cpu()
    if flat.numel() == 0:
        return 0.0
    if flat.numel() > 2_000_000:
        idx = torch.linspace(0, flat.numel() - 1, steps=2_000_000).long()
        flat = flat[idx]
    _, counts = torch.unique(flat, return_counts=True)
    probs = counts.float() / counts.sum().float()
    entropy = -(probs * torch.log2(probs.clamp_min(1e-12))).sum().item()
    return float(entropy)


def inspect_awq_metadata_entropy(state_dict_sample: Dict[str, torch.Tensor]) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    for key in ("qweight", "qzeros"):
        entropies = [
            estimate_tensor_entropy_bits(t)
            for name, t in state_dict_sample.items()
            if key in name
        ]
        if entropies:
            metrics[f"{key}_mean_entropy_bits"] = sum(entropies) / len(entropies)
    return metrics


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True)
    solo_prompt = format_prompt(tokenizer, "Define TTFT and TPOT in one sentence each.")
    batch_prompts = [
        format_prompt(tokenizer, f"Summarize inference optimization point #{i+1} concisely.")
        for i in range(16)
    ]

    llm = None
    try:
        llm = build_llm(max_num_seqs=16)
        solo_tok_s, answer = bench_solo(llm, solo_prompt, max_tokens=80, n_runs=3)
        agg_tok_s = bench_batch(llm, batch_prompts, max_tokens=80)
        print(f"Solo decode speed: {solo_tok_s:.2f} tok/s | Contains <think>: {'<think>' in answer.lower()}")
        print(f"Batch-16 aggregate speed: {agg_tok_s:.2f} tok/s")
        print(f"Sample answer: {answer}")
    finally:
        cleanup_llm(llm)


if __name__ == "__main__":
    main()
