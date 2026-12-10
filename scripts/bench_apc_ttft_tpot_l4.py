import gc
import os
import time
from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import torch
from vllm import LLM, SamplingParams

APC_MODE = "off"

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL_ID = "ELVISIO/Qwen3-30B-A3B-AWQ"
REVISION = "834359b0faf39073052b60d5775f1134cd2ed494"

SYSTEM_PROMPT = (
    "You are a precise, concise AI systems and research-engineering assistant. "
    "Ground answers strictly in provided technical context. Never invent metrics, "
    "API names, or benchmark numbers. Keep explanations clear and structured."
)

SHARED_RESEARCH_CONTEXT = """
[RESEARCH BRIEF: KV CACHE & PREFIX CACHING IN VLLM V1 ON ADA (L4) GPUS]
1. Workload Profile: Interactive research assistant handling multi-turn synthesis,
   literature comparison, and parallel sub-queries over shared reference notes.
2. Memory Hierarchy on L4 (24 GB GDDR6, ~22.03 GiB usable):
   - Model weights occupy static VRAM; remaining VRAM forms the paged KV cache pool.
   - FP8 KV cache reduces KV bytes per token relative to FP16/BF16, increasing
     concurrent sequence capacity and reducing memory bandwidth pressure during decode.
3. Automatic Prefix Caching (APC):
   - Hashes prompt token blocks so identical leading prefixes reuse existing KV
     blocks in GPU memory instead of recomputing prefill attention.
   - High prefix reuse lowers TTFT on shared system prompts, pinned context blocks,
     and multi-turn conversation histories.
4. Key Serving Metrics:
   - TTFT (Time to First Token): Captures prefill compute + scheduling/queue wait.
   - TPOT (Time Per Output Token): Captures per-step decode bandwidth & batching efficiency.
   - Goodput: Throughput meeting latency targets under realistic concurrency.
5. Engineering Discipline:
   - Isolate one variable per run, verify active kernels in logs, clean up GPU
     instances between runs, and report TTFT, TPOT, and throughput clearly.
""" * 4

MAX_NUM_SEQS = 16
GPU_MEMORY_UTILIZATION = 0.90
MAX_MODEL_LEN = 8192
DECODE_TOKENS = 128


@dataclass
class BatchTimingResult:
    ttft_s: float
    total_decode_s: float
    tpot_ms: float
    total_gen_tokens: int
    agg_decode_tok_per_s: float


def cleanup_llm(llm_instance) -> None:
    if llm_instance is not None:
        del llm_instance
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def build_llm(enable_prefix_caching: bool) -> LLM:
    return LLM(
        model=MODEL_ID,
        revision=REVISION,
        quantization="awq_marlin",
        kv_cache_dtype="fp8",
        attention_backend="FLASHINFER",
        enable_prefix_caching=enable_prefix_caching,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=MAX_NUM_SEQS,
        dtype="float16",
        trust_remote_code=True,
    )


def format_chat_prompts(tokenizer, conversations: List[List[Dict[str, str]]]) -> List[str]:
    formatted = []
    for messages in conversations:
        try:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        formatted.append(text)
    return formatted


def measure_batch_ttft_and_tpot(
    llm: LLM,
    prompts: List[str],
    decode_tokens: int = DECODE_TOKENS,
    temperature: float = 0.0,
) -> BatchTimingResult:
    params_1 = SamplingParams(temperature=temperature, max_tokens=1)
    params_n = SamplingParams(temperature=temperature, max_tokens=decode_tokens)

    t0 = time.perf_counter()
    _ = llm.generate(prompts, params_1, use_tqdm=False)
    t1 = time.perf_counter()
    batch_ttft_wall = t1 - t0

    t2 = time.perf_counter()
    outputs_n = llm.generate(prompts, params_n, use_tqdm=False)
    t3 = time.perf_counter()
    batch_full_wall = t3 - t2

    gen_token_counts = [len(out.outputs[0].token_ids) for out in outputs_n]
    total_gen_tokens = sum(gen_token_counts)
    avg_tokens_per_req = max(float(np.mean(gen_token_counts)), 2.0)

    mean_ttft_s = batch_ttft_wall / len(prompts)
    decode_only_s = max(batch_full_wall - batch_ttft_wall, 1e-6)
    tpot_ms = (decode_only_s / max(avg_tokens_per_req - 1.0, 1.0)) * 1000.0
    agg_decode_tok_per_s = total_gen_tokens / max(batch_full_wall, 1e-6)

    return BatchTimingResult(
        ttft_s=mean_ttft_s,
        total_decode_s=batch_full_wall,
        tpot_ms=tpot_ms,
        total_gen_tokens=total_gen_tokens,
        agg_decode_tok_per_s=agg_decode_tok_per_s,
    )


def build_shared_prefix_batch(tokenizer, n_seqs: int = MAX_NUM_SEQS) -> List[str]:
    questions = [
        "Summarize the role of FP8 KV cache on L4 GPUs in three bullet points.",
        "How does Automatic Prefix Caching reduce TTFT for shared context?",
        "Why separate TTFT from TPOT when evaluating interactive assistants?",
        "What happens to decode bandwidth as concurrent sequences scale?",
        "Contrast prefill-bound and decode-bound phases in LLM inference.",
        "Why is single-variable ablation essential in inference benchmarking?",
        "How does block alignment affect prefix cache hit rates?",
        "What is the practical trade-off of higher max_num_seqs on 24 GB VRAM?",
    ]
    convos = []
    for i in range(n_seqs):
        q = questions[i % len(questions)]
        convos.append([
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Reference Material:\n{SHARED_RESEARCH_CONTEXT}\n\nQuestion #{i+1}: {q}",
            },
        ])
    return format_chat_prompts(tokenizer, convos)


def build_multi_turn_turns(tokenizer, n_turns: int = 4) -> List[List[str]]:
    turn_prompts = [
        "Give a crisp overview of paged KV cache attention and why fragmentation matters.",
        "Now compare prefix caching vs. chunked prefill in terms of TTFT impact.",
        "Suppose 16 research threads share a system prompt and paper notes. What risks appear at high concurrency?",
        "Summarize the top three metrics to track when tuning multi-turn assistant latency.",
    ]
    assistant_stubs = [
        "Paged KV cache partitions attention keys and values into fixed-size blocks in non-contiguous VRAM, reducing internal fragmentation and enabling fine-grained memory sharing.",
        "Prefix caching reuses KV blocks from matching leading token sequences to cut prefill work and TTFT, whereas chunked prefill splits long prompts into chunks to smooth scheduling and inter-token latency.",
        "At 16 concurrent threads, watch for KV cache pressure, queueing delays inflating TTFT, and decode bandwidth contention slowing TPOT.",
        "Track TTFT for responsiveness, TPOT for streaming smoothness, and p95 end-to-end latency under target concurrency.",
    ]

    threads: List[List[Dict[str, str]]] = [
        [{"role": "system", "content": f"{SYSTEM_PROMPT}\nContext:\n{SHARED_RESEARCH_CONTEXT}"}]
        for _ in range(MAX_NUM_SEQS)
    ]

    per_turn_batches: List[List[str]] = []
    for t in range(n_turns):
        user_msg = f"[Thread {{idx}} | Turn {t+1}] {turn_prompts[t % len(turn_prompts)]}"
        batch_convos = []
        for idx in range(MAX_NUM_SEQS):
            convo = list(threads[idx])
            convo.append({"role": "user", "content": user_msg.format(idx=idx + 1)})
            batch_convos.append(convo)
            threads[idx] = convo + [
                {"role": "assistant", "content": assistant_stubs[t % len(assistant_stubs)]}
            ]
        per_turn_batches.append(format_chat_prompts(tokenizer, batch_convos))
    return per_turn_batches


def main():
    assert APC_MODE in ("off", "on"), "APC_MODE must be 'off' or 'on'"
    apc_enabled = APC_MODE == "on"
    tag = f"APC={'ON' if apc_enabled else 'OFF'}"

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free_gib, total_gib = [x / (1024**3) for x in torch.cuda.mem_get_info()]
        print(
            f"GPU: {props.name} | Free/Total VRAM: {free_gib:.2f}/{total_gib:.2f} GiB | "
            f"{tag} | max_num_seqs={MAX_NUM_SEQS}"
        )

    llm = None
    try:
        llm = build_llm(enable_prefix_caching=apc_enabled)
        tokenizer = llm.get_tokenizer()
        shared_batch = build_shared_prefix_batch(tokenizer, MAX_NUM_SEQS)
        multi_turn_batches = build_multi_turn_turns(tokenizer, n_turns=4)

        _ = llm.generate(
            shared_batch[:2],
            SamplingParams(temperature=0.0, max_tokens=16),
            use_tqdm=False,
        )

        cold_res = measure_batch_ttft_and_tpot(llm, shared_batch, decode_tokens=DECODE_TOKENS)
        warm_res = measure_batch_ttft_and_tpot(llm, shared_batch, decode_tokens=DECODE_TOKENS)

        turn_results = []
        for turn_idx, turn_prompts in enumerate(multi_turn_batches, start=1):
            tr = measure_batch_ttft_and_tpot(llm, turn_prompts, decode_tokens=DECODE_TOKENS)
            turn_results.append((turn_idx, tr))

        print(f"\n=== SHARED PREFIX ({tag}, batch={MAX_NUM_SEQS}, target={DECODE_TOKENS} tok) ===")
        print(f"{'Phase':<8} {'TTFT (s)':<10} {'TPOT (ms/t)':<13} {'Wall (s)':<10} {'Agg Tok/s':<10}")
        for phase_name, r in [("Cold", cold_res), ("Warm", warm_res)]:
            print(f"{phase_name:<8} {r.ttft_s:<10.4f} {r.tpot_ms:<13.2f} {r.total_decode_s:<10.3f} {r.agg_decode_tok_per_s:<10.1f}")

        print(f"\n=== MULTI-TURN ({tag}, batch={MAX_NUM_SEQS}, target={DECODE_TOKENS} tok) ===")
        print(f"{'Turn':<6} {'TTFT (s)':<10} {'TPOT (ms/t)':<13} {'Wall (s)':<10} {'Agg Tok/s':<10}")
        for turn_idx, r in turn_results:
            print(f"{turn_idx:<6} {r.ttft_s:<10.4f} {r.tpot_ms:<13.2f} {r.total_decode_s:<10.3f} {r.agg_decode_tok_per_s:<10.1f}")
    finally:
        cleanup_llm(llm)


if __name__ == "__main__":
    main()
