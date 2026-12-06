"""Benchmark 8k/16k long context, native CPU KV offloading, and 24-task FP8 vs FP16 KV quality on L4."""

from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
import json
from pathlib import Path
import re
from statistics import mean, median
import subprocess
import sys
import tempfile
import time
import traceback

from optimization_benchmark import extract_stream_text, parse_kv_cache_tokens, sync_to_drive
from smoke_test import (
    MODEL_ID, MODEL_REVISION, ROOT, SERVED_MODEL, VLLM_VERSION,
    experiment_parser, parse_experiment_args, request, run_experiment,
    run_logged, save_json, serve_model,
)
from stream_benchmark import (
    measure_request, save_request_records, stream_request, summarize_itl, summarize_latency,
)


MAX_MODEL_LEN = 16896
MAX_NUM_SEQS = 32
GPU_MEMORY_UTIL = 0.90
OFFLOAD_SIZE_GIB = 8
SWEEP_OUTPUT_TOKENS = 128


def _repo_corpus() -> str:
    """Build deterministic realistic technical prose/code filler from repo files."""
    candidates = (
        ROOT / "engines/vllm/smoke_test.py",
        ROOT / "engines/vllm/stream_benchmark.py",
        ROOT / "engines/vllm/optimization_benchmark.py",
        ROOT / "scripts/prepare_model.py",
        ROOT / "benchmarks/architecture_analysis.py",
    )
    parts = []
    for path in candidates:
        if path.is_file():
            parts.append(f"### Source: {path.name}\n{path.read_text(encoding='utf-8')}\n")
    if not parts:
        parts = ["Inference Lab technical engineering archive line for deterministic long-context testing.\n" * 80]
    return "\n".join(parts)


def build_haystack_document(
    *,
    doc_id: str,
    target_tokens: int,
    needle_code: str,
    needle_depth: float = 0.5,
) -> str:
    """Build a deterministic ~target_tokens document containing a unique verifiable needle."""
    # ~3.6 chars/token for Python source; stay safely under target_tokens so prompt + output < MAX_MODEL_LEN.
    target_chars = max(1200, int(target_tokens * 3.55))
    corpus = _repo_corpus()
    header = f"[DOCUMENT {doc_id} | ARCHIVE SNAPSHOT]\n"
    needle_block = (
        f"\n\n=== VERIFIED AUDIT RECORD ({doc_id}) ===\n"
        f"The secret deployment verification token for {doc_id} is: {needle_code}\n"
        f"=== END AUDIT RECORD ===\n\n"
    )
    body_budget = max(400, target_chars - len(header) - len(needle_block))
    # Rotate corpus offset by doc_id hash so different documents have unique prefixes (no accidental APC collision).
    seed_offset = sum(ord(ch) * (i + 1) for i, ch in enumerate(doc_id)) % max(1, len(corpus))
    rotated = corpus[seed_offset:] + "\n" + corpus[:seed_offset]
    chunks = []
    total_len = 0
    block_idx = 0
    while total_len < body_budget:
        block = f"\n# Section {doc_id}-{block_idx}\n" + rotated
        chunks.append(block)
        total_len += len(block)
        block_idx += 1
    body = "".join(chunks)[:body_budget]
    cut = int(len(body) * max(0.05, min(0.95, needle_depth)))
    return header + body[:cut] + needle_block + body[cut:]


def make_chat_payload(prompt: str, *, max_tokens: int, ignore_eos: bool = False) -> dict:
    return dict(
        model=SERVED_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0,
        seed=0,
        stream=True,
        return_token_ids=True,
        stream_options={"include_usage": True},
        ignore_eos=ignore_eos,
        chat_template_kwargs={"enable_thinking": False},
    )


def run_batch(port: int, payloads: list[dict], *, concurrency: int, phase: str = "measured", timeout: int = 360):
    started_wall = time.perf_counter()

    def _one(idx: int, payload: dict):
        expected = payload["max_tokens"] if payload.get("ignore_eos") else None
        body = json.dumps(payload).encode("utf-8")
        return measure_request(
            idx + 1, phase, port, body, started_wall,
            send_stream=partial(stream_request, endpoint="/v1/chat/completions", expected_output_tokens=expected),
        )

    if concurrency <= 1:
        records = [_one(i, p) for i, p in enumerate(payloads)]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_one, i, p) for i, p in enumerate(payloads)]
            records = [f.result() for f in futs]
    wall_s = time.perf_counter() - started_wall
    return records, wall_s


def summarize_records(records: list[dict], wall_s: float) -> dict:
    ok = [r for r in records if r["status"] == "ok"]
    per_user = [1000.0 / r["tpot_ms"] for r in ok if r.get("tpot_ms") and r["tpot_ms"] > 0]
    out_tokens = sum(r["output_tokens"] or 0 for r in ok)
    in_tokens = sum(r["input_tokens"] or 0 for r in ok)
    lat = summarize_latency(ok)
    return dict(
        requests=len(records),
        succeeded=len(ok),
        failed=len(records) - len(ok),
        wall_seconds=round(wall_s, 4),
        mean_input_tokens=round(in_tokens / len(ok), 1) if ok else 0.0,
        total_output_tokens=out_tokens,
        aggregate_output_tok_s=round(out_tokens / wall_s, 2) if wall_s > 0 else 0.0,
        mean_per_user_decode_tok_s=round(mean(per_user), 2) if per_user else None,
        p50_per_user_decode_tok_s=round(median(per_user), 2) if per_user else None,
        ttft_ms=lat.get("ttft_ms", {}),
        tpot_ms=lat.get("tpot_ms", {}),
        e2e_ms=lat.get("e2e_ms", {}),
        itl_ms=summarize_itl(ok),
    )


# ---------------------------------------------------------------------------
# Expanded 24-Task Deterministic Quality Suite
# ---------------------------------------------------------------------------

CODE_TASKS = (
    dict(
        id="code_is_prime",
        prompt="Write a Python function `is_prime(n: int) -> bool` returning True iff n is a prime integer. Output only Python code in a ```python block.",
        tests="assert [is_prime(x) for x in (-3, 0, 1, 2, 3, 4, 17, 18, 97, 100)] == [False, False, False, True, True, False, True, False, True, False]",
    ),
    dict(
        id="code_merge_intervals",
        prompt="Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` that merges overlapping closed intervals sorted by start. Output only Python code in a ```python block.",
        tests="assert merge_intervals([(5, 7), (1, 3), (2, 6), (8, 10), (10, 12)]) == [(1, 7), (8, 12)]\nassert merge_intervals([]) == []",
    ),
    dict(
        id="code_rle_encode",
        prompt="Write a Python function `rle_encode(s: str) -> list[tuple[str, int]]` returning consecutive run-length pairs. Output only Python code in a ```python block.",
        tests="assert rle_encode('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]\nassert rle_encode('') == []\nassert rle_encode('x') == [('x', 1)]",
    ),
    dict(
        id="code_sliding_max",
        prompt="Write a Python function `sliding_window_max(nums: list[int], k: int) -> list[int]` returning the maximum in each contiguous window of size k. Output only Python code in a ```python block.",
        tests="assert sliding_window_max([1, 3, -1, -3, 5, 3, 6, 7], 3) == [3, 3, 5, 5, 6, 7]\nassert sliding_window_max([4, 2], 1) == [4, 2]",
    ),
    dict(
        id="code_topo_sort",
        prompt="Write a Python function `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` for nodes 0..n-1 returning a valid topological order (breaking ties by smallest node index) or [] if a cycle exists. Output only Python code in a ```python block.",
        tests="assert topo_sort(4, [(0, 1), (0, 2), (1, 3), (2, 3)]) == [0, 1, 2, 3]\nassert topo_sort(2, [(0, 1), (1, 0)]) == []",
    ),
    dict(
        id="code_lis_length",
        prompt="Write a Python function `lis_length(nums: list[int]) -> int` returning the length of the longest strictly increasing subsequence. Output only Python code in a ```python block.",
        tests="assert lis_length([10, 9, 2, 5, 3, 7, 101, 18]) == 4\nassert lis_length([7, 7, 7]) == 1\nassert lis_length([]) == 0",
    ),
    dict(
        id="code_kv_bytes",
        prompt="Write a Python function `kv_bytes_per_token(layers: int, kv_heads: int, head_dim: int, elem_bytes: int) -> int` computing 2 * layers * kv_heads * head_dim * elem_bytes. Output only Python code in a ```python block.",
        tests="assert kv_bytes_per_token(48, 4, 128, 2) == 98304\nassert kv_bytes_per_token(48, 4, 128, 1) == 49152",
    ),
    dict(
        id="code_balanced_brackets",
        prompt="Write a Python function `is_balanced(s: str) -> bool` checking whether (), [], and {} brackets in s are properly balanced (ignoring other chars). Output only Python code in a ```python block.",
        tests="assert is_balanced('a(b[c]{d})') is True\nassert is_balanced('([)]') is False\nassert is_balanced('(((') is False\nassert is_balanced('') is True",
    ),
)

MATH_TASKS = (
    dict(
        id="math_kv_fp8",
        prompt="A transformer has 48 layers, 4 KV heads, and head_dim 128. How many bytes per token does its FP8 (1 byte/element) KV cache require (both K and V)? End your answer with `ANSWER: <integer>`.",
        expected="49152",
    ),
    dict(
        id="math_kv_slots",
        prompt="If 4,194,304,000 bytes of VRAM are available for KV cache and each token uses 49,152 bytes, what is the integer floor of tokens that fit? End your answer with `ANSWER: <integer>`.",
        expected="85333",
    ),
    dict(
        id="math_roofline",
        prompt="An NVIDIA L4 has 300 GB/s memory bandwidth and each decode step reads 2.0 GB of active weights. What is the theoretical ceiling in tokens per second? End your answer with `ANSWER: <integer>`.",
        expected="150",
    ),
    dict(
        id="math_workday_cost",
        prompt="A rented GPU costs $0.75 per hour and runs 10 hours per day for 22 workdays per month. What is the monthly cost in whole dollars? End your answer with `ANSWER: <integer>`.",
        expected="165",
    ),
    dict(
        id="math_modular",
        prompt="Compute (17^3 + 29 * 13) mod 97. Show concise steps and end with `ANSWER: <integer>`.",
        expected="52",
    ),
    dict(
        id="math_combinatorics",
        prompt="How many ways can you choose 3 distinct experts out of 12 experts? End your answer with `ANSWER: <integer>`.",
        expected="220",
    ),
    dict(
        id="math_tokens_budget",
        prompt="A 20-person team sends 150 requests per person per day, averaging 240 output tokens per request. How many total output tokens per day does the team generate? End your answer with `ANSWER: <integer>`.",
        expected="720000",
    ),
    dict(
        id="math_recurrence",
        prompt="Let a_0 = 2, a_1 = 5, and a_n = 2*a_{n-1} - a_{n-2} + 2 for n >= 2. What is a_5? End your answer with `ANSWER: <integer>`.",
        expected="37",
    ),
)

JSON_TASKS = (
    dict(
        id="json_gpu_spec",
        prompt='Return ONLY a valid JSON object (no markdown fences, no commentary) with exact keys: "gpu" (string "NVIDIA L4"), "vram_gb" (int 24), "fp8_native" (bool true), "bandwidth_gbs" (int 300).',
        expected={"gpu": "NVIDIA L4", "vram_gb": 24, "fp8_native": True, "bandwidth_gbs": 300},
    ),
    dict(
        id="json_slo_policy",
        prompt='Return ONLY a valid JSON object with exact keys: "ttft_ms" (int 2000), "e2e_ms" (int 15000), "enable_thinking" (bool false), "tags" (list ["l4", "fp8", "apc"]).',
        expected={"ttft_ms": 2000, "e2e_ms": 15000, "enable_thinking": False, "tags": ["l4", "fp8", "apc"]},
    ),
    dict(
        id="json_moe_params",
        prompt='Return ONLY a valid JSON object with exact keys: "total_experts" (int 128), "active_experts" (int 8), "layers" (int 48), "kv_heads" (int 4).',
        expected={"total_experts": 128, "active_experts": 8, "layers": 48, "kv_heads": 4},
    ),
    dict(
        id="json_rate_limits",
        prompt='Return ONLY a valid JSON object with exact keys: "rpm" (int 30), "max_concurrent" (int 8), "daily_tokens" (int 500000), "role" (string "user").',
        expected={"rpm": 30, "max_concurrent": 8, "daily_tokens": 500000, "role": "user"},
    ),
)


def build_niah_quality_tasks() -> list[dict]:
    """4 long-context needle retrieval tasks across 8k and 16k tokens at early/middle/late depths."""
    specs = (
        ("niah_8k_early", 8000, 0.15, "ORION-8192-ALPHA"),
        ("niah_8k_late", 8000, 0.85, "VEGA-8192-OMEGA"),
        ("niah_16k_mid", 15600, 0.50, "CYGNUS-16384-DELTA"),
        ("niah_16k_late", 15600, 0.88, "LYRA-16384-SIGMA"),
    )
    tasks = []
    for task_id, target_toks, depth, needle in specs:
        doc = build_haystack_document(doc_id=task_id, target_tokens=target_toks, needle_code=needle, needle_depth=depth)
        prompt = (
            f"{doc}\n\n"
            f"Question: What is the exact secret deployment verification token for {task_id}? "
            f"Reply with ONLY the token string."
        )
        tasks.append(dict(id=task_id, target_tokens=target_toks, depth=depth, expected=needle, prompt=prompt))
    return tasks


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[0].strip()
    return text.strip()


def grade_code_task(response_text: str, test_code: str, *, python_exe: str | None = None) -> tuple[bool, str]:
    code = extract_python_code(response_text)
    if not code:
        return False, "empty code block"
    script = f"{code}\n\n{test_code}\nprint('PASS_OK')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as fh:
        fh.write(script)
        tmp_path = Path(fh.name)
    try:
        proc = subprocess.run(
            [python_exe or sys.executable, "-I", str(tmp_path)],
            capture_output=True, text=True, timeout=3,
        )
        if proc.returncode == 0 and "PASS_OK" in proc.stdout:
            return True, "ok"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, err[-1][:180] if err else f"exit={proc.returncode}"
    except subprocess.TimeoutExpired:
        return False, "timeout (>3s)"
    finally:
        tmp_path.unlink(missing_ok=True)


def grade_math_task(response_text: str, expected: str) -> tuple[bool, str]:
    cleaned = response_text.replace(",", "")
    m = re.findall(r"ANSWER\s*:\s*\$?(-?\d+(?:\.\d+)?)", cleaned, flags=re.IGNORECASE)
    if m:
        got = m[-1].rstrip("0").rstrip(".") if "." in m[-1] else m[-1]
        return (got == expected), f"parsed={got} expected={expected}"
    # Fallback: check final number in response.
    nums = re.findall(r"-?\d+", cleaned)
    if nums and nums[-1] == expected:
        return True, f"fallback_final={nums[-1]}"
    return False, f"no match for {expected}"


def grade_json_task(response_text: str, expected: dict) -> tuple[bool, str]:
    raw = response_text.strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    if m:
        raw = m.group(1).strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return False, f"invalid json: {exc}"
    if parsed == expected:
        return True, "ok"
    return False, f"mismatch: got={parsed}"


def grade_niah_task(response_text: str, expected: str) -> tuple[bool, str]:
    ok = expected in response_text
    return ok, "ok" if ok else f"missing {expected}"


def evaluate_quality_suite(port: int, *, python_exe: str | None = None, out_dir: Path | None = None) -> dict:
    """Run all 24 deterministic quality checks (8 code, 8 math, 4 JSON, 4 8k/16k NIAH) on a live server."""
    niah_tasks = build_niah_quality_tasks()
    all_items = [
        ("code", CODE_TASKS),
        ("math", MATH_TASKS),
        ("json", JSON_TASKS),
        ("niah", niah_tasks),
    ]
    rows = []
    category_counts: dict[str, dict] = {}
    for category, tasks in all_items:
        passed_cat = 0
        for task in tasks:
            max_toks = 384 if category in ("code", "math") else 128
            payload = make_chat_payload(task["prompt"], max_tokens=max_toks, ignore_eos=False)
            recs, _ = run_batch(port, [payload], concurrency=1, phase=f"quality_{category}", timeout=300)
            rec = recs[0]
            if rec["status"] != "ok":
                passed, detail, text = False, f"http/stream error: {rec.get('error')}", ""
            else:
                text, _ = extract_stream_text(rec["events"])
                if category == "code":
                    passed, detail = grade_code_task(text, task["tests"], python_exe=python_exe)
                elif category == "math":
                    passed, detail = grade_math_task(text, task["expected"])
                elif category == "json":
                    passed, detail = grade_json_task(text, task["expected"])
                else:
                    passed, detail = grade_niah_task(text, task["expected"])
            if passed:
                passed_cat += 1
            rows.append(dict(
                id=task["id"],
                category=category,
                passed=passed,
                detail=detail,
                input_tokens=rec.get("input_tokens"),
                output_tokens=rec.get("output_tokens"),
                ttft_ms=rec.get("ttft_ms"),
                response_preview=text[:240],
            ))
        category_counts[category] = dict(
            passed=passed_cat,
            total=len(tasks),
            pass_rate=round(passed_cat / len(tasks), 4),
        )
    total_passed = sum(1 for r in rows if r["passed"])
    summary = dict(
        passed=total_passed,
        total=len(rows),
        pass_rate=round(total_passed / len(rows), 4) if rows else 0.0,
        by_category=category_counts,
        tasks=rows,
    )
    if out_dir is not None:
        save_json(out_dir / "quality_suite.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Stage 1: Long-Context Sweep (4k / 8k / 16k on L4 FP8 KV)
# ---------------------------------------------------------------------------

def run_long_context_sweep(port: int, stage_dir: Path) -> list[dict]:
    """Measure cold prefill, APC warm hit, and concurrent decode at 4k, 8k, and 16k input tokens."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    # (label, target_tokens, concurrencies)
    sweep_plan = (
        ("ctx_4k", 4000, (1, 4)),
        ("ctx_8k", 8000, (1, 4)),
        ("ctx_16k", 15600, (1, 2)),
    )
    rows = []
    for label, target_toks, conc_list in sweep_plan:
        for conc in conc_list:
            # Cold unique documents for concurrency sweep.
            payloads = []
            needles = []
            for idx in range(conc):
                doc_id = f"{label}_c{conc}_req{idx}"
                needle = f"NEEDLE-{label.upper()}-{conc}-{idx}"
                doc = build_haystack_document(doc_id=doc_id, target_tokens=target_toks, needle_code=needle, needle_depth=0.5)
                prompt = (
                    f"{doc}\n\n"
                    f"State the exact secret deployment verification token for {doc_id}, then summarize the main modules in 4 bullet points."
                )
                payloads.append(make_chat_payload(prompt, max_tokens=SWEEP_OUTPUT_TOKENS, ignore_eos=True))
                needles.append(needle)
            sub_dir = stage_dir / f"{label}_c{conc}_cold"
            sub_dir.mkdir()
            recs, wall_s = run_batch(port, payloads, concurrency=conc)
            save_request_records(sub_dir, recs)
            s = summarize_records(recs, wall_s)
            hits = 0
            for rec, needle in zip(recs, needles):
                if rec["status"] == "ok":
                    txt, _ = extract_stream_text(rec["events"])
                    if needle in txt:
                        hits += 1
            entry = dict(
                point=f"{label}_c{conc}_cold",
                context_label=label,
                mode="cold",
                concurrency=conc,
                needle_hits=hits,
                needle_total=len(needles),
                **s,
            )
            save_json(sub_dir / "summary.json", entry)
            rows.append(entry)
            print(
                f"  [{entry['point']}] in={s['mean_input_tokens']:.0f} tok | "
                f"p50_TTFT={s['ttft_ms'].get('p50')} ms | solo/user={s['mean_per_user_decode_tok_s']} tok/s | "
                f"agg={s['aggregate_output_tok_s']} tok/s | needle={hits}/{len(needles)}",
                flush=True,
            )

        # Warm APC hit check at c=1 reusing the first document from c=1 with a new follow-up question.
        warm_doc_id = f"{label}_c1_req0"
        warm_needle = f"NEEDLE-{label.upper()}-1-0"
        warm_doc = build_haystack_document(doc_id=warm_doc_id, target_tokens=target_toks, needle_code=warm_needle, needle_depth=0.5)
        warm_prompt = (
            f"{warm_doc}\n\n"
            f"Follow-up question: Repeat the exact secret deployment verification token for {warm_doc_id} and list three functions present in the snapshot."
        )
        warm_dir = stage_dir / f"{label}_c1_warm_apc"
        warm_dir.mkdir()
        w_recs, w_wall = run_batch(port, [make_chat_payload(warm_prompt, max_tokens=SWEEP_OUTPUT_TOKENS, ignore_eos=True)], concurrency=1)
        save_request_records(warm_dir, w_recs)
        ws = summarize_records(w_recs, w_wall)
        w_hit = 0
        if w_recs[0]["status"] == "ok":
            txt, _ = extract_stream_text(w_recs[0]["events"])
            w_hit = int(warm_needle in txt)
        w_entry = dict(
            point=f"{label}_c1_warm_apc",
            context_label=label,
            mode="warm_apc",
            concurrency=1,
            needle_hits=w_hit,
            needle_total=1,
            **ws,
        )
        save_json(warm_dir / "summary.json", w_entry)
        rows.append(w_entry)
        print(
            f"  [{w_entry['point']}] in={ws['mean_input_tokens']:.0f} tok | "
            f"warm_TTFT={ws['ttft_ms'].get('p50')} ms | user={ws['mean_per_user_decode_tok_s']} tok/s",
            flush=True,
        )

    save_json(stage_dir / "summary.json", {"points": rows})
    fields = [
        "point", "context_label", "mode", "concurrency", "mean_input_tokens",
        "succeeded", "failed", "ttft_p50_ms", "ttft_p95_ms", "tpot_p50_ms",
        "itl_p95_ms", "mean_per_user_decode_tok_s", "aggregate_output_tok_s", "needle_hits", "needle_total",
    ]
    with (stage_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow(dict(
                point=r["point"], context_label=r["context_label"], mode=r["mode"],
                concurrency=r["concurrency"], mean_input_tokens=r["mean_input_tokens"],
                succeeded=r["succeeded"], failed=r["failed"],
                ttft_p50_ms=r["ttft_ms"].get("p50"), ttft_p95_ms=r["ttft_ms"].get("p95"),
                tpot_p50_ms=r["tpot_ms"].get("p50"), itl_p95_ms=r["itl_ms"].get("p95"),
                mean_per_user_decode_tok_s=r["mean_per_user_decode_tok_s"],
                aggregate_output_tok_s=r["aggregate_output_tok_s"],
                needle_hits=r["needle_hits"], needle_total=r["needle_total"],
            ))
    return rows


# ---------------------------------------------------------------------------
# Stage 2: Native CPU KV Cache Offloading Eviction-Recovery Benchmark
# ---------------------------------------------------------------------------

def run_kv_offload_probe(port: int, arm_dir: Path, *, num_docs: int = 12, doc_tokens: int = 8000, recheck_docs: int = 3) -> dict:
    """Fill >85k GPU KV cache with 12x8k docs so early docs evict, then re-query early docs to measure TTFT recovery."""
    docs = [
        (
            f"offload_doc_{i:02d}",
            f"OFFLOAD-TOKEN-{i:02d}",
            build_haystack_document(doc_id=f"offload_doc_{i:02d}", target_tokens=doc_tokens, needle_code=f"OFFLOAD-TOKEN-{i:02d}", needle_depth=0.5),
        )
        for i in range(num_docs)
    ]

    # Pass 1: Cold prefill all 12 documents sequentially (~96k tokens > ~85k GPU FP8 KV pool -> early docs evict from GPU).
    pass1_payloads = [
        make_chat_payload(f"{doc}\n\nReply with the exact verification token for {doc_id}.", max_tokens=24, ignore_eos=False)
        for doc_id, _, doc in docs
    ]
    p1_dir = arm_dir / "pass1_cold_fill"
    p1_dir.mkdir()
    p1_recs, p1_wall = run_batch(port, pass1_payloads, concurrency=1, phase="offload_fill")
    save_request_records(p1_dir, p1_recs)
    p1_sum = summarize_records(p1_recs, p1_wall)

    # Pass 2: Re-query the oldest `recheck_docs` documents (evicted from GPU HBM, potentially resident in CPU offload RAM).
    pass2_payloads = [
        make_chat_payload(f"{doc}\n\nSecond check: repeat the exact verification token for {doc_id} and confirm status OK.", max_tokens=24, ignore_eos=False)
        for doc_id, _, doc in docs[:recheck_docs]
    ]
    p2_dir = arm_dir / "pass2_evicted_requery"
    p2_dir.mkdir()
    p2_recs, p2_wall = run_batch(port, pass2_payloads, concurrency=1, phase="offload_requery")
    save_request_records(p2_dir, p2_recs)
    p2_sum = summarize_records(p2_recs, p2_wall)

    p1_first_ttfts = [r["ttft_ms"] for r in p1_recs[:recheck_docs] if r["status"] == "ok" and r.get("ttft_ms") is not None]
    p2_ttfts = [r["ttft_ms"] for r in p2_recs if r["status"] == "ok" and r.get("ttft_ms") is not None]
    cold_mean = mean(p1_first_ttfts) if p1_first_ttfts else None
    requery_mean = mean(p2_ttfts) if p2_ttfts else None
    speedup = (cold_mean / requery_mean) if (cold_mean and requery_mean and requery_mean > 0) else None

    result = dict(
        num_docs=num_docs,
        doc_tokens_target=doc_tokens,
        recheck_docs=recheck_docs,
        pass1_cold_fill=p1_sum,
        pass2_evicted_requery=p2_sum,
        cold_early_docs_mean_ttft_ms=round(cold_mean, 2) if cold_mean is not None else None,
        requery_evicted_mean_ttft_ms=round(requery_mean, 2) if requery_mean is not None else None,
        ttft_speedup_ratio=round(speedup, 3) if speedup is not None else None,
    )
    save_json(arm_dir / "offload_summary.json", result)
    return result


PLOT_SCRIPT = """
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(sys.argv[1])
summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# 1. Long-context cold vs warm TTFT
ax0 = axes[0]
pts = summary.get("stage1_long_context", []) or []
c1_cold = [p for p in pts if p["mode"] == "cold" and p["concurrency"] == 1]
c1_warm = [p for p in pts if p["mode"] == "warm_apc" and p["concurrency"] == 1]
if c1_cold:
    labels = [p["context_label"] for p in c1_cold]
    x = list(range(len(labels)))
    ax0.bar([i - 0.18 for i in x], [p["ttft_ms"]["p50"] or 0 for p in c1_cold], width=0.35, label="Cold prefill TTFT (ms)")
    ax0.bar([i + 0.18 for i in x], [p["ttft_ms"]["p50"] or 0 for p in c1_warm], width=0.35, label="APC warm hit TTFT (ms)")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels)
    ax0.set_ylabel("p50 TTFT (ms)")
    ax0.set_title("L4 Long-Context TTFT (FP8 KV)")
    ax0.legend(fontsize=8)
else:
    ax0.text(0.5, 0.5, "Stage 1 skipped", ha="center", va="center")

# 2. CPU KV Offloading Evicted Re-Query TTFT
ax1 = axes[1]
offload = summary.get("stage2_kv_offload", {}) or {}
arms = [k for k in ("gpu_only_apc", "cpu_offload_apc") if offload.get(k, {}).get("status") == "ok"]
if arms:
    cold_vals = [offload[k]["cold_early_docs_mean_ttft_ms"] or 0 for k in arms]
    req_vals = [offload[k]["requery_evicted_mean_ttft_ms"] or 0 for k in arms]
    x = list(range(len(arms)))
    ax1.bar([i - 0.18 for i in x], cold_vals, width=0.35, label="Pass 1 Cold TTFT (ms)")
    ax1.bar([i + 0.18 for i in x], req_vals, width=0.35, label="Pass 2 Evicted Re-query TTFT (ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(arms)
    ax1.set_ylabel("Mean TTFT (ms)")
    ax1.set_title("Native CPU KV Offload (12x8k Eviction)")
    ax1.legend(fontsize=8)
else:
    ax1.text(0.5, 0.5, "Stage 2 skipped/failed", ha="center", va="center")

# 3. 24-task quality pass rate (FP8 KV vs FP16 KV)
ax2 = axes[2]
qual = summary.get("stage3_quality", {}) or {}
cats = ["code", "math", "json", "niah"]
fp8_q = qual.get("fp8_kv", {})
fp16_q = qual.get("fp16_kv", {})
if fp8_q.get("by_category"):
    x = list(range(len(cats)))
    ax2.bar([i - 0.18 for i in x], [100 * fp8_q["by_category"][c]["pass_rate"] for c in cats], width=0.35, label=f"FP8 KV ({fp8_q['passed']}/{fp8_q['total']})")
    if fp16_q.get("by_category"):
        ax2.bar([i + 0.18 for i in x], [100 * fp16_q["by_category"][c]["pass_rate"] for c in cats], width=0.35, label=f"FP16 KV ({fp16_q['passed']}/{fp16_q['total']})")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("Pass Rate (%)")
    ax2.set_title("24-Task Quality Suite (FP8 vs FP16 KV)")
    ax2.legend(fontsize=8)
else:
    ax2.text(0.5, 0.5, "Stage 3 skipped", ha="center", va="center")

fig.tight_layout()
fig.savefig(out / "metrics.png", dpi=150)
"""


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--skip-offload", action="store_true")
    parser.add_argument("--skip-fp16-quality", action="store_true")
    parser.add_argument("--offload-size-gib", type=int, default=OFFLOAD_SIZE_GIB)
    args = parse_experiment_args(parser)

    def workload(python, model_path, out):
        relative = out.relative_to(ROOT)
        save_json(out / "benchmark_config.json", dict(
            model_id=MODEL_ID, revision=MODEL_REVISION, vllm=VLLM_VERSION,
            max_model_len=MAX_MODEL_LEN, max_num_seqs=MAX_NUM_SEQS,
            gpu_memory_utilization=GPU_MEMORY_UTIL, offload_size_gib=args.offload_size_gib,
            skip_sweep=args.skip_sweep, skip_offload=args.skip_offload,
            skip_fp16_quality=args.skip_fp16_quality,
        ))
        summary = dict(stage1_long_context=None, stage2_kv_offload={}, stage3_quality={})

        # Server 1: FP8 KV + APC ON (runs Stage 1 long-context sweep, Stage 2 GPU-only baseline, and Stage 3 FP8 quality)
        fp8_dir = out / "server_fp8_kv_apc"
        fp8_dir.mkdir()
        print("\n=== Server 1: Compiled FP8 KV + APC (16k context) ===", flush=True)
        with serve_model(
            python, model_path, fp8_dir,
            max_num_seqs=MAX_NUM_SEQS, max_model_len=MAX_MODEL_LEN,
            gpu_memory_utilization=GPU_MEMORY_UTIL, kv_cache_dtype="fp8",
            enforce_eager=False, enable_prefix_caching=True,
        ) as (port, ready_s):
            kv_tokens = parse_kv_cache_tokens(fp8_dir / "server.log")
            save_json(fp8_dir / "server_startup.json", dict(server_ready_seconds=ready_s, kv_cache_tokens=kv_tokens))
            print(f"  FP8 KV server ready in {ready_s:.1f}s | KV capacity={kv_tokens} tokens", flush=True)

            # Warmup
            run_batch(port, [make_chat_payload("Reply OK.", max_tokens=8)], concurrency=1, phase="warmup")

            if not args.skip_sweep:
                print("\n--- Stage 1: 4k / 8k / 16k Long-Context Sweep ---", flush=True)
                summary["stage1_long_context"] = run_long_context_sweep(port, out / "stage1_long_context")
                sync_to_drive(out, args.drive, relative)

            print("\n--- Stage 3a: 24-Task Quality Suite on FP8 KV ---", flush=True)
            q_fp8_dir = out / "stage3_quality" / "fp8_kv"
            q_fp8_dir.mkdir(parents=True)
            q_fp8 = evaluate_quality_suite(port, python_exe=str(python), out_dir=q_fp8_dir)
            summary["stage3_quality"]["fp8_kv"] = q_fp8
            print(f"  FP8 KV quality: {q_fp8['passed']}/{q_fp8['total']} ({100*q_fp8['pass_rate']:.1f}%) | {q_fp8['by_category']}", flush=True)
            sync_to_drive(out, args.drive, relative)

            if not args.skip_offload:
                print("\n--- Stage 2a: GPU-Only APC Eviction Baseline (12x8k docs) ---", flush=True)
                g_dir = out / "stage2_kv_offload" / "gpu_only_apc"
                g_dir.mkdir(parents=True)
                g_res = run_kv_offload_probe(port, g_dir)
                summary["stage2_kv_offload"]["gpu_only_apc"] = {"status": "ok", "kv_cache_tokens": kv_tokens, **g_res}
                print(
                    f"  GPU-only: cold_TTFT={g_res['cold_early_docs_mean_ttft_ms']} ms -> "
                    f"evicted_requery_TTFT={g_res['requery_evicted_mean_ttft_ms']} ms (speedup={g_res['ttft_speedup_ratio']}x)",
                    flush=True,
                )
                sync_to_drive(out, args.drive, relative)

        # Server 2: Native CPU KV Offloading (Stage 2b)
        if not args.skip_offload:
            print(f"\n=== Server 2: Native CPU KV Offloading ({args.offload_size_gib} GiB host RAM) ===", flush=True)
            off_dir = out / "stage2_kv_offload" / "cpu_offload_apc"
            off_dir.mkdir(parents=True)
            try:
                with serve_model(
                    python, model_path, off_dir,
                    max_num_seqs=MAX_NUM_SEQS, max_model_len=MAX_MODEL_LEN,
                    gpu_memory_utilization=GPU_MEMORY_UTIL, kv_cache_dtype="fp8",
                    enforce_eager=False, enable_prefix_caching=True,
                    extra_args=(
                        "--disable-hybrid-kv-cache-manager",
                        "--kv-offloading-backend", "native",
                        "--kv-offloading-size", str(args.offload_size_gib),
                    ),
                ) as (port, ready_s):
                    kv_tokens_off = parse_kv_cache_tokens(off_dir / "server.log")
                    save_json(off_dir / "server_startup.json", dict(server_ready_seconds=ready_s, kv_cache_tokens=kv_tokens_off))
                    run_batch(port, [make_chat_payload("Reply OK.", max_tokens=8)], concurrency=1, phase="warmup")
                    o_res = run_kv_offload_probe(port, off_dir)
                    summary["stage2_kv_offload"]["cpu_offload_apc"] = {"status": "ok", "kv_cache_tokens": kv_tokens_off, **o_res}
                    print(
                        f"  CPU offload ({args.offload_size_gib} GiB): cold_TTFT={o_res['cold_early_docs_mean_ttft_ms']} ms -> "
                        f"evicted_requery_TTFT={o_res['requery_evicted_mean_ttft_ms']} ms (speedup={o_res['ttft_speedup_ratio']}x)",
                        flush=True,
                    )
            except Exception as error:
                print(f"CPU KV offload arm failed: {error}", file=sys.stderr, flush=True)
                save_json(off_dir / "error.json", {"error": str(error), "traceback": traceback.format_exc()})
                summary["stage2_kv_offload"]["cpu_offload_apc"] = {"status": "failed", "error": str(error)}
            sync_to_drive(out, args.drive, relative)

        # Server 3: FP16 KV Quality Control (Stage 3b)
        if not args.skip_fp16_quality:
            print("\n=== Server 3: FP16 KV Control (24-Task Quality Suite) ===", flush=True)
            fp16_dir = out / "stage3_quality" / "fp16_kv"
            fp16_dir.mkdir(parents=True)
            try:
                with serve_model(
                    python, model_path, fp16_dir,
                    max_num_seqs=MAX_NUM_SEQS, max_model_len=MAX_MODEL_LEN,
                    gpu_memory_utilization=GPU_MEMORY_UTIL, kv_cache_dtype="auto",
                    enforce_eager=False, enable_prefix_caching=True,
                ) as (port, ready_s):
                    kv_tokens_fp16 = parse_kv_cache_tokens(fp16_dir / "server.log")
                    save_json(fp16_dir / "server_startup.json", dict(server_ready_seconds=ready_s, kv_cache_tokens=kv_tokens_fp16))
                    run_batch(port, [make_chat_payload("Reply OK.", max_tokens=8)], concurrency=1, phase="warmup")
                    q_fp16 = evaluate_quality_suite(port, python_exe=str(python), out_dir=fp16_dir)
                    summary["stage3_quality"]["fp16_kv"] = q_fp16
                    print(f"  FP16 KV quality: {q_fp16['passed']}/{q_fp16['total']} ({100*q_fp16['pass_rate']:.1f}%) | {q_fp16['by_category']}", flush=True)
            except Exception as error:
                print(f"FP16 KV quality control failed: {error}", file=sys.stderr, flush=True)
                save_json(fp16_dir / "error.json", {"error": str(error), "traceback": traceback.format_exc()})
                summary["stage3_quality"]["fp16_kv"] = {"status": "failed", "error": str(error)}
            sync_to_drive(out, args.drive, relative)

        save_json(out / "summary.json", summary)
        run_logged(
            [str(python), "-c", PLOT_SCRIPT, str(out)],
            out / "plot.log",
            env_overrides={"MPLBACKEND": "Agg"},
        )
        sync_to_drive(out, args.drive, relative)

    run_experiment(
        args, "long_context_quality_l4", "L4 long-context, KV offload, and quality suite",
        workload,
        extra_sources=(
            Path(__file__),
            Path(__file__).with_name("stream_benchmark.py"),
            Path(__file__).with_name("arrival_benchmark.py"),
            Path(__file__).with_name("mixed_benchmark.py"),
            Path(__file__).with_name("output_length_benchmark.py"),
            Path(__file__).with_name("optimization_benchmark.py"),
        ),
        expected_gpu="NVIDIA L4",
    )


if __name__ == "__main__":
    main()
