import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
ENGINE_PATH = ROOT / "engines" / "vllm"
with patch.object(sys, "path", [str(ENGINE_PATH), *sys.path]):
    import long_context_quality_benchmark as lcq


class LongContextQualityTests(unittest.TestCase):
    def test_haystack_document_contains_unique_needle_and_scales_length(self):
        d8 = lcq.build_haystack_document(doc_id="docA", target_tokens=8000, needle_code="TOKEN-8K", needle_depth=0.2)
        d16 = lcq.build_haystack_document(doc_id="docB", target_tokens=16000, needle_code="TOKEN-16K", needle_depth=0.8)
        self.assertIn("TOKEN-8K", d8)
        self.assertIn("TOKEN-16K", d16)
        self.assertGreater(len(d16), len(d8) * 1.7)
        # Distinct doc_ids should produce distinct prefixes.
        self.assertNotEqual(d8[:300], d16[:300])

    def test_math_expected_answers_are_exact(self):
        # Verify every math problem expected answer programmatically.
        a = [2, 5]
        for _ in range(4):
            a.append(2 * a[-1] - a[-2] + 2)
        computed = {
            "math_kv_fp8": str(2 * 48 * 4 * 128 * 1),
            "math_kv_slots": str(4_194_304_000 // 49_152),
            "math_roofline": str(int(300 / 2.0)),
            "math_workday_cost": str(int(round(0.75 * 10 * 22))),
            "math_modular": str((17**3 + 29 * 13) % 97),
            "math_combinatorics": str(math.comb(12, 3)),
            "math_tokens_budget": str(20 * 150 * 240),
            "math_recurrence": str(a[5]),
        }
        for task in lcq.MATH_TASKS:
            self.assertEqual(task["expected"], computed[task["id"]], f"Mismatch in {task['id']}")
            ok, _ = lcq.grade_math_task(f"Step by step... ANSWER: {task['expected']}", task["expected"])
            self.assertTrue(ok)
            bad, _ = lcq.grade_math_task("ANSWER: 99999999", task["expected"])
            self.assertFalse(bad)

    def test_code_json_and_niah_graders(self):
        code_resp = "```python\ndef is_prime(n: int) -> bool:\n    if n < 2: return False\n    for d in range(2, int(n**0.5) + 1):\n        if n % d == 0: return False\n    return True\n```"
        ok, detail = lcq.grade_code_task(code_resp, lcq.CODE_TASKS[0]["tests"])
        self.assertTrue(ok, detail)
        bad, _ = lcq.grade_code_task("```python\ndef is_prime(n): return True\n```", lcq.CODE_TASKS[0]["tests"])
        self.assertFalse(bad)

        j_task = lcq.JSON_TASKS[0]
        ok_j, _ = lcq.grade_json_task(json.dumps(j_task["expected"]), j_task["expected"])
        self.assertTrue(ok_j)
        bad_j, _ = lcq.grade_json_task('{"gpu": "wrong"}', j_task["expected"])
        self.assertFalse(bad_j)

        niah = lcq.build_niah_quality_tasks()
        self.assertEqual(len(niah), 4)
        self.assertTrue(lcq.grade_niah_task(f"The token is {niah[0]['expected']}.", niah[0]["expected"])[0])
        self.assertFalse(lcq.grade_niah_task("unknown", niah[0]["expected"])[0])

    def test_run_batch_and_summarize_records_contract(self):
        def fake_stream(port, body, events, started, *, endpoint="", expected_output_tokens=None):
            parsed = json.loads(body.decode("utf-8"))
            self.assertTrue(parsed.get("return_token_ids"))
            events.extend([
                {"elapsed_seconds": 0.10, "data": json.dumps({"choices": [{"token_ids": [1]}]})},
                {"elapsed_seconds": 0.11, "data": json.dumps({"choices": [{"token_ids": [2]}]})},
                {"elapsed_seconds": 0.12, "data": "[DONE]"},
            ])
            return dict(
                input_tokens=50, output_tokens=2, finish_reason="stop",
                ttft_ms=100.0, tpot_ms=10.0, itl_p95_ms=10.0, itl_max_ms=10.0,
                e2e_ms=120.0, request_output_tokens_per_second=16.6,
            )

        payloads = [lcq.make_chat_payload("hello", max_tokens=16, ignore_eos=False)]
        with patch.object(lcq, "stream_request", side_effect=fake_stream):
            recs, wall = lcq.run_batch(8000, payloads, concurrency=1)
        summary = lcq.summarize_records(recs, wall)
        self.assertEqual(summary["succeeded"], 1)
        self.assertAlmostEqual(summary["mean_per_user_decode_tok_s"], 100.0)
        self.assertAlmostEqual(summary["ttft_ms"]["p50"], 100.0)

    def test_notebook_13_matches_repo_sources_and_compiles(self):
        nb_path = ROOT / "notebooks/13_Long_Context_Quality_L4.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        seen = set()
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            if src.startswith("%%writefile /content/inference-lab/"):
                header, body = src.split("\n", 1)
                rel = header.removeprefix("%%writefile /content/inference-lab/").strip()
                seen.add(rel)
                expected = (ROOT / rel).read_text(encoding="utf-8").strip()
                self.assertEqual(body.strip(), expected, f"Notebook 13 cell drift in {rel}")
                compile(body, rel, "exec")
            else:
                compile(src, f"nb13_cell_{idx}", "exec")
        self.assertIn("engines/vllm/long_context_quality_benchmark.py", seen)


if __name__ == "__main__":
    unittest.main()
