import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
ENGINE_PATH = ROOT / "engines" / "vllm"
with patch.object(sys, "path", [str(ENGINE_PATH), *sys.path]):
    import a100_architecture_benchmark as a100


class A100BenchmarkTests(unittest.TestCase):
    def test_pinned_dense_metadata_and_fp16_kv_on_ampere(self):
        self.assertEqual(a100.DENSE_MODEL_ID, "Qwen/Qwen3-32B-AWQ")
        self.assertEqual(len(a100.DENSE_MODEL_REVISION), 40)
        self.assertEqual(a100.A100_KV_CACHE_DTYPE, "auto")

    def test_build_a100_arms_selection(self):
        arms = a100.build_a100_arms(
            moe_path=Path("/models/moe"),
            eagle3_path=Path("/models/eagle3"),
            dense_path=Path("/models/dense"),
        )
        self.assertEqual(
            [a["name"] for a in arms],
            ["moe_baseline", "moe_eagle3_k2", "moe_eagle3_k3", "moe_eagle3_k4", "dense_qwen3_32b_awq"],
        )
        subset = a100.build_a100_arms(
            moe_path=Path("/models/moe"),
            eagle3_path=Path("/models/eagle3"),
            dense_path=Path("/models/dense"),
            selected_names=["moe_baseline", "dense_qwen3_32b_awq"],
        )
        self.assertEqual([a["name"] for a in subset], ["moe_baseline", "dense_qwen3_32b_awq"])

    def test_unit_cost_comparison_calculation(self):
        fake_arms = [
            dict(
                arm="moe_baseline", status="ok",
                solo_general=dict(mean_per_user_decode_tok_s=240.0),
                concurrencies={"8": dict(aggregate_output_tok_s=1200.0)},
            )
        ]
        rows = a100.compute_unit_cost_comparison(fake_arms)
        l4_rows = [r for r in rows if "L4" in r["hardware"]]
        a100_rows = [r for r in rows if "A100" in r["hardware"]]
        self.assertEqual(len(l4_rows), 4)
        self.assertEqual(len(a100_rows), 6)  # 2 slices * 3 hourly rates
        c8_220 = next(r for r in a100_rows if r["arm"] == "moe_baseline_c8_agg" and r["hourly_usd"] == 2.20)
        expected_100pct = (2.20 / (1200.0 * 3600.0)) * 1_000_000.0
        self.assertAlmostEqual(c8_220["usd_per_1m_output_tokens_at_100pct_util"], round(expected_100pct, 4))

    def test_run_prompt_batch_and_summarize_slice_contract(self):
        def fake_stream(port, body, events, started, *, endpoint="", expected_output_tokens=None):
            parsed = json.loads(body.decode("utf-8"))
            self.assertTrue(parsed.get("return_token_ids"))
            events.extend([
                {"elapsed_seconds": 0.04, "data": json.dumps({"choices": [{"token_ids": [1]}]})},
                {"elapsed_seconds": 0.045, "data": json.dumps({"choices": [{"token_ids": [2]}]})},
                {"elapsed_seconds": 0.05, "data": "[DONE]"},
            ])
            return dict(
                input_tokens=30, output_tokens=2, finish_reason="stop",
                ttft_ms=40.0, tpot_ms=5.0, itl_p95_ms=5.0, itl_max_ms=5.0,
                e2e_ms=50.0, request_output_tokens_per_second=40.0,
            )

        items = [dict(id="p1", workload="general", prompt="test")]
        with patch.object(a100, "stream_request", side_effect=fake_stream):
            recs, wall = a100.run_prompt_batch(8000, a100.SERVED_MODEL, items, concurrency=1)
        summary = a100.summarize_slice(recs, wall)
        self.assertEqual(summary["succeeded"], 1)
        self.assertAlmostEqual(summary["mean_per_user_decode_tok_s"], 200.0)
        self.assertAlmostEqual(summary["tpot_ms"]["p50"], 5.0)

    def test_notebook_14_matches_repo_sources_and_compiles(self):
        nb_path = ROOT / "notebooks/14_A100_MoE_vs_Dense_Benchmark.ipynb"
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
                self.assertEqual(body.strip(), expected, f"Notebook 14 cell drift in {rel}")
                compile(body, rel, "exec")
            else:
                compile(src, f"nb14_cell_{idx}", "exec")
        self.assertIn("engines/vllm/a100_architecture_benchmark.py", seen)
        self.assertIn("engines/vllm/speculative_benchmark.py", seen)
        self.assertIn("engines/vllm/long_context_quality_benchmark.py", seen)


if __name__ == "__main__":
    unittest.main()
