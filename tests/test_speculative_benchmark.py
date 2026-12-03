import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
ENGINE_PATH = ROOT / "engines" / "vllm"
with patch.object(sys, "path", [str(ENGINE_PATH), *sys.path]):
    import speculative_benchmark as spec


class SpeculativeBenchmarkTests(unittest.TestCase):
    def test_build_arms_with_and_without_eagle3(self):
        no_eagle = spec.build_arms()
        self.assertEqual([a["name"] for a in no_eagle], ["baseline", "ngram_k3", "ngram_k5", "suffix"])
        with_eagle = spec.build_arms(eagle3_local_path=Path("/models/eagle3"))
        self.assertEqual(len(with_eagle), 7)
        e3 = next(a for a in with_eagle if a["name"] == "eagle3_k3")
        self.assertEqual(e3["spec_config"]["method"], "eagle3")
        self.assertEqual(e3["spec_config"]["num_speculative_tokens"], 3)
        self.assertEqual(e3["spec_config"]["model"], str(Path("/models/eagle3")))

    def test_spec_metrics_delta_and_acceptance(self):
        body = b"""# TYPE vllm:spec_decode_num_drafts_total counter
vllm:spec_decode_num_drafts_total{engine="0"} 100.0
vllm:spec_decode_num_draft_tokens_total{engine="0"} 300.0
vllm:spec_decode_num_accepted_tokens_total{engine="0"} 210.0
"""
        with patch.object(spec, "request", return_value=(200, body)):
            after = spec.read_spec_metrics(8000)
        before = dict(drafts=20.0, draft_tokens=60.0, accepted_tokens=50.0)
        delta = spec.spec_stats_delta(before, after)
        self.assertAlmostEqual(delta["acceptance_rate"], 160.0 / 240.0)
        self.assertAlmostEqual(delta["mean_accepted_tokens_per_step"], 1.0 + 160.0 / 80.0)

    def test_grounded_prompts_and_lossless_compare(self):
        grounded = spec.build_grounded_prompts()
        self.assertEqual(len(grounded), 6)
        self.assertTrue(all("```python" in p["prompt"] for p in grounded))
        comp = spec.compare_lossless_texts({"a": "hello world", "b": "exact"}, {"a": "hello world!", "b": "exact"})
        self.assertEqual(comp["compared"], 2)
        self.assertEqual(comp["exact_matches"], 1)
        self.assertAlmostEqual(comp["exact_match_rate"], 0.5)

    def test_notebook_11_matches_repo_sources_and_compiles(self):
        nb_path = ROOT / "notebooks/11_Speculative_Decoding_L4.ipynb"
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
                self.assertEqual(body.strip(), expected, f"Notebook 11 cell drift in {rel}")
                compile(body, rel, "exec")
            else:
                compile(src, f"nb11_cell_{idx}", "exec")
        self.assertIn("engines/vllm/speculative_benchmark.py", seen)


if __name__ == "__main__":
    unittest.main()
