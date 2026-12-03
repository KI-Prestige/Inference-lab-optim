from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
ENGINE_PATH = ROOT / "engines" / "vllm"
with patch.object(sys, "path", [str(ENGINE_PATH), *sys.path]):
    import capacity_benchmark as cap
    import mixed_benchmark


class CapacityBenchmarkTests(unittest.TestCase):
    def test_scaled_mixed_trace_matches_notebook_06_at_30_rpm(self):
        self.assertEqual(cap.scaled_mixed_trace(30, 300), mixed_benchmark.mixed_trace(300))

    def test_scaled_traces_preserve_proportions_and_bursts(self):
        trace60 = cap.scaled_mixed_trace(60, 120)
        self.assertEqual(len(trace60), 120)
        self.assertEqual(Counter(r["profile"] for r in trace60), {"short": 48, "medium": 48, "long": 24})
        offsets = Counter(r["scheduled_offset_seconds"] for r in trace60)
        self.assertEqual(offsets[0.0], 1)
        self.assertEqual(offsets[1.0], 1)
        self.assertEqual(offsets[10.0], 5)
        self.assertEqual(offsets[15.0], 5)

        prefix180 = cap.scaled_prefix_trace(180, 120)
        self.assertEqual(len(prefix180), 360)
        p_offsets = Counter(r["scheduled_offset_seconds"] for r in prefix180)
        self.assertEqual(p_offsets[10.0], 5)

        with self.assertRaises(ValueError):
            cap.scaled_mixed_trace(45, 120)

    def test_early_stop_guard(self):
        self.assertFalse(cap.should_stop_early(dict(scheduled_requests=100, failed_requests=0, qualifying_share=0.5)))
        self.assertTrue(cap.should_stop_early(dict(scheduled_requests=100, failed_requests=0, qualifying_share=0.20)))
        self.assertTrue(cap.should_stop_early(dict(scheduled_requests=100, failed_requests=25, qualifying_share=0.75)))

    def test_tco_summary_and_csv_output(self):
        levels = [
            dict(
                mode="uncached_mixed", source="in_session", offered_requests_per_minute=90,
                kv_cache_tokens=72000, measurement_complete=True,
                scheduled_requests=180, succeeded_requests=180, failed_requests=0,
                qualifying_requests=176, qualifying_share=176 / 180,
                serving_seconds_including_drain=122.0,
                completed_requests_per_minute_in_window=88.0,
                output_tokens_per_second_including_drain=220.0,
                qualifying_requests_per_gpu_hour=3600 * 176 / 122.0,
                gpu_cost_per_qualifying_request_at_1_usd_per_hour=122.0 / (3600 * 176),
                gpu_cost_per_qualifying_request_usd=0.8 * 122.0 / (3600 * 176),
                prefix_cache_hit_rate=None, peak_kv_cache_fraction=0.45,
                waiting_peak=4.0, preemptions=0.0,
                latency={"ttft_ms": {"p50": 400, "p95": 1400}, "tpot_ms": {"p50": 25, "p95": 42}, "e2e_ms": {"p50": 4000, "p95": 9500}},
                itl_ms={"p50": 20, "p95": 35, "p99": 50, "max": 300},
            ),
        ]
        targets = dict(ttft_ms=2000, e2e_ms=15000, gpu_hourly_usd=0.8)
        with TemporaryDirectory() as directory:
            out = Path(directory)
            cap.save_suite_outputs(out, levels, targets)
            tco = json.loads((out / "tco_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(tco["modes"]["uncached_mixed"]["max_rate_at_95pct_slo_rpm"], 90)
            self.assertEqual(tco["modes"]["shared_prefix_apc"]["max_rate_at_95pct_slo_rpm"], 30)
            csv_text = (out / "comparison.csv").read_text(encoding="utf-8")
            self.assertIn("archived_run_20261203_142347_149418", csv_text)
            self.assertIn(",90,", csv_text)

    def test_notebook_08_matches_repo_sources_and_compiles(self):
        nb_path = ROOT / "notebooks/08_Capacity_Saturation_Sweep_L4.ipynb"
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
                if rel == "mixed_prompts.json":
                    prompts = json.loads(body)
                    self.assertEqual(len(prompts["short"]), 44)
                    self.assertEqual(len(prompts["medium"]), 1024)
                    self.assertEqual(len(prompts["long"]), 4096)
                else:
                    expected = (ROOT / rel).read_text(encoding="utf-8").strip()
                    self.assertEqual(body.strip(), expected, f"Notebook 08 cell drift in {rel}")
                    compile(body, rel, "exec")
            else:
                compile(src, f"nb08_cell_{idx}", "exec")
        self.assertIn("engines/vllm/capacity_benchmark.py", seen)
        self.assertIn("engines/vllm/optimization_benchmark.py", seen)
        self.assertIn("mixed_prompts.json", seen)


if __name__ == "__main__":
    unittest.main()
