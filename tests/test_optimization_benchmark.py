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
    import optimization_benchmark as opt
    import smoke_test
    import stream_benchmark


def event(elapsed, chunk):
    return {"elapsed_seconds": elapsed, "data": json.dumps(chunk)}


class OptimizationBenchmarkTests(unittest.TestCase):
    def test_serve_model_flag_combinations(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            python = out / ".venv" / "bin" / "python"
            with (
                patch.object(smoke_test, "available_port", return_value=8123),
                patch.object(smoke_test, "serve_command") as serve,
            ):
                smoke_test.serve_model(
                    python, out / "model", out,
                    max_num_seqs=32, max_model_len=4352,
                    gpu_memory_utilization=0.90, kv_cache_dtype="fp8",
                    enforce_eager=False, enable_prefix_caching=True,
                    max_num_batched_tokens=1024,
                )
            cmd = serve.call_args.args[0]
            env = serve.call_args.kwargs["env_overrides"]
            self.assertEqual(env["PATH"].split(smoke_test.os.pathsep)[0], str(python.parent))
            self.assertNotIn("--enforce-eager", cmd)
            self.assertIn("--enable-prefix-caching", cmd)
            self.assertNotIn("--no-enable-prefix-caching", cmd)
            self.assertEqual(cmd[cmd.index("--kv-cache-dtype") + 1], "fp8")
            self.assertEqual(cmd[cmd.index("--gpu-memory-utilization") + 1], "0.9")
            self.assertEqual(cmd[cmd.index("--max-num-batched-tokens") + 1], "1024")
            self.assertEqual(cmd[cmd.index("--max-num-seqs") + 1], "32")

    def test_winner_prefers_kv_headroom_within_e2e_noise_band(self):
        arms = opt.build_arms()
        results = [
            dict(arm="compiled_mem85_fp16kv", label="0.85", status="ok", measurement_complete=True,
                 failed_requests=0, kv_cache_dtype="auto", kv_cache_tokens=25584, qualifying_requests=150,
                 qualifying_requests_per_gpu_hour=1800.0,
                 latency={"ttft_ms": {"p50": 747.0}, "e2e_ms": {"p95": 6552.0}}, itl_ms={"p95": 31.3}),
            dict(arm="compiled_mem90_fp16kv", label="0.90", status="ok", measurement_complete=True,
                 failed_requests=0, kv_cache_dtype="auto", kv_cache_tokens=42512, qualifying_requests=150,
                 qualifying_requests_per_gpu_hour=1800.0,
                 latency={"ttft_ms": {"p50": 390.0}, "e2e_ms": {"p95": 6572.0}}, itl_ms={"p95": 31.2}),
        ]
        winner, _ = opt.select_winning_arm(arms, results, None)
        self.assertEqual(winner["name"], "compiled_mem90_fp16kv")

    def test_server_failure_excerpt_surfaces_engine_core_error(self):
        with TemporaryDirectory() as directory:
            log = Path(directory) / "server.log"
            log.write_text(
                "(EngineCore pid=1) ERROR core.py FileNotFoundError: 'ninja'\n"
                + "\n".join(f"(APIServer pid=2) line {i}" for i in range(80)),
                encoding="utf-8",
            )
            excerpt = smoke_test.server_failure_excerpt(log)
            self.assertIn("FileNotFoundError: 'ninja'", excerpt)

    def test_itl_and_natural_eos_stream_summary(self):
        events = [
            event(0.10, {"choices": [{"delta": {"content": "Hi"}, "token_ids": [1]}]}),
            event(0.15, {"choices": [{"delta": {"content": " there"}, "token_ids": [2]}]}),
            event(0.45, {"choices": [{"delta": {"content": "!"}, "token_ids": [3], "finish_reason": "stop"}]}),
            event(0.46, {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 3}}),
            {"elapsed_seconds": 0.47, "data": "[DONE]"},
        ]
        metrics = stream_benchmark.summarize_stream(events, expected_output_tokens=None)
        self.assertAlmostEqual(metrics["ttft_ms"], 100.0)
        self.assertAlmostEqual(metrics["tpot_ms"], 175.0)
        self.assertAlmostEqual(metrics["itl_max_ms"], 300.0)
        pooled = stream_benchmark.summarize_itl([{"events": events}])
        self.assertAlmostEqual(pooled["mean"], 175.0)
        self.assertAlmostEqual(pooled["max"], 300.0)

        one_token = [
            event(0.10, {"choices": [{"delta": {"content": "42"}, "token_ids": [1], "finish_reason": "stop"}]}),
            event(0.11, {"choices": [], "usage": {"prompt_tokens": 8, "completion_tokens": 1}}),
            {"elapsed_seconds": 0.12, "data": "[DONE]"},
        ]
        single = stream_benchmark.summarize_stream(one_token, expected_output_tokens=None)
        self.assertIsNone(single["tpot_ms"])
        self.assertIsNone(single["itl_max_ms"])

    def test_build_arms_marks_fp16_and_fp8_quality_gates(self):
        arms = opt.build_arms()
        self.assertEqual(len(arms), 4)
        gated = [a["name"] for a in arms if a["run_quality_gate"]]
        self.assertEqual(gated, ["compiled_mem90_fp16kv", "compiled_mem90_fp8kv"])
        with_eager = opt.build_arms(run_eager_baseline=True)
        self.assertEqual(len(with_eager), 5)
        self.assertTrue(with_eager[0]["enforce_eager"])

    def test_metrics_and_kv_log_parsing(self):
        body = b"""# HELP vllm metrics
vllm:num_requests_waiting{engine="0"} 2.0
vllm:num_requests_running{engine="0"} 6.0
vllm:kv_cache_usage_perc{engine="0"} 0.55
vllm:num_preemptions_total{engine="0"} 1.0
vllm:prefix_cache_hits_total{engine="0"} 4000.0
vllm:prefix_cache_queries_total{engine="0"} 5000.0
"""
        with patch.object(opt, "request", return_value=(200, body)):
            parsed = opt.read_vllm_metrics(8000)
        self.assertEqual(parsed["waiting_requests"], 2.0)
        self.assertEqual(parsed["preemptions_total"], 1.0)
        self.assertEqual(parsed["prefix_cache_hits_total"], 4000.0)

        with TemporaryDirectory() as directory:
            log = Path(directory) / "server.log"
            log.write_text("INFO: GPU KV cache size: 62,048 tokens\n", encoding="utf-8")
            self.assertEqual(opt.parse_kv_cache_tokens(log), 62048)

    def test_quality_gate_blocks_regressed_fp8_from_winning(self):
        arms = opt.build_arms()
        fp16_gate = dict(
            arm="compiled_mem90_fp16kv", prompts_total=2, prompts_succeeded=2,
            objective_total=2, objective_passed=2, degenerate_count=0,
            results=[
                dict(id="a", response="1591", objective_pass=True, output_tokens=5),
                dict(id="b", response="781", objective_pass=True, output_tokens=5),
            ],
        )
        fp8_gate_bad = dict(
            arm="compiled_mem90_fp8kv", prompts_total=2, prompts_succeeded=2,
            objective_total=2, objective_passed=1, degenerate_count=0,
            results=[
                dict(id="a", response="1591", objective_pass=True, output_tokens=5),
                dict(id="b", response="780", objective_pass=False, output_tokens=5),
            ],
        )
        comp = opt.compare_quality_gates(fp16_gate, fp8_gate_bad)
        self.assertFalse(comp["fp8_passed_quality_gate"])

        results = [
            dict(arm="compiled_mem90_fp16kv", label="FP16", status="ok", measurement_complete=True,
                 failed_requests=0, kv_cache_dtype="auto", qualifying_requests=140,
                 qualifying_requests_per_gpu_hour=1650.0,
                 latency={"e2e_ms": {"p95": 11000.0}}, itl_ms={"p95": 45.0}),
            dict(arm="compiled_mem90_fp8kv", label="FP8", status="ok", measurement_complete=True,
                 failed_requests=0, kv_cache_dtype="fp8", qualifying_requests=150,
                 qualifying_requests_per_gpu_hour=1780.0,
                 latency={"e2e_ms": {"p95": 10000.0}}, itl_ms={"p95": 40.0}),
        ]
        winner, info = opt.select_winning_arm(arms, results, comp)
        self.assertEqual(winner["name"], "compiled_mem90_fp16kv")
        self.assertTrue(info["fp8_blocked"])

        self.assertTrue(opt.has_repetition_loop("repeat this exact phrase! " * 10))
        self.assertFalse(opt.has_repetition_loop("Prefill is compute-bound while decode is memory-bandwidth-bound."))

    def test_prefix_trace_alternates_steady_and_bursts(self):
        trace = opt.prefix_trace(120)
        self.assertEqual(len(trace), 60)
        offsets = Counter(row["scheduled_offset_seconds"] for row in trace)
        self.assertEqual(offsets[0], 1)
        self.assertEqual(offsets[10], 5)
        self.assertEqual(offsets[110], 5)

    def test_notebook_07_matches_repo_sources_and_prompts(self):
        nb_path = ROOT / "notebooks/07_vLLM_Optimization_Suite_L4.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        seen_files = set()
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            if not src.startswith("%%writefile /content/inference-lab/"):
                continue
            header, body = src.split("\n", 1)
            rel = header.removeprefix("%%writefile /content/inference-lab/").strip()
            seen_files.add(rel)
            if rel == "mixed_prompts.json":
                prompts = json.loads(body)
                self.assertEqual(len(prompts["short"]), 44)
                self.assertEqual(len(prompts["medium"]), 1024)
                self.assertEqual(len(prompts["long"]), 4096)
            else:
                expected = (ROOT / rel).read_text(encoding="utf-8").strip()
                self.assertEqual(body.strip(), expected, f"Notebook cell drift in {rel}")
        self.assertIn("engines/vllm/optimization_benchmark.py", seen_files)
        self.assertIn("mixed_prompts.json", seen_files)


if __name__ == "__main__":
    unittest.main()
