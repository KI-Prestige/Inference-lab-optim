from collections import Counter
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


ENGINE_PATH = Path(__file__).resolve().parents[1] / "engines" / "vllm"
with patch.object(sys, "path", [str(ENGINE_PATH), *sys.path]):
    import mixed_benchmark as benchmark


class MixedBenchmarkTests(unittest.TestCase):
    def test_sglang_installs_missing_ninja_and_uses_the_same_path_for_probe_and_server(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "results"
            out.mkdir()
            python = root / ".venv-sglang" / "bin" / "python"
            python.parent.mkdir(parents=True)
            python.touch()

            def log_command(command, log, **kwargs):
                if log.name == "cuda_awq_probe.log":
                    log.write_text('{"ninja_version": "test"}\n', encoding="utf-8")

            with (
                patch.object(benchmark, "ROOT", root),
                patch.object(benchmark.shutil, "which", side_effect=["uv", None]) as which,
                patch.object(benchmark, "run_logged", side_effect=log_command) as run,
                patch.object(benchmark, "available_port", return_value=1234),
                patch.object(benchmark, "serve_command") as serve,
            ):
                self.assertEqual(benchmark.sglang_environment(out, root / "config.json"), python)
                benchmark.serve_sglang(python, root / "model", out)

            install, _, probe, precompile = run.call_args_list
            self.assertEqual(install.args[0][-1], "ninja")
            env = probe.kwargs["env_overrides"]
            self.assertEqual(env["PATH"].split(os.pathsep)[0], str(python.parent))
            which.assert_called_with("ninja", path=env["PATH"])
            self.assertEqual(precompile.args[1].name, "marlin_precompile.log")
            self.assertEqual(precompile.args[0][0], str(python))
            self.assertEqual(precompile.kwargs["env_overrides"], env)
            self.assertEqual(serve.call_args.kwargs["env_overrides"], env)

    def test_trace_replays_variable_lengths_and_bursts(self):
        trace = benchmark.mixed_trace()
        self.assertEqual(len(trace), 150)
        self.assertEqual(Counter(row["profile"] for row in trace), {"short": 60, "medium": 60, "long": 30})
        offsets = Counter(row["scheduled_offset_seconds"] for row in trace)
        self.assertEqual(offsets[0], 1)
        self.assertEqual(offsets[10], 5)
        self.assertEqual(offsets[22], 1)
        self.assertEqual(max(offsets), 290)

    def test_cost_counts_failures_as_misses_and_includes_drain(self):
        base = dict(phase="measured", profile="short", dispatch_offset_seconds=0, dispatch_lag_ms=0, events=[])
        records = [
            dict(base, request_index=1, status="ok", ttft_ms=900, e2e_ms=12000, tpot_ms=60,
                 input_tokens=44, output_tokens=64, completion_offset_seconds=12),
            dict(base, request_index=2, status="ok", ttft_ms=1900, e2e_ms=16000, tpot_ms=80,
                 input_tokens=44, output_tokens=64, completion_offset_seconds=126),
            dict(base, request_index=3, status="ok", ttft_ms=2100, e2e_ms=13000, tpot_ms=60,
                 input_tokens=44, output_tokens=64, completion_offset_seconds=13),
            dict(base, request_index=4, status="failed", error="timeout", completion_offset_seconds=10),
        ]
        targets = dict(ttft_ms=2000, e2e_ms=15000, gpu_hourly_usd=1.8)
        with TemporaryDirectory() as directory:
            summary = benchmark.summarize_replay(Path(directory), records, 4, 120, targets, "vllm", 2)
        self.assertTrue(summary["measurement_complete"])
        self.assertEqual(summary["qualifying_requests"], 1)
        self.assertEqual(summary["qualifying_share"], 0.25)
        self.assertEqual(summary["serving_seconds_including_drain"], 126)
        self.assertAlmostEqual(summary["gpu_cost_per_qualifying_request_usd"], 1.8 * 126 / 3600)

    def test_no_qualifying_requests_has_no_cost_estimate(self):
        targets = dict(ttft_ms=2000, e2e_ms=15000, gpu_hourly_usd=None)
        with TemporaryDirectory() as directory:
            summary = benchmark.summarize_replay(Path(directory), [], 150, 300, targets, "sglang", 2)
        self.assertEqual(summary["qualifying_requests_per_gpu_hour"], 0)
        self.assertIsNone(summary["gpu_cost_per_qualifying_request_at_1_usd_per_hour"])
        self.assertIsNone(summary["gpu_cost_per_qualifying_request_usd"])


if __name__ == "__main__":
    unittest.main()
