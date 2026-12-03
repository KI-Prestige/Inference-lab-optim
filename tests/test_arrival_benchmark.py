import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
import time
import unittest
from unittest.mock import patch


ENGINE_PATH = Path(__file__).resolve().parents[1] / "engines" / "vllm"
with patch.object(sys, "path", [str(ENGINE_PATH), *sys.path]):
    import arrival_benchmark as benchmark


class ArrivalBenchmarkTests(unittest.TestCase):
    def test_reads_pinned_metrics_labels(self):
        body = b"""# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="0",model_name="qwen3-30b-a3b-awq"} 3.0
vllm:num_requests_running{engine="0",model_name="qwen3-30b-a3b-awq"} 7.0
vllm:kv_cache_usage_perc{engine="0",model_name="qwen3-30b-a3b-awq"} 0.94
vllm:prefix_cache_hits_total{engine="0",model_name="qwen3-30b-a3b-awq"} 0.0
"""
        with patch.object(benchmark, "request", return_value=(200, body)) as request:
            values = benchmark.read_queue(8000)
        request.assert_called_once_with(8000, "/metrics", timeout=5)
        self.assertEqual(values, dict(waiting_requests=3, running_requests=7, kv_cache_fraction=0.94))

    def test_arrivals_do_not_wait_for_prior_completions(self):
        ready = Barrier(3)

        def measure(*args, **kwargs):
            index, phase, port, body, origin = args
            dispatched = time.perf_counter() - origin
            ready.wait(timeout=2)
            return dict(request_index=index, phase=phase, dispatch_offset_seconds=dispatched,
                        completion_offset_seconds=time.perf_counter() - origin)

        records = []
        with patch.object(benchmark, "measure_request", side_effect=measure):
            benchmark.collect_arrivals(records, 8000, b"", time.perf_counter(), 1200, 0.15)
        ordered = sorted(records, key=lambda row: row["request_index"])
        self.assertEqual([row["scheduled_offset_seconds"] for row in ordered], [0.0, 0.05, 0.1])
        self.assertLess(max(row["dispatch_offset_seconds"] for row in ordered),
                        min(row["completion_offset_seconds"] for row in ordered))

    def test_burst_arrivals_share_a_dispatch_deadline(self):
        def measure(index, phase, port, body, origin, *, expected_input_tokens):
            return dict(request_index=index, dispatch_offset_seconds=time.perf_counter() - origin)

        records = []
        with patch.object(benchmark, "measure_request", side_effect=measure):
            benchmark.collect_arrivals(records, 8000, b"", time.perf_counter(), 3000, 0.2, burst_size=5)
        ordered = sorted(records, key=lambda row: row["request_index"])
        self.assertEqual([row["scheduled_offset_seconds"] for row in ordered], [0.0] * 5 + [0.1] * 5)

    def test_waiting_episode_can_clear_after_arrival_window(self):
        samples = [
            dict(offset_seconds=0, waiting_requests=0),
            dict(offset_seconds=1, waiting_requests=2),
            dict(offset_seconds=1.5, error="timeout"),
            dict(offset_seconds=2, waiting_requests=1),
            dict(offset_seconds=2.5, waiting_requests=0),
            dict(offset_seconds=3, waiting_requests=1),
        ]
        episodes = benchmark.waiting_episodes(samples, duration=2.25)
        self.assertEqual(episodes, [dict(start_offset_seconds=1, clear_offset_seconds=2.5, seconds=1.5)])
        self.assertIsNone(benchmark.waiting_episodes(samples[:4], duration=2.25)[0]["seconds"])

    def test_rate_summary_separates_arrivals_window_and_drain(self):
        token_data = json.dumps({"choices": [{"token_ids": [23, 42]}]})
        records = [
            dict(request_index=1, phase="warmup", status="ok", events=[]),
            dict(request_index=2, phase="measured", status="ok", dispatch_offset_seconds=0,
                 completion_offset_seconds=15, dispatch_lag_ms=0, input_tokens=4096, output_tokens=2,
                 events=[dict(elapsed_seconds=10, data=token_data), dict(elapsed_seconds=15, data="[DONE]")]),
            dict(request_index=3, phase="measured", status="ok", dispatch_offset_seconds=30,
                 completion_offset_seconds=65, dispatch_lag_ms=0, input_tokens=4096, output_tokens=2,
                 events=[dict(elapsed_seconds=33, data=token_data), dict(elapsed_seconds=35, data="[DONE]")]),
        ]
        samples = [
            dict(offset_seconds=1, waiting_requests=0, kv_cache_fraction=0.3),
            dict(offset_seconds=40, waiting_requests=2, kv_cache_fraction=0.9),
            dict(offset_seconds=61, waiting_requests=9, kv_cache_fraction=0.9),
        ]
        with TemporaryDirectory() as tmp, patch.object(benchmark, "WARMUP_REQUESTS", 1):
            result = benchmark.save_rate(Path(tmp), records, samples, 2, 60)
        self.assertTrue(result["measurement_complete"])
        self.assertEqual(result["requests_completed_in_window"], 1)
        self.assertEqual(result["requests_completed_after_cutoff"], 1)
        self.assertEqual(result["in_flight_at_cutoff"], 1)
        self.assertEqual(result["drain_seconds"], 5)
        self.assertAlmostEqual(result["output_tokens_per_second_in_window"], 2 / 60)
        self.assertEqual(result["waiting_mean_change"], 2)
        self.assertEqual(result["waiting_peak"], 2)


if __name__ == "__main__":
    unittest.main()
