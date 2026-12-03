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
    import stream_benchmark as benchmark


def event(elapsed, chunk):
    return {"elapsed_seconds": elapsed, "data": json.dumps(chunk)}


def recorded_stream():
    return [
        event(0.01, {"choices": [{"delta": {"role": "assistant"}}]}),
        event(0.12, {"choices": [{"delta": {"content": ""}, "token_ids": [10]}]}),
        event(0.30, {"choices": [{"token_ids": [11, 12], "finish_reason": "length"}]}),
        event(0.31, {"choices": [], "usage": {"prompt_tokens": 32, "completion_tokens": 3}}),
        {"elapsed_seconds": 0.32, "data": "[DONE]"},
    ]


class StreamBenchmarkTests(unittest.TestCase):
    def test_latency_uses_output_token_events(self):
        metrics = benchmark.summarize_stream(recorded_stream(), expected_output_tokens=3)
        self.assertEqual(metrics["output_tokens"], 3)
        self.assertAlmostEqual(metrics["ttft_ms"], 120)
        self.assertAlmostEqual(metrics["tpot_ms"], 90)
        self.assertAlmostEqual(metrics["e2e_ms"], 320)

    def test_incomplete_or_mismatched_stream_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, r"closed before \[DONE\]"):
            benchmark.summarize_stream(recorded_stream()[:-1], expected_output_tokens=3)
        events = recorded_stream()
        events[-2] = event(0.31, {"usage": {"prompt_tokens": 32, "completion_tokens": 4}})
        with self.assertRaisesRegex(RuntimeError, "disagrees"):
            benchmark.summarize_stream(events, expected_output_tokens=3)

    def test_summary_excludes_warmups_and_keeps_failed_requests(self):
        events = recorded_stream()
        metrics = benchmark.summarize_stream(events, expected_output_tokens=3)
        records = [
            dict(request_index=1, phase="warmup", status="ok", events=events, **metrics),
            dict(request_index=2, phase="measured", status="ok", events=events,
                 dispatch_offset_seconds=1, completion_offset_seconds=1.32, **metrics),
            dict(request_index=3, phase="measured", status="failed", events=[], error="timeout",
                 dispatch_offset_seconds=1.1, completion_offset_seconds=2.5),
        ]
        with TemporaryDirectory() as directory:
            out = Path(directory)
            summary = benchmark.save_measurements(out, records, concurrency=2, ready_seconds=2)
            self.assertEqual(summary["output_tokens"], 3)
            self.assertEqual(summary["output_tokens_per_second"], 2)
            self.assertEqual(summary["peak_measured_in_flight"], 2)
            self.assertEqual(summary["measured_requests_failed"], 1)
            self.assertFalse(summary["measurement_complete"])
            self.assertIn("timeout", (out / "requests.csv").read_text(encoding="utf-8"))

    def test_workers_dispatch_overlapping_requests(self):
        metrics = benchmark.summarize_stream(recorded_stream(), expected_output_tokens=3)
        for concurrency in benchmark.CONCURRENCIES:
            with self.subTest(concurrency=concurrency):
                barrier = Barrier(concurrency)

                def stream_request(port, body, events, started):
                    barrier.wait(timeout=3)
                    return {**metrics, "e2e_ms": 1000 * (time.perf_counter() - started)}

                records = []
                with patch.object(benchmark, "stream_request", side_effect=stream_request):
                    benchmark.collect_requests(records, 8000, b"", time.perf_counter(), concurrency, "measured", concurrency)
                self.assertEqual(len(records), concurrency)
                self.assertTrue(all(row["status"] == "ok" for row in records))
                self.assertLess(
                    max(row["dispatch_offset_seconds"] for row in records),
                    min(row["completion_offset_seconds"] for row in records),
                )

    def test_long_prompt_uses_exact_rendered_count(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            for name in benchmark.LONG_PROMPT_SOURCES:
                (out / name).write_text("result = value + 1\n" * 200, encoding="utf-8")

            def tokenize(port, route, timeout, payload):
                self.assertEqual(route, "/tokenize")
                self.assertTrue(payload["add_generation_prompt"])
                self.assertFalse(payload["add_special_tokens"])
                self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
                count = len(payload["messages"][0]["content"]) + 14
                return 200, json.dumps({"count": count}).encode()

            with patch.object(benchmark, "request", side_effect=tokenize):
                messages = benchmark.prepare_long_prompt(8000, out, {"enable_thinking": False})
            tokenization = json.loads((out / "prompt_tokenization.json").read_text(encoding="utf-8"))
            self.assertEqual(tokenization["count"], 4096)
            self.assertEqual(len(messages[0]["content"]) + 14, 4096)

    def test_requests_with_the_wrong_input_length_are_rejected(self):
        records = []
        metrics = {"input_tokens": 4095, "e2e_ms": 20}
        with patch.object(benchmark, "stream_request", return_value=metrics):
            benchmark.collect_requests(
                records, 8000, b"", time.perf_counter(), 1, "measured", 1, expected_input_tokens=4096,
            )
        self.assertEqual(records[0]["status"], "failed")
        self.assertIn("got 4095", records[0]["error"])


if __name__ == "__main__":
    unittest.main()
