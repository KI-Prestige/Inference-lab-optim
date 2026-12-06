import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
LLAMA_DIR = ROOT / "engines" / "llama_cpp"
with patch.object(sys, "path", [str(LLAMA_DIR), *sys.path]):
    import qwen4_benchmark as q4


class Qwen4BenchmarkTests(unittest.TestCase):
    def test_pinned_checkpoint_and_llama_cpp_release(self):
        self.assertEqual(q4.QWEN4_REPO_ID, "unsloth/Qwen4-35B-A3B-GGUF")
        self.assertEqual(len(q4.QWEN4_REVISION), 40)
        self.assertEqual(q4.QWEN4_LICENSE, "apache-2.0")
        self.assertEqual(q4.LLAMA_CPP_TAG, "b12977")
        self.assertEqual(len(q4.QUANT_SHARDS["UD-IQ4_XS"]), 2)

    def test_build_arms_and_ple_mtp_cli_flags(self):
        arms = q4.build_qwen4_arms(local_model_root=Path("/models/qwen4"), include_q3=True)
        self.assertEqual(
            [a["name"] for a in arms],
            ["qwen4_iq4xs_base", "qwen4_iq4xs_mtp2", "qwen4_iq4xs_mtp4", "qwen4_q3kxl_mtp2"],
        )
        base_cmd = q4.build_llama_server_command(Path("/bin/llama-server"), arms[0], 8123)
        self.assertIn("-ot", base_cmd)
        self.assertIn("per_layer_token_embd=CPU", base_cmd)
        self.assertNotIn("--spec-type", base_cmd)

        mtp_cmd = q4.build_llama_server_command(Path("/bin/llama-server"), arms[1], 8124)
        self.assertIn("--spec-type", mtp_cmd)
        self.assertIn("draft-mtp", mtp_cmd)
        self.assertIn("--spec-draft-n-max", mtp_cmd)
        self.assertIn("2", mtp_cmd)

    def test_parse_openai_sse_events_with_mtp_timings(self):
        events = [
            {"elapsed_seconds": 0.120, "data": json.dumps({"choices": [{"delta": {"content": "Hello"}}]})},
            {"elapsed_seconds": 0.130, "data": json.dumps({"choices": [{"delta": {"content": " world"}}]})},
            {"elapsed_seconds": 0.140, "data": json.dumps({
                "choices": [{"delta": {"content": "!"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 25, "completion_tokens": 3},
                "timings": {"predicted_per_second": 100.0, "draft_n": 4, "draft_n_accepted": 3},
            })},
            {"elapsed_seconds": 0.141, "data": "[DONE]"},
        ]
        res = q4.parse_openai_sse_events(events)
        self.assertEqual(res["input_tokens"], 25)
        self.assertEqual(res["output_tokens"], 3)
        self.assertAlmostEqual(res["ttft_ms"], 120.0, places=2)
        self.assertAlmostEqual(res["tpot_ms"], 10.0, places=2)
        self.assertAlmostEqual(res["decode_tokens_per_second"], 100.0, places=2)
        self.assertEqual(res["draft_n"], 4)
        self.assertEqual(res["draft_n_accepted"], 3)
        self.assertEqual(res["text"], "Hello world!")

    def test_notebook_15_matches_repo_sources_and_compiles(self):
        nb_path = ROOT / "notebooks/15_Qwen4_35B_A3B_L4_Benchmark.ipynb"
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
                self.assertEqual(body.strip(), expected, f"Notebook 15 cell drift in {rel}")
                compile(body, rel, "exec")
            else:
                compile(src, f"nb15_cell_{idx}", "exec")
        self.assertIn("engines/llama_cpp/qwen4_benchmark.py", seen)
        self.assertIn("engines/vllm/long_context_quality_benchmark.py", seen)
        self.assertIn("engines/vllm/speculative_benchmark.py", seen)


if __name__ == "__main__":
    unittest.main()
