import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
ENGINE_PATH = ROOT / "engines" / "vllm"
with patch.object(sys, "path", [str(ENGINE_PATH), *sys.path]):
    import profile_l4_kernels as prof


class ProfileL4KernelsTests(unittest.TestCase):
    def test_classify_kernel_categories(self):
        self.assertEqual(prof.classify_kernel("marlin::moe_wna16_marlin_kernel_fp16"), "moe_awq_marlin_gemm")
        self.assertEqual(prof.classify_kernel("vllm::fused_moe_kernel_128"), "moe_awq_marlin_gemm")
        self.assertEqual(prof.classify_kernel("flashinfer::BatchDecodeWithPagedKVCacheKernel"), "attention_kv_cache")
        self.assertEqual(prof.classify_kernel("vllm::moe_align_block_size_kernel"), "moe_routing_permute")
        self.assertEqual(prof.classify_kernel("vllm::marlin_gemm_4bit_kernel"), "dense_linear_gemm")
        self.assertEqual(prof.classify_kernel("vllm::rms_norm_kernel"), "norm_rope_elementwise")
        self.assertEqual(prof.classify_kernel("Memcpy DtoD (Device -> Device)", "gpu_memcpy"), "memcpy_memset_comm")
        self.assertEqual(prof.classify_kernel("mystery_custom_op"), "other_cuda_kernels")

    def test_parse_kineto_trace_json_and_gz(self):
        trace = {
            "traceEvents": [
                {"ph": "X", "cat": "kernel", "name": "moe_wna16_marlin_kernel", "ts": 1000, "dur": 6000},
                {"ph": "X", "cat": "kernel", "name": "BatchDecodeWithPagedKVCacheKernel", "ts": 7000, "dur": 2000},
                {"ph": "X", "cat": "kernel", "name": "rms_norm_kernel", "ts": 9000, "dur": 1000},
                {"ph": "X", "cat": "cpu_op", "name": "aten::linear", "ts": 1000, "dur": 9000},
                {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy HtoD", "ts": 10500, "dur": 1000},
            ]
        }
        with TemporaryDirectory() as tmp:
            p_json = Path(tmp) / "sample.pt.trace.json"
            p_json.write_text(json.dumps(trace), encoding="utf-8")
            res = prof.parse_kineto_trace(p_json, generated_tokens=1)
            self.assertEqual(res["kernel_events"], 4)
            self.assertAlmostEqual(res["total_gpu_kernel_ms"], 10.0)
            self.assertAlmostEqual(res["gpu_kernel_ms_per_token"], 10.0)
            self.assertEqual(res["categories"][0]["category"], "moe_awq_marlin_gemm")
            self.assertAlmostEqual(res["categories"][0]["share_pct"], 60.0)

            p_gz = Path(tmp) / "sample.pt.trace.json.gz"
            with gzip.open(p_gz, "wt", encoding="utf-8") as fh:
                json.dump(trace, fh)
            res_gz = prof.parse_kineto_trace(p_gz, generated_tokens=2)
            self.assertAlmostEqual(res_gz["gpu_kernel_ms_per_token"], 5.0)

    def test_parse_server_diagnostics(self):
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "server.log"
            log.write_text(
                "INFO: Using FlashInfer backend on V1 engine.\n"
                "WARNING: Using default MoE config. Performance might be sub-optimal!\n"
                "INFO: Capturing CUDA graphs (mixed prefill-decode, PIECEWISE)\n"
                "INFO: GPU KV cache size: 85,104 tokens\n",
                encoding="utf-8",
            )
            diag = prof.parse_server_diagnostics(log)
            self.assertEqual(diag["kv_cache_tokens"], 85104)
            self.assertTrue(diag["default_moe_config_fallback"])
            self.assertTrue(len(diag["attention_backend_lines"]) >= 1)
            self.assertTrue(len(diag["cudagraph_lines"]) >= 1)

    def test_build_ablation_arms_and_prefill_prompt(self):
        arms = prof.build_ablation_arms()
        self.assertEqual(len(arms), 5)
        subset = prof.build_ablation_arms(["baseline_fp8_default", "attn_triton_fp8"])
        self.assertEqual([a["name"] for a in subset], ["baseline_fp8_default", "attn_triton_fp8"])
        prompt = prof.build_long_prefill_prompt("nonce-42")
        self.assertIn("nonce-42", prompt)
        self.assertGreater(len(prompt), 12000)

    def test_run_batch_and_summarize_records_contract(self):
        def fake_stream(port, body, events, started, *, endpoint="", expected_output_tokens=None):
            parsed = json.loads(body.decode("utf-8"))
            self.assertTrue(parsed.get("return_token_ids"))
            events.extend([
                {"elapsed_seconds": 0.05, "data": json.dumps({"choices": [{"token_ids": [1]}]})},
                {"elapsed_seconds": 0.06, "data": json.dumps({"choices": [{"token_ids": [2]}]})},
                {"elapsed_seconds": 0.07, "data": "[DONE]"},
            ])
            return dict(
                input_tokens=12, output_tokens=2, finish_reason="length",
                ttft_ms=50.0, tpot_ms=10.0, itl_p95_ms=10.0, itl_max_ms=10.0,
                e2e_ms=70.0, request_output_tokens_per_second=28.5,
            )

        payloads = [prof.make_chat_payload("hello", max_tokens=2, ignore_eos=True)]
        with patch.object(prof, "stream_request", side_effect=fake_stream):
            recs, wall = prof.run_batch(8000, payloads, concurrency=1)
        summary = prof.summarize_records(recs, wall)
        self.assertEqual(summary["succeeded"], 1)
        self.assertAlmostEqual(summary["mean_per_user_decode_tok_s"], 100.0)
        self.assertAlmostEqual(summary["ttft_ms"]["p50"], 50.0)
        self.assertAlmostEqual(summary["tpot_ms"]["p50"], 10.0)

    def test_notebook_12_matches_repo_sources_and_compiles(self):
        nb_path = ROOT / "notebooks/12_Kernel_Profiler_L4.ipynb"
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
                self.assertEqual(body.strip(), expected, f"Notebook 12 cell drift in {rel}")
                compile(body, rel, "exec")
            else:
                compile(src, f"nb12_cell_{idx}", "exec")
        self.assertIn("engines/vllm/profile_l4_kernels.py", seen)


if __name__ == "__main__":
    unittest.main()
