import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
ENGINE_DIR = ROOT / "engines" / "vllm"

with patch.object(sys, "path", [str(SCRIPTS_DIR), str(ENGINE_DIR), *sys.path]):
    import qwen4_vllm_l4_benchmark as q4v
    try:
        import torch
        import quantize_qwen4_l4 as qq4
        HAS_TORCH = True
    except ImportError:
        qq4 = None
        HAS_TORCH = False


class Qwen4VllmL4Tests(unittest.TestCase):
    def test_quantizer_compiles_cleanly(self):
        src = (SCRIPTS_DIR / "quantize_qwen4_l4.py").read_text(encoding="utf-8")
        compile(src, "scripts/quantize_qwen4_l4.py", "exec")
        self.assertIn("l4_v2", src)
        self.assertIn("probe_vllm_qwen4_quant_support", src)
        self.assertIn("reuse_v1_dir", src)

    @unittest.skipUnless(HAS_TORCH, "torch not installed in local CPU environment")
    def test_quantizer_v1_and_v2_target_regex_and_config_schema(self):
        # v1 uniform W4A16 checks
        self.assertTrue(qq4.should_quantize_module("model.language_model.layers.0.mlp.experts.0.gate_proj", profile="l4_v1"))
        self.assertTrue(qq4.should_quantize_module("mtp.layers.0.mlp.experts.7.down_proj", profile="l4_v1"))
        self.assertTrue(qq4.should_quantize_module("model.language_model.layers.0.linear_attn.in_proj_qkv", profile="l4_v1"))
        self.assertTrue(qq4.should_quantize_module("model.language_model.layers.3.self_attn.q_proj", profile="l4_v1"))
        self.assertTrue(qq4.should_quantize_module("model.language_model.layers.0.mlp.shared_expert.up_proj", profile="l4_v1"))
        self.assertFalse(qq4.should_quantize_module("lm_head", profile="l4_v1"))
        self.assertFalse(qq4.should_quantize_module("model.language_model.embed_tokens", profile="l4_v1"))
        self.assertFalse(qq4.should_quantize_module("model.language_model.layers.0.linear_attn.conv1d", profile="l4_v1"))
        self.assertFalse(qq4.should_quantize_module("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0", profile="l4_v1"))
        self.assertFalse(qq4.should_quantize_module("model.visual.blocks.0.attn.proj", profile="l4_v1"))

        # v2 mixed W4/W8 checks
        self.assertEqual(qq4.target_bits_for_module("model.language_model.layers.0.mlp.experts.0.gate_proj", profile="l4_v2"), 4)
        self.assertEqual(qq4.target_bits_for_module("model.language_model.layers.3.self_attn.q_proj", profile="l4_v2"), 8)
        self.assertEqual(qq4.target_bits_for_module("mtp.layers.0.self_attn.o_proj", profile="l4_v2"), 8)
        self.assertEqual(qq4.target_bits_for_module("lm_head", profile="l4_v2", quantize_lm_head_bits=8), 8)
        self.assertIsNone(qq4.target_bits_for_module("lm_head", profile="l4_v2", quantize_lm_head_bits=None))
        self.assertEqual(qq4.target_bits_for_module("model.language_model.embed_tokens", profile="l4_v2", quantize_embed_bits=4), 4)
        self.assertIsNone(qq4.target_bits_for_module("model.language_model.layers.3.self_attn.indexer.index_qk_proj", profile="l4_v2"))

        cfg_v2 = qq4.build_quantization_config(profile="l4_v2", quantize_lm_head_bits=8, quantize_embed_bits=4)
        self.assertEqual(cfg_v2["quant_method"], "compressed-tensors")
        self.assertEqual(cfg_v2["config_groups"]["group_0"]["weights"]["num_bits"], 4)
        self.assertEqual(cfg_v2["config_groups"]["group_1"]["weights"]["num_bits"], 8)
        self.assertEqual(cfg_v2["config_groups"]["group_2"]["weights"]["num_bits"], 4)
        self.assertIn(qq4.V2_LM_HEAD_PATTERN, cfg_v2["config_groups"]["group_1"]["targets"])
        self.assertNotIn("lm_head", cfg_v2["ignore"])

        # Incremental shard diff check
        self.assertFalse(qq4._shard_changes_between_v1_and_v2(
            ["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"],
            quantize_lm_head_bits=8, quantize_embed_bits=4,
        ))
        self.assertTrue(qq4._shard_changes_between_v1_and_v2(
            ["model.language_model.layers.3.self_attn.q_proj.weight"],
            quantize_lm_head_bits=8, quantize_embed_bits=4,
        ))

    @unittest.skipUnless(HAS_TORCH, "torch not installed in local CPU environment")
    def test_quantizer_int4_and_int8_pack_and_fp8_dequant_math(self):
        w = torch.randn(32, 256, dtype=torch.bfloat16)
        for num_bits, max_rmse in ((4, 0.12), (8, 0.01)):
            pack_factor = 32 // num_bits
            mask = (1 << num_bits) - 1
            offset = 1 << (num_bits - 1)
            q, s, rel = qq4.quantize_int_symmetric_mse(w, num_bits=num_bits, group_size=128)
            self.assertEqual(tuple(q.shape), (32, 256))
            self.assertEqual(tuple(s.shape), (32, 2))
            self.assertLess(rel, max_rmse)
            packed = qq4.pack_int_to_int32(q, num_bits=num_bits)
            self.assertEqual(tuple(packed.shape), (32, 256 // pack_factor))
            self.assertEqual(packed.dtype, torch.int32)
            shifts = torch.arange(pack_factor, dtype=torch.int32) * num_bits
            unpacked = (((packed.unsqueeze(-1) >> shifts) & mask) - offset).reshape(32, 256).to(torch.int8)
            self.assertTrue(torch.equal(unpacked, q))

        w_fp8 = torch.ones(128, 256, dtype=torch.float8_e4m3fn)
        scale_inv = torch.tensor([[2.0, 3.0]], dtype=torch.float32)
        deq = qq4.dequantize_fp8_blockwise(w_fp8, scale_inv, block_size=128)
        self.assertAlmostEqual(float(deq[0, 0]), 2.0, places=3)
        self.assertAlmostEqual(float(deq[0, 200]), 3.0, places=3)

    def test_vllm_qwen4_v2_arms_and_command_flags(self):
        arms = q4v.build_qwen4_vllm_arms(
            model_path=Path("/models/qwen4_l4_v2"),
            kv_cache_dtype="fp8",
            gpu_memory_utilization=0.95,
            mamba_ssm_cache_dtype="bfloat16",
            max_num_batched_tokens=2048,
            mode="path1_custom_l4_v2",
        )
        self.assertEqual([a["name"] for a in arms], ["vllm_qwen4_base", "vllm_qwen4_mtp1", "vllm_qwen4_mtp2"])
        self.assertEqual(arms[2]["max_num_seqs"], 12)
        self.assertGreaterEqual(arms[2]["gpu_memory_utilization"], 0.995)
        self.assertEqual(arms[2]["cudagraph_capture_sizes"], [1, 3, 6, 12, 24])
        self.assertTrue(arms[2]["run_quality"])

        base_cmd = q4v.build_vllm_qwen4_command(Path("/venv/bin/python"), arms[0], 8111)
        self.assertIn("--language-model-only", base_cmd)
        self.assertEqual(base_cmd[base_cmd.index("--engram-config.disk_offload") + 1], "false")
        self.assertEqual(base_cmd[base_cmd.index("--engram-config.cpu_offload") + 1], "true")
        self.assertEqual(base_cmd[base_cmd.index("--mamba-ssm-cache-dtype") + 1], "bfloat16")
        self.assertEqual(base_cmd[base_cmd.index("--mamba-cache-dtype") + 1], "bfloat16")
        self.assertEqual(base_cmd[base_cmd.index("--max-num-batched-tokens") + 1], "2048")
        self.assertNotIn("--speculative-config", base_cmd)

        # Ensure unsupported optional flags are safely omitted when gated
        gated_cmd = q4v.build_vllm_qwen4_command(
            Path("/venv/bin/python"), arms[0], 8111, supported_opt_flags={"--max-num-batched-tokens"},
        )
        self.assertNotIn("--mamba-ssm-cache-dtype", gated_cmd)
        self.assertIn("--max-num-batched-tokens", gated_cmd)

        mtp_cmd = q4v.build_vllm_qwen4_command(Path("/venv/bin/python"), arms[2], 8112)
        self.assertIn("--speculative-config", mtp_cmd)
        spec_json = json.loads(mtp_cmd[mtp_cmd.index("--speculative-config") + 1])
        self.assertEqual(spec_json["method"], "mtp")
        self.assertEqual(spec_json["num_speculative_tokens"], 2)

    def test_vllm_qwen4_path2_custom_a100_arms_and_unit_cost(self):
        arms = q4v.build_qwen4_vllm_arms(
            model_path=Path("/models/custom--Qwen4-35B-A3B-L4-v2-lm8"),
            kv_cache_dtype="auto",
            gpu_memory_utilization=q4v.GPU_MEMORY_UTIL_A100,
            mamba_ssm_cache_dtype="bfloat16",
            max_num_batched_tokens=None,
            mode="path2_custom_a100",
        )
        self.assertEqual([a["name"] for a in arms], ["vllm_qwen4_base", "vllm_qwen4_mtp1", "vllm_qwen4_mtp2"])
        self.assertEqual(arms[0]["max_num_seqs"], 32)
        self.assertEqual(arms[2]["max_num_seqs"], 32)
        self.assertAlmostEqual(arms[2]["gpu_memory_utilization"], 0.92)
        self.assertIsNone(arms[1]["cudagraph_capture_sizes"])
        self.assertIsNone(arms[2]["cudagraph_capture_sizes"])
        self.assertTrue(arms[0]["run_quality"])
        self.assertFalse(arms[1]["run_quality"])
        self.assertTrue(arms[2]["run_quality"])

        cost = q4v.compute_unit_cost_comparison(
            [
                dict(
                    arm="vllm_qwen4_base", status="ok",
                    solo_general=dict(mean_per_user_decode_tok_s=180.0, aggregate_output_tok_s=180.0),
                    concurrencies={"8": dict(aggregate_output_tok_s=900.0), "16": dict(aggregate_output_tok_s=1200.0)},
                ),
            ],
            mode="path2_custom_a100",
        )
        self.assertEqual(cost["measured_arms"][0]["peak_concurrency"], 16)
        self.assertAlmostEqual(cost["measured_arms"][0]["peak_agg_tok_s"], 1200.0)
        self.assertIn("$1.80/hr", cost["measured_arms"][0]["usd_per_1m_at_peak"])
        self.assertAlmostEqual(cost["measured_arms"][0]["usd_per_1m_at_peak"]["$1.80/hr"], 0.4167, places=3)

    def test_vllm_qwen4_path2_custom_g4_blackwell_arms_and_vrample_flag(self):
        arms = q4v.build_qwen4_vllm_arms(
            model_path=Path("/models/custom--Qwen4-35B-A3B-L4-v2-lm8"),
            kv_cache_dtype="fp8",
            gpu_memory_utilization=q4v.GPU_MEMORY_UTIL_A100,
            mamba_ssm_cache_dtype="bfloat16",
            max_num_batched_tokens=None,
            mode="path2_custom_g4_blackwell",
        )
        self.assertEqual(
            [a["name"] for a in arms],
            ["vllm_qwen4_base", "vllm_qwen4_mtp1", "vllm_qwen4_mtp2", "vllm_qwen4_mtp2_vrample"],
        )
        self.assertTrue(arms[2]["ple_cpu_offload"])
        self.assertFalse(arms[3]["ple_cpu_offload"])
        cmd_ram = q4v.build_vllm_qwen4_command(Path("/venv/bin/python"), arms[2], 8112)
        cmd_vram = q4v.build_vllm_qwen4_command(Path("/venv/bin/python"), arms[3], 8113)
        self.assertEqual(cmd_ram[cmd_ram.index("--engram-config.cpu_offload") + 1], "true")
        self.assertEqual(cmd_vram[cmd_vram.index("--engram-config.cpu_offload") + 1], "false")
        self.assertEqual(cmd_vram[cmd_vram.index("--kv-cache-dtype") + 1], "fp8")

        cost = q4v.compute_unit_cost_comparison(
            [
                dict(
                    arm="vllm_qwen4_mtp2_vrample", status="ok",
                    solo_general=dict(mean_per_user_decode_tok_s=300.0, aggregate_output_tok_s=300.0),
                    concurrencies={"8": dict(aggregate_output_tok_s=1200.0), "16": dict(aggregate_output_tok_s=2000.0)},
                ),
            ],
            mode="path2_custom_g4_blackwell",
        )
        self.assertIn("$1.70/hr", cost["measured_arms"][0]["usd_per_1m_at_peak"])
        self.assertIn("qwen4_vllm_a100_80gb_mtp2_c16", cost["l4_references"])

        nvfp4_arms = q4v.build_qwen4_vllm_arms(
            model_path=Path("/models/RadixArk--Qwen4-35B-A3B-NVFP4"),
            kv_cache_dtype="fp8",
            gpu_memory_utilization=q4v.GPU_MEMORY_UTIL_A100,
            mamba_ssm_cache_dtype="bfloat16",
            max_num_batched_tokens=None,
            mode="path2_g4_nvfp4",
        )
        self.assertEqual(len(nvfp4_arms), 4)
        self.assertIn("native NVFP4", nvfp4_arms[3]["label"])
        self.assertTrue(hasattr(q4v, "patch_vllm_blackwell_humming_priority"))

    def test_parse_server_memory_metrics_for_ab_proof(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            log_fail = Path(td) / "unpatched.log"
            log_fail.write_text(
                "(EngineCore pid=1) INFO [model_runner.py:467] Model loading took 20.51 GiB memory and 253.6s\n"
                "(EngineCore pid=1) INFO [interface.py:1211] Setting attention block size to 1088 tokens\n"
                "(EngineCore pid=1) INFO [gpu_worker.py:889] Available KV cache memory: 0.28 GiB\n"
                "ValueError: To serve at least one request with the model's max seq len (16896), 0.4 GiB KV cache is needed\n",
                encoding="utf-8",
            )
            m_u = q4v.parse_server_memory_metrics(log_fail)
            self.assertAlmostEqual(m_u["model_load_gib"], 20.51)
            self.assertAlmostEqual(m_u["available_kv_gib"], 0.28)
            self.assertEqual(m_u["attention_block_size"], 1088)
            self.assertIsNone(m_u["kv_cache_tokens"])
            self.assertIn("0.4 GiB", m_u["kv_error"])

            log_ok = Path(td) / "patched.log"
            log_ok.write_text(
                "(EngineCore pid=2) INFO [model_runner.py:467] Model loading took 19.08 GiB memory and 240.1s\n"
                "(EngineCore pid=2) INFO [interface.py:1211] Setting attention block size to 1088 tokens\n"
                "(EngineCore pid=2) INFO [gpu_worker.py:889] Available KV cache memory: 1.71 GiB\n"
                "(EngineCore pid=2) INFO [kv_cache_utils.py:1218] GPU KV cache size: 31,552 tokens\n",
                encoding="utf-8",
            )
            m_p = q4v.parse_server_memory_metrics(log_ok)
            self.assertAlmostEqual(m_p["model_load_gib"], 19.08)
            self.assertAlmostEqual(m_p["available_kv_gib"], 1.71)
            self.assertEqual(m_p["kv_cache_tokens"], 31552)
            self.assertIsNone(m_p["kv_error"])

    def test_run_prompt_batch_and_summarize_slice_contract(self):
        def fake_stream(port, body, events, started, *, endpoint="", expected_output_tokens=None):
            parsed = json.loads(body.decode("utf-8"))
            self.assertTrue(parsed.get("return_token_ids"))
            events.extend([
                {"elapsed_seconds": 0.08, "data": json.dumps({"choices": [{"token_ids": [1]}]})},
                {"elapsed_seconds": 0.09, "data": json.dumps({"choices": [{"token_ids": [2]}]})},
                {"elapsed_seconds": 0.10, "data": "[DONE]"},
            ])
            return dict(
                input_tokens=40, output_tokens=2, finish_reason="stop",
                ttft_ms=80.0, tpot_ms=10.0, itl_p95_ms=10.0, itl_max_ms=10.0,
                e2e_ms=100.0, request_output_tokens_per_second=20.0,
            )

        items = [dict(id="p1", workload="general", prompt="test")]
        with patch.object(q4v, "stream_request", side_effect=fake_stream):
            recs, wall = q4v.run_prompt_batch(8000, items, concurrency=1)
        summary = q4v.summarize_slice(recs, wall)
        self.assertEqual(summary["succeeded"], 1)
        self.assertAlmostEqual(summary["mean_per_user_decode_tok_s"], 100.0)

    def test_notebooks_16_17_and_18_match_repo_sources_and_compile(self):
        for rel_nb, expected_gpu, expected_mode in (
            ("notebooks/16_Qwen4_35B_A3B_Custom_vLLM_L4.ipynb", "L4", "path1_custom_l4_v2"),
            ("notebooks/17_Qwen4_35B_A3B_Custom_vLLM_A100.ipynb", "A100", "path2_custom_a100"),
            ("notebooks/18_Qwen4_35B_A3B_Custom_vLLM_G4_Blackwell.ipynb", "G4", "path2_custom_g4_blackwell"),
        ):
            nb_path = ROOT / rel_nb
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb["metadata"]["colab"]["gpuType"], expected_gpu)
            seen = set()
            run_found = False
            for idx, cell in enumerate(nb["cells"]):
                if cell["cell_type"] != "code":
                    continue
                src = "".join(cell["source"])
                if src.startswith("%%writefile /content/inference-lab/"):
                    header, body = src.split("\n", 1)
                    rel = header.removeprefix("%%writefile /content/inference-lab/").strip()
                    seen.add(rel)
                    expected = (ROOT / rel).read_text(encoding="utf-8").strip()
                    self.assertEqual(body.strip(), expected, f"{rel_nb} cell drift in {rel}")
                    compile(body, rel, "exec")
                else:
                    compile(src, f"{rel_nb}_cell_{idx}", "exec")
                    if f"MODE = '{expected_mode}'" in src:
                        run_found = True
            self.assertTrue(run_found, f"{rel_nb} missing default MODE = '{expected_mode}'")
            self.assertIn("scripts/quantize_qwen4_l4.py", seen)
            self.assertIn("engines/vllm/qwen4_vllm_l4_benchmark.py", seen)


if __name__ == "__main__":
    unittest.main()
