import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
ENGINE_PATH = ROOT / "engines" / "vllm"
with patch.object(sys, "path", [str(ENGINE_PATH), *sys.path]):
    import engine_rematch_benchmark as rematch


class EngineRematchTests(unittest.TestCase):
    def test_serve_sglang_tuned_flags(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            python = out / ".venv-sglang" / "bin" / "python"
            with (
                patch.object(rematch, "available_port", return_value=8456),
                patch.object(rematch, "serve_command") as serve,
            ):
                rematch.serve_sglang_tuned(python, out / "model", out, enable_radix_cache=False)
                cmd_off = serve.call_args.args[0]
                rematch.serve_sglang_tuned(python, out / "model", out, enable_radix_cache=True)
                cmd_on = serve.call_args.args[0]
            self.assertIn("--disable-radix-cache", cmd_off)
            self.assertNotIn("--disable-radix-cache", cmd_on)
            self.assertNotIn("--cuda-graph-backend-decode", cmd_on)
            self.assertEqual(cmd_on[cmd_on.index("--attention-backend") + 1], "flashinfer")
            self.assertEqual(cmd_on[cmd_on.index("--kv-cache-dtype") + 1], "fp8_e4m3")
            self.assertEqual(cmd_on[cmd_on.index("--max-running-requests") + 1], "64")

    def test_parse_engine_kv_tokens_for_both_engines(self):
        with TemporaryDirectory() as directory:
            v_log = Path(directory) / "vllm.log"
            s_log = Path(directory) / "sglang.log"
            v_log.write_text("INFO: GPU KV cache size: 84,480 tokens\n", encoding="utf-8")
            s_log.write_text("[2026-12-02] KV Cache is allocated. dtype: torch.float8_e4m3fn, #tokens: 79412, K size: 1.9 GB\n", encoding="utf-8")
            self.assertEqual(rematch.parse_engine_kv_tokens("vllm", v_log), 84480)
            self.assertEqual(rematch.parse_engine_kv_tokens("sglang", s_log), 79412)

    def test_pretokenized_prefix_bodies_share_exact_2048_prefix_and_differ_in_suffix(self):
        long_ids = list(range(100, 100 + 4096))
        bodies = rematch.build_pretokenized_prefix_bodies(long_ids)
        self.assertEqual(len(bodies), 10)
        prompts = [json.loads(b)["prompt"] for b in bodies]
        self.assertTrue(all(len(p) == rematch.PREFIX_TOTAL_INPUT_TOKENS for p in prompts))
        self.assertTrue(all(p[:2048] == long_ids[:2048] for p in prompts))
        self.assertTrue(all(p[-10:] == long_ids[-10:] for p in prompts))
        suffixes = {tuple(p[2048:-10]) for p in prompts}
        self.assertEqual(len(suffixes), 10)

    def test_notebook_09_matches_repo_sources_and_compiles(self):
        nb_path = ROOT / "notebooks/09_Tuned_Engine_Rematch_L4.ipynb"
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
                    self.assertEqual(body.strip(), expected, f"Notebook 09 cell drift in {rel}")
                    compile(body, rel, "exec")
            else:
                compile(src, f"nb09_cell_{idx}", "exec")
        self.assertIn("engines/vllm/engine_rematch_benchmark.py", seen)
        self.assertIn("mixed_prompts.json", seen)


if __name__ == "__main__":
    unittest.main()
