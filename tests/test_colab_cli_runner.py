import base64
import io
import sys
import tarfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"

with patch.object(sys, "path", [str(SCRIPTS_DIR), *sys.path]):
    import colab_cli_runner as ccr


class ColabCliRunnerTests(unittest.TestCase):
    def test_strict_gpu_verification_rejects_fallbacks(self):
        ccr.assert_expected_gpu_name("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "G4")
        ccr.assert_expected_gpu_name("NVIDIA A100-SXM4-80GB", "A100")
        ccr.assert_expected_gpu_name("NVIDIA L4", "L4")

        with self.assertRaises(RuntimeError):
            ccr.assert_expected_gpu_name("NVIDIA A100-SXM4-80GB", "G4")
        with self.assertRaises(RuntimeError):
            ccr.assert_expected_gpu_name("Tesla T4", "G4")
        with self.assertRaises(RuntimeError):
            ccr.assert_expected_gpu_name("NVIDIA L4", "G4")

    def test_stage_archive_contains_all_required_scripts(self):
        b64 = ccr.build_stage_archive_b64(ROOT)
        raw = base64.b64decode(b64)
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
            names = set(tf.getnames())
        for rel in ccr.STAGE_FILES:
            self.assertIn(rel, names)

    def test_build_remote_qwen4_g4_command_uses_drive_and_fp8_kv(self):
        cmd = ccr.build_remote_qwen4_command(
            mode="path2_custom_g4_blackwell",
            drive_root="/content/drive/MyDrive/inference-lab",
            concurrencies="1,2,4,8,16",
            gpu_memory_utilization=0.92,
            kv_cache_dtype="fp8",
            mamba_ssm_cache_dtype="bfloat16",
        )
        self.assertEqual(cmd[cmd.index("--drive") + 1], "/content/drive/MyDrive/inference-lab")
        self.assertEqual(cmd[cmd.index("--mode") + 1], "path2_custom_g4_blackwell")
        self.assertEqual(cmd[cmd.index("--kv-cache-dtype") + 1], "fp8")
        self.assertEqual(cmd[cmd.index("--mamba-ssm-cache-dtype") + 1], "bfloat16")
        self.assertEqual(cmd[cmd.index("--concurrencies") + 1], "1,2,4,8,16")

    def test_ensure_drive_mounted_non_tty_guides_human_instead_of_hanging(self):
        fake_probe = dict(
            gpu_name="NVIDIA RTX PRO 6000 Blackwell",
            gpu_memory="97887 MiB",
            driver="580.0",
            local_free_gb=200.0,
            drive_mounted=False,
            drive_root="/content/drive/MyDrive/inference-lab",
            drive_free_gb=None,
            has_v2_lm8_checkpoint=False,
        )
        with patch.object(ccr, "probe_remote_session", return_value=fake_probe):
            with self.assertRaises(RuntimeError) as ctx:
                ccr.ensure_drive_mounted("qwen4-g4", interactive_tty=False)
        self.assertIn("colab drivemount -s qwen4-g4 /content/drive", str(ctx.exception))

    def test_ensure_drive_mounted_returns_immediately_when_already_mounted(self):
        fake_probe = dict(
            gpu_name="NVIDIA RTX PRO 6000 Blackwell",
            gpu_memory="97887 MiB",
            driver="580.0",
            local_free_gb=200.0,
            drive_mounted=True,
            drive_root="/content/drive/MyDrive/inference-lab",
            drive_free_gb=120.5,
            has_v2_lm8_checkpoint=True,
        )
        with patch.object(ccr, "probe_remote_session", return_value=fake_probe):
            out = ccr.ensure_drive_mounted("qwen4-g4", interactive_tty=False)
        self.assertTrue(out["drive_mounted"])
        self.assertTrue(out["has_v2_lm8_checkpoint"])


if __name__ == "__main__":
    unittest.main()
