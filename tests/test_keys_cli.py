import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from gateway import keys_cli
from gateway.config import hash_api_key, load_config
from gateway.ledger import UsageLedger


ROOT = Path(__file__).resolve().parents[1]


class KeysCliTests(unittest.TestCase):
    def test_init_add_rotate_revoke_and_validate_lifecycle(self):
        with TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "pilot_config.json"
            template = ROOT / "gateway/pilot_config.example.json"

            admin_key, _ = keys_cli.init_config(
                template_path=template,
                output_path=cfg_path,
                upstream_url="http://vllm:8000",
            )
            self.assertTrue(admin_key.startswith("sk-inf-"))
            loaded = load_config(cfg_path)
            self.assertIsNotNone(loaded.authenticate(admin_key))
            self.assertEqual(loaded.models["qwen3-30b-a3b-awq"].upstream_url, "http://vllm:8000")
            self.assertEqual(keys_cli.validate_config_file(cfg_path), [])

            # Add user
            user_key, entry = keys_cli.add_user(cfg_path, user_id="alice", team="ml", rpm_limit=45)
            self.assertEqual(entry["key_sha256"], hash_api_key(user_key))
            loaded = load_config(cfg_path)
            self.assertEqual(loaded.authenticate(user_key).user_id, "alice")
            self.assertEqual(loaded.authenticate(user_key).rpm_limit, 45)

            # Duplicate user rejected
            with self.assertRaises(ValueError):
                keys_cli.add_user(cfg_path, user_id="alice")

            # Rotate user key invalidates old key and activates new key
            new_key, _ = keys_cli.rotate_user(cfg_path, user_id="alice")
            self.assertNotEqual(new_key, user_key)
            loaded = load_config(cfg_path)
            self.assertIsNone(loaded.authenticate(user_key))
            self.assertEqual(loaded.authenticate(new_key).user_id, "alice")

            # Revoke user
            keys_cli.revoke_user(cfg_path, user_id="alice")
            loaded = load_config(cfg_path)
            self.assertIsNone(loaded.authenticate(new_key))

            # Refuses to revoke final remaining key without force
            with self.assertRaises(ValueError):
                keys_cli.revoke_user(cfg_path, user_id="admin")

    def test_usage_cli_reads_sqlite_ledger(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "usage.db"
            ledger = UsageLedger(db)
            try:
                ledger.record(
                    request_id="req-1", user_id="alice", team="research",
                    model="qwen3-30b-a3b-awq", endpoint="/v1/chat/completions",
                    stream=True, thinking_enabled=False, status_code=200,
                    input_tokens=100, output_tokens=200,
                    ttft_ms=120.0, e2e_ms=2100.0, meets_slo=True,
                    estimated_cost_usd=0.000375, error=None,
                )
            finally:
                ledger.close()
            rc = keys_cli.main(["usage", "--db", str(db), "--hours", "24", "--json"])
            self.assertEqual(rc, 0)
            rc_tbl = keys_cli.main(["usage", "--db", str(db), "--hours", "24"])
            self.assertEqual(rc_tbl, 0)

    def test_production_hardening_files_present(self):
        caddy = (ROOT / "infrastructure/Caddyfile").read_text(encoding="utf-8")
        self.assertIn("flush_interval -1", caddy)
        self.assertIn("respond @metrics", caddy)
        tls_compose = (ROOT / "infrastructure/docker-compose.tls.yml").read_text(encoding="utf-8")
        self.assertIn("127.0.0.1:8080:8080", tls_compose)
        self.assertIn("caddy:2.8-alpine", tls_compose)
        sched = (ROOT / "infrastructure/workday_schedule.sh").read_text(encoding="utf-8")
        self.assertIn("docker compose", sched)
        self.assertTrue((ROOT / "infrastructure/DEPLOY_CHECKLIST.md").is_file())


if __name__ == "__main__":
    unittest.main()
