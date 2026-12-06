"""CLI for API key lifecycle management, config validation, and usage reporting."""

import argparse
import json
from pathlib import Path
import secrets
import sys
import tempfile

from gateway.config import hash_api_key, load_config
from gateway.ledger import UsageLedger


KEY_PREFIX = "sk-inf-"


def generate_api_key(prefix: str = KEY_PREFIX) -> str:
    return f"{prefix}{secrets.token_urlsafe(32)}"


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8", suffix=".tmp") as fh:
        json.dump(data, fh, indent=2)
        fh.write("\n")
        tmp = Path(fh.name)
    tmp.replace(path)


def _read_raw(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def init_config(
    *,
    template_path: Path,
    output_path: Path,
    upstream_url: str | None = None,
    admin_user_id: str = "admin",
    overwrite: bool = False,
) -> tuple[str, dict]:
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"{output_path} already exists. Pass --overwrite to replace it.")
    raw = _read_raw(template_path)
    if upstream_url:
        for model in raw.get("models", []):
            model["upstream_url"] = upstream_url
    admin_key = generate_api_key()
    raw["api_keys"] = [
        {
            "user_id": admin_user_id,
            "team": "platform",
            "role": "admin",
            "key_sha256": hash_api_key(admin_key),
            "rpm_limit": 120,
            "max_concurrent": 32,
            "daily_token_quota": 5_000_000,
        }
    ]
    _atomic_write_json(output_path, raw)
    load_config(output_path)
    return admin_key, raw


def add_user(
    config_path: Path,
    *,
    user_id: str,
    team: str = "research",
    role: str = "user",
    rpm_limit: int = 30,
    max_concurrent: int = 8,
    daily_token_quota: int = 500_000,
) -> tuple[str, dict]:
    raw = _read_raw(config_path)
    keys = raw.setdefault("api_keys", [])
    if any(k.get("user_id") == user_id for k in keys):
        raise ValueError(f"User '{user_id}' already exists. Use 'rotate' to issue a new key.")
    plaintext = generate_api_key()
    entry = {
        "user_id": user_id,
        "team": team,
        "role": role,
        "key_sha256": hash_api_key(plaintext),
        "rpm_limit": rpm_limit,
        "max_concurrent": max_concurrent,
        "daily_token_quota": daily_token_quota,
    }
    keys.append(entry)
    _atomic_write_json(config_path, raw)
    load_config(config_path)
    return plaintext, entry


def rotate_user(config_path: Path, *, user_id: str) -> tuple[str, dict]:
    raw = _read_raw(config_path)
    keys = raw.get("api_keys", [])
    matches = [k for k in keys if k.get("user_id") == user_id]
    if not matches:
        raise KeyError(f"User '{user_id}' not found in {config_path}.")
    plaintext = generate_api_key()
    matches[0]["key_sha256"] = hash_api_key(plaintext)
    matches[0].pop("key", None)
    _atomic_write_json(config_path, raw)
    load_config(config_path)
    return plaintext, matches[0]


def revoke_user(config_path: Path, *, user_id: str, force: bool = False) -> dict:
    raw = _read_raw(config_path)
    keys = raw.get("api_keys", [])
    remaining = [k for k in keys if k.get("user_id") != user_id]
    if len(remaining) == len(keys):
        raise KeyError(f"User '{user_id}' not found in {config_path}.")
    if not remaining and not force:
        raise ValueError("Refusing to revoke the final API key. Pass --force to override.")
    removed = next(k for k in keys if k.get("user_id") == user_id)
    raw["api_keys"] = remaining
    _atomic_write_json(config_path, raw)
    if remaining:
        load_config(config_path)
    return removed


def validate_config_file(config_path: Path) -> list[str]:
    cfg = load_config(config_path)
    raw = _read_raw(config_path)
    warnings = []
    seen_users = set()
    for entry in raw.get("api_keys", []):
        uid = entry.get("user_id")
        if uid in seen_users:
            raise ValueError(f"Duplicate user_id in api_keys: {uid}")
        seen_users.add(uid)
        if entry.get("key"):
            warnings.append(f"User '{uid}' uses plaintext 'key' instead of 'key_sha256'; rotate to hash-only.")
    if not any(k.role == "admin" for k in cfg.keys):
        warnings.append("No admin API key configured; /admin/usage endpoint will be inaccessible.")
    return warnings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage Inference Lab gateway API keys and inspect usage.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Create pilot_config.json from template with a fresh hashed admin key.")
    p_init.add_argument("--template", type=Path, default=Path("gateway/pilot_config.example.json"))
    p_init.add_argument("--config", type=Path, default=Path("gateway/pilot_config.json"))
    p_init.add_argument("--upstream-url", help="Override upstream_url for all model routes (e.g. http://vllm:8000).")
    p_init.add_argument("--admin-user-id", default="admin")
    p_init.add_argument("--overwrite", action="store_true")

    p_add = sub.add_parser("add-user", help="Provision a new user API key (stores SHA-256 hash only).")
    p_add.add_argument("--config", type=Path, required=True)
    p_add.add_argument("--user-id", required=True)
    p_add.add_argument("--team", default="research")
    p_add.add_argument("--role", choices=("user", "admin"), default="user")
    p_add.add_argument("--rpm-limit", type=int, default=30)
    p_add.add_argument("--max-concurrent", type=int, default=8)
    p_add.add_argument("--daily-token-quota", type=int, default=500_000)

    p_rot = sub.add_parser("rotate", help="Rotate an existing user's API key.")
    p_rot.add_argument("--config", type=Path, required=True)
    p_rot.add_argument("--user-id", required=True)

    p_rev = sub.add_parser("revoke", help="Revoke and remove a user from api_keys.")
    p_rev.add_argument("--config", type=Path, required=True)
    p_rev.add_argument("--user-id", required=True)
    p_rev.add_argument("--force", action="store_true")

    p_list = sub.add_parser("list", help="List configured users and quotas.")
    p_list.add_argument("--config", type=Path, required=True)

    p_val = sub.add_parser("validate", help="Validate gateway config schema and key security.")
    p_val.add_argument("--config", type=Path, required=True)

    p_use = sub.add_parser("usage", help="Summarize per-user usage and cost from SQLite ledger.")
    p_use.add_argument("--db", type=Path, required=True)
    p_use.add_argument("--hours", type=int, default=24)
    p_use.add_argument("--json", action="store_true", dest="as_json")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "init":
        key, _ = init_config(
            template_path=args.template, output_path=args.config,
            upstream_url=args.upstream_url, admin_user_id=args.admin_user_id,
            overwrite=args.overwrite,
        )
        print(f"Initialized {args.config} with admin user '{args.admin_user_id}'.")
        print(f"Admin API key (save now, shown once): {key}")
        return 0

    if args.command == "add-user":
        key, entry = add_user(
            args.config, user_id=args.user_id, team=args.team, role=args.role,
            rpm_limit=args.rpm_limit, max_concurrent=args.max_concurrent,
            daily_token_quota=args.daily_token_quota,
        )
        print(f"Added user '{entry['user_id']}' (team={entry['team']}, role={entry['role']}).")
        print(f"API key (save now, shown once): {key}")
        return 0

    if args.command == "rotate":
        key, entry = rotate_user(args.config, user_id=args.user_id)
        print(f"Rotated key for '{entry['user_id']}'. New hash prefix: {entry['key_sha256'][:12]}")
        print(f"New API key (save now, shown once): {key}")
        return 0

    if args.command == "revoke":
        removed = revoke_user(args.config, user_id=args.user_id, force=args.force)
        print(f"Revoked user '{removed['user_id']}'.")
        return 0

    if args.command == "list":
        cfg = load_config(args.config)
        print(f"{'USER_ID':<20} {'TEAM':<12} {'ROLE':<8} {'RPM':>5} {'CONC':>5} {'DAILY_TOK':>10} {'HASH_PREFIX'}")
        for k in cfg.keys:
            print(
                f"{k.user_id:<20} {k.team:<12} {k.role:<8} {k.rpm_limit:>5} "
                f"{k.max_concurrent:>5} {k.daily_token_quota:>10} {k.key_sha256[:12]}"
            )
        return 0

    if args.command == "validate":
        warnings = validate_config_file(args.config)
        print(f"OK: {args.config} is valid.")
        for w in warnings:
            print(f"WARNING: {w}", file=sys.stderr)
        return 0

    if args.command == "usage":
        ledger = UsageLedger(args.db)
        try:
            report = ledger.summary(hours=args.hours)
        finally:
            ledger.close()
        if args.as_json:
            print(json.dumps(report, indent=2))
            return 0
        rows = report["by_user"]
        print(f"Usage summary (last {args.hours}h) from {args.db}:")
        if not rows:
            print("  (no recorded requests)")
            return 0
        print(f"{'USER_ID':<18} {'TEAM':<12} {'REQS':>6} {'OK':>6} {'IN_TOK':>10} {'OUT_TOK':>10} {'SLO_OK':>7} {'EST_USD':>9}")
        for r in rows:
            print(
                f"{r['user_id']:<18} {r['team']:<12} {r['requests_total']:>6} {r['requests_ok']:>6} "
                f"{r['input_tokens']:>10} {r['output_tokens']:>10} {r['slo_qualifying']:>7} "
                f"${r['estimated_cost_usd']:>8.4f}"
            )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
