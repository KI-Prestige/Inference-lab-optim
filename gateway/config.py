"""Configuration and model registry loader for the Inference Lab gateway."""

from dataclasses import dataclass, field
import hashlib
import hmac
import json
from pathlib import Path
from urllib.parse import urlparse


@dataclass(frozen=True)
class ModelRoute:
    name: str
    upstream_url: str
    upstream_model: str
    default_enable_thinking: bool = False
    allow_thinking_override: bool = True
    max_tokens_cap: int = 2048
    thinking_max_tokens_cap: int = 4096
    gpu_hourly_usd: float = 0.75
    cost_per_million_output_tokens_usd: float = 1.80
    cost_per_million_input_tokens_usd: float = 0.15


@dataclass(frozen=True)
class ApiKeyPolicy:
    user_id: str
    team: str
    key_sha256: str
    role: str = "user"
    rpm_limit: int = 30
    max_concurrent: int = 8
    daily_token_quota: int = 500_000


@dataclass(frozen=True)
class GatewayConfig:
    host: str = "127.0.0.1"
    port: int = 8080
    db_path: Path = Path("gateway_usage.db")
    global_max_concurrent: int = 64
    upstream_timeout_seconds: float = 180.0
    ttft_slo_ms: float = 2000.0
    e2e_slo_ms: float = 15000.0
    models: dict[str, ModelRoute] = field(default_factory=dict)
    keys: tuple[ApiKeyPolicy, ...] = ()

    def authenticate(self, bearer_token: str | None) -> ApiKeyPolicy | None:
        if not bearer_token:
            return None
        digest = hashlib.sha256(bearer_token.encode("utf-8")).hexdigest()
        matched = None
        for policy in self.keys:
            if hmac.compare_digest(digest, policy.key_sha256):
                matched = policy
        return matched


def hash_api_key(plaintext_key: str) -> str:
    return hashlib.sha256(plaintext_key.encode("utf-8")).hexdigest()


def _validate_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid upstream URL: {url}")
    return url.rstrip("/")


def load_config(path: Path) -> GatewayConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    models = {}
    for entry in raw.get("models", []):
        route = ModelRoute(
            name=entry["name"],
            upstream_url=_validate_url(entry["upstream_url"]),
            upstream_model=entry.get("upstream_model", entry["name"]),
            default_enable_thinking=bool(entry.get("default_enable_thinking", False)),
            allow_thinking_override=bool(entry.get("allow_thinking_override", True)),
            max_tokens_cap=int(entry.get("max_tokens_cap", 2048)),
            thinking_max_tokens_cap=int(entry.get("thinking_max_tokens_cap", 4096)),
            gpu_hourly_usd=float(entry.get("gpu_hourly_usd", 0.75)),
            cost_per_million_output_tokens_usd=float(entry.get("cost_per_million_output_tokens_usd", 1.80)),
            cost_per_million_input_tokens_usd=float(entry.get("cost_per_million_input_tokens_usd", 0.15)),
        )
        models[route.name] = route
    if not models:
        raise ValueError("Gateway config must define at least one model route.")

    keys = []
    for entry in raw.get("api_keys", []):
        key_sha256 = entry.get("key_sha256")
        if not key_sha256 and entry.get("key"):
            key_sha256 = hash_api_key(entry["key"])
        if not key_sha256 or len(key_sha256) != 64:
            raise ValueError(f"API key entry for {entry.get('user_id')} requires a valid key or 64-hex key_sha256.")
        keys.append(ApiKeyPolicy(
            user_id=entry["user_id"],
            team=entry.get("team", "research"),
            key_sha256=key_sha256.lower(),
            role=entry.get("role", "user"),
            rpm_limit=int(entry.get("rpm_limit", 30)),
            max_concurrent=int(entry.get("max_concurrent", 8)),
            daily_token_quota=int(entry.get("daily_token_quota", 500_000)),
        ))
    if not keys:
        raise ValueError("Gateway config must define at least one API key policy.")

    db_raw = raw.get("db_path", "gateway_usage.db")
    db_path = Path(db_raw)
    if not db_path.is_absolute():
        db_path = (path.parent / db_path).resolve()

    slo = raw.get("slo_targets", {})
    return GatewayConfig(
        host=raw.get("host", "127.0.0.1"),
        port=int(raw.get("port", 8080)),
        db_path=db_path,
        global_max_concurrent=int(raw.get("global_max_concurrent", 64)),
        upstream_timeout_seconds=float(raw.get("upstream_timeout_seconds", 180.0)),
        ttft_slo_ms=float(slo.get("ttft_ms", 2000.0)),
        e2e_slo_ms=float(slo.get("e2e_ms", 15000.0)),
        models=models,
        keys=tuple(keys),
    )
