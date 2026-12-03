# Inference Lab Pilot Gateway

Zero-dependency (Python 3.11+ stdlib) OpenAI-compatible HTTP gateway sitting in front of the tuned vLLM 0.19.1 L4 server.

## Features

- **OpenAI-compatible endpoints:** `POST /v1/chat/completions`, `POST /v1/completions` (full SSE streaming + non-streaming), `GET /v1/models`.
- **Auth & quotas:** Bearer token authentication via SHA-256 + constant-time `hmac.compare_digest`, per-user sliding-window RPM limits, per-user concurrency caps, UTC daily token quotas, and global concurrency admission control (`64` by default, preventing vLLM KV-cache preemption collapse).
- **Qwen3 thinking policy:** Defaults `chat_template_kwargs.enable_thinking = false` on `qwen3-30b-a3b-awq` (avoiding the measured 14×–16× thinking-mode token multiplier on routine traffic), while allowing explicit opt-in via `chat_template_kwargs` or the `qwen3-30b-a3b-awq-thinking` model alias.
- **Metering & observability:** Automatic `stream_options.include_usage=true` injection, SQLite WAL usage/cost ledger (`usage.db`), `GET /admin/usage` reporting, `GET /healthz`, `GET /readyz`, and Prometheus `GET /metrics` (SLO goodput, TTFT/E2E histograms, tokens, cost, rate limits).

## Generate a key hash and run

```bash
python -c "import secrets, hashlib; k='ilab-'+secrets.token_urlsafe(24); print('KEY:', k); print('SHA256:', hashlib.sha256(k.encode()).hexdigest())"
cp gateway/pilot_config.example.json gateway/pilot_config.json
# Replace placeholder key_sha256 values in gateway/pilot_config.json (never commit real keys!)
python -m gateway.server --config gateway/pilot_config.json
```
