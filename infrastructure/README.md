# Inference Lab L4 Pilot Infrastructure

Reproducible deployment templates for one NVIDIA L4 (24 GB) Linux server running the verified winning stack:
- **Engine:** `vLLM 0.19.1` serving `ELVISIO/Qwen3-30B-A3B-AWQ` (`834359b0faf39073052b60d5775f1134cd2ed494`) with compiled CUDA graphs, `--kv-cache-dtype fp8`, `--gpu-memory-utilization 0.90`, `--enable-prefix-caching`, `--max-num-seqs 64`.
- **Gateway:** `gateway.server` on port `8080` (auth, quotas, `enable_thinking=False` default policy, SQLite usage ledger, `/metrics`).
- **Observability:** Prometheus (`127.0.0.1:9090`) + Grafana (`127.0.0.1:3000`).

## Option A — Docker Compose (recommended on rented Linux L4)

1. Verify and place the pinned checkpoint on local SSD (`MODEL_HOST_DIR`).
2. Create `gateway/pilot_config.json` from `gateway/pilot_config.example.json` (set `upstream_url` to `http://vllm:8000` for Docker Compose networking and replace placeholder `key_sha256` hashes).
3. Export `MODEL_HOST_DIR` and `GRAFANA_ADMIN_PASSWORD`, then run:

```bash
cd infrastructure
docker compose up -d --build
```

## Option B — Bare-metal Linux + systemd

1. Create `.venv-vllm` with `vllm==0.19.1` and `ninja`.
2. Copy `systemd/inference-vllm.service` and `systemd/inference-gateway.service` to `/etc/systemd/system/`.
3. Enable and start both units (`systemctl enable --now inference-vllm inference-gateway`).

## Cost & Operations Notes

- Keep vLLM bound to loopback (`127.0.0.1:8000`) or Docker internal network; expose only the gateway (`:8080`) behind TLS (Caddy/nginx/VPN).
- Derived L4 GPU cost at `$0.70–$0.80/hr`: `$511–$584/month` 24/7, or `$154–$176/month` if scheduled/stopped outside 10h workdays (220 hr/mo).
- To test the full stack before renting a server, run [notebooks/10_Pilot_Stack_Colab_Test.ipynb](../notebooks/10_Pilot_Stack_Colab_Test.ipynb) on a Colab L4.
