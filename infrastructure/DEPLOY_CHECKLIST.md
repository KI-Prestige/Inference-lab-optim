# Production Linux L4 Deployment Checklist

Runbook for deploying the verified Inference Lab pilot stack (`ELVISIO/Qwen3-30B-A3B-AWQ@834359b` + `vLLM 0.19.1` + `gateway` + Caddy TLS + Prometheus/Grafana) on a rented single-GPU **NVIDIA L4 (24 GB)** Linux host.

## 1. Host & GPU Preflight
- [ ] Confirm GPU is NVIDIA L4 (24 GB, compute capability 8.9) and driver >= 550:
  ```bash
  nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
  ```
- [ ] Confirm Docker Engine and NVIDIA Container Toolkit work:
  ```bash
  docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
  ```
- [ ] Confirm >= 60 GB free fast local SSD space for weights (~16.9 GB) + CUDA/Triton/FlashInfer JIT caches + SQLite WAL logs.

## 2. Firewall & Network Isolation
- [ ] Restrict public inbound ports to **22 (SSH)**, **80 (ACME/HTTP redirect)**, and **443 (Caddy HTTPS)**.
- [ ] Keep **vLLM `:8000`**, **gateway `:8080`**, **Prometheus `:9090`**, and **Grafana `:3000`** bound to loopback or Docker internal networks only (access Grafana/Prometheus over SSH tunnel or WireGuard/Tailscale).
  ```bash
  sudo ufw default deny incoming
  sudo ufw allow 22/tcp
  sudo ufw allow 80/tcp
  sudo ufw allow 443/tcp
  sudo ufw enable
  ```

## 3. Pinned Checkpoint Verification
- [ ] Stage `ELVISIO/Qwen3-30B-A3B-AWQ` revision `834359b0faf39073052b60d5775f1134cd2ed494` on local NVMe/SSD (`MODEL_HOST_DIR`).
- [ ] Verify all 4 SafeTensors shard SHA-256 checksums against `manifest.json` / Hugging Face metadata before starting vLLM (`HF_HUB_OFFLINE=1` prevents silent drift).

## 4. Provision Hashed API Keys (Never Store Plaintext)
- [ ] Initialize `gateway/pilot_config.json` with a hashed admin key and Docker upstream URL:
  ```bash
  python3 -m gateway.keys_cli init \
    --config gateway/pilot_config.json \
    --upstream-url http://vllm:8000
  ```
- [ ] Provision each researcher key (record plaintext keys in your team password manager; only SHA-256 digests are written to disk):
  ```bash
  python3 -m gateway.keys_cli add-user --config gateway/pilot_config.json --user-id alice --team research
  ```
- [ ] Validate config schema & file permissions:
  ```bash
  chmod 600 gateway/pilot_config.json
  python3 -m gateway.keys_cli validate --config gateway/pilot_config.json
  ```

## 5. Launch Stack with Automatic TLS
- [ ] Configure `infrastructure/.env`:
  ```bash
  MODEL_HOST_DIR=/srv/models/ELVISIO--Qwen3-30B-A3B-AWQ/834359b0faf39073052b60d5775f1134cd2ed494
  INFERENCE_DOMAIN=llm.your-team.example
  GRAFANA_ADMIN_PASSWORD=<strong-password>
  ```
- [ ] Start services:
  ```bash
  cd infrastructure
  docker compose -f docker-compose.yml -f docker-compose.tls.yml up -d --build
  ```
- [ ] Wait for vLLM healthcheck (~3 min cold, ~80 s warm) and inspect `docker compose logs -f vllm` for `GPU KV cache size: 85,... tokens`.

## 6. Live Verification Gate
- [ ] Run the automated 7-check pilot verifier against the gateway:
  ```bash
  python3 -m gateway.pilot_verify \
    --gateway-url https://${INFERENCE_DOMAIN} \
    --user-key "<RESEARCHER_KEY>" \
    --admin-key "<ADMIN_KEY>"
  ```
- [ ] Confirm `/metrics` returns `403 Forbidden` externally through Caddy while `http://127.0.0.1:8080/metrics` is scraped cleanly by Prometheus.
- [ ] Import `monitoring/grafana_dashboard.json` into Grafana (via SSH tunnel `ssh -L 3000:127.0.0.1:3000 user@host`) and verify alert rules in `monitoring/alerts.yml` are loaded in Prometheus.

## 7. Workday Cost Scheduling & Backups
- [ ] Install systemd timers (or cloud provider VM stop/start schedules) using `infrastructure/systemd/inference-workday-*.{service,timer}` if the team only needs 10h weekday coverage (`$154–$176/mo` vs. `$511–$584/mo` 24/7).
- [ ] Schedule daily SQLite online backup of `usage.db` (`sqlite3 usage.db ".backup usage_backup.db"`) and weekly review via:
  ```bash
  python3 -m gateway.keys_cli usage --db /var/lib/inference-gateway/usage.db --hours 168
  ```
