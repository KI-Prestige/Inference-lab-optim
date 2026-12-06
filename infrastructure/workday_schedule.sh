#!/usr/bin/env bash
# Workday start/stop helper for the Inference Lab L4 pilot stack.
# Stopping the stack outside 10-hour workdays (220 hr/mo vs 730 hr/mo) cuts
# cloud GPU spend by ~70% ($154-$176/mo vs $511-$584/mo at $0.70-$0.80/hr)
# when paired with cloud-instance stop/start (optional HOOK_* env vars).
#
# Usage:
#   ./workday_schedule.sh start   [--mode compose|systemd] [--tls]
#   ./workday_schedule.sh stop    [--mode compose|systemd] [--tls]
#   ./workday_schedule.sh status  [--mode compose|systemd] [--tls]

set -euo pipefail

ACTION="${1:-status}"
shift || true

MODE="compose"
USE_TLS="0"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="$2"
      shift 2
      ;;
    --tls)
      USE_TLS="1"
      shift
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

compose_cmd() {
  local files=(-f "${SCRIPT_DIR}/docker-compose.yml")
  if [[ "${USE_TLS}" == "1" ]]; then
    files+=(-f "${SCRIPT_DIR}/docker-compose.tls.yml")
  fi
  docker compose "${files[@]}" "$@"
}

case "${ACTION}" in
  start)
    echo "[$(date -Is)] Starting Inference Lab stack (mode=${MODE}, tls=${USE_TLS})"
    if [[ "${MODE}" == "compose" ]]; then
      compose_cmd up -d
    else
      systemctl start inference-vllm inference-gateway
    fi
    if [[ -n "${HOOK_AFTER_START:-}" ]]; then
      eval "${HOOK_AFTER_START}"
    fi
    ;;
  stop)
    echo "[$(date -Is)] Stopping Inference Lab stack (mode=${MODE}, tls=${USE_TLS})"
    if [[ "${MODE}" == "compose" ]]; then
      compose_cmd stop vllm gateway
    else
      systemctl stop inference-gateway inference-vllm
    fi
    if [[ -n "${HOOK_AFTER_STOP:-}" ]]; then
      eval "${HOOK_AFTER_STOP}"
    fi
    ;;
  status)
    if [[ "${MODE}" == "compose" ]]; then
      compose_cmd ps
    else
      systemctl status inference-vllm inference-gateway --no-pager
    fi
    ;;
  *)
    echo "Usage: $0 {start|stop|status} [--mode compose|systemd] [--tls]" >&2
    exit 2
    ;;
esac
