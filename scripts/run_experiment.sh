#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
experiment="${1:?Provide experiment script}"
shift
status=0
python "$experiment" "$@" || status=$?
# Backup partial results too, but only when explicitly configured and mounted.
if [[ -n "${INFERENCE_DRIVE:-}" && -d "$INFERENCE_DRIVE" ]]; then
  if [[ "$INFERENCE_DRIVE" == /content/drive/* && ! -d /content/drive/MyDrive ]]; then
    echo 'Drive unavailable; local results retained' >&2
  else
    mkdir -p "$INFERENCE_DRIVE/results"
    cp -a results/. "$INFERENCE_DRIVE/results/"
  fi
fi
if (( status != 0 )); then exit "$status"; fi
# Explicit opt-in. Review staged content before enabling.
if [[ "${INFERENCE_GIT_PUSH:-0}" == 1 ]]; then
  git add -- "$experiment" results/
  git diff --cached --quiet || git commit -m "Experiment: $(basename "$experiment") $(date -u +%FT%TZ)"
  git push
fi
