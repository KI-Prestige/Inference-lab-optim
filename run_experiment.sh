#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")"

EXPERIMENT="${1:?Provide an experiment script}"
shift

echo "Running experiment: $EXPERIMENT"

python "$EXPERIMENT" "$@"

echo "Archiving experimental results..."

git add -- "$EXPERIMENT" results/

if git diff --cached --quiet; then
    echo "No new changes to commit."
else
    git commit -m "Experiment: $(basename "$EXPERIMENT") | $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
fi

git push origin main

echo "Experiment successfully archived."
