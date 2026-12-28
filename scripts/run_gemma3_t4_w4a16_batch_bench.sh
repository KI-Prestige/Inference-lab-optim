#!/usr/bin/env bash
set -euo pipefail

ADAPT_CLI="/content/adapt-infer/target/release/adapt-cli"
MODEL_DIR="/content/models/gemma-3-4b-it-adapt"
PROMPTS_JSON="/tmp/gemma3_prompts.json"

"$ADAPT_CLI" bench-batch \
  --model-dir "$MODEL_DIR" \
  --prompts-file "$PROMPTS_JSON" \
  --dtype w4a16 \
  --concurrency 1,2,4,8 \
  --max-new-tokens 32 \
  --device 0
