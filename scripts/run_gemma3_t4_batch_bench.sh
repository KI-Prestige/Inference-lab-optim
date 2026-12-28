#!/usr/bin/env bash
set -euo pipefail

ADAPT_CLI="/content/adapt-infer/target/release/adapt-cli"
MODEL_DIR="/content/models/gemma-3-4b-it-adapt"
PROMPTS_JSON="/tmp/gemma3_prompts.json"

python3 - <<'EOF'
import json
from tokenizers import Tokenizer

tok = Tokenizer.from_file("/content/models/gemma-3-4b-it/tokenizer.json")
prompts = [
    "Explain Time To First Token in one sentence.",
    "Explain Time Per Output Token in one sentence.",
    "Why is KV cache quantization useful on a 16 GB GPU?",
    "What is the difference between prefill and decode?",
    "Why does batching improve aggregate LLM throughput?",
    "What limits solo decode speed on a Tesla T4 GPU?",
    "What is Grouped-Query Attention?",
    "Why use CUDA graphs for LLM serving?",
]
token_lists = []
for p in prompts:
    ids = tok.encode(p).ids
    if not ids or ids[0] != 2:
        ids = [2] + ids
    token_lists.append(ids)

with open("/tmp/gemma3_prompts.json", "w") as f:
    json.dump(token_lists, f)
EOF

"$ADAPT_CLI" bench-batch \
  --model-dir "$MODEL_DIR" \
  --prompts-file "$PROMPTS_JSON" \
  --dtype bf16 \
  --concurrency 1,2,4,8 \
  --max-new-tokens 32 \
  --device 0
