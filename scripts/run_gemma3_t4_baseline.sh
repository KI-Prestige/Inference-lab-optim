#!/usr/bin/env bash
set -euo pipefail

SRC_MODEL="/content/models/gemma-3-4b-it"
DST_MODEL="/content/models/gemma-3-4b-it-adapt"
ADAPT_CLI="/content/adapt-infer/target/release/adapt-cli"

python3 - <<'EOF'
import json, shutil
from pathlib import Path

src = Path("/content/models/gemma-3-4b-it")
dst = Path("/content/models/gemma-3-4b-it-adapt")
if dst.exists():
    shutil.rmtree(dst)
dst.mkdir(parents=True)

for item in src.iterdir():
    if item.name == "config.json":
        continue
    (dst / item.name).symlink_to(item)

with open(src / "config.json") as f:
    root = json.load(f)

tc = root.get("text_config", {})
defaults = {
    "vocab_size": 262208,
    "hidden_size": 2560,
    "intermediate_size": 10240,
    "num_hidden_layers": 34,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "rope_local_base_freq": 10000.0,
    "sliding_window": 1024,
    "max_position_embeddings": 131072,
    "tie_word_embeddings": True,
    "hidden_activation": "gelu_pytorch_tanh",
    "attention_bias": False,
    "query_pre_attn_scalar": 256,
    "sliding_window_pattern": 6,
    "model_type": "gemma3_text",
}
merged = {**defaults, **tc}
with open(dst / "config.json", "w") as f:
    json.dump(merged, f, indent=2)
EOF

"$ADAPT_CLI" run-gpu \
  --model-dir "$DST_MODEL" \
  --dtype bf16 \
  --tokens 2,107,235285 \
  --max-new-tokens 32 \
  --device 0
