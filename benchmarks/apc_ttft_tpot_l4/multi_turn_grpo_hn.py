#!/usr/bin/env python3
"""
Multi-turn Trajectory Agentic GRPO on train_HN.jsonl
====================================================
T4-compatible (fp16) version.

- Model: Qwen/Qwen2.5-0.5B-Instruct
- Data: /content/drive/MyDrive/Agentic_AI/train_HN.jsonl
- GRPO: G=4, 300 steps, log/save every 50 steps, best + final
- Precision: fp16 (T4 safe)
- Tools: search_web / search_docs / code_interpreter / file_ops
- Reward: correct tool name (or correct direct answer) + format
"""

import json
import re
from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

# ---------------------------------------------------------------------------
# 1. Tools (must match the names in the dataset)
# ---------------------------------------------------------------------------

def search_web(query: str) -> str:
    """
    Search the open internet for public, current, or time-sensitive information.

    Args:
        query: The search query.

    Returns:
        Mock search results.
    """
    return f"Search results for '{query}': [mock relevant snippets]"


def search_docs(query: str) -> str:
    """
    Search the user's own indexed documents.

    Args:
        query: What to look for in the documents.

    Returns:
        Mock document excerpts.
    """
    return f"Document excerpts for '{query}': [mock relevant passages]"


def code_interpreter(code: str) -> str:
    """
    Run Python code for precise computation or analysis.

    Args:
        code: The Python code to execute.

    Returns:
        Mock execution result.
    """
    return "Execution result: [mock output of the code]"


def file_ops(operation: str, path: str, new_path: str = "", content: str = "") -> str:
    """
    Create, read, edit, rename, move, or delete files.

    Args:
        operation: One of create, read, edit, rename, move, delete.
        path: Path of the file.
        new_path: Destination path (for rename/move).
        content: Content to write (for create/edit).

    Returns:
        Mock confirmation.
    """
    return f"File operation '{operation}' on '{path}' completed (mock)."


# ---------------------------------------------------------------------------
# 2. Load and format train_HN.jsonl
# ---------------------------------------------------------------------------

def load_hn_dataset(path: str, train_ratio: float = 0.9):
    examples = []
    with open(path) as f:
        for line in f:
            ex = json.loads(line)
            messages = ex["messages"]
            # Prompt = everything up to (but not including) the assistant turn
            prompt_msgs = [m for m in messages if m["role"] != "assistant"]
            assistant = next(m for m in messages if m["role"] == "assistant")

            if assistant.get("tool_calls"):
                expected_tool = assistant["tool_calls"][0]["function"]["name"]
                ground_truth = expected_tool
            else:
                ground_truth = "direct"

            examples.append({
                "prompt": prompt_msgs,
                "ground_truth": ground_truth,
            })

    ds = Dataset.from_list(examples)
    ds = ds.shuffle(seed=42)
    split = int(len(ds) * train_ratio)
    return ds.select(range(split)), ds.select(range(split, len(ds)))


# Your Drive path
DATA_PATH = "/content/drive/MyDrive/Agentic_AI/train_HN.jsonl"
train_dataset, eval_dataset = load_hn_dataset(DATA_PATH)

# ---------------------------------------------------------------------------
# 3. Reward function
# ---------------------------------------------------------------------------

def trajectory_reward(completions, ground_truth, **kwargs) -> list[float]:
    """
    Reward correct tool choice or correct decision to answer directly.
    """
    rewards = []
    for completion, gt in zip(completions, ground_truth):
        text = completion if isinstance(completion, str) else str(completion)
        text_lower = text.lower()

        # Detect which tool (if any) was called
        called_tool = None
        for tool_name in ["search_web", "search_docs", "code_interpreter", "file_ops"]:
            if tool_name in text_lower or f'"{tool_name}"' in text or f"'{tool_name}'" in text:
                called_tool = tool_name
                break

        if gt == "direct":
            # Reward absence of tool call + some content
            reward = 1.0 if called_tool is None and len(text) > 20 else 0.2
        else:
            # Reward correct tool
            reward = 1.0 if called_tool == gt else (0.3 if called_tool else 0.0)

        # Small format bonus if it looks like a structured call
        if "tool_calls" in text or "<tool_call>" in text or '"name"' in text:
            reward += 0.1

        # Mild length penalty
        reward -= 0.0005 * len(text)
        rewards.append(max(0.0, reward))
    return rewards


# ---------------------------------------------------------------------------
# 4. GRPO config (T4-compatible fp16)
# ---------------------------------------------------------------------------

training_args = GRPOConfig(
    output_dir="multi_turn_grpo_hn_qwen05b",
    num_generations=4,                    # G=4
    max_steps=300,
    logging_steps=50,
    save_steps=50,
    eval_strategy="steps",
    eval_steps=50,
    max_completion_length=512,
    temperature=0.7,
    learning_rate=5e-6,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    beta=0.04,
    max_tool_calling_iterations=4,
    # T4 fix: use fp16 instead of bf16
    fp16=True,
    bf16=False,
    report_to="none",
    seed=42,
    load_best_model_at_end=True,
    metric_for_best_model="eval_reward",
)

# ---------------------------------------------------------------------------
# 5. Trainer
# ---------------------------------------------------------------------------

trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    reward_funcs=trajectory_reward,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tools=[search_web, search_docs, code_interpreter, file_ops],
)

# ---------------------------------------------------------------------------
# 6. Train
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"Train examples: {len(train_dataset)}")
    print(f"Eval examples:  {len(eval_dataset)}")
    print(f"Loading data from: {DATA_PATH}")
    print("Starting GRPO on train_HN.jsonl (fp16 / T4) ...")
    trainer.train()
    trainer.save_model("multi_turn_grpo_hn_qwen05b/final")
    print("Done. Best and final checkpoints saved under multi_turn_grpo_hn_qwen05b/")
