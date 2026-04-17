# math-self-correct

Local `verifiers` environment for self-correction prompts derived from failed math rollouts.

By default the training dataset is empty. PRIME-RL's example deriver fills it online by
inserting derived examples into the buffer under the `math-self-correct` env name.

## Install

From the repo root:

```bash
uv sync --all-extras
```

Verify the package import:

```bash
uv run python -c "import math_self_correct"
```

## Optional offline examples

If you want to bootstrap or evaluate the env with saved examples, pass JSON or JSONL files
containing rows with at least:

```json
{
  "example_id": 0,
  "prompt": [
    {"role": "user", "content": "Original problem ..."},
    {"role": "assistant", "content": "Incorrect reasoning prefix ..."}
  ],
  "answer": "42",
  "generation_mode": "continue_last_assistant",
  "metadata": {}
}
```

If the prompt ends with an assistant message, the env requests vLLM's
`continue_final_message` behavior so generation continues that unfinished
assistant turn instead of starting a new one.
