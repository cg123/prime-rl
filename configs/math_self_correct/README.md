# math-self-correct

This configuration mixes a standard math environment with a mined self-correction environment.

Failed rollouts from `math-env` are converted into new examples for `math-self-correct` using
the in-tree miner:

`prime_rl.orchestrator.example_miners.math_self_correct.mine_failed_math_rollouts`

The default mined self-correction prompt is assistant-prefill: it replays the original problem,
appends the failed reasoning as an unfinished assistant message, and relies on vLLM's
`continue_final_message` behavior so the model must continue that same turn.

## Install the local environment

From the repo root:

```bash
uv pip install -e environments/math_self_correct
```

Verify installation:

```bash
uv run python -c "import math_self_correct"
```

## Start training

```bash
uv run rl @ configs/math_self_correct/rl.toml \
  --wandb.project your-project-name \
  --wandb.name your-run-name
```

## Notes

- The `math-self-correct` env starts with an empty dataset and is filled online by the buffer's
  `example_miner`.
- The example miner is configured to source failures only from `hendrycks-math` and to ignore
  `math-self-correct` rollouts, so the buffer does not recursively mine self-correction prompts
  back into the same env.
- The provided miner is intentionally simple. It only mines verifier-failed rollouts, strips
  obvious terminal answers, and truncates the incorrect prefix by character count.
- The env uses `vf.MathRubric`, so self-corrections are graded with the same math-equivalence
  verifier as the base math task instead of exact string equality.
- For serious experiments you will probably want to tune:
  - env ratios
  - prefix truncation limits
  - reward threshold for mining
  - prompt mode (`assistant_prefill`, `neutral_continue`, `explicit_repair`)
