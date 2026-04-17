# math-self-correct

This configuration mixes a standard math environment with a derived self-correction environment.

Failed rollouts from `math-env` are converted into new examples for `math-self-correct` using
the in-tree deriver:

`prime_rl.orchestrator.example_derivers.continuation.derive_failed_math_rollout_continuations`

The default derived self-correction prompt continues the last assistant message: it replays the original problem,
appends the failed reasoning as an unfinished assistant message, and relies on vLLM's
`continue_final_message` behavior so the model must continue that same turn.

## Install Dependencies

From the repo root:

```bash
uv sync --all-extras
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
  `example_deriver`.
- The example deriver is configured to source failures only from `hendrycks-math` and to ignore
  `math-self-correct` rollouts, so the buffer does not recursively derive self-correction prompts
  back into the same env.
- The provided deriver is intentionally simple. It only derives verifier-failed rollouts, strips
  obvious terminal answers, and truncates the incorrect prefix by character count.
- The env uses `vf.MathRubric`, so self-corrections are graded with the same math-equivalence
  verifier as the base math task instead of exact string equality.
- For serious experiments you will probably want to tune:
  - env ratios
  - prefix truncation limits
  - reward threshold for derivation
  - prompt template (`continue_last_assistant`, `neutral_continue`, `explicit_repair`)
