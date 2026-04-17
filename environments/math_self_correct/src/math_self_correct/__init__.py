import verifiers as vf
from derived_single_turn import DerivedSingleTurnEnv, load_examples


class MathSelfCorrectEnv(DerivedSingleTurnEnv):
    """Math-specific wrapper over the shared derived single-turn helper."""


def load_environment(
    examples_path: str | None = None,
    eval_examples_path: str | None = None,
    math_verify_max_workers: int = 8,
    math_verify_timeout: float = 5,
    math_verify_max_chars: int = vf.MathRubric.MAX_VERIFY_CHARS,
) -> vf.Environment:
    """Load a prompt+answer self-correction environment.

    Training is usually driven by derived examples inserted online through PRIME-RL's
    example deriver hook, so the default dataset is intentionally empty.
    """
    dataset = load_examples(examples_path)
    eval_dataset = load_examples(eval_examples_path) if eval_examples_path is not None else None
    rubric = vf.MathRubric(
        max_workers=math_verify_max_workers,
        timeout_seconds=math_verify_timeout,
        max_verify_chars=math_verify_max_chars,
    )
    return MathSelfCorrectEnv(
        dataset=dataset,
        eval_dataset=eval_dataset,
        parser=rubric.parser,
        rubric=rubric,
        env_id="math-self-correct",
        env_args={
            "examples_path": examples_path,
            "eval_examples_path": eval_examples_path,
            "math_verify_max_workers": math_verify_max_workers,
            "math_verify_timeout": math_verify_timeout,
            "math_verify_max_chars": math_verify_max_chars,
        },
    )
