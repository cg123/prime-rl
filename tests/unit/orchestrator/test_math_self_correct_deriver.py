from prime_rl.orchestrator.derivation import ExampleDeriverInputs, SourceExampleRollouts
from prime_rl.orchestrator.example_derivers.continuation import (
    EXPLICIT_REPAIR_FOLLOWUP,
    NEUTRAL_CONTINUE_FOLLOWUP,
    derive_failed_math_rollout_continuations,
)


def _inputs(*groups: SourceExampleRollouts) -> ExampleDeriverInputs:
    return ExampleDeriverInputs(groups=list(groups))


def test_derive_failed_math_rollouts_defaults_to_continue_last_assistant():
    source_prompt = [{"role": "user", "content": "What is 6 * 7?"}]
    inputs = _inputs(
        SourceExampleRollouts(
            env_name="hendrycks-math",
            example_id=3,
            source_example={"prompt": source_prompt, "answer": "42"},
            rollouts=[
                {
                    "env_name": "hendrycks-math",
                    "example_id": 3,
                    "reward": 0.0,
                    "completion": [
                        {
                            "role": "assistant",
                            "content": "We compute 6 * 7 = 41.\nTherefore the answer is \\boxed{41}.",
                        }
                    ],
                }
            ],
        )
    )

    derived = derive_failed_math_rollout_continuations(inputs, min_prefix_chars=8, max_prefix_chars=200)

    assert len(derived) == 1
    example = derived[0].example
    assert derived[0].target_env_name == "math-self-correct"
    assert example["answer"] == "42"
    assert example["prompt"][:1] == source_prompt
    assert example["generation_mode"] == "continue_last_assistant"
    assert example["prompt"][-1]["role"] == "assistant"
    assert "\\boxed{41}" not in example["prompt"][-1]["content"]


def test_derive_failed_math_rollouts_supports_neutral_continue_prompt():
    inputs = _inputs(
        SourceExampleRollouts(
            env_name="hendrycks-math",
            example_id=3,
            source_example={"prompt": [{"role": "user", "content": "What is 6 * 7?"}], "answer": "42"},
            rollouts=[
                {
                    "env_name": "hendrycks-math",
                    "example_id": 3,
                    "reward": 0.0,
                    "completion": [{"role": "assistant", "content": "Bad path.\n\\boxed{41}"}],
                }
            ],
        )
    )

    derived = derive_failed_math_rollout_continuations(inputs, min_prefix_chars=4, prompt_template="neutral_continue")

    assert len(derived) == 1
    assert derived[0].example["prompt"][-1]["content"] == NEUTRAL_CONTINUE_FOLLOWUP
    assert derived[0].example["generation_mode"] == "default"


def test_derive_failed_math_rollouts_supports_explicit_repair_prompt():
    inputs = _inputs(
        SourceExampleRollouts(
            env_name="hendrycks-math",
            example_id=3,
            source_example={"prompt": [{"role": "user", "content": "What is 6 * 7?"}], "answer": "42"},
            rollouts=[
                {
                    "env_name": "hendrycks-math",
                    "example_id": 3,
                    "reward": 0.0,
                    "completion": [{"role": "assistant", "content": "Bad path.\n\\boxed{41}"}],
                }
            ],
        )
    )

    derived = derive_failed_math_rollout_continuations(inputs, min_prefix_chars=4, prompt_template="explicit_repair")

    assert len(derived) == 1
    assert derived[0].example["prompt"][-1]["content"] == EXPLICIT_REPAIR_FOLLOWUP


def test_derive_failed_math_rollouts_skips_short_prefixes():
    inputs = _inputs(
        SourceExampleRollouts(
            env_name="hendrycks-math",
            example_id=1,
            source_example={"prompt": [{"role": "user", "content": "Question"}], "answer": "5"},
            rollouts=[
                {
                    "env_name": "hendrycks-math",
                    "example_id": 1,
                    "reward": 0.0,
                    "completion": [{"role": "assistant", "content": "\\boxed{5}"}],
                }
            ],
        )
    )

    derived = derive_failed_math_rollout_continuations(inputs, min_prefix_chars=16)

    assert derived == []


def test_derive_failed_math_rollouts_keeps_zero_valued_source_answers():
    inputs = _inputs(
        SourceExampleRollouts(
            env_name="hendrycks-math",
            example_id=7,
            source_example={"prompt": [{"role": "user", "content": "Compute the determinant."}], "answer": 0},
            rollouts=[
                {
                    "env_name": "hendrycks-math",
                    "example_id": 7,
                    "reward": 0.0,
                    "completion": [{"role": "assistant", "content": "We should get zero.\n\\boxed{1}"}],
                }
            ],
        )
    )

    derived = derive_failed_math_rollout_continuations(inputs, min_prefix_chars=8)

    assert len(derived) == 1
    assert derived[0].example["answer"] == "0"


def test_derive_failed_math_rollouts_strips_plain_text_terminal_answer_suffix():
    inputs = _inputs(
        SourceExampleRollouts(
            env_name="hendrycks-math",
            example_id=8,
            source_example={"prompt": [{"role": "user", "content": "What is 6 * 7?"}], "answer": "42"},
            rollouts=[
                {
                    "env_name": "hendrycks-math",
                    "example_id": 8,
                    "reward": 0.0,
                    "completion": [
                        {
                            "role": "assistant",
                            "content": "Compute carefully and simplify. Final answer: 41",
                        }
                    ],
                }
            ],
        )
    )

    derived = derive_failed_math_rollout_continuations(inputs, min_prefix_chars=8)

    assert len(derived) == 1
    assert "Final answer: 41" not in derived[0].example["prompt"][-1]["content"]
    assert derived[0].example["prompt"][-1]["content"] == "Compute carefully and simplify."


def test_derive_failed_math_rollouts_skips_target_env_rollouts():
    inputs = _inputs(
        SourceExampleRollouts(
            env_name="math-self-correct",
            example_id=1,
            source_example={"prompt": [{"role": "user", "content": "Question"}], "answer": "42"},
            rollouts=[
                {
                    "env_name": "math-self-correct",
                    "example_id": 1,
                    "reward": 0.0,
                    "completion": [{"role": "assistant", "content": "Bad path.\n\\boxed{41}"}],
                }
            ],
        )
    )

    derived = derive_failed_math_rollout_continuations(inputs, min_prefix_chars=4)

    assert derived == []


def test_derive_failed_math_rollouts_respects_source_env_allowlist():
    inputs = _inputs(
        SourceExampleRollouts(
            env_name="hendrycks-math",
            example_id=1,
            source_example={"prompt": [{"role": "user", "content": "What is 6 * 7?"}], "answer": "42"},
            rollouts=[
                {
                    "env_name": "hendrycks-math",
                    "example_id": 1,
                    "reward": 0.0,
                    "completion": [{"role": "assistant", "content": "Bad path.\n\\boxed{41}"}],
                }
            ],
        ),
        SourceExampleRollouts(
            env_name="gsm8k",
            example_id=2,
            source_example={"prompt": [{"role": "user", "content": "Question"}], "answer": "5"},
            rollouts=[
                {
                    "env_name": "gsm8k",
                    "example_id": 2,
                    "reward": 0.0,
                    "completion": [{"role": "assistant", "content": "Different task.\n\\boxed{5}"}],
                }
            ],
        ),
    )

    derived = derive_failed_math_rollout_continuations(
        inputs,
        min_prefix_chars=4,
        source_env_names=("hendrycks-math",),
    )

    assert len(derived) == 1
    assert derived[0].example["metadata"]["source_env_name"] == "hendrycks-math"


def test_derive_failed_math_rollouts_preserves_explicit_empty_source_prompt():
    inputs = _inputs(
        SourceExampleRollouts(
            env_name="hendrycks-math",
            example_id=9,
            source_example={"prompt": [], "answer": "42"},
            rollouts=[
                {
                    "env_name": "hendrycks-math",
                    "example_id": 9,
                    "prompt": [{"role": "user", "content": "Fallback prompt"}],
                    "reward": 0.0,
                    "completion": [{"role": "assistant", "content": "Bad path.\n\\boxed{41}"}],
                }
            ],
        )
    )

    derived = derive_failed_math_rollout_continuations(inputs, min_prefix_chars=4)

    assert len(derived) == 1
    assert derived[0].example["prompt"] == [{"role": "assistant", "content": "Bad path."}]
