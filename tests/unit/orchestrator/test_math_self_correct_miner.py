from prime_rl.orchestrator.example_miners.math_self_correct import (
    EXPLICIT_REPAIR_FOLLOWUP,
    NEUTRAL_CONTINUE_FOLLOWUP,
    mine_failed_math_rollouts,
)
from prime_rl.orchestrator.mining import ExampleMinerInputs


def test_mine_failed_math_rollouts_defaults_to_assistant_prefill():
    source_prompt = [{"role": "user", "content": "What is 6 * 7?"}]
    inputs = ExampleMinerInputs(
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
        source_examples={
            ("hendrycks-math", 3): {
                "prompt": source_prompt,
                "answer": "42",
            }
        },
    )

    mined = mine_failed_math_rollouts(inputs, min_prefix_chars=8, max_prefix_chars=200)

    assert len(mined) == 1
    example = mined[0].example
    assert mined[0].target_env_name == "math-self-correct"
    assert example["answer"] == "42"
    assert example["prompt"][:1] == source_prompt
    assert example["prompt_mode"] == "assistant_prefill"
    assert example["prompt"][-1]["role"] == "assistant"
    assert "\\boxed{41}" not in example["prompt"][-1]["content"]


def test_mine_failed_math_rollouts_supports_neutral_continue_prompt():
    inputs = ExampleMinerInputs(
        rollouts=[
            {
                "env_name": "hendrycks-math",
                "example_id": 3,
                "reward": 0.0,
                "completion": [{"role": "assistant", "content": "Bad path.\n\\boxed{41}"}],
            }
        ],
        source_examples={
            ("hendrycks-math", 3): {
                "prompt": [{"role": "user", "content": "What is 6 * 7?"}],
                "answer": "42",
            }
        },
    )

    mined = mine_failed_math_rollouts(inputs, min_prefix_chars=4, prompt_mode="neutral_continue")

    assert len(mined) == 1
    assert mined[0].example["prompt"][-1]["content"] == NEUTRAL_CONTINUE_FOLLOWUP


def test_mine_failed_math_rollouts_supports_explicit_repair_prompt():
    inputs = ExampleMinerInputs(
        rollouts=[
            {
                "env_name": "hendrycks-math",
                "example_id": 3,
                "reward": 0.0,
                "completion": [{"role": "assistant", "content": "Bad path.\n\\boxed{41}"}],
            }
        ],
        source_examples={
            ("hendrycks-math", 3): {
                "prompt": [{"role": "user", "content": "What is 6 * 7?"}],
                "answer": "42",
            }
        },
    )

    mined = mine_failed_math_rollouts(inputs, min_prefix_chars=4, prompt_mode="explicit_repair")

    assert len(mined) == 1
    assert mined[0].example["prompt"][-1]["content"] == EXPLICIT_REPAIR_FOLLOWUP


def test_mine_failed_math_rollouts_skips_short_prefixes():
    inputs = ExampleMinerInputs(
        rollouts=[
            {
                "env_name": "hendrycks-math",
                "example_id": 1,
                "reward": 0.0,
                "completion": [{"role": "assistant", "content": "\\boxed{5}"}],
            }
        ],
        source_examples={
            ("hendrycks-math", 1): {
                "prompt": [{"role": "user", "content": "Question"}],
                "answer": "5",
            }
        },
    )

    mined = mine_failed_math_rollouts(inputs, min_prefix_chars=16)

    assert mined == []


def test_mine_failed_math_rollouts_keeps_zero_valued_source_answers():
    inputs = ExampleMinerInputs(
        rollouts=[
            {
                "env_name": "hendrycks-math",
                "example_id": 7,
                "reward": 0.0,
                "completion": [{"role": "assistant", "content": "We should get zero.\n\\boxed{1}"}],
            }
        ],
        source_examples={
            ("hendrycks-math", 7): {
                "prompt": [{"role": "user", "content": "Compute the determinant."}],
                "answer": 0,
            }
        },
    )

    mined = mine_failed_math_rollouts(inputs, min_prefix_chars=8)

    assert len(mined) == 1
    assert mined[0].example["answer"] == "0"


def test_mine_failed_math_rollouts_strips_plain_text_terminal_answer_suffix():
    inputs = ExampleMinerInputs(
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
        source_examples={
            ("hendrycks-math", 8): {
                "prompt": [{"role": "user", "content": "What is 6 * 7?"}],
                "answer": "42",
            }
        },
    )

    mined = mine_failed_math_rollouts(inputs, min_prefix_chars=8)

    assert len(mined) == 1
    assert "Final answer: 41" not in mined[0].example["prompt"][-1]["content"]
    assert mined[0].example["prompt"][-1]["content"] == "Compute carefully and simplify."


def test_mine_failed_math_rollouts_skips_target_env_rollouts():
    inputs = ExampleMinerInputs(
        rollouts=[
            {
                "env_name": "math-self-correct",
                "example_id": 1,
                "reward": 0.0,
                "completion": [{"role": "assistant", "content": "Bad path.\n\\boxed{41}"}],
            }
        ],
        source_examples={
            ("math-self-correct", 1): {
                "prompt": [{"role": "user", "content": "Question"}],
                "answer": "42",
            }
        },
    )

    mined = mine_failed_math_rollouts(inputs, min_prefix_chars=4)

    assert mined == []


def test_mine_failed_math_rollouts_respects_source_env_allowlist():
    inputs = ExampleMinerInputs(
        rollouts=[
            {
                "env_name": "hendrycks-math",
                "example_id": 1,
                "reward": 0.0,
                "completion": [{"role": "assistant", "content": "Bad path.\n\\boxed{41}"}],
            },
            {
                "env_name": "gsm8k",
                "example_id": 2,
                "reward": 0.0,
                "completion": [{"role": "assistant", "content": "Different task.\n\\boxed{5}"}],
            },
        ],
        source_examples={
            ("hendrycks-math", 1): {
                "prompt": [{"role": "user", "content": "What is 6 * 7?"}],
                "answer": "42",
            },
            ("gsm8k", 2): {
                "prompt": [{"role": "user", "content": "Question"}],
                "answer": "5",
            },
        },
    )

    mined = mine_failed_math_rollouts(
        inputs,
        min_prefix_chars=4,
        source_env_names=("hendrycks-math",),
    )

    assert len(mined) == 1
    assert mined[0].example["source_env_name"] == "hendrycks-math"


def test_mine_failed_math_rollouts_preserves_explicit_empty_source_prompt():
    inputs = ExampleMinerInputs(
        rollouts=[
            {
                "env_name": "hendrycks-math",
                "example_id": 9,
                "reward": 0.0,
                "prompt": [{"role": "user", "content": "Fallback prompt"}],
                "completion": [{"role": "assistant", "content": "Bad path.\n\\boxed{41}"}],
            }
        ],
        source_examples={
            ("hendrycks-math", 9): {
                "prompt": [],
                "answer": "42",
            }
        },
    )

    mined = mine_failed_math_rollouts(inputs, min_prefix_chars=4)

    assert len(mined) == 1
    assert mined[0].example["prompt"] == [{"role": "assistant", "content": "Bad path."}]
