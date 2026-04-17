import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import verifiers as vf

DERIVED_ENV_SRC = Path(__file__).resolve().parents[3] / "environments" / "derived_single_turn" / "src"
ENV_SRC = Path(__file__).resolve().parents[3] / "environments" / "math_self_correct" / "src"
if DERIVED_ENV_SRC.as_posix() not in sys.path:
    sys.path.insert(0, DERIVED_ENV_SRC.as_posix())
if ENV_SRC.as_posix() not in sys.path:
    sys.path.insert(0, ENV_SRC.as_posix())

from derived_single_turn import resolve_sampling_args_for_generation_mode  # noqa: E402
from math_self_correct import load_environment  # noqa: E402


def test_math_self_correct_env_loads_empty_dataset_by_default():
    env = load_environment()

    dataset = env.get_dataset()
    assert len(dataset) == 0
    assert set(dataset.column_names) == {"example_id", "prompt", "answer", "generation_mode", "metadata"}


def test_math_self_correct_env_stringifies_offline_numeric_answers(tmp_path: Path):
    examples_path = tmp_path / "examples.json"
    examples_path.write_text(
        json.dumps(
            [
                {
                    "prompt": [{"role": "user", "content": "2 + 2?"}],
                    "answer": 4,
                }
            ]
        )
    )

    env = load_environment(examples_path=str(examples_path))
    dataset = env.get_dataset()

    assert dataset[0]["answer"] == "4"


def test_math_self_correct_reward_matches_boxed_answer():
    env = load_environment()
    math_rubric = env.rubric.rubrics[0]

    reward = asyncio.run(
        math_rubric.correct_answer(
            parser=math_rubric.parser,
            completion=[{"role": "assistant", "content": "After checking, the answer is \\boxed{42}."}],
            answer="42",
        )
    )
    assert reward == 1.0


def test_math_self_correct_reward_accepts_equivalent_math_answer():
    env = load_environment()
    math_rubric = env.rubric.rubrics[0]

    reward = asyncio.run(
        math_rubric.correct_answer(
            parser=math_rubric.parser,
            completion=[{"role": "assistant", "content": "The corrected answer is \\boxed{\\frac{1}{2}}."}],
            answer="1/2",
        )
    )
    assert reward == 1.0


def test_math_self_correct_reward_rejects_incorrect_answer():
    env = load_environment()
    math_rubric = env.rubric.rubrics[0]

    reward = asyncio.run(
        math_rubric.correct_answer(
            parser=math_rubric.parser,
            completion=[{"role": "assistant", "content": "I think the answer is \\boxed{41}."}],
            answer="42",
        )
    )
    assert reward == 0.0


def test_math_self_correct_sets_continue_final_message_for_assistant_prefill():
    prompt: vf.Messages = [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Bad reasoning prefix"},
    ]

    sampling_args = resolve_sampling_args_for_generation_mode(
        prompt=prompt,
        generation_mode="continue_last_assistant",
        sampling_args={"temperature": 1.0},
    )

    assert sampling_args == {
        "temperature": 1.0,
        "extra_body": {"continue_final_message": True, "add_generation_prompt": False},
    }


def test_math_self_correct_preserves_existing_continue_final_message_flag():
    prompt: vf.Messages = [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Bad reasoning prefix"},
    ]

    sampling_args = resolve_sampling_args_for_generation_mode(
        prompt=prompt,
        generation_mode="continue_last_assistant",
        sampling_args={"extra_body": {"continue_final_message": False, "foo": "bar"}},
    )

    assert sampling_args == {
        "extra_body": {"continue_final_message": False, "add_generation_prompt": False, "foo": "bar"},
    }


def test_math_self_correct_leaves_user_terminated_prompts_unchanged():
    prompt: vf.Messages = [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Bad reasoning prefix"},
        {"role": "user", "content": "Continue."},
    ]

    sampling_args = resolve_sampling_args_for_generation_mode(
        prompt=prompt,
        generation_mode="continue_last_assistant",
        sampling_args={"temperature": 1.0},
    )

    assert sampling_args == {"temperature": 1.0}


def test_math_self_correct_get_model_response_preserves_state_sampling_args():
    env = load_environment()
    prompt: vf.Messages = [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Bad reasoning prefix"},
    ]
    state = {"sampling_args": {"temperature": 0.7, "max_completion_tokens": 321}}

    with patch.object(vf.Environment, "get_model_response", new=AsyncMock(return_value="ok")) as mock_get:
        result = asyncio.run(env.get_model_response(state=state, prompt=prompt))

    assert result == "ok"
    assert mock_get.await_count == 1
    assert mock_get.await_args.kwargs["sampling_args"] == {
        "temperature": 0.7,
        "max_completion_tokens": 321,
        "extra_body": {"continue_final_message": True, "add_generation_prompt": False},
    }
