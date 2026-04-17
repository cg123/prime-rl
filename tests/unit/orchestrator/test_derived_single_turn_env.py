import json
import sys
from pathlib import Path

import verifiers as vf

DERIVED_ENV_SRC = Path(__file__).resolve().parents[3] / "environments" / "derived_single_turn" / "src"
if DERIVED_ENV_SRC.as_posix() not in sys.path:
    sys.path.insert(0, DERIVED_ENV_SRC.as_posix())

from derived_single_turn import load_examples, resolve_sampling_args_for_generation_mode  # noqa: E402


def test_load_examples_defaults_generation_mode_and_metadata(tmp_path: Path):
    examples_path = tmp_path / "examples.json"
    examples_path.write_text(
        json.dumps(
            [
                {
                    "prompt": [{"role": "user", "content": "Question"}],
                    "answer": 4,
                }
            ]
        )
    )

    dataset = load_examples(str(examples_path), default_generation_mode="continue_last_assistant")

    assert dataset[0]["answer"] == "4"
    assert dataset[0]["generation_mode"] == "continue_last_assistant"
    assert dataset[0]["metadata"] == {}


def test_resolve_sampling_args_for_default_generation_mode_is_noop():
    prompt: vf.Messages = [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Prefix"},
    ]

    sampling_args = resolve_sampling_args_for_generation_mode(
        prompt=prompt,
        generation_mode="default",
        sampling_args={"temperature": 1.0},
    )

    assert sampling_args == {"temperature": 1.0}
