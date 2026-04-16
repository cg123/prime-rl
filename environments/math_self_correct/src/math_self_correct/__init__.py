from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datasets import Dataset

import verifiers as vf


class MathSelfCorrectEnv(vf.SingleTurnEnv):
    """Single-turn env that permits an empty bootstrap dataset."""

    def _ensure_example_id(self, dataset: Dataset) -> Dataset:
        if len(dataset) == 0:
            if "example_id" not in dataset.column_names:
                dataset = dataset.add_column("example_id", [])
            return dataset
        return super()._ensure_example_id(dataset)

    async def get_model_response(
        self,
        state: vf.State,
        prompt: vf.Messages,
        client: vf.Client | None = None,
        model: str | None = None,
        tool_defs: list[vf.Tool] | None = None,
        sampling_args: vf.SamplingArgs | None = None,
    ) -> vf.Response:
        base_sampling_args = sampling_args if sampling_args is not None else state.get("sampling_args")
        resolved_sampling_args = _resolve_sampling_args_for_prompt(prompt, base_sampling_args)
        return await super().get_model_response(
            state=state,
            prompt=prompt,
            client=client,
            model=model,
            tool_defs=tool_defs,
            sampling_args=resolved_sampling_args,
        )


def _load_examples(path: str | None) -> Dataset:
    if path is None:
        return Dataset.from_dict(
            {
                "example_id": [],
                "prompt": [],
                "answer": [],
                "prompt_mode": [],
            }
        )

    examples_path = Path(path)
    if not examples_path.exists():
        raise FileNotFoundError(f"Examples path does not exist: {examples_path}")

    if examples_path.suffix == ".jsonl":
        rows = [json.loads(line) for line in examples_path.read_text().splitlines() if line.strip()]
    else:
        rows = json.loads(examples_path.read_text())
        if not isinstance(rows, list):
            raise ValueError(f"Expected a list of examples in {examples_path}")

    if not rows:
        return Dataset.from_dict(
            {
                "example_id": [],
                "prompt": [],
                "answer": [],
                "prompt_mode": [],
            }
        )

    for idx, row in enumerate(rows):
        row.setdefault("example_id", idx)
        if "prompt" not in row:
            raise ValueError("Each example must include a 'prompt' field")
        if "answer" not in row:
            raise ValueError("Each example must include an 'answer' field")
        row["answer"] = str(row["answer"])
        row.setdefault("prompt_mode", "assistant_prefill")

    return Dataset.from_list(rows)


def _resolve_sampling_args_for_prompt(
    prompt: Any,
    sampling_args: vf.SamplingArgs | None,
) -> vf.SamplingArgs | None:
    if not isinstance(prompt, list) or not prompt:
        return sampling_args

    last_message = prompt[-1]
    last_role = last_message.get("role") if isinstance(last_message, dict) else getattr(last_message, "role", None)
    if last_role != "assistant":
        return sampling_args

    resolved = dict(sampling_args or {})
    extra_body = dict(resolved.get("extra_body") or {})
    extra_body.setdefault("continue_final_message", True)
    extra_body["add_generation_prompt"] = False
    resolved["extra_body"] = extra_body
    return resolved


def load_environment(
    examples_path: str | None = None,
    eval_examples_path: str | None = None,
    math_verify_max_workers: int = 8,
    math_verify_timeout: float = 5,
    math_verify_max_chars: int = vf.MathRubric.MAX_VERIFY_CHARS,
) -> vf.Environment:
    """Load a prompt+answer self-correction environment.

    Training is usually driven by mined examples inserted online through PRIME-RL's
    example miner hook, so the default dataset is intentionally empty.
    """
    dataset = _load_examples(examples_path)
    eval_dataset = _load_examples(eval_examples_path) if eval_examples_path is not None else None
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
