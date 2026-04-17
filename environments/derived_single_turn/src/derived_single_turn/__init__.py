import json
from pathlib import Path
from typing import Any, Literal

import verifiers as vf
from datasets import Dataset

GenerationMode = Literal["default", "continue_last_assistant"]


class DerivedSingleTurnEnv(vf.SingleTurnEnv):
    """Single-turn env that supports empty datasets and per-example generation modes."""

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
        generation_mode = state.get("generation_mode") or infer_generation_mode(prompt)
        resolved_sampling_args = resolve_sampling_args_for_generation_mode(
            prompt=prompt,
            generation_mode=generation_mode,
            sampling_args=base_sampling_args,
        )
        return await super().get_model_response(
            state=state,
            prompt=prompt,
            client=client,
            model=model,
            tool_defs=tool_defs,
            sampling_args=resolved_sampling_args,
        )


def empty_dataset() -> Dataset:
    return Dataset.from_dict(
        {
            "example_id": [],
            "prompt": [],
            "answer": [],
            "generation_mode": [],
            "metadata": [],
        }
    )


def load_examples(path: str | None, default_generation_mode: GenerationMode = "default") -> Dataset:
    if path is None:
        return empty_dataset()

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
        return empty_dataset()

    for idx, row in enumerate(rows):
        row.setdefault("example_id", idx)
        if "prompt" not in row:
            raise ValueError("Each example must include a 'prompt' field")
        if "answer" not in row:
            raise ValueError("Each example must include an 'answer' field")
        row["answer"] = str(row["answer"])
        row.setdefault("generation_mode", default_generation_mode)
        row.setdefault("metadata", {})

    return Dataset.from_list(rows)


def infer_generation_mode(prompt: Any) -> GenerationMode:
    if not isinstance(prompt, list) or not prompt:
        return "default"

    last_message = prompt[-1]
    last_role = last_message.get("role") if isinstance(last_message, dict) else getattr(last_message, "role", None)
    if last_role == "assistant":
        return "continue_last_assistant"
    return "default"


def resolve_sampling_args_for_generation_mode(
    prompt: Any,
    generation_mode: GenerationMode | str | None,
    sampling_args: vf.SamplingArgs | None,
) -> vf.SamplingArgs | None:
    if generation_mode != "continue_last_assistant":
        return sampling_args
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
