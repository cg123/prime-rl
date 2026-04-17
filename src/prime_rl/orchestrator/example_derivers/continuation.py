from __future__ import annotations

import re
from collections.abc import Collection
from typing import Any, Literal

import verifiers as vf

from prime_rl.orchestrator.derivation import DerivedExample, ExampleDeriverInputs

PromptTemplate = Literal["continue_last_assistant", "neutral_continue", "explicit_repair"]

NEUTRAL_CONTINUE_FOLLOWUP = "Continue."
EXPLICIT_REPAIR_FOLLOWUP = (
    "Continue from the reasoning above. It may contain mistakes. "
    "Correct the approach if needed, then finish with your final answer inside \\boxed{}."
)


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict) and item.get("type") == "text":
            parts.append(str(item.get("text", "")))
    return "".join(parts)


def _messages_to_text(messages: Any, role: str = "assistant") -> str:
    if not isinstance(messages, list):
        return ""
    parts: list[str] = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != role:
            continue
        reasoning = message.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning.strip():
            parts.append(reasoning)
        content_text = _content_to_text(message.get("content"))
        if content_text.strip():
            parts.append(content_text)
    return "\n".join(part for part in parts if part.strip()).strip()


def _get_rollout_completion_text(rollout: vf.RolloutOutput) -> str:
    completion_text = _messages_to_text(rollout.get("completion"))
    if completion_text:
        return completion_text
    trajectory = rollout.get("trajectory") or []
    if not trajectory:
        return ""
    return _messages_to_text(trajectory[-1].get("completion"))


def _strip_terminal_answer(text: str) -> str:
    stripped = text.strip()
    boxed_idx = stripped.rfind("\\boxed{")
    if boxed_idx != -1:
        stripped = stripped[:boxed_idx].rstrip()
    hash_idx = stripped.rfind("####")
    if hash_idx != -1:
        stripped = stripped[:hash_idx].rstrip()
    stripped = re.sub(
        r"(?is)(?:^|[\n\r]|(?<=[.!?])\s+)(?:final answer|answer)\s*:\s*\S.*$",
        "",
        stripped,
    ).strip()
    stripped = re.sub(r"(?im)\n?(final answer|answer)\s*:\s*$", "", stripped).strip()
    return stripped


def _truncate_prefix(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text.strip()
    candidate = text[:max_chars].rstrip()
    for sep in ("\n\n", "\n", ". "):
        idx = candidate.rfind(sep)
        if idx >= max_chars // 2:
            return candidate[: idx + len(sep)].strip()
    return candidate.strip()


def _ensure_messages(prompt: Any) -> vf.Messages:
    if isinstance(prompt, list):
        return prompt
    return [{"role": "user", "content": str(prompt)}]


def _build_prompt(source_prompt: vf.Messages, bad_prefix: str, prompt_template: PromptTemplate) -> vf.Messages:
    prompt = list(source_prompt)
    prompt.append({"role": "assistant", "content": bad_prefix})

    if prompt_template == "continue_last_assistant":
        return prompt
    if prompt_template == "neutral_continue":
        prompt.append({"role": "user", "content": NEUTRAL_CONTINUE_FOLLOWUP})
        return prompt
    if prompt_template == "explicit_repair":
        prompt.append({"role": "user", "content": EXPLICIT_REPAIR_FOLLOWUP})
        return prompt
    raise ValueError(f"Unsupported prompt_template: {prompt_template}")


def _generation_mode_for_prompt_template(prompt_template: PromptTemplate) -> str:
    if prompt_template == "continue_last_assistant":
        return "continue_last_assistant"
    return "default"


def derive_failed_math_rollout_continuations(
    inputs: ExampleDeriverInputs,
    target_env_name: str = "math-self-correct",
    source_env_names: Collection[str] | None = None,
    reward_threshold: float = 0.0,
    min_prefix_chars: int = 96,
    max_prefix_chars: int = 1536,
    prompt_template: PromptTemplate = "continue_last_assistant",
) -> list[DerivedExample]:
    """Turn verifier-failed math rollouts into derived continuation examples."""
    derived: list[DerivedExample] = []

    for group in inputs.groups:
        if group.env_name == target_env_name:
            continue
        if source_env_names is not None and group.env_name not in source_env_names:
            continue

        source_example = group.source_example
        if source_example is None:
            continue

        answer = source_example.get("answer")
        if answer is None:
            answer = next((rollout.get("answer") for rollout in group.rollouts if rollout.get("answer") is not None), None)
        if answer is None:
            continue

        for rollout in group.rollouts:
            if rollout.get("reward", 0.0) > reward_threshold:
                continue

            bad_prefix = _strip_terminal_answer(_get_rollout_completion_text(rollout))
            bad_prefix = _truncate_prefix(bad_prefix, max_chars=max_prefix_chars)
            if len(bad_prefix) < min_prefix_chars:
                continue

            prompt_field = source_example.get("prompt")
            if prompt_field is None:
                prompt_field = rollout.get("prompt")

            derived.append(
                DerivedExample(
                    target_env_name=target_env_name,
                    example={
                        "prompt": _build_prompt(_ensure_messages(prompt_field), bad_prefix, prompt_template),
                        "answer": str(answer),
                        "generation_mode": _generation_mode_for_prompt_template(prompt_template),
                        "metadata": {
                            "prompt_template": prompt_template,
                            "source_env_name": group.env_name,
                            "source_example_id": group.example_id,
                            "source_reward": rollout.get("reward", 0.0),
                        },
                    },
                )
            )

    return derived
