from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import verifiers as vf

from prime_rl.configs.orchestrator import CustomExampleDeriverConfig, ExampleDeriverConfig
from prime_rl.utils.utils import import_object


@dataclass
class SourceExampleRollouts:
    """Completed rollouts grouped by their source example."""

    env_name: str
    example_id: int
    source_example: dict[str, Any] | None
    rollouts: list[vf.RolloutOutput]


@dataclass
class ExampleDeriverInputs:
    """Inputs for rollout-to-example derivation."""

    groups: list[SourceExampleRollouts]


@dataclass
class DerivedExample:
    """A single derived example targeted at a specific environment."""

    target_env_name: str
    example: dict[str, Any]


ExampleDeriverFn = Callable[[ExampleDeriverInputs], list[DerivedExample]]


def setup_example_deriver(config: ExampleDeriverConfig) -> ExampleDeriverFn:
    """Setup an example deriver from config."""
    if isinstance(config, CustomExampleDeriverConfig):
        custom_fn = import_object(config.import_path)
        kwargs = config.kwargs

        def example_deriver(inputs: ExampleDeriverInputs) -> list[DerivedExample]:
            return custom_fn(inputs, **kwargs)

        return example_deriver

    raise TypeError(f"Unsupported example deriver config: {type(config).__name__}")
