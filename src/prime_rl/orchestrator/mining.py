from dataclasses import dataclass
from typing import Callable

import verifiers as vf

from prime_rl.configs.orchestrator import CustomExampleMinerConfig, ExampleMinerConfig
from prime_rl.utils.utils import import_object


@dataclass
class ExampleMinerInputs:
    """Inputs for rollout-to-example mining."""

    rollouts: list[vf.RolloutOutput]
    source_examples: dict[tuple[str, int], dict]


@dataclass
class MinedExample:
    """A single mined example targeted at a specific environment."""

    target_env_name: str
    example: dict


ExampleMinerFn = Callable[[ExampleMinerInputs], list[MinedExample]]


def setup_example_miner(config: ExampleMinerConfig) -> ExampleMinerFn:
    """Setup an example miner from config."""
    if isinstance(config, CustomExampleMinerConfig):
        custom_fn = import_object(config.import_path)
        kwargs = config.kwargs

        def example_miner(inputs: ExampleMinerInputs) -> list[MinedExample]:
            return custom_fn(inputs, **kwargs)

        return example_miner

    raise TypeError(f"Unsupported example miner config: {type(config).__name__}")
