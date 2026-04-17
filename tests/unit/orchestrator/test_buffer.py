import random
from unittest.mock import MagicMock

import pytest
import verifiers as vf
from datasets import Dataset

from prime_rl.configs.orchestrator import BufferConfig, CustomExampleDeriverConfig, EnvConfig
from prime_rl.orchestrator.buffer import Buffer
from prime_rl.orchestrator.derivation import DerivedExample, ExampleDeriverInputs
from prime_rl.orchestrator.envs import Envs, TrainEnv


def make_env(name: str, vf_env: vf.Environment, **config_kwargs) -> TrainEnv:
    """Create a TrainEnv without calling vf.load_environment."""
    config = EnvConfig(id=name, name=name, **config_kwargs)
    env = TrainEnv.__new__(TrainEnv)
    env.config = config
    env._env = vf_env
    env._env_client = None
    env._env_server_process = None
    env.sampling_args = {}
    return env


def make_envs(env_dict: dict[str, TrainEnv]) -> Envs:
    """Create an Envs container from a dict of Env instances."""
    envs = Envs.__new__(Envs)
    envs._envs = env_dict
    return envs


@pytest.fixture(autouse=True)
def set_seed():
    random.seed(42)


@pytest.fixture
def mock_openai_client():
    """Return a mocked OpenAI client."""
    return MagicMock()


@pytest.fixture
def dummy_dataset() -> Dataset:
    """Return a dummy dataset with 5 examples."""
    return Dataset.from_dict(
        {
            "question": ["q0", "q1", "q2", "q3", "q4"],
            "answer": ["a0", "a1", "a2", "a3", "a4"],
        }
    )


@pytest.fixture
def dummy_envs(mock_openai_client, dummy_dataset) -> Envs:
    """Return an Envs with two dummy envs."""
    env_a = vf.SingleTurnEnv(
        client=mock_openai_client,
        model="test-model",
        dataset=dummy_dataset,
        rubric=vf.Rubric(),
    )
    env_b = vf.SingleTurnEnv(
        client=mock_openai_client,
        model="test-model",
        dataset=dummy_dataset,
        rubric=vf.Rubric(),
    )
    return make_envs(
        {
            "env_a": make_env("env_a", env_a),
            "env_b": make_env("env_b", env_b),
        }
    )


@pytest.fixture
def make_rollouts():
    def _make_rollouts(
        buffer: Buffer, env_name: str, indices: list[int], rewards: list[float]
    ) -> list[vf.RolloutOutput]:
        all_rollouts = []
        eb = buffer.env_buffers[env_name]
        examples = list(eb.examples.values())
        for idx, reward in zip(indices, rewards):
            example = examples[idx]
            rollouts = [
                vf.RolloutOutput(
                    example_id=example["example_id"],
                    task=example["env_name"],
                    prompt=example["prompt"],
                    prompt_ids=[0],
                    prompt_mask=[1],
                    completion_ids=[1],
                    completion_mask=[1],
                    completion_logprobs=[0.0],
                    is_truncated=False,
                    reward=reward,
                    advantage=1.0,
                    metrics={},
                )
            ] * 2
            for r in rollouts:
                r["env_name"] = env_name
            all_rollouts.extend(rollouts)
        return all_rollouts

    return _make_rollouts


def get_normal_count(buffer: Buffer) -> int:
    return sum(eb.num_normal for eb in buffer.env_buffers.values())


def test_buffer_init_and_sample(dummy_envs):
    buffer = Buffer(dummy_envs, BufferConfig())
    assert buffer.env_buffers["env_a"].num_normal == 5
    assert buffer.env_buffers["env_b"].num_normal == 5
    samples = buffer.sample_examples(2)
    assert len(samples) == 2


def test_buffer_problem_pool_assignment(dummy_envs, make_rollouts):
    """Problems are moved to easy/hard pools based on reward thresholds."""
    buffer = Buffer(dummy_envs, BufferConfig(easy_threshold=1.0, hard_threshold=0.0))
    buffer.update(make_rollouts(buffer, "env_a", list(range(5)), rewards=[1.0, 1.0, 0.5, 0.5, 0.0]))

    assert len(buffer.env_buffers["env_a"].easy_examples) == 2
    assert len(buffer.env_buffers["env_a"].hard_examples) == 1
    # 2 normal from env_a + 5 from env_b = 7
    assert get_normal_count(buffer) == 7


def test_buffer_online_difficulty_filtering(dummy_envs, make_rollouts):
    """With online_difficulty_filtering=True, only partial reward rollouts are kept."""
    buffer = Buffer(
        dummy_envs,
        BufferConfig(online_difficulty_filtering=True),
    )
    buffer.update(make_rollouts(buffer, "env_a", list(range(5)), rewards=[1.0, 0.5, 0.0, 0.5, 0.5]))

    # Only 3 problems with reward 0.5 -> 6 rollouts kept
    assert len(buffer.rollout_buffer) == 6


def test_buffer_no_filtering_by_default(dummy_envs, make_rollouts):
    """With online_difficulty_filtering=False (default), all rollouts are kept."""
    buffer = Buffer(dummy_envs, BufferConfig())
    buffer.update(make_rollouts(buffer, "env_a", list(range(5)), rewards=[1.0, 0.5, 0.0, 0.5, 0.5]))

    # All 5 problems -> 10 rollouts kept
    assert len(buffer.rollout_buffer) == 10


def test_buffer_save_load_with_conversion(dummy_envs, make_rollouts, tmp_path):
    """Easy/hard problems are partially converted to normal on load."""
    buffer = Buffer(dummy_envs, BufferConfig(easy_threshold=1.0, hard_threshold=0.0))
    buffer.update(make_rollouts(buffer, "env_a", list(range(5)), rewards=[1.0, 1.0, 0.5, 0.5, 0.0]))
    buffer.save(tmp_path / "buffer")

    new_buffer = Buffer(dummy_envs, BufferConfig(easy_fraction=0.5, hash_keys=["prompt", "env_name"]))
    new_buffer.load(tmp_path / "buffer")

    # 1 of 2 easy problems converted to normal
    assert len(new_buffer.env_buffers["env_a"].easy_examples) == 1
    # 2 were normal + 5 from env_b + 1 converted from easy = 8
    assert get_normal_count(new_buffer) == 8


def test_buffer_env_ratios(mock_openai_client, dummy_dataset):
    env_a = vf.SingleTurnEnv(client=mock_openai_client, model="test-model", dataset=dummy_dataset, rubric=vf.Rubric())
    env_b = vf.SingleTurnEnv(client=mock_openai_client, model="test-model", dataset=dummy_dataset, rubric=vf.Rubric())
    envs = make_envs(
        {
            "env_a": make_env("env_a", env_a, ratio=0.8),
            "env_b": make_env("env_b", env_b, ratio=0.2),
        }
    )

    buffer = Buffer(envs, BufferConfig())
    assert buffer.env_buffers["env_a"].num_normal == 5
    assert buffer.env_buffers["env_b"].num_normal == 5

    samples = buffer.sample_examples(100)
    env_a_count = sum(1 for p in samples if p["env_name"] == "env_a")
    assert 60 <= env_a_count <= 95


def test_buffer_env_ratios_validation():
    """Validates that env ratios must be positive and all-or-nothing."""
    from pydantic import ValidationError

    from prime_rl.configs.orchestrator import TrainConfig, TrainEnvConfig

    with pytest.raises(ValidationError):
        EnvConfig(id="env_a", ratio=-0.3)

    with pytest.raises(ValidationError, match="mix of set and unset"):
        TrainConfig(env=[TrainEnvConfig(id="a", ratio=0.5), TrainEnvConfig(id="b")])


def test_buffer_no_cross_env_pool_assignment(mock_openai_client, tmp_path):
    """Pool assignments don't transfer if example_id exists but env changed."""
    original_dataset = Dataset.from_dict({"question": ["q0"], "answer": ["a0"]})
    original_env = vf.SingleTurnEnv(
        client=mock_openai_client,
        model="test-model",
        dataset=original_dataset,
        rubric=vf.Rubric(),
    )
    original_env_set = make_envs({"env_a": make_env("env_a", original_env)})

    buffer = Buffer(original_env_set, BufferConfig(easy_threshold=1.0))
    eb = buffer.env_buffers["env_a"]
    example_id = list(eb.examples.keys())[0]
    example = eb.examples.pop(example_id)
    eb.easy_examples.append(example)
    buffer.save(tmp_path / "buffer")

    new_dataset = Dataset.from_dict({"question": ["different_q"], "answer": ["different_a"]})
    new_env = vf.SingleTurnEnv(
        client=mock_openai_client,
        model="test-model",
        dataset=new_dataset,
        rubric=vf.Rubric(),
    )
    new_env_set = make_envs({"env_b": make_env("env_b", new_env)})

    new_buffer = Buffer(new_env_set, BufferConfig())
    new_buffer.load(tmp_path / "buffer")

    assert len(new_buffer.env_buffers["env_b"].easy_examples) == 0
    assert new_buffer.env_buffers["env_b"].num_normal == 1


def test_buffer_allows_empty_env_dataset(mock_openai_client):
    empty_dataset = Dataset.from_dict({"prompt": [], "question": [], "answer": []})
    empty_env = vf.SingleTurnEnv(
        client=mock_openai_client,
        model="test-model",
        dataset=empty_dataset,
        rubric=vf.Rubric(),
    )
    envs = make_envs({"env_empty": make_env("env_empty", empty_env)})

    buffer = Buffer(envs, BufferConfig())
    assert buffer.env_buffers["env_empty"].num_normal == 0


def test_buffer_can_derive_examples_into_different_env(mock_openai_client, dummy_dataset, make_rollouts):
    empty_dataset = Dataset.from_dict({"prompt": [], "question": [], "answer": []})
    env_a = vf.SingleTurnEnv(client=mock_openai_client, model="test-model", dataset=dummy_dataset, rubric=vf.Rubric())
    env_b = vf.SingleTurnEnv(client=mock_openai_client, model="test-model", dataset=empty_dataset, rubric=vf.Rubric())
    envs = make_envs(
        {
            "env_a": make_env("env_a", env_a),
            "env_b": make_env("env_b", env_b),
        }
    )

    buffer = Buffer(
        envs,
        BufferConfig(
            example_deriver=CustomExampleDeriverConfig(
                import_path="tests.unit.orchestrator.test_buffer._derive_failures_into_env_b",
            ),
        ),
    )

    rollouts = make_rollouts(buffer, "env_a", [0], rewards=[0.0])
    buffer.update(rollouts)

    assert buffer.env_buffers["env_b"].num_normal == 1
    samples = buffer.sample_examples(200)
    env_b_count = sum(1 for sample in samples if sample["env_name"] == "env_b")
    assert env_b_count > 0
    derived_sample = next(sample for sample in samples if sample["env_name"] == "env_b")
    assert derived_sample["prompt"].endswith("[self-correct]")


def test_buffer_saves_and_loads_derived_examples(mock_openai_client, dummy_dataset, tmp_path, make_rollouts):
    empty_dataset = Dataset.from_dict({"prompt": [], "question": [], "answer": []})
    env_a = vf.SingleTurnEnv(client=mock_openai_client, model="test-model", dataset=dummy_dataset, rubric=vf.Rubric())
    env_b = vf.SingleTurnEnv(client=mock_openai_client, model="test-model", dataset=empty_dataset, rubric=vf.Rubric())
    envs = make_envs(
        {
            "env_a": make_env("env_a", env_a),
            "env_b": make_env("env_b", env_b),
        }
    )

    buffer = Buffer(
        envs,
        BufferConfig(
            example_deriver=CustomExampleDeriverConfig(
                import_path="tests.unit.orchestrator.test_buffer._derive_failures_into_env_b",
            ),
        ),
    )
    buffer.update(make_rollouts(buffer, "env_a", [0], rewards=[0.0]))
    buffer.save(tmp_path / "buffer")

    new_buffer = Buffer(envs, BufferConfig())
    new_buffer.load(tmp_path / "buffer")

    assert new_buffer.env_buffers["env_b"].num_normal == 1
    samples = new_buffer.sample_examples(100)
    assert any(sample["env_name"] == "env_b" for sample in samples)


def test_buffer_preserves_evicted_derived_examples_for_source_lookup(mock_openai_client):
    empty_dataset = Dataset.from_dict({"prompt": [], "question": [], "answer": []})
    env = vf.SingleTurnEnv(client=mock_openai_client, model="test-model", dataset=empty_dataset, rubric=vf.Rubric())
    envs = make_envs({"env_b": make_env("env_b", env)})

    buffer = Buffer(
        envs,
        BufferConfig(
            max_derived_examples_per_env=1,
            example_deriver=CustomExampleDeriverConfig(
                import_path="tests.unit.orchestrator.test_buffer._assert_evicted_source_example_present",
            ),
        ),
    )
    eb = buffer.env_buffers["env_b"]
    assert eb.add_derived_example({"prompt": "first derived prompt"})
    first_sample = buffer.sample_examples(1)[0]
    first_example_id = first_sample["example_id"]
    assert eb.add_derived_example({"prompt": "second derived prompt"})
    assert first_example_id not in eb.examples
    assert first_example_id in eb.retired_derived_examples

    rollout = vf.RolloutOutput(
        example_id=first_example_id,
        task="env_b",
        prompt="first derived prompt",
        prompt_ids=[0],
        prompt_mask=[1],
        completion_ids=[1],
        completion_mask=[1],
        completion_logprobs=[0.0],
        is_truncated=False,
        reward=0.0,
        advantage=1.0,
        metrics={},
    )
    rollout["env_name"] = "env_b"
    buffer.update([rollout])
    assert first_example_id not in eb.retired_derived_examples


def test_buffer_does_not_retain_unsampled_evicted_derived_examples(mock_openai_client):
    empty_dataset = Dataset.from_dict({"prompt": [], "question": [], "answer": []})
    env = vf.SingleTurnEnv(client=mock_openai_client, model="test-model", dataset=empty_dataset, rubric=vf.Rubric())
    envs = make_envs({"env_b": make_env("env_b", env)})

    buffer = Buffer(envs, BufferConfig(max_derived_examples_per_env=1))
    eb = buffer.env_buffers["env_b"]
    assert eb.add_derived_example({"prompt": "first derived prompt"})
    first_example_id = eb.active_derived_example_ids[0]
    assert eb.add_derived_example({"prompt": "second derived prompt"})

    assert first_example_id not in eb.examples
    assert first_example_id not in eb.retired_derived_examples


def test_buffer_dedupes_derived_examples_with_example_id_hash_key(mock_openai_client):
    empty_dataset = Dataset.from_dict({"prompt": [], "question": [], "answer": []})
    env = vf.SingleTurnEnv(client=mock_openai_client, model="test-model", dataset=empty_dataset, rubric=vf.Rubric())
    envs = make_envs({"env_b": make_env("env_b", env)})

    buffer = Buffer(envs, BufferConfig(hash_keys=["env_name", "example_id"]))
    eb = buffer.env_buffers["env_b"]

    assert eb.add_derived_example({"prompt": "same derived prompt"})
    assert not eb.add_derived_example({"prompt": "same derived prompt"})
    assert eb.num_normal == 1


def test_buffer_dedupes_against_retired_derived_examples(mock_openai_client):
    empty_dataset = Dataset.from_dict({"prompt": [], "question": [], "answer": []})
    env = vf.SingleTurnEnv(client=mock_openai_client, model="test-model", dataset=empty_dataset, rubric=vf.Rubric())
    envs = make_envs({"env_b": make_env("env_b", env)})

    buffer = Buffer(envs, BufferConfig(max_derived_examples_per_env=1, hash_keys=["env_name", "example_id"]))
    eb = buffer.env_buffers["env_b"]

    assert eb.add_derived_example({"prompt": "first derived prompt"})
    first_sample = buffer.sample_examples(1)[0]
    first_example_id = first_sample["example_id"]

    assert eb.add_derived_example({"prompt": "second derived prompt"})
    assert first_example_id in eb.retired_derived_examples

    assert not eb.add_derived_example({"prompt": "first derived prompt"})


def test_buffer_reserves_derived_ids_outside_dataset_id_space(mock_openai_client):
    dataset = Dataset.from_dict({"example_id": [-1], "prompt": ["dataset prompt"], "question": ["q0"], "answer": ["a0"]})
    env = vf.SingleTurnEnv(client=mock_openai_client, model="test-model", dataset=dataset, rubric=vf.Rubric())
    envs = make_envs({"env_b": make_env("env_b", env)})

    buffer = Buffer(envs, BufferConfig())
    eb = buffer.env_buffers["env_b"]

    assert -1 in eb.examples
    assert eb.examples[-1]["prompt"] == "dataset prompt"
    assert eb.add_derived_example({"prompt": "derived prompt"})
    assert -1 in eb.examples
    assert eb.examples[-1]["prompt"] == "dataset prompt"
    assert any(example["prompt"] == "derived prompt" for example in eb.examples.values())


def test_buffer_allows_distinct_descendants_from_copied_derived_source(mock_openai_client):
    empty_dataset = Dataset.from_dict({"prompt": [], "question": [], "answer": []})
    env = vf.SingleTurnEnv(client=mock_openai_client, model="test-model", dataset=empty_dataset, rubric=vf.Rubric())
    envs = make_envs({"env_b": make_env("env_b", env)})

    buffer = Buffer(envs, BufferConfig(hash_keys=["env_name", "example_id"]))
    eb = buffer.env_buffers["env_b"]

    assert eb.add_derived_example({"prompt": "parent derived prompt"})
    parent = next(iter(eb.examples.values()))

    child_one = dict(parent)
    child_one["prompt"] = "child derived prompt one"
    child_two = dict(parent)
    child_two["prompt"] = "child derived prompt two"

    assert eb.add_derived_example(child_one)
    assert eb.add_derived_example(child_two)
    assert eb.num_normal == 3


def test_buffer_retracks_derived_examples_promoted_from_pool_on_load(mock_openai_client, tmp_path):
    empty_dataset = Dataset.from_dict({"prompt": [], "question": [], "answer": []})
    env = vf.SingleTurnEnv(client=mock_openai_client, model="test-model", dataset=empty_dataset, rubric=vf.Rubric())
    envs = make_envs({"env_b": make_env("env_b", env)})

    buffer = Buffer(envs, BufferConfig())
    assert buffer.env_buffers["env_b"].add_derived_example({"prompt": "pooled derived prompt"}, pool="easy")
    buffer.save(tmp_path / "buffer")

    resumed = Buffer(envs, BufferConfig(easy_fraction=1.0))
    resumed.load(tmp_path / "buffer")

    eb = resumed.env_buffers["env_b"]
    assert len(eb.active_derived_example_ids) == 1
    active_example_id = eb.active_derived_example_ids[0]
    assert active_example_id in eb.examples
    resumed.save(tmp_path / "resumed")

    derived_path = tmp_path / "resumed" / "derived_examples.jsonl"
    assert derived_path.exists()
    assert len(derived_path.read_text().strip().splitlines()) == 1


def _derive_failures_into_env_b(inputs: ExampleDeriverInputs) -> list[DerivedExample]:
    derived_examples = []
    for group in inputs.groups:
        if group.env_name != "env_a" or not any(rollout["reward"] == 0.0 for rollout in group.rollouts):
            continue
        assert group.source_example is not None
        derived_examples.append(
            DerivedExample(
                target_env_name="env_b",
                example={
                    "prompt": f"{group.source_example['prompt']} [self-correct]",
                    "source_example_id": group.source_example["example_id"],
                },
            )
        )
    return derived_examples


def _assert_evicted_source_example_present(inputs: ExampleDeriverInputs) -> list[DerivedExample]:
    source = inputs.groups[0].source_example
    assert source is not None
    assert source["prompt"] == "first derived prompt"
    return []
