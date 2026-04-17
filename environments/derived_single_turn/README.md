# derived-single-turn

Reusable helpers for verifiers environments whose examples are derived from prior
rollouts.

The shared helper provides:

- empty bootstrap dataset support
- a standard `generation_mode` field on examples
- `continue_last_assistant` request shaping for unfinished assistant messages
- JSON / JSONL loading for offline bootstrap or eval examples
