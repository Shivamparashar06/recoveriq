"""
Baseline policies to compare RecoverIQ against.

- RandomPolicy    : picks a uniformly random affordable action. The "no
                    intelligence, but still spends the budget" control.
- FixedRetryPolicy: always tries `retry_now` — the classic dumb dunning strategy
                    ("just retry the card"). Cheap, but blind to why the payment
                    failed, so it only ever rescues the transient failures.
- DoNothingPolicy : never acts. Defines the zero line — any recovery here is
                    purely spontaneous. Used to measure *incremental* revenue.

All policies share the bandit's interface (`select_action`, `update`) so the
evaluation loop can treat them interchangeably. For the non-learning baselines,
`update` is a no-op.
"""
from __future__ import annotations

import numpy as np

from . import config

_NO_ACTION = config.ACTION_NAMES.index("no_action")
_RETRY_NOW = config.ACTION_NAMES.index("retry_now")


class RandomPolicy:
    name = "Random"

    def __init__(self, seed: int = config.GLOBAL_SEED):
        self.rng = np.random.default_rng(seed + 101)

    def select_action(self, x, amount, affordable_actions) -> int:
        return int(self.rng.choice(np.asarray(affordable_actions, dtype=int)))

    def update(self, x, action, reward) -> None:
        pass


class FixedRetryPolicy:
    name = "Fixed Retry"

    def select_action(self, x, amount, affordable_actions) -> int:
        aff = set(int(a) for a in affordable_actions)
        return _RETRY_NOW if _RETRY_NOW in aff else _NO_ACTION

    def update(self, x, action, reward) -> None:
        pass


class DoNothingPolicy:
    name = "Do Nothing"

    def select_action(self, x, amount, affordable_actions) -> int:
        return _NO_ACTION

    def update(self, x, action, reward) -> None:
        pass
