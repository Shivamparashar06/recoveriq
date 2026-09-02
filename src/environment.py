"""
The recovery environment: the hidden ground truth the policies are trying to
learn, and the simulator that decides whether a recovery attempt succeeds.

Two ideas matter here:

1.  **Structured true probabilities.** `BASE_PROB[failure_type][action]` encodes
    the domain knowledge that different failures respond to different actions:
    a network error just needs a retry; an expired card needs the customer to
    act (nudge / human outreach); a risk block only clears with manual review.
    Context (amount, retries, segment, method) then shifts every probability up
    or down. None of this is visible to the policies — they must learn it.

2.  **Common random numbers.** We pre-draw one uniform random number per
    (event, action) cell. Whether an attempt succeeds is `U < p_true`. So if two
    different policies happen to pick the same action for the same event, they
    get the *same* outcome. This removes luck from the comparison and is what
    makes "RecoverIQ vs Random vs Fixed-Retry" a fair fight.
"""
from __future__ import annotations

import numpy as np

from . import config

# ----------------------------------------------------------------------------
# Ground-truth recovery probability at "average" context.
# Rows = config.FAILURE_TYPES order, Cols = config.ACTIONS order:
#   [no_action, retry_now, retry_smart_delay, sms_nudge, email_nudge,
#    offer_discount, human_outreach]
# ----------------------------------------------------------------------------
BASE_PROB = np.array(
    [
        # insufficient_funds  -> wait for payday (smart delay) / discount / human
        [0.06, 0.09, 0.42, 0.30, 0.22, 0.48, 0.50],
        # expired_card        -> retries useless; customer must update card
        [0.03, 0.04, 0.05, 0.34, 0.28, 0.30, 0.62],
        # do_not_honor        -> partly transient; delay/discount/human help
        [0.05, 0.16, 0.28, 0.20, 0.16, 0.34, 0.46],
        # network_error       -> transient; a plain retry is king
        [0.18, 0.78, 0.66, 0.24, 0.20, 0.30, 0.42],
        # risk_block          -> only manual review (human) clears it
        [0.02, 0.03, 0.04, 0.08, 0.07, 0.10, 0.60],
        # invalid_cvv         -> customer re-enters; nudges work, human best
        [0.05, 0.10, 0.10, 0.46, 0.36, 0.30, 0.54],
        # bank_downtime       -> issuer down; retry a bit later
        [0.10, 0.30, 0.72, 0.18, 0.15, 0.22, 0.40],
    ],
    dtype=float,
)

# Context adjustments (added in logit space, shared across actions per event).
_SEGMENT_ADJ = {"new": -0.10, "returning": 0.10, "vip": 0.35}
_METHOD_ADJ = {"card": 0.0, "upi": 0.15, "netbanking": -0.10, "wallet": 0.05}
_B_AMOUNT = -0.10   # bigger charges are a little harder to recover
_B_RETRY = -0.30    # each prior failed retry lowers the odds (fatigue)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class RecoveryEnvironment:
    """Ground-truth simulator for failed-payment recovery."""

    def __init__(self, events_df, seed: int = config.GLOBAL_SEED):
        self.df = events_df.reset_index(drop=True)
        self.n = len(self.df)
        self.amounts = self.df["amount"].to_numpy(dtype=float)
        self.costs = np.array(config.ACTION_COSTS, dtype=float)

        self._build_true_probs()

        # Common random numbers: one uniform per (event, action).
        rng = np.random.default_rng(seed + 777)
        self.U = rng.random((self.n, config.N_ACTIONS))

        # Expected net value of every action on every event: p*amount - cost.
        # Used for the (unconstrained) oracle and for computing regret.
        self.value = self.P * self.amounts[:, None] - self.costs[None, :]
        self.oracle_action = self.value.argmax(axis=1)
        self.oracle_value = self.value.max(axis=1)

    def _build_true_probs(self) -> None:
        ft_index = {name: i for i, name in enumerate(config.FAILURE_TYPES)}
        ft_idx = self.df["failure_type"].map(ft_index).to_numpy()

        amount_z = (np.log(self.amounts) - 6.3) / 0.7
        seg = self.df["customer_segment"].map(_SEGMENT_ADJ).to_numpy(dtype=float)
        method = self.df["payment_method"].map(_METHOD_ADJ).to_numpy(dtype=float)
        retry = self.df["retry_count"].to_numpy(dtype=float)

        logit_shift = _B_AMOUNT * amount_z + _B_RETRY * retry + seg + method  # (n,)

        base_logit = _logit(BASE_PROB)          # (F, A)
        event_base = base_logit[ft_idx]          # (n, A)
        self.P = _sigmoid(event_base + logit_shift[:, None])  # (n, A)

    # -- interaction API ------------------------------------------------------
    def simulate(self, event_id: int, action: int):
        """Attempt `action` on `event_id`. Returns (recovered, gross, cost, net)."""
        recovered = int(self.U[event_id, action] < self.P[event_id, action])
        gross = float(self.amounts[event_id]) if recovered else 0.0
        cost = float(self.costs[action])
        return recovered, gross, cost, gross - cost

    def true_prob(self, event_id: int, action: int) -> float:
        return float(self.P[event_id, action])

    def expected_value(self, event_id: int, action: int) -> float:
        return float(self.value[event_id, action])

    def oracle(self, event_id: int):
        """Best action (ignoring budget) and its expected net value."""
        return int(self.oracle_action[event_id]), float(self.oracle_value[event_id])
