"""
RecoverIQ's brain: contextual Thompson Sampling.

Each recovery action ("arm") gets its own online Bayesian **logistic
regression** that predicts P(recover | context). We keep a diagonal Gaussian
posterior over each arm's weights (mean `m`, precision `q`) and update it online
with a Laplace approximation — the streaming logistic-regression Thompson
Sampling of Chapelle & Li (2011), "An Empirical Evaluation of Thompson
Sampling".

Decision rule at each event:
    1. For every affordable action, SAMPLE a weight vector from its posterior.
    2. Turn that into a recovery probability p, then an expected **net value**
       = p * amount - cost.
    3. Play the action with the highest sampled net value.

Sampling (rather than using the mean) is what gives us exploration: arms we're
unsure about occasionally look great and get tried, and the posterior tightens
as evidence accrues. Because value is p*amount - cost, the bandit naturally
reserves expensive actions (human outreach, discounts) for high-value payments
where they actually pay for themselves.
"""
from __future__ import annotations

import numpy as np

from . import config


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class ThompsonSamplingBandit:
    name = "RecoverIQ"

    def __init__(
        self,
        n_actions: int = config.N_ACTIONS,
        dim: int = config.FEATURE_DIM,
        costs=None,
        prior_precision: float = 1.0,
        seed: int = config.GLOBAL_SEED,
        budget: float = config.TOTAL_BUDGET,
        horizon: int = config.N_EVENTS,
        lam_init: float = 0.0,
        dual_lr: float = 5e-3,
        lam_max: float = 40.0,
    ):
        self.n_actions = n_actions
        self.dim = dim
        self.costs = np.array(config.ACTION_COSTS if costs is None else costs, dtype=float)
        # Diagonal Gaussian posterior per arm: weights ~ N(m, diag(1/q)).
        self.m = np.zeros((n_actions, dim), dtype=float)
        self.q = np.full((n_actions, dim), prior_precision, dtype=float)
        self.rng = np.random.default_rng(seed)
        self.pulls = np.zeros(n_actions, dtype=int)

        # Budget shadow price (Lagrange multiplier). We value an action as
        #   p * amount - (1 + lam) * cost
        # and nudge `lam` up whenever we spend faster than the per-event budget
        # rate `rho`, down when slower (online dual ascent). This paces spend
        # across the whole stream instead of blowing the budget up front, and
        # reserves the expensive actions for genuinely high-value payments.
        self.rho = budget / max(horizon, 1)
        self.lam = float(lam_init)
        self.dual_lr = float(dual_lr)
        self.lam_max = float(lam_max)
        self.lam_history = []   # recorded per event for the "learns the budget price" chart

    # -- decision -------------------------------------------------------------
    def select_action(self, x: np.ndarray, amount: float, affordable_actions) -> int:
        # Sample one weight vector per arm from its posterior, all at once.
        noise = self.rng.standard_normal((self.n_actions, self.dim))
        w = self.m + noise / np.sqrt(self.q)          # (A, dim)
        z = w @ x                                     # (A,)
        p = _sigmoid(z)                               # sampled recovery prob
        value = p * amount - (1.0 + self.lam) * self.costs   # budget-priced net value

        # Restrict to actions we can still afford.
        mask = np.full(self.n_actions, -np.inf)
        aff = np.asarray(affordable_actions, dtype=int)
        mask[aff] = value[aff]
        return int(np.argmax(mask))

    # -- learning -------------------------------------------------------------
    def update(self, x: np.ndarray, action: int, reward: float) -> None:
        """Online Laplace update of arm `action` with observed reward in {0,1}."""
        m_a, q_a = self.m[action], self.q[action]
        p = _sigmoid(float(m_a @ x))
        # Precision grows by the Hessian diagonal; mean takes a scaled step.
        q_a += (x * x) * p * (1.0 - p)
        m_a += (reward - p) * x / q_a
        self.pulls[action] += 1

    def note_spend(self, cost: float) -> None:
        """Online dual ascent on the budget shadow price after each event."""
        self.lam = float(np.clip(self.lam + self.dual_lr * (cost - self.rho), 0.0, self.lam_max))
        self.lam_history.append(self.lam)

    # -- introspection (used by reporting / the future AI explainer) ----------
    def predict_prob_mean(self, x: np.ndarray) -> np.ndarray:
        """Posterior-mean recovery probability for each action given context."""
        return _sigmoid(self.m @ x)

    def expected_value_mean(self, x: np.ndarray, amount: float) -> np.ndarray:
        return self.predict_prob_mean(x) * amount - self.costs
