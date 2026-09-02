"""
Stage 2 — Evaluation Engine (core).

`run_policy` streams a single policy through the failed-payment events under a
hard budget and records a complete, auditable decision log: what it saw, what it
chose, what it cost, and whether the money came back. `compute_metrics` turns a
decision log into the headline numbers.

Budgeting is deliberately simple and identical for every policy: an action is
"affordable" only if its cost fits in the remaining budget, and every policy
gets the same total budget. `no_action` costs 0, so there is always at least one
legal choice. This keeps the comparison about *decision quality*, not about who
got a cleverer budget scheduler.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

_COSTS = np.array(config.ACTION_COSTS, dtype=float)
_NO_ACTION = config.ACTION_NAMES.index("no_action")


def run_policy(policy, events_df, X, env, budget: float = config.TOTAL_BUDGET) -> pd.DataFrame:
    """Stream `policy` through every event under `budget`; return a decision log."""
    n = len(events_df)
    amounts = env.amounts
    ft = events_df["failure_type"].to_numpy()
    seg = events_df["customer_segment"].to_numpy()
    method = events_df["payment_method"].to_numpy()
    retry = events_df["retry_count"].to_numpy()

    spent = 0.0
    rows = []
    for i in range(n):
        remaining = budget - spent
        affordable = np.nonzero(_COSTS <= remaining + 1e-9)[0]  # always includes no_action

        x = X[i]
        amount = float(amounts[i])
        a = policy.select_action(x, amount, affordable)

        recovered, gross, cost, net = env.simulate(i, a)
        spent += cost
        policy.update(x, a, recovered)
        if hasattr(policy, "note_spend") and len(affordable) > 1:
            policy.note_spend(cost)   # pace spend, but freeze the price once budget is exhausted

        rows.append(
            (
                i, ft[i], seg[i], method[i], amount, int(retry[i]),
                int(a), config.ACTION_NAMES[a], cost, recovered, gross, net,
                env.expected_value(i, a),          # expected net of the chosen action
                budget - spent,                    # remaining budget after acting
            )
        )

    log = pd.DataFrame(
        rows,
        columns=[
            "event_id", "failure_type", "customer_segment", "payment_method",
            "amount", "retry_count", "action_id", "action", "cost", "recovered",
            "gross_recovered", "net", "exp_net", "remaining_budget",
        ],
    )
    log["cum_net"] = log["net"].cumsum()
    log["cum_spend"] = log["cost"].cumsum()
    log["cum_recovered"] = log["recovered"].cumsum()
    log["cum_exp_net"] = log["exp_net"].cumsum()
    return log


def compute_metrics(log: pd.DataFrame, budget: float, donothing_net: float | None = None) -> dict:
    """Reduce a decision log to headline metrics."""
    n = len(log)
    spend = float(log["cost"].sum())
    net = float(log["net"].sum())
    gross = float(log["gross_recovered"].sum())
    n_recovered = int(log["recovered"].sum())
    n_attempts = int((log["action_id"] != _NO_ACTION).sum())

    metrics = {
        "net_revenue": net,
        "gross_recovered": gross,
        "spend": spend,
        "budget_used_pct": 100.0 * spend / budget if budget else 0.0,
        "recovery_rate_pct": 100.0 * n_recovered / n,
        "n_recovered": n_recovered,
        "n_attempts": n_attempts,
        # Budget efficiency: net revenue produced per rupee actually spent.
        "net_per_rupee_spent": (net / spend) if spend > 0 else float("nan"),
        "recovered_per_rupee_spent": (gross / spend) if spend > 0 else float("nan"),
    }
    if donothing_net is not None:
        metrics["incremental_net_revenue"] = net - donothing_net
    return metrics


def calibrate_oracle_lambda(env, budget: float = config.TOTAL_BUDGET,
                            hi: float = 40.0, iters: int = 40) -> float:
    """
    Find the shadow price `lam` at which the (perfect-knowledge) oracle's total
    spend equals the budget. Spend decreases monotonically in `lam`, so we
    bisect. If the unconstrained net-optimal choice already fits the budget,
    lam = 0. Vectorized, so this is cheap.
    """
    costs = _COSTS

    def spend_at(lam: float) -> float:
        a = (env.value - lam * costs).argmax(axis=1)   # (n,)
        return float(costs[a].sum())

    if spend_at(0.0) <= budget:
        return 0.0
    lo, hi = 0.0, hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if spend_at(mid) > budget:
            lo = mid          # still overspending -> raise the price
        else:
            hi = mid
    return 0.5 * (lo + hi)


def run_oracle(env, events_df, X=None, budget: float = config.TOTAL_BUDGET,
               lam: float = 0.0) -> pd.DataFrame:
    """
    Best achievable decision log *under the same budget rule*, if we already knew
    the true recovery probabilities. It plays argmax of the budget-priced value
    `p*amount - (1+lam)*cost` among affordable actions at every event. With `lam`
    calibrated so total spend hits the budget (see `calibrate_oracle_lambda`),
    this is the strong feasible benchmark for regret: RecoverIQ should converge
    toward it as it learns, while Random/Fixed-Retry never do.
    """
    n = len(events_df)
    spent = 0.0
    rows = []
    for i in range(n):
        remaining = budget - spent
        affordable = np.nonzero(_COSTS <= remaining + 1e-9)[0]
        values = env.value[i] - lam * _COSTS       # budget-priced net value
        mask = np.full(config.N_ACTIONS, -np.inf)
        mask[affordable] = values[affordable]
        a = int(np.argmax(mask))

        recovered, gross, cost, net = env.simulate(i, a)
        spent += cost
        rows.append(
            (
                i, events_df["failure_type"].iat[i], float(env.amounts[i]),
                int(a), config.ACTION_NAMES[a], cost, recovered, gross, net,
                env.expected_value(i, a), budget - spent,
            )
        )

    log = pd.DataFrame(
        rows,
        columns=[
            "event_id", "failure_type", "amount", "action_id", "action", "cost",
            "recovered", "gross_recovered", "net", "exp_net", "remaining_budget",
        ],
    )
    log["cum_net"] = log["net"].cumsum()
    log["cum_spend"] = log["cost"].cumsum()
    log["cum_recovered"] = log["recovered"].cumsum()
    log["cum_exp_net"] = log["exp_net"].cumsum()
    return log
