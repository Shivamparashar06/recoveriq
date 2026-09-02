"""
Synthetic failed-payment generator.

We don't have a real ledger of failed payments, so we fabricate a realistic one.
Each row is a single failed payment attempt with the context we'd actually have
at decision time: why it failed, how much money is at stake, who the customer
is, how they were paying, how many times we've already retried, and when it
happened.

The generator is deterministic given a seed so every run of the evaluation is
reproducible.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


# Relative frequency of each failure reason in the stream.
_FAILURE_PROBS = {
    "insufficient_funds": 0.26,
    "expired_card": 0.12,
    "do_not_honor": 0.16,
    "network_error": 0.16,
    "risk_block": 0.08,
    "invalid_cvv": 0.10,
    "bank_downtime": 0.12,
}

_SEGMENT_PROBS = {"new": 0.45, "returning": 0.40, "vip": 0.15}
_METHOD_PROBS = {"card": 0.50, "upi": 0.30, "netbanking": 0.12, "wallet": 0.08}

# Payments cluster around business hours / evening; almost nothing at 4am.
_HOUR_WEIGHTS = np.array(
    [2, 1, 1, 1, 1, 2, 3, 5, 7, 9, 11, 12, 12, 11, 10, 10, 11, 12, 13, 12, 9, 7, 5, 3],
    dtype=float,
)


def generate_events(n: int = config.N_EVENTS, seed: int = config.GLOBAL_SEED) -> pd.DataFrame:
    """Generate `n` synthetic failed-payment events as a DataFrame."""
    rng = np.random.default_rng(seed)

    failure_type = rng.choice(
        list(_FAILURE_PROBS.keys()), size=n, p=list(_FAILURE_PROBS.values())
    )
    segment = rng.choice(
        list(_SEGMENT_PROBS.keys()), size=n, p=list(_SEGMENT_PROBS.values())
    )
    method = rng.choice(
        list(_METHOD_PROBS.keys()), size=n, p=list(_METHOD_PROBS.values())
    )

    # Amount: lognormal, then scaled by who the customer is. VIPs pay more,
    # new customers less. This makes "amount at stake" correlate with segment,
    # exactly the kind of interaction a contextual policy can exploit.
    base_amount = rng.lognormal(mean=6.3, sigma=0.7, size=n)
    seg_mult = np.where(segment == "vip", 2.4, np.where(segment == "new", 0.8, 1.0))
    amount = np.clip(np.round(base_amount * seg_mult, 2), 49.0, 25_000.0)

    # How many times this payment has already been retried before now.
    retry_count = np.clip(rng.poisson(lam=0.7, size=n), 0, 5)

    hour = rng.choice(np.arange(24), size=n, p=_HOUR_WEIGHTS / _HOUR_WEIGHTS.sum())

    df = pd.DataFrame(
        {
            "event_id": np.arange(n),
            "failure_type": failure_type,
            "amount": amount,
            "customer_segment": segment,
            "payment_method": method,
            "retry_count": retry_count,
            "hour_of_day": hour,
        }
    )

    # Customer identity. Drawn from a *separate* RNG and appended last, so the
    # rest of the stream (amounts, failure types, ...) is byte-for-byte unchanged
    # whether or not this column exists — the canonical Stage 2 numbers are
    # unaffected. A customer pool smaller than n means customers recur (~3 failed
    # payments each on average), which is what makes the Stage 5 safety features
    # meaningful: per-customer contact-frequency caps and a do-not-contact list.
    cust_rng = np.random.default_rng(seed + 202)
    n_customers = max(1, n // 3)
    df["customer_id"] = [f"C{c:06d}" for c in cust_rng.integers(0, n_customers, size=n)]
    return df


if __name__ == "__main__":
    import os

    df = generate_events()
    out = os.path.join(os.path.dirname(__file__), "..", "data", "events.csv")
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} events -> {os.path.abspath(out)}")
    print(df["failure_type"].value_counts())
    print(df["amount"].describe())
