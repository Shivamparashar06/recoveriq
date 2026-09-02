"""
Stage 5 — Safety guardrails + a tamper-evident audit trail.

A recovery engine that decides to spend real money and contact real customers
can't just be "whatever the model sampled". Two things make it deployable:

  1. **Guardrails (`SafetyGuard`).** Hard operational rules applied on top of any
     policy's chosen action:
       - cost/benefit floor    : never spend more than a fraction of the payment
                                 amount on one attempt (no ₹90 human call on a
                                 ₹150 charge);
       - minimum-amount gates  : expensive actions (discount, human outreach)
                                 only for payments above a threshold;
       - contact frequency cap : at most N outbound contacts (SMS/email/human)
                                 per customer, so we don't fatigue people;
       - do-not-contact list   : a suppression set that is never contacted;
       - global volume caps    : hard ceilings on total human-outreach / discount
                                 actions across the run (ops capacity / margin).
     When the policy's preferred action is vetoed, the guard forbids it and the
     policy re-picks among the *allowed* actions — so we keep decision quality
     while staying inside the rules. Every override is logged with its reason.

  2. **Audit trail (`AuditTrail`).** Every decision is appended to a hash chain
     (`row_hash = sha256(prev_hash + canonical(row))`). Changing, inserting, or
     deleting any past record breaks the chain, so the log is tamper-evident —
     exactly what a payments/compliance review wants.

`run_with_safety` mirrors `evaluation.run_policy` but threads the guard and the
audit trail through the loop.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from . import config

_NAME = {n: i for i, n in enumerate(config.ACTION_NAMES)}
_NO_ACTION = _NAME["no_action"]
_COSTS = np.array(config.ACTION_COSTS, dtype=float)

CONTACT_ACTIONS = {_NAME["sms_nudge"], _NAME["email_nudge"], _NAME["human_outreach"]}
# Safe, cheap fallbacks tried in order when the preferred action is vetoed.
_FALLBACK_ORDER = [_NAME["retry_smart_delay"], _NAME["retry_now"],
                   _NAME["email_nudge"], _NO_ACTION]


@dataclass
class SafetyConfig:
    max_cost_fraction: float = 0.5      # spend <= 50% of the payment on one attempt
    human_min_amount: float = 1500.0    # only escalate to a human above this value
    discount_min_amount: float = 500.0  # only discount above this value
    max_contacts_per_customer: int = 3  # SMS/email/human combined, per customer
    max_human_outreach: int = 150       # hard ceiling on human actions (ops capacity)
    max_discount: int = 300             # hard ceiling on discounts (margin control)
    suppression_list: set = field(default_factory=set)  # do-not-contact customer_ids


class SafetyGuard:
    """Stateful rule engine. `disallowed`/`reasons_for` read state; `commit` writes it."""

    def __init__(self, cfg: Optional[SafetyConfig] = None):
        self.cfg = cfg or SafetyConfig()
        self.contact_count: dict[str, int] = {}
        self.human_used = 0
        self.discount_used = 0

    def reasons_for(self, action: int, amount: float, customer_id: str) -> list[str]:
        """Why (if at all) `action` is not permitted for this event, given state."""
        if action == _NO_ACTION:
            return []
        cfg = self.cfg
        name = config.ACTION_NAMES[action]
        cost = _COSTS[action]
        reasons = []
        if cost > cfg.max_cost_fraction * amount:
            reasons.append("cost_exceeds_amount_fraction")
        if name == "human_outreach" and amount < cfg.human_min_amount:
            reasons.append("below_min_amount_for_human")
        if name == "offer_discount" and amount < cfg.discount_min_amount:
            reasons.append("below_min_amount_for_discount")
        if name == "human_outreach" and self.human_used >= cfg.max_human_outreach:
            reasons.append("human_outreach_cap_reached")
        if name == "offer_discount" and self.discount_used >= cfg.max_discount:
            reasons.append("discount_cap_reached")
        if action in CONTACT_ACTIONS:
            if customer_id in cfg.suppression_list:
                reasons.append("customer_on_do_not_contact_list")
            if self.contact_count.get(customer_id, 0) >= cfg.max_contacts_per_customer:
                reasons.append("contact_frequency_cap_reached")
        return reasons

    def disallowed(self, amount: float, customer_id: str) -> set[int]:
        """Set of action ids not permitted for this event (never includes no_action)."""
        return {a for a in range(config.N_ACTIONS)
                if a != _NO_ACTION and self.reasons_for(a, amount, customer_id)}

    def commit(self, action: int, customer_id: str) -> None:
        """Record that `action` was actually taken (updates frequency/volume state)."""
        if action in CONTACT_ACTIONS:
            self.contact_count[customer_id] = self.contact_count.get(customer_id, 0) + 1
        if action == _NAME["human_outreach"]:
            self.human_used += 1
        if action == _NAME["offer_discount"]:
            self.discount_used += 1


class AuditTrail:
    """
    Append-only, hash-chained record of decisions. Tamper-evident: any change to a
    past row (or a reordering/deletion) breaks every subsequent `row_hash`.
    """

    FIELDS = ["event_id", "customer_id", "failure_type", "amount", "action",
              "cost", "recovered", "net", "overridden", "rules"]
    GENESIS = "GENESIS"

    def __init__(self):
        self.rows: list[dict] = []
        self._prev = self.GENESIS

    @staticmethod
    def _canonical(rec: dict) -> str:
        return "|".join(str(rec[k]) for k in AuditTrail.FIELDS)

    def record(self, *, event_id, customer_id, failure_type, amount, action,
               cost, recovered, net, overridden, rules) -> str:
        # All values stored as strings so the chain verifies byte-for-byte after a
        # CSV round-trip (read back with dtype=str).
        rec = {
            "event_id": str(int(event_id)),
            "customer_id": str(customer_id),
            "failure_type": str(failure_type),
            "amount": f"{float(amount):.2f}",
            "action": str(action),
            "cost": f"{float(cost):.2f}",
            "recovered": str(int(recovered)),
            "net": f"{float(net):.2f}",
            "overridden": str(int(bool(overridden))),
            "rules": (";".join(rules) if isinstance(rules, (list, tuple)) else str(rules)) or "-",
        }
        digest = hashlib.sha256((self._prev + self._canonical(rec)).encode()).hexdigest()
        rec["prev_hash"] = self._prev
        rec["row_hash"] = digest
        self.rows.append(rec)
        self._prev = digest
        return digest

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=self.FIELDS + ["prev_hash", "row_hash"])

    def verify(self) -> bool:
        return self._verify_iter(self.rows)

    @classmethod
    def verify_csv(cls, path: str) -> bool:
        df = pd.read_csv(path, dtype=str).fillna("")
        return cls._verify_iter(df.to_dict("records"))

    @classmethod
    def _verify_iter(cls, rows) -> bool:
        prev = cls.GENESIS
        for row in rows:
            digest = hashlib.sha256((prev + cls._canonical(row)).encode()).hexdigest()
            if str(row.get("prev_hash")) != prev or str(row.get("row_hash")) != digest:
                return False
            prev = digest
        return True


def run_with_safety(policy, guard: SafetyGuard, events_df, X, env,
                    budget: float = config.TOTAL_BUDGET, audit: Optional[AuditTrail] = None):
    """
    Stream `policy` through the events under `budget` with `guard` enforced.

    Returns (log, overrides, audit): `log` mirrors evaluation.run_policy plus
    `customer_id`/`overridden`/`safety_rules`; `overrides` is the subset that was
    vetoed; `audit` is the hash-chained AuditTrail (created if not supplied).
    """
    audit = audit or AuditTrail()
    n = len(events_df)
    amounts = env.amounts
    ft = events_df["failure_type"].to_numpy()
    seg = events_df["customer_segment"].to_numpy()
    method = events_df["payment_method"].to_numpy()
    retry = events_df["retry_count"].to_numpy()
    cust = events_df["customer_id"].to_numpy()

    spent = 0.0
    rows, overrides = [], []
    for i in range(n):
        remaining = budget - spent
        affordable = np.nonzero(_COSTS <= remaining + 1e-9)[0]
        x = X[i]
        amount = float(amounts[i])
        cid = str(cust[i])

        # What the policy would do unrestricted, then what the guard permits.
        proposed = policy.select_action(x, amount, affordable)
        dis = guard.disallowed(amount, cid) & set(int(a) for a in affordable)

        if proposed in dis:
            allowed = [int(a) for a in affordable if a not in dis]
            final = next((a for a in _FALLBACK_ORDER if a in allowed), _NO_ACTION)
            triggered = guard.reasons_for(proposed, amount, cid)
            overridden = True
        else:
            final = int(proposed)
            triggered = []
            overridden = False

        recovered, gross, cost, net = env.simulate(i, final)
        spent += cost
        policy.update(x, final, recovered)          # learn from what was actually done
        if hasattr(policy, "note_spend") and len(affordable) > 1:
            policy.note_spend(cost)
        guard.commit(final, cid)

        audit.record(event_id=i, customer_id=cid, failure_type=ft[i], amount=amount,
                     action=config.ACTION_NAMES[final], cost=cost, recovered=recovered,
                     net=net, overridden=overridden, rules=triggered)

        rows.append((i, cid, ft[i], seg[i], method[i], amount, int(retry[i]),
                     int(final), config.ACTION_NAMES[final], cost, recovered, gross, net,
                     env.expected_value(i, final), budget - spent,
                     overridden, config.ACTION_NAMES[proposed] if overridden else "",
                     ";".join(triggered)))

    cols = ["event_id", "customer_id", "failure_type", "customer_segment",
            "payment_method", "amount", "retry_count", "action_id", "action", "cost",
            "recovered", "gross_recovered", "net", "exp_net", "remaining_budget",
            "overridden", "proposed_action", "safety_rules"]
    log = pd.DataFrame(rows, columns=cols)
    log["cum_net"] = log["net"].cumsum()
    log["cum_spend"] = log["cost"].cumsum()
    log["cum_recovered"] = log["recovered"].cumsum()
    log["cum_exp_net"] = log["exp_net"].cumsum()
    overrides = log[log["overridden"]].copy()
    return log, overrides, audit
