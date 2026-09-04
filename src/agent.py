"""
Agent layer — the executor.

The Stage 1-7 system *decides*. It never *acts*: ``evaluate.py`` picks an action
id and immediately asks the environment what would have happened. Nothing
composes a message, nothing creates a payment link, nothing schedules anything,
and nothing records what was actually sent to whom.

This module closes that gap. It is a small tool-calling agent that takes a
bandit decision and carries it out end to end:

    OBSERVE   -> read the failed payment
    DECIDE    -> ask the trained bandit for an action (budget-priced)
    GUARDRAIL -> ask the existing SafetyGuard whether that action is permitted;
                 if not, fall back to a permitted one and record the rule
    SCHEDULE  -> decide *when* (payday-aware / quiet hours / downtime backoff)
    COMPOSE   -> render the outbound text from a registered template
    EXECUTE   -> call the tools, in order, and capture every result
    OUTCOME   -> simulate what the customer did, and record it in the audit chain

Every step is appended to a human-readable trace, because the point of an agent
is not that it acts — it is that you can see *why* it acted, and prove what it
did afterwards.

Two things this deliberately is **not**
---------------------------------------
* **Not a live integration.** Every adapter is simulated and says so in its
  return value (``"simulated": True``). No network call is made, no credential
  is read, nothing is sent to anybody. The tool boundary is real; the far side
  of it is a stub.
* **Not dependent on an LLM.** Message text comes from the registered template
  registry in ``agent_messaging.py``, so the whole path is deterministic and
  runs offline. ``TOOL_SPECS`` is published in function-calling shape so an LLM
  *could* drive this loop, but nothing here requires one.

Nothing in ``src/`` outside this file, ``agent_messaging.py`` and
``agent_timing.py`` is modified. The bandit, environment, evaluation and safety
modules are imported and used exactly as they already exist — which is why the
canonical seed-42 numbers and the 44-test suite are unaffected.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

import numpy as np

from . import config
from . import agent_messaging as msg
from . import agent_timing as timing
from .safety import SafetyGuard, AuditTrail, _FALLBACK_ORDER, _NO_ACTION

_COSTS = np.array(config.ACTION_COSTS, dtype=float)
_NAME_OF = list(config.ACTION_NAMES)
_ID_OF = {n: i for i, n in enumerate(_NAME_OF)}

# Which channel each action speaks on (None = no outbound message).
CHANNEL_OF_ACTION = {
    "sms_nudge": "sms",
    "email_nudge": "email",
    "offer_discount": "whatsapp",
    "human_outreach": "voice_script",
}

# Face value of the offer made by ``offer_discount``.
#
# Deliberately pinned to the action's own cost in ``config``, not picked freely.
# The bandit priced ``offer_discount`` at that cost and the evaluation harness
# accounted for exactly that much spend. If the agent told the customer "Rs 100
# off" while the books recorded a Rs 40 action, the trace would be implying a
# spend the evaluation never counted. Keeping them equal means the message and
# the ledger agree.
DISCOUNT_RUPEES = float(config.ACTION_COSTS[_ID_OF["offer_discount"]])


# ==========================================================================
# Simulated tool adapters
# ==========================================================================
# Each tool is a pure function of its arguments, returns a dict, and marks
# itself simulated. Deterministic ids come from hashing, not from a clock or an
# RNG, so a re-run produces a byte-identical trace.

def _short_hash(*parts: Any, n: int = 10) -> str:
    raw = "|".join(str(p) for p in parts)
    return hashlib.sha256(raw.encode()).hexdigest()[:n]


def _masked_phone(customer_id: str) -> str:
    """A stable, obviously-fake masked number. Never a real contact detail."""
    tail = _short_hash("phone", customer_id, n=4)
    return f"+91-9XXXXX{int(tail, 16) % 100:02d}"


def _masked_email(customer_id: str) -> str:
    return f"{str(customer_id).lower().replace('_', '.')}@example.invalid"


def _card_last4(customer_id: str) -> str:
    return f"{int(_short_hash('card', customer_id, n=6), 16) % 10000:04d}"


def create_payment_link(*, event_id, customer_id, amount, expires_hours: int = 72) -> dict:
    """Create a hosted link the customer can pay on. SIMULATED."""
    link_id = _short_hash("link", event_id, customer_id)
    return {
        "simulated": True,
        "ok": True,
        "link_id": link_id,
        "url": f"https://rzp.io/i/{link_id}",
        "amount": round(float(amount), 2),
        "expires_hours": expires_hours,
    }


def send_sms(*, customer_id, template_id, body) -> dict:
    """Send a DLT-registered transactional SMS. SIMULATED."""
    return {
        "simulated": True, "ok": True, "channel": "sms",
        "to": _masked_phone(customer_id), "template_id": template_id,
        "message_id": _short_hash("sms", customer_id, template_id, body),
        "segments": max(1, (len(body) + 159) // 160),
    }


def send_whatsapp(*, customer_id, template_id, body) -> dict:
    """Send an approved WhatsApp template message. SIMULATED."""
    return {
        "simulated": True, "ok": True, "channel": "whatsapp",
        "to": _masked_phone(customer_id), "template_id": template_id,
        "message_id": _short_hash("wa", customer_id, template_id, body),
    }


def send_email(*, customer_id, template_id, body) -> dict:
    """Send a transactional email. SIMULATED."""
    return {
        "simulated": True, "ok": True, "channel": "email",
        "to": _masked_email(customer_id), "template_id": template_id,
        "message_id": _short_hash("email", customer_id, template_id, body),
    }


def schedule_retry(*, event_id, delay_hours, at_hour, strategy, reason) -> dict:
    """Queue a retry of the original charge at a future time. SIMULATED."""
    return {
        "simulated": True, "ok": True,
        "retry_id": _short_hash("retry", event_id, delay_hours),
        "delay_hours": int(delay_hours),
        "fires_at_hour": int(at_hour),
        "strategy": strategy,
        "reason": reason,
    }


def apply_discount(*, event_id, amount, discount) -> dict:
    """Attach a one-time discount to the retry/link. SIMULATED."""
    return {
        "simulated": True, "ok": True,
        "coupon_id": _short_hash("coupon", event_id).upper(),
        "discount": round(float(discount), 2),
        "payable": round(float(amount) - float(discount), 2),
    }


def escalate_to_human(*, event_id, customer_id, script_template_id, script, priority="normal") -> dict:
    """Create a queue item for a human agent, with an approved script. SIMULATED."""
    return {
        "simulated": True, "ok": True,
        "ticket_id": "REC-" + _short_hash("ticket", event_id, n=6).upper(),
        "assigned_queue": "recovery_voice",
        "priority": priority,
        "script_template_id": script_template_id,
        "script": script,
        "customer": _masked_phone(customer_id),
    }


def no_op(*, event_id, reason) -> dict:
    """Deliberately do nothing, and say why. Not a failure — a decision."""
    return {"simulated": True, "ok": True, "action": "none", "reason": reason}


TOOLS = {
    "create_payment_link": create_payment_link,
    "send_sms": send_sms,
    "send_whatsapp": send_whatsapp,
    "send_email": send_email,
    "schedule_retry": schedule_retry,
    "apply_discount": apply_discount,
    "escalate_to_human": escalate_to_human,
    "no_op": no_op,
}

# Published in function-calling shape. An LLM planner could be dropped in to
# choose these instead of the fixed plans below; the guardrail and audit layers
# would still sit underneath it unchanged. Nothing here calls an LLM.
TOOL_SPECS = [
    {"name": name, "description": (fn.__doc__ or "").strip().splitlines()[0],
     "parameters": sorted(fn.__kwdefaults__.keys() if fn.__kwdefaults__ else [])}
    for name, fn in TOOLS.items()
]


# ==========================================================================
# Trace records
# ==========================================================================
@dataclass
class ToolCall:
    tool: str
    args: dict
    result: dict

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TraceStep:
    step: str          # OBSERVE | DECIDE | GUARDRAIL | SCHEDULE | COMPOSE | EXECUTE | OUTCOME
    summary: str
    detail: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AgentDecision:
    event_id: int
    customer_id: str
    failure_type: str
    amount: float
    payment_method: str
    day_of_month: int
    hour_of_day: int
    proposed_action: str
    final_action: str
    overridden: bool
    safety_rules: list
    schedule: dict
    message: Optional[dict]
    tool_calls: list
    steps: list
    outcome: dict
    est_recovery_prob: float
    est_net_value: float

    def to_dict(self) -> dict:
        d = asdict(self)
        d["tool_calls"] = [tc.to_dict() if isinstance(tc, ToolCall) else tc
                           for tc in self.tool_calls]
        d["steps"] = [s.to_dict() if isinstance(s, TraceStep) else s
                      for s in self.steps]
        return d


# ==========================================================================
# The agent
# ==========================================================================
class RecoveryAgent:
    """
    Executes recovery decisions for a trained policy.

    Parameters
    ----------
    policy   : anything with ``select_action(x, amount, affordable)`` — normally a
               ``ThompsonSamplingBandit`` already trained by ``run_policy``.
    guard    : an existing ``SafetyGuard``; its rules and its state are reused, so
               frequency caps and volume ceilings carry over rather than resetting.
    env      : ``RecoveryEnvironment`` — used only to simulate the outcome so the
               trace can show whether the attempt worked.
    X        : the feature matrix for ``events_df``.
    budget   : the agent's own execution budget for this shift.

    Note on λ: the bandit's shadow price was learned during the training pass and
    is intentionally **left fixed** here. The agent shift is short, so continuing
    dual ascent on it would move the budget price for reasons that have nothing to
    do with the shift — decisions stay stable and inspectable this way.
    """

    def __init__(self, *, policy, guard: SafetyGuard, env, X, events_df,
                 budget: float, audit: Optional[AuditTrail] = None,
                 merchant: str = "Acme Store", seed: int = config.GLOBAL_SEED,
                 learn: bool = True):
        self.policy = policy
        self.guard = guard
        self.env = env
        self.X = X
        self.events = events_df
        self.budget = float(budget)
        self.spent = 0.0
        self.audit = audit if audit is not None else AuditTrail()
        self.merchant = merchant
        self.seed = seed
        self.learn = learn
        self.decisions: list[AgentDecision] = []

    # ---------------------------------------------------------------- helpers
    def _affordable(self) -> np.ndarray:
        remaining = self.budget - self.spent
        return np.nonzero(_COSTS <= remaining + 1e-9)[0]

    def _plan(self, action: str, *, event_id, customer_id, amount, payable,
              hour, sched, message) -> list[tuple[str, dict]]:
        """
        The ordered tool calls that carry out ``action``.

        The payment link is created *inside* the plan (so it appears in the
        trace as a real step) but its id depends only on the event and customer,
        so it is the same link the message was composed against.
        """
        body = message["body"] if message else ""
        tid = message["template_id"] if message else ""
        link_args = {"event_id": event_id, "customer_id": customer_id,
                     "amount": payable}

        if action == "no_action":
            return [("no_op", {"event_id": event_id,
                               "reason": "expected net value below every "
                                         "alternative once budget price is applied"})]
        if action in ("retry_now", "retry_smart_delay"):
            return [("schedule_retry", {
                "event_id": event_id, "delay_hours": sched.delay_hours,
                "at_hour": timing.at_hour(hour, sched.delay_hours),
                "strategy": sched.strategy, "reason": sched.rationale})]
        if action == "sms_nudge":
            return [("create_payment_link", link_args),
                    ("send_sms", {"customer_id": customer_id,
                                  "template_id": tid, "body": body})]
        if action == "email_nudge":
            return [("create_payment_link", link_args),
                    ("send_email", {"customer_id": customer_id,
                                    "template_id": tid, "body": body})]
        if action == "offer_discount":
            return [("apply_discount", {"event_id": event_id, "amount": amount,
                                        "discount": DISCOUNT_RUPEES}),
                    ("create_payment_link", link_args),
                    ("send_whatsapp", {"customer_id": customer_id,
                                       "template_id": tid, "body": body})]
        if action == "human_outreach":
            return [("escalate_to_human", {
                "event_id": event_id, "customer_id": customer_id,
                "script_template_id": tid, "script": body,
                "priority": "high" if amount >= 5000 else "normal"})]
        raise ValueError(f"no tool plan for action {action!r}")

    # ------------------------------------------------------------------ main
    def handle(self, i: int) -> AgentDecision:
        """Run the full observe -> decide -> guard -> schedule -> act loop for row ``i``."""
        row = self.events.loc[i]
        cid = str(row["customer_id"])
        failure = str(row["failure_type"])
        amount = float(self.env.amounts[i])
        hour = int(row["hour_of_day"])
        day = timing.assign_day_of_month(i, self.seed)
        x = self.X[i]
        steps: list[TraceStep] = []

        # --- OBSERVE --------------------------------------------------------
        steps.append(TraceStep(
            "OBSERVE",
            f"Rs {amount:,.0f} failed on '{failure}' "
            f"({row['customer_segment']}, {row['payment_method']}, "
            f"attempt #{int(row['retry_count'])}) at {hour:02d}:00 on day {day}",
            {"event_id": int(i), "customer_id": cid, "failure_type": failure,
             "amount": amount, "hour_of_day": hour, "day_of_month": day,
             "segment": str(row["customer_segment"]),
             "payment_method": str(row["payment_method"]),
             "retry_count": int(row["retry_count"])}))

        # --- DECIDE ---------------------------------------------------------
        affordable = self._affordable()
        proposed = int(self.policy.select_action(x, amount, affordable))
        p_hat = float(self.policy.predict_prob_mean(x)[proposed]) \
            if hasattr(self.policy, "predict_prob_mean") else float("nan")
        v_hat = float(self.policy.expected_value_mean(x, amount)[proposed]) \
            if hasattr(self.policy, "expected_value_mean") else float("nan")
        steps.append(TraceStep(
            "DECIDE",
            f"bandit proposes '{_NAME_OF[proposed]}' "
            f"(p(recover)={p_hat:.0%}, cost=Rs {_COSTS[proposed]:.2f}, "
            f"budget-priced net=Rs {v_hat:,.0f})",
            {"proposed": _NAME_OF[proposed], "p_recover": p_hat,
             "cost": float(_COSTS[proposed]), "net_value": v_hat,
             "lambda": float(getattr(self.policy, "lam", float("nan")))}))

        # --- GUARDRAIL ------------------------------------------------------
        dis = self.guard.disallowed(amount, cid) & {int(a) for a in affordable}
        if proposed in dis:
            allowed = [int(a) for a in affordable if a not in dis]
            final = next((a for a in _FALLBACK_ORDER if a in allowed), _NO_ACTION)
            rules = self.guard.reasons_for(proposed, amount, cid)
            overridden = True
            steps.append(TraceStep(
                "GUARDRAIL",
                f"BLOCKED '{_NAME_OF[proposed]}' -> {', '.join(rules)}; "
                f"falling back to '{_NAME_OF[final]}'",
                {"blocked": _NAME_OF[proposed], "rules": rules,
                 "fallback": _NAME_OF[final]}))
        else:
            final = proposed
            rules = []
            overridden = False
            steps.append(TraceStep(
                "GUARDRAIL",
                f"'{_NAME_OF[final]}' permitted (no rule fired)",
                {"rules": []}))

        action = _NAME_OF[final]

        # --- SCHEDULE -------------------------------------------------------
        sched = timing.schedule(action=action, failure_type=failure,
                                hour_of_day=hour, day_of_month=day)
        fires_at = timing.at_hour(hour, sched.delay_hours)
        steps.append(TraceStep(
            "SCHEDULE",
            (f"wait {sched.delay_hours}h -> fires {fires_at:02d}:00 "
             f"[{sched.strategy}]: {sched.rationale}") if sched.delay_hours
            else f"fire now [{sched.strategy}]: {sched.rationale}",
            {**sched.to_dict(), "fires_at_hour": fires_at}))

        # --- COMPOSE --------------------------------------------------------
        # What the customer is actually asked to pay. Only a discount changes it.
        payable = amount - DISCOUNT_RUPEES if action == "offer_discount" else amount
        channel = CHANNEL_OF_ACTION.get(action)
        message = None
        if channel:
            link_url = create_payment_link(event_id=i, customer_id=cid,
                                           amount=payable)["url"]
            message = msg.compose(failure_type=failure, channel=channel,
                                  customer_id=cid, amount=payable,
                                  payment_method=str(row["payment_method"]),
                                  merchant=self.merchant, link=link_url,
                                  last4=_card_last4(cid))
            steps.append(TraceStep(
                "COMPOSE",
                f"template {message['template_id']} "
                f"(lang={message['language']}, {channel}, {message['chars']} chars)",
                message))
        else:
            steps.append(TraceStep("COMPOSE", "no outbound message for this action", {}))

        # --- EXECUTE --------------------------------------------------------
        calls: list[ToolCall] = []
        for tool_name, args in self._plan(action, event_id=i, customer_id=cid,
                                          amount=amount, payable=payable,
                                          hour=hour, sched=sched, message=message):
            result = TOOLS[tool_name](**args)
            calls.append(ToolCall(tool_name, args, result))
        steps.append(TraceStep(
            "EXECUTE",
            " -> ".join(c.tool for c in calls) + "  (all adapters simulated)",
            {"n_calls": len(calls)}))

        # --- OUTCOME --------------------------------------------------------
        recovered, gross, cost, net = self.env.simulate(i, final)
        self.spent += cost
        if self.learn:
            self.policy.update(x, final, recovered)     # learn from what was done
        self.guard.commit(final, cid)
        self.audit.record(event_id=i, customer_id=cid, failure_type=failure,
                          amount=amount, action=action, cost=cost,
                          recovered=recovered, net=net, overridden=overridden,
                          rules=rules)
        steps.append(TraceStep(
            "OUTCOME",
            f"{'RECOVERED' if recovered else 'not recovered'} — "
            f"cost Rs {cost:.2f}, net Rs {net:,.2f}; "
            f"budget left Rs {self.budget - self.spent:,.2f}",
            {"recovered": int(recovered), "gross": float(gross),
             "cost": float(cost), "net": float(net),
             "budget_remaining": self.budget - self.spent}))

        decision = AgentDecision(
            event_id=int(i), customer_id=cid, failure_type=failure,
            amount=amount, payment_method=str(row["payment_method"]),
            day_of_month=day, hour_of_day=hour,
            proposed_action=_NAME_OF[proposed], final_action=action,
            overridden=overridden, safety_rules=list(rules),
            schedule={**sched.to_dict(), "fires_at_hour": fires_at},
            message=message, tool_calls=calls, steps=steps,
            outcome={"recovered": int(recovered), "cost": float(cost),
                     "net": float(net), "gross": float(gross)},
            est_recovery_prob=p_hat, est_net_value=v_hat)
        self.decisions.append(decision)
        return decision

    # --------------------------------------------------------------- reporting
    def render_trace(self, decision: AgentDecision) -> str:
        """The trace as an operator would read it."""
        lines = [f"EVENT {decision.event_id}  ·  customer {decision.customer_id}"]
        for s in decision.steps:
            lines.append(f"  [{s.step:<9}] {s.summary}")
            if s.step == "COMPOSE" and decision.message:
                for ln in decision.message["body"].splitlines():
                    lines.append(f"              | {ln}")
            if s.step == "EXECUTE":
                for c in decision.tool_calls:
                    keys = ("url", "retry_id", "message_id", "ticket_id",
                            "coupon_id", "action")
                    got = next((f"{k}={c.result[k]}" for k in keys if k in c.result), "ok")
                    lines.append(f"              -> {c.tool}({got})")
        return "\n".join(lines)

    def summary(self) -> dict:
        d = self.decisions
        return {
            "events": len(d),
            "recovered": sum(x.outcome["recovered"] for x in d),
            "spent": round(self.spent, 2),
            "net": round(sum(x.outcome["net"] for x in d), 2),
            "guardrail_overrides": sum(1 for x in d if x.overridden),
            "quiet_hours_defers": sum(1 for x in d
                                      if x.schedule.get("deferred_for_quiet_hours")),
            "payday_waits": sum(1 for x in d
                                if x.schedule.get("strategy") == "payday_wait"),
            "tool_calls": sum(len(x.tool_calls) for x in d),
            "languages": sorted({x.message["language"] for x in d if x.message}),
            "audit_chain_valid": self.audit.verify(),
        }
