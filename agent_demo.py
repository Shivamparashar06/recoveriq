"""
RecoverIQ Agent — the agentic execution layer, end to end, in one command.

    python agent_demo.py

What this shows
---------------
The Stage 1-7 system decides *which* recovery action each failed payment
deserves. It stops there. This layer actually carries the decision out: it
checks the action against operational guardrails, works out *when* to fire it,
renders the customer message from a registered template in the customer's own
language, calls the (simulated) tools in order, and writes every step into a
hash-chained audit trail.

Method
------
1. Train the bandit on the canonical seed-42 stream under the canonical
   Rs 25,000 budget — the exact run the README numbers come from.
2. Hand the trained policy to the agent, which then works a **shift of 400
   previously-unseen failed payments** (a held-out stream, different seed) with
   its own execution budget. So the agent is judged on events the model has
   never seen, not replayed on its own training data.
3. Highlight five moments from that shift that a reviewer should actually look
   at — including the two where the agent decides *not* to do the thing the
   model asked for.

Outputs
-------
    results/agent_trace.md      the readable report (traces + shift summary)
    results/agent_trace.json    every decision from the shift, machine-readable
    results/agent_audit.csv     the shift's hash-chained audit trail

Everything is simulated and offline: no network call, no API key, no LLM. Re-run
it and you get a byte-identical trace.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Windows consoles default to a legacy codepage; the templates contain rupee
# amounts and non-ASCII punctuation, so make stdout UTF-8 tolerant up front.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:      # pragma: no cover - very old interpreters
    pass

from src import config
from src import data as data_mod
from src import features as feat_mod
from src.environment import RecoveryEnvironment
from src.bandit import ThompsonSamplingBandit
from src.evaluation import run_policy
from src.safety import SafetyConfig, SafetyGuard, AuditTrail
from src.agent import RecoveryAgent, TOOL_SPECS
from src import agent_messaging as msg

RESULTS = Path("results")
SHIFT_SEED = config.GLOBAL_SEED + 1000      # held-out stream
N_SHIFT = 400                               # events in the agent's shift
SHIFT_BUDGET = 4000.0                       # the agent's own execution budget
SUPPRESS_EVERY = 7                          # every 7th customer opts out


BANNER = """
================================================================================
  RecoverIQ Agent — agentic execution layer
================================================================================
  WHAT ALREADY EXISTED (Stages 1-7, unchanged — its 44 tests still green):
    contextual Thompson Sampling under a budget shadow price, a feasible-oracle
    evaluation harness, a grounded explainer, safety guardrails, and a
    hash-chained audit trail.

  WHAT IS NEW (this layer, additive only — no existing file was modified):
    src/agent.py            tool-calling executor over 8 simulated adapters
    src/agent_messaging.py  registered template registry (hi-Latn/en/hinglish)
    src/agent_timing.py     payday-aware retries, quiet hours, downtime backoff
    agent_demo.py           this end-to-end run
    tests/test_agent.py     49 tests covering the new layer (93 total)

  The old system chose an action. This one carries it out, refuses when a rule
  says no, waits until the money is likely to be there, and can prove
  afterwards exactly what it sent to whom.
================================================================================
"""


def build_suppression_list(events) -> set:
    """
    A do-not-contact list, built deterministically from the shift's own
    customers so the demo reliably exercises the consent rule.
    """
    customers = sorted(set(events["customer_id"].astype(str)))
    return set(customers[::SUPPRESS_EVERY])


def train_policy():
    """Reproduce the canonical training run and return the trained bandit."""
    print("[1/4] Training the bandit on the canonical seed-42 stream "
          f"(Rs {config.TOTAL_BUDGET:,.0f} budget, {config.N_EVENTS:,} events)...")
    events = data_mod.generate_events(config.N_EVENTS, seed=config.GLOBAL_SEED)
    X = feat_mod.build_feature_matrix(events)
    env = RecoveryEnvironment(events, seed=config.GLOBAL_SEED)
    policy = ThompsonSamplingBandit(seed=config.GLOBAL_SEED,
                                    budget=config.TOTAL_BUDGET,
                                    horizon=len(events))
    log = run_policy(policy, events, X, env, budget=config.TOTAL_BUDGET)
    print(f"      trained: net Rs {log['net'].sum():,.0f}, "
          f"recovery {log['recovered'].mean():.1%}, "
          f"learned budget price lambda={policy.lam:.3f}")
    return policy


def run_shift(policy):
    """Run the agent over a held-out shift and return (agent, events)."""
    print(f"\n[2/4] Agent shift: {N_SHIFT} previously-unseen failed payments "
          f"(seed {SHIFT_SEED}), own budget Rs {SHIFT_BUDGET:,.0f}...")
    events = data_mod.generate_events(N_SHIFT, seed=SHIFT_SEED)
    X = feat_mod.build_feature_matrix(events)
    env = RecoveryEnvironment(events, seed=SHIFT_SEED)

    suppressed = build_suppression_list(events)
    guard = SafetyGuard(SafetyConfig(suppression_list=suppressed))
    print(f"      {len(suppressed)} of {events['customer_id'].nunique()} customers "
          f"are on the do-not-contact list")

    agent = RecoveryAgent(policy=policy, guard=guard, env=env, X=X,
                          events_df=events, budget=SHIFT_BUDGET,
                          audit=AuditTrail(), merchant="Acme Store",
                          seed=config.GLOBAL_SEED)
    for i in range(len(events)):
        agent.handle(i)
    return agent, events


# ---------------------------------------------------------------------------
# Pick the moments worth showing
# ---------------------------------------------------------------------------
SHOWCASE = [
    ("Payday-aware retry",
     "The money was not there — so the agent waits for the money, instead of "
     "burning a retry on an empty account.",
     lambda d: d.schedule["strategy"] == "payday_wait"),

    ("Guardrail refuses to act",
     "The model wanted to contact this customer. The customer is on the "
     "do-not-contact list, so the agent does not — and records which rule "
     "stopped it.",
     lambda d: d.overridden and "customer_on_do_not_contact_list" in d.safety_rules),

    ("Quiet hours deferral",
     "A nudge that would have landed in the middle of the night is deferred to "
     "a civil hour, not dropped.",
     lambda d: bool(d.schedule.get("deferred_for_quiet_hours"))),

    ("Message in the customer's language",
     "Text comes from a registered template, filled by slot substitution — the "
     "agent cannot invent what goes out.",
     lambda d: d.message is not None and d.message["language"] == "hi-Latn"),

    ("Issuer downtime backoff",
     "The bank is down. Retrying right now spends an attempt on a guaranteed "
     "failure, so the agent backs off.",
     lambda d: d.schedule["strategy"] == "downtime_backoff"),
]


def pick_showcase(agent):
    """First decision from the shift matching each showcase predicate."""
    picked = []
    used = set()
    for title, why, pred in SHOWCASE:
        hit = next((d for d in agent.decisions
                    if d.event_id not in used and pred(d)), None)
        if hit is None:      # do not fabricate — say it did not occur
            picked.append((title, why, None))
        else:
            used.add(hit.event_id)
            picked.append((title, why, hit))
    return picked


def print_showcase(agent, picked):
    print(f"\n[3/4] Five moments from the shift\n")
    for n, (title, why, d) in enumerate(picked, 1):
        print("-" * 78)
        print(f"{n}. {title}")
        print(f"   {why}")
        print("-" * 78)
        if d is None:
            print("   (did not occur in this shift — not fabricated)\n")
            continue
        print(agent.render_trace(d))
        print()


def write_report(agent, picked, summary):
    RESULTS.mkdir(exist_ok=True)

    lines = [
        "# RecoverIQ Agent — execution trace",
        "",
        "Generated by `python agent_demo.py`. Every adapter is **simulated** "
        "(`\"simulated\": true` in each tool result): no network call, no API "
        "key, no LLM, no message actually sent. Re-running reproduces this file "
        "byte for byte.",
        "",
        "## What existed before vs. what is new",
        "",
        "| | |",
        "|---|---|",
        "| **Already existed** (Stages 1-7, unmodified) | contextual Thompson "
        "Sampling with a budget shadow price λ, feasible-oracle evaluation, "
        "grounded explainer, safety guardrails, hash-chained audit trail, "
        "44 tests |",
        "| **New in this layer** | `src/agent.py` (tool-calling executor, 8 "
        "simulated adapters), `src/agent_messaging.py` (registered multilingual "
        "template registry), `src/agent_timing.py` (payday-aware retries, quiet "
        "hours, downtime backoff), `agent_demo.py` (this run), "
        "`tests/test_agent.py` (49 tests) |",
        "",
        "The new layer adds files only. No existing module was edited, which is "
        "why the canonical seed-42 numbers and the existing test suite are "
        "unchanged.",
        "",
        "## Method",
        "",
        f"The bandit is trained on the canonical seed-42 stream "
        f"({config.N_EVENTS:,} events, Rs {config.TOTAL_BUDGET:,.0f} budget). "
        f"The agent then works a shift of **{N_SHIFT} previously-unseen failed "
        f"payments** (held-out stream, seed {SHIFT_SEED}) with its own "
        f"Rs {SHIFT_BUDGET:,.0f} execution budget. The learned budget price λ is "
        "held fixed during the shift so decisions stay inspectable.",
        "",
        "## Shift summary",
        "",
        "| Metric | Value |",
        "|---|--:|",
        f"| Failed payments handled | {summary['events']} |",
        f"| Recovered | {summary['recovered']} "
        f"({summary['recovered'] / max(summary['events'], 1):.1%}) |",
        f"| Net revenue | Rs {summary['net']:,.2f} |",
        f"| Budget spent | Rs {summary['spent']:,.2f} of {SHIFT_BUDGET:,.0f} |",
        f"| Tool calls executed | {summary['tool_calls']} |",
        f"| Guardrail overrides | {summary['guardrail_overrides']} |",
        f"| Quiet-hours deferrals | {summary['quiet_hours_defers']} |",
        f"| Payday-aware waits | {summary['payday_waits']} |",
        f"| Languages used | {', '.join(summary['languages']) or '—'} |",
        f"| Audit chain verified | {summary['audit_chain_valid']} |",
        "",
        "## Five moments worth reading",
        "",
    ]

    for n, (title, why, d) in enumerate(picked, 1):
        lines += [f"### {n}. {title}", "", why, ""]
        if d is None:
            lines += ["_Did not occur in this shift — not fabricated._", ""]
            continue
        lines += ["```", agent.render_trace(d), "```", ""]
        if d.message:
            lines += [
                f"Outbound text (template `{d.message['template_id']}`, "
                f"language `{d.message['language']}`, channel "
                f"`{d.message['channel']}`):",
                "",
                "> " + d.message["body"].replace("\n", "\n> "),
                "",
            ]

    lines += [
        "## Tools the agent can call",
        "",
        "| Tool | What it does | Arguments |",
        "|---|---|---|",
    ]
    for spec in TOOL_SPECS:
        desc = spec["description"].replace(" SIMULATED.", "")
        lines.append(f"| `{spec['name']}` | {desc} | "
                     f"{', '.join('`%s`' % p for p in spec['parameters'])} |")

    lines += [
        "",
        "These are published in function-calling shape (`src.agent.TOOL_SPECS`), "
        "so an LLM planner could choose them instead of the fixed per-action "
        "plans — with the guardrail and audit layers still underneath it. "
        "Nothing here calls an LLM today.",
        "",
        "## Honest limitations",
        "",
        "- **No real customer is in the loop.** Outcomes come from the same "
        "synthetic environment the model was evaluated on. This run therefore "
        "demonstrates *behaviour* — what the agent does and refuses to do — not "
        "a measured uplift. Any claim that the timing rules lift recovery by a "
        "specific percentage would need a live A/B test.",
        "- **The timing rules are rules, not a model.** Payday is assumed to be "
        "the 1st of a 30-day month. A learned timing model is the obvious next "
        "step; calling a hand-set rule a model would be dishonest.",
        "- **The calendar is derived, not observed.** The event generator has no "
        "day-of-month field, so `agent_timing.assign_day_of_month` hashes the "
        "event id into a day. It is deliberately kept out of `src/data.py` so "
        "the canonical numbers cannot shift.",
        "- **Adapters are stubs.** The tool boundary is real; the far side is "
        "simulated. Wiring a live provider means replacing the function bodies "
        "in `src/agent.py`, nothing else.",
        "",
    ]

    (RESULTS / "agent_trace.md").write_text("\n".join(lines), encoding="utf-8")

    # The full step-by-step trace is only kept for the highlighted events; for
    # the rest of the shift the steps just restate fields already present, and
    # carrying 400 copies of them would bloat the file for no reader's benefit.
    showcase_ids = {d.event_id for _, _, d in picked if d is not None}

    def compact(d):
        rec = d.to_dict()
        if d.event_id not in showcase_ids:
            rec.pop("steps", None)
        return rec

    payload = {
        "method": {
            "train_seed": config.GLOBAL_SEED,
            "train_events": config.N_EVENTS,
            "train_budget": config.TOTAL_BUDGET,
            "shift_seed": SHIFT_SEED,
            "shift_events": N_SHIFT,
            "shift_budget": SHIFT_BUDGET,
            "simulated": True,
            "llm_used": False,
            "note": "Full `steps` are included only for the highlighted events; "
                    "every other decision carries the same fields without the "
                    "step-by-step narration.",
        },
        "summary": summary,
        "showcase_event_ids": sorted(showcase_ids),
        "tools": TOOL_SPECS,
        "templates": [
            {"template_id": t.template_id, "family": t.family,
             "language": t.language, "channel": t.channel}
            for t in msg.TEMPLATES
        ],
        "decisions": [compact(d) for d in agent.decisions],
    }
    (RESULTS / "agent_trace.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    agent.audit.to_frame().to_csv(RESULTS / "agent_audit.csv", index=False)


def main():
    print(BANNER)
    policy = train_policy()
    agent, events = run_shift(policy)
    summary = agent.summary()
    picked = pick_showcase(agent)
    print_showcase(agent, picked)

    print("[4/4] Shift summary")
    print(f"      handled            : {summary['events']} failed payments")
    print(f"      recovered          : {summary['recovered']} "
          f"({summary['recovered'] / max(summary['events'], 1):.1%})")
    print(f"      net revenue        : Rs {summary['net']:,.2f}")
    print(f"      budget spent       : Rs {summary['spent']:,.2f} "
          f"of {SHIFT_BUDGET:,.0f}")
    print(f"      tool calls         : {summary['tool_calls']}")
    print(f"      guardrail overrides: {summary['guardrail_overrides']}")
    print(f"      quiet-hours defers : {summary['quiet_hours_defers']}")
    print(f"      payday-aware waits : {summary['payday_waits']}")
    print(f"      languages used     : {', '.join(summary['languages']) or '-'}")
    print(f"      audit chain valid  : {summary['audit_chain_valid']}")

    write_report(agent, picked, summary)
    print("\n      wrote results/agent_trace.md")
    print("      wrote results/agent_trace.json")
    print("      wrote results/agent_audit.csv")
    print("\nNote: every adapter is simulated. Nothing was sent to anybody, and "
          "no LLM was called.\n")


if __name__ == "__main__":
    main()
