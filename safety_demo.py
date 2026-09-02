"""
Stage 5 entry point — Safety + audit demonstration.

Runs RecoverIQ with the operational guardrails enabled, alongside an unguarded
run, so we can quantify the *cost of safety* (how much net revenue the guardrails
give up in exchange for being deployable). Writes:

    data/audit_trail.csv               hash-chained, tamper-evident decision log
    results/safety_overrides.csv       every vetoed decision + the rule that fired
    results/safety_summary.(md|json)   headline safety numbers
    results/safety_overrides_by_rule.png

Run:  python safety_demo.py
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config, data, features
from src.environment import RecoveryEnvironment
from src.bandit import ThompsonSamplingBandit
from src.baselines import DoNothingPolicy
from src.evaluation import run_policy, compute_metrics
from src.safety import SafetyConfig, SafetyGuard, AuditTrail, run_with_safety

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
RESULTS_DIR = os.path.join(BASE, "results")

_RULE_LABEL = {
    "cost_exceeds_amount_fraction": "cost > 50% of amount",
    "below_min_amount_for_human": "human: amount too low",
    "below_min_amount_for_discount": "discount: amount too low",
    "human_outreach_cap_reached": "human volume cap",
    "discount_cap_reached": "discount volume cap",
    "customer_on_do_not_contact_list": "do-not-contact list",
    "contact_frequency_cap_reached": "contact frequency cap",
}


def _fresh_bandit(n):
    return ThompsonSamplingBandit(seed=config.GLOBAL_SEED, budget=config.TOTAL_BUDGET, horizon=n)


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    budget = config.TOTAL_BUDGET

    df = data.generate_events(config.N_EVENTS, config.GLOBAL_SEED)
    X = features.build_feature_matrix(df)
    env = RecoveryEnvironment(df, config.GLOBAL_SEED)

    # A do-not-contact (opt-out) suppression list: a seeded ~2% sample of customers.
    customers = np.unique(df["customer_id"].to_numpy())
    supp_rng = np.random.default_rng(config.GLOBAL_SEED + 303)
    n_supp = max(1, int(0.02 * len(customers)))
    suppression = set(supp_rng.choice(customers, size=n_supp, replace=False).tolist())

    cfg = SafetyConfig(suppression_list=suppression)
    guard = SafetyGuard(cfg)
    audit = AuditTrail()

    print(f"Running RecoverIQ WITH guardrails "
          f"({len(suppression)} customers on the do-not-contact list) ...")
    guarded_log, overrides, audit = run_with_safety(
        _fresh_bandit(len(df)), guard, df, X, env, budget, audit)

    print("Running RecoverIQ WITHOUT guardrails (for the cost-of-safety delta) ...")
    unguarded_log = run_policy(_fresh_bandit(len(df)), df, X, env, budget)

    donothing_net = float(run_policy(DoNothingPolicy(), df, X, env, budget)["net"].sum())
    m_guard = compute_metrics(guarded_log, budget, donothing_net)
    m_free = compute_metrics(unguarded_log, budget, donothing_net)

    # Persist audit trail + overrides, then verify the chain end-to-end.
    audit_path = os.path.join(DATA_DIR, "audit_trail.csv")
    audit.to_frame().to_csv(audit_path, index=False)
    overrides.to_csv(os.path.join(RESULTS_DIR, "safety_overrides.csv"), index=False)
    chain_ok = audit.verify() and AuditTrail.verify_csv(audit_path)

    # Override breakdown by rule.
    rule_counts: dict[str, int] = {}
    for rules in overrides["safety_rules"]:
        for r in str(rules).split(";"):
            if r:
                rule_counts[r] = rule_counts.get(r, 0) + 1

    net_cost = m_free["net_revenue"] - m_guard["net_revenue"]
    net_cost_pct = 100.0 * net_cost / m_free["net_revenue"] if m_free["net_revenue"] else 0.0
    if net_cost > 0:
        cost_note = (f"a small revenue cost of ₹{net_cost:,.0f} ({net_cost_pct:.1f}% of "
                     f"unguarded net) — the price of being deployable")
    else:
        cost_note = (f"**no** net revenue cost — in fact +₹{-net_cost:,.0f} "
                     f"({-net_cost_pct:.1f}%): the guardrails block low-value spends the "
                     f"greedy learner sometimes explores, so safety more than pays for itself here")

    summary = {
        "n_events": int(len(df)),
        "n_overrides": int(len(overrides)),
        "override_rate_pct": round(100.0 * len(overrides) / len(df), 2),
        "overrides_by_rule": rule_counts,
        "do_not_contact_customers": len(suppression),
        "net_revenue_guarded": round(m_guard["net_revenue"], 2),
        "net_revenue_unguarded": round(m_free["net_revenue"], 2),
        "cost_of_safety_rs": round(net_cost, 2),
        "cost_of_safety_pct": round(net_cost_pct, 2),
        "cost_of_safety_note": cost_note,
        "recovery_rate_guarded_pct": round(m_guard["recovery_rate_pct"], 2),
        "recovery_rate_unguarded_pct": round(m_free["recovery_rate_pct"], 2),
        "audit_chain_verified": bool(chain_ok),
        "audit_rows": int(len(audit.rows)),
    }
    with open(os.path.join(RESULTS_DIR, "safety_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    _write_summary_md(summary)
    _chart_overrides(rule_counts)

    # Console read-out.
    print("\n" + "=" * 70)
    print("STAGE 5 — SAFETY + AUDIT")
    print("=" * 70)
    print(f"Overrides            : {summary['n_overrides']:,} of {summary['n_events']:,} "
          f"decisions ({summary['override_rate_pct']}%)")
    for r, c in sorted(rule_counts.items(), key=lambda kv: -kv[1]):
        print(f"    - {_RULE_LABEL.get(r, r):<28} {c:,}")
    if net_cost > 0:
        print(f"Cost of safety       : Rs {net_cost:,.0f} given up "
              f"({net_cost_pct:.1f}% of unguarded net) — deployable, at a small cost")
    else:
        print(f"Cost of safety       : none — +Rs {-net_cost:,.0f} "
              f"({-net_cost_pct:.1f}%) gained; guardrails block low-value spends")
    print(f"Recovery rate        : {m_guard['recovery_rate_pct']:.1f}% guarded "
          f"vs {m_free['recovery_rate_pct']:.1f}% unguarded")
    print(f"Audit chain verified : {chain_ok}  ({len(audit.rows):,} hash-chained rows)")
    print(f"\nAudit trail -> {audit_path}")


def _write_summary_md(s: dict) -> None:
    lines = [
        "# RecoverIQ — Safety & Audit summary\n",
        f"RecoverIQ ran under operational guardrails and vetoed **{s['n_overrides']:,} "
        f"of {s['n_events']:,}** decisions ({s['override_rate_pct']}%), re-picking a safe "
        f"alternative each time.\n",
        f"- **Cost of safety:** {s['cost_of_safety_note']}. Recovery rate "
        f"{s['recovery_rate_guarded_pct']}% guarded vs {s['recovery_rate_unguarded_pct']}% "
        f"unguarded.\n",
        f"- **Do-not-contact list:** {s['do_not_contact_customers']} customers never contacted.\n",
        f"- **Audit trail:** {s['audit_rows']:,} decisions in a hash chain; "
        f"tamper-evident verification = **{s['audit_chain_verified']}**.\n",
        "\n## Overrides by rule\n",
        "| Guardrail | Times it fired |",
        "|---|--:|",
    ]
    for r, c in sorted(s["overrides_by_rule"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {_RULE_LABEL.get(r, r)} | {c:,} |")
    with open(os.path.join(RESULTS_DIR, "safety_summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def _chart_overrides(rule_counts: dict) -> None:
    if not rule_counts:
        return
    items = sorted(rule_counts.items(), key=lambda kv: kv[1])
    labels = [_RULE_LABEL.get(r, r) for r, _ in items]
    vals = [c for _, c in items]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.barh(labels, vals, color="#2563eb")
    ax.bar_label(bars, padding=3)
    ax.set_title("Safety overrides by guardrail")
    ax.set_xlabel("Number of decisions vetoed")
    ax.margins(x=0.12)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "safety_overrides_by_rule.png"), dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
