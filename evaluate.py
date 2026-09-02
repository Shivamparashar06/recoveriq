"""
Stage 2 entry point — the Evaluation Engine.

Runs RecoverIQ against Random, Fixed-Retry, and a Do-Nothing baseline on the
*same* event stream under the *same* budget, plus a feasible oracle that knows
the true probabilities. Produces:

    data/events.csv                    the synthetic stream
    data/decision_log_<policy>.csv     full auditable decision logs
    results/summary_metrics.csv        headline metrics table
    results/*.png                      charts (net revenue, regret, etc.)

Run:  python evaluate.py
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, data, features
from src.environment import RecoveryEnvironment
from src.bandit import ThompsonSamplingBandit
from src.baselines import RandomPolicy, FixedRetryPolicy, DoNothingPolicy
from src.evaluation import run_policy, run_oracle, compute_metrics, calibrate_oracle_lambda

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
RESULTS_DIR = os.path.join(BASE, "results")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

COLORS = {
    "RecoverIQ": "#2563eb",
    "Random": "#9ca3af",
    "Fixed Retry": "#f59e0b",
    "Do Nothing": "#cbd5e1",
    "Oracle (feasible)": "#10b981",
}
plt.rcParams.update({"figure.autolayout": True, "axes.grid": True,
                     "grid.alpha": 0.25, "font.size": 11})


def _slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("(", "").replace(")", "")


def _save(fig, name: str) -> str:
    path = os.path.join(RESULTS_DIR, name)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    budget = config.TOTAL_BUDGET
    seed = config.GLOBAL_SEED

    # 1. Data + context + ground-truth environment (shared across all policies).
    print(f"Generating {config.N_EVENTS:,} failed-payment events (seed={seed}) ...")
    df = data.generate_events(config.N_EVENTS, seed)
    df.to_csv(os.path.join(DATA_DIR, "events.csv"), index=False)
    X = features.build_feature_matrix(df)
    env = RecoveryEnvironment(df, seed)

    # 2. Policies (fresh instances so learning starts from scratch).
    policies = {
        "RecoverIQ": ThompsonSamplingBandit(seed=seed, budget=budget, horizon=len(df)),
        "Fixed Retry": FixedRetryPolicy(),
        "Random": RandomPolicy(seed),
        "Do Nothing": DoNothingPolicy(),
    }

    print(f"Running policies under a shared budget of Rs {budget:,.0f} ...")
    logs = {name: run_policy(p, df, X, env, budget) for name, p in policies.items()}

    # Feasible oracle: knows true probabilities, priced to hit the same budget.
    oracle_lam = calibrate_oracle_lambda(env, budget)
    oracle_log = run_oracle(env, df, X, budget, lam=oracle_lam)
    logs_all = {**logs, "Oracle (feasible)": oracle_log}
    print(f"  oracle budget shadow-price lambda = {oracle_lam:.3f}; "
          f"RecoverIQ learned lambda = {policies['RecoverIQ'].lam:.3f}")

    donothing_net = float(logs["Do Nothing"]["net"].sum())

    # 3. Metrics table.
    rows = []
    for name, log in logs_all.items():
        m = compute_metrics(log, budget, donothing_net)
        m["policy"] = name
        rows.append(m)
    metrics = pd.DataFrame(rows).set_index("policy")
    oracle_net = metrics.loc["Oracle (feasible)", "net_revenue"]
    metrics["pct_of_oracle_net"] = 100.0 * metrics["net_revenue"] / oracle_net
    order = ["RecoverIQ", "Oracle (feasible)", "Fixed Retry", "Random", "Do Nothing"]
    metrics = metrics.loc[order]
    metrics.to_csv(os.path.join(RESULTS_DIR, "summary_metrics.csv"))

    # 4. Persist decision logs.
    for name, log in logs_all.items():
        log.to_csv(os.path.join(DATA_DIR, f"decision_log_{_slug(name)}.csv"), index=False)

    # 5. Console read-out.
    _print_table(metrics, budget)

    # 6. Charts.
    _chart_cumulative_net(logs_all)
    _chart_regret(logs, oracle_log)
    _chart_recovery_rate(metrics)
    _chart_budget_efficiency(metrics)
    _chart_spend_vs_revenue(metrics)
    _chart_action_mix(logs)
    _chart_lambda(policies["RecoverIQ"], oracle_lam)
    print(f"\nCharts + metrics written to: {RESULTS_DIR}")
    print(f"Decision logs written to:   {DATA_DIR}")


# ----------------------------------------------------------------------------
# Reporting helpers
# ----------------------------------------------------------------------------
def _print_table(metrics: pd.DataFrame, budget: float) -> None:
    print("\n" + "=" * 78)
    print("STAGE 2 — EVALUATION RESULTS  (all policies, same stream, same budget)")
    print("=" * 78)
    hdr = f"{'Policy':<20}{'Net Rev':>12}{'Increment':>12}{'Recov%':>9}{'Spend':>11}{'Net/Rs':>9}"
    print(hdr)
    print("-" * 78)
    for name, r in metrics.iterrows():
        print(
            f"{name:<20}"
            f"{r['net_revenue']:>12,.0f}"
            f"{r['incremental_net_revenue']:>12,.0f}"
            f"{r['recovery_rate_pct']:>8.1f}%"
            f"{r['spend']:>11,.0f}"
            f"{r['net_per_rupee_spent']:>9.1f}"
        )
    print("-" * 78)
    riq = metrics.loc["RecoverIQ"]
    print(
        f"RecoverIQ captured {riq['pct_of_oracle_net']:.1f}% of the feasible-oracle net "
        f"revenue and used {riq['budget_used_pct']:.0f}% of budget."
    )


def _fmt_rs(ax):
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1000:,.0f}k"))


def _chart_cumulative_net(logs_all: dict) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for name, log in logs_all.items():
        style = "--" if name in ("Oracle (feasible)", "Do Nothing") else "-"
        ax.plot(np.arange(1, len(log) + 1), log["cum_net"], style,
                label=name, color=COLORS[name], linewidth=2)
    ax.set_title("Cumulative net revenue recovered")
    ax.set_xlabel("Failed-payment events processed")
    ax.set_ylabel("Net revenue (Rs)")
    _fmt_rs(ax)
    ax.legend(loc="upper left", frameon=False)
    _save(fig, "cumulative_net_revenue.png")


def _chart_regret(logs: dict, oracle_log) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.2))
    oracle_cum = oracle_log["cum_exp_net"].to_numpy()
    for name in ("RecoverIQ", "Fixed Retry", "Random"):
        regret = oracle_cum - logs[name]["cum_exp_net"].to_numpy()
        ax.plot(np.arange(1, len(regret) + 1), regret, label=name,
                color=COLORS[name], linewidth=2)
    ax.set_title("Cumulative regret vs feasible oracle (lower = better)")
    ax.set_xlabel("Failed-payment events processed")
    ax.set_ylabel("Regret in expected net revenue (Rs)")
    _fmt_rs(ax)
    ax.legend(loc="upper left", frameon=False)
    _save(fig, "cumulative_regret.png")


def _chart_recovery_rate(metrics: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    m = metrics.drop(index=["Oracle (feasible)"], errors="ignore")
    bars = ax.bar(m.index, m["recovery_rate_pct"],
                  color=[COLORS[i] for i in m.index])
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_title("Recovery rate (share of failed payments rescued)")
    ax.set_ylabel("Recovery rate (%)")
    ax.set_ylim(0, max(m["recovery_rate_pct"]) * 1.25)
    _save(fig, "recovery_rate.png")


def _chart_budget_efficiency(metrics: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    m = metrics.loc[["RecoverIQ", "Fixed Retry", "Random", "Oracle (feasible)"]]
    bars = ax.bar(m.index, m["net_per_rupee_spent"],
                  color=[COLORS[i] for i in m.index])
    ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.set_title("Budget efficiency: net revenue earned per Rs spent")
    ax.set_ylabel("Net revenue per Rs of budget spent")
    _save(fig, "budget_efficiency.png")


def _chart_spend_vs_revenue(metrics: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    m = metrics.drop(index=["Do Nothing"], errors="ignore")
    x = np.arange(len(m))
    w = 0.38
    ax.bar(x - w / 2, m["spend"], w, label="Budget spent", color="#94a3b8")
    ax.bar(x + w / 2, m["gross_recovered"], w, label="Revenue recovered", color="#2563eb")
    ax.set_xticks(x)
    ax.set_xticklabels(m.index)
    ax.set_title("What each policy spent vs what it recovered")
    ax.set_ylabel("Rs")
    _fmt_rs(ax)
    ax.legend(frameon=False)
    _save(fig, "spend_vs_revenue.png")


def _chart_action_mix(logs: dict) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.4))
    names = ["RecoverIQ", "Fixed Retry", "Random"]
    actions = config.ACTION_NAMES
    counts = {
        name: logs[name]["action"].value_counts().reindex(actions, fill_value=0).to_numpy()
        for name in names
    }
    x = np.arange(len(actions))
    w = 0.26
    for k, name in enumerate(names):
        ax.bar(x + (k - 1) * w, counts[name], w, label=name, color=COLORS[name])
    ax.set_xticks(x)
    ax.set_xticklabels(actions, rotation=30, ha="right")
    ax.set_title("How each policy allocates its 7 recovery actions")
    ax.set_ylabel("Number of events")
    ax.legend(frameon=False)
    _save(fig, "action_mix.png")


def _chart_lambda(bandit, oracle_lam: float) -> None:
    hist = getattr(bandit, "lam_history", [])
    if not hist:
        return
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(np.arange(1, len(hist) + 1), hist, color=COLORS["RecoverIQ"],
            linewidth=2, label="RecoverIQ learned price")
    ax.axhline(oracle_lam, ls="--", color=COLORS["Oracle (feasible)"],
               linewidth=2, label=f"oracle price = {oracle_lam:.1f}")
    ax.set_title("RecoverIQ learning the budget shadow-price (lambda) online")
    ax.set_xlabel("Failed-payment events processed")
    ax.set_ylabel("Budget shadow price (lambda)")
    ax.legend(loc="upper right", frameon=False)
    _save(fig, "budget_shadow_price.png")


if __name__ == "__main__":
    main()