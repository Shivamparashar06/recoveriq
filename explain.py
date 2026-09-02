"""
Stage 3 entry point — the AI Explainer.

Trains RecoverIQ on the canonical stream (same seed as evaluate.py, so the
decisions match), then attaches a natural-language "why this action" explanation
to every decision. Writes:

    data/decision_log_recoveriq_explained.csv   full log + `explanation` column
    results/explanations_sample.md               a curated, readable set of examples

Run:  python explain.py
The explanations are grounded in the model's own estimated probabilities and
expected values (see src/explainer.py). Set RECOVERIQ_LLM=1 (+ an API key) to
have an LLM rephrase them into prose; otherwise the deterministic text is used.
"""
from __future__ import annotations

import os

import pandas as pd

from src import config, data, features, explainer
from src.environment import RecoveryEnvironment
from src.bandit import ThompsonSamplingBandit
from src.evaluation import run_policy

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
RESULTS_DIR = os.path.join(BASE, "results")


def _train_recoveriq():
    """Reproduce the canonical RecoverIQ run and return (trained_bandit, X, log)."""
    df = data.generate_events(config.N_EVENTS, config.GLOBAL_SEED)
    X = features.build_feature_matrix(df)
    env = RecoveryEnvironment(df, config.GLOBAL_SEED)
    bandit = ThompsonSamplingBandit(seed=config.GLOBAL_SEED, budget=config.TOTAL_BUDGET,
                                    horizon=len(df))
    log = run_policy(bandit, df, X, env, config.TOTAL_BUDGET)
    return bandit, X, log


def _explain_all(bandit, X, log: pd.DataFrame) -> pd.DataFrame:
    texts = []
    for i in range(len(log)):
        row = log.iloc[i]
        context = {
            "failure_type": row["failure_type"],
            "amount": float(row["amount"]),
            "customer_segment": row["customer_segment"],
            "payment_method": row["payment_method"],
            "retry_count": int(row["retry_count"]),
        }
        texts.append(
            explainer.explain_decision(bandit, X[i], context, int(row["action_id"]))["text"]
        )
    out = log.copy()
    out["explanation"] = texts
    return out


def _curated_examples(explained: pd.DataFrame) -> pd.DataFrame:
    """Pick a small, varied set of decisions that showcase the explainer."""
    picks = []
    # The highest-value case of each failure type (most interesting decisions).
    for ft in config.FAILURE_TYPES:
        sub = explained[explained["failure_type"] == ft]
        if len(sub):
            picks.append(int(sub["amount"].idxmax()))
    # Make sure the expensive / do-nothing actions are represented.
    for act in ("human_outreach", "offer_discount", "no_action"):
        sub = explained[explained["action"] == act]
        if len(sub):
            picks.append(int(sub["amount"].idxmax()))
    seen, ordered = set(), []
    for i in picks:
        if i not in seen:
            seen.add(i)
            ordered.append(i)
    return explained.loc[ordered]


def _write_sample_md(examples: pd.DataFrame) -> str:
    lines = [
        "# RecoverIQ — AI Explainer samples\n",
        "Each explanation is generated from RecoverIQ's *own* learned recovery "
        "probabilities and budget-priced expected values — no invented numbers. "
        "(Deterministic; an optional LLM layer can rephrase them into prose.)\n",
    ]
    for _, r in examples.iterrows():
        outcome = "recovered ✅" if int(r["recovered"]) == 1 else "not recovered"
        lines.append(
            f"### {str(r['failure_type']).replace('_', ' ').title()} — "
            f"₹{float(r['amount']):,.0f} — action: `{r['action']}`\n"
        )
        lines.append(
            f"*Event #{int(r['event_id'])} · {r['customer_segment']} · {r['payment_method']} · "
            f"{int(r['retry_count'])} prior retries · outcome: {outcome} "
            f"(net ₹{float(r['net']):,.0f})*\n"
        )
        lines.append(f"> {r['explanation']}\n")
    text = "\n".join(lines)
    path = os.path.join(RESULTS_DIR, "explanations_sample.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Training RecoverIQ to reproduce its decisions ...")
    bandit, X, log = _train_recoveriq()

    print(f"Explaining {len(log):,} decisions (learned budget price λ={bandit.lam:.2f}) ...")
    explained = _explain_all(bandit, X, log)
    csv_path = os.path.join(DATA_DIR, "decision_log_recoveriq_explained.csv")
    explained.to_csv(csv_path, index=False)

    examples = _curated_examples(explained)
    md_path = _write_sample_md(examples)

    # A couple to stdout so the run is self-demonstrating.
    print("\nSample explanations:")
    for _, r in examples.head(3).iterrows():
        print(f"\n• [{r['failure_type']} / ₹{float(r['amount']):,.0f} / {r['action']}]")
        print(f"  {r['explanation']}")

    print(f"\nExplained decision log -> {csv_path}")
    print(f"Curated examples       -> {md_path}")


if __name__ == "__main__":
    main()
