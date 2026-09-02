"""
Single-policy runner (handy for quick experiments and smoke tests).

Runs one policy end-to-end over a fresh event stream and prints its headline
metrics, then saves the full decision log. For the head-to-head comparison and
charts, use `evaluate.py` instead.

Examples:
    python run_experiment.py                       # RecoverIQ, defaults
    python run_experiment.py --policy fixed        # the dumb-retry baseline
    python run_experiment.py --events 10000 --budget 40000 --seed 7
"""
from __future__ import annotations

import argparse
import os

from src import config, data, features
from src.environment import RecoveryEnvironment
from src.bandit import ThompsonSamplingBandit
from src.baselines import RandomPolicy, FixedRetryPolicy, DoNothingPolicy
from src.evaluation import run_policy, compute_metrics

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def build_policy(name: str, seed: int, budget: float, horizon: int):
    name = name.lower()
    if name in ("recoveriq", "riq", "bandit", "ts"):
        return ThompsonSamplingBandit(seed=seed, budget=budget, horizon=horizon)
    if name in ("random", "rand"):
        return RandomPolicy(seed)
    if name in ("fixed", "fixed_retry", "retry"):
        return FixedRetryPolicy()
    if name in ("donothing", "none", "control"):
        return DoNothingPolicy()
    raise SystemExit(f"Unknown policy '{name}'. Use recoveriq | random | fixed | donothing.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run one RecoverIQ policy over a payment stream.")
    ap.add_argument("--policy", default="recoveriq")
    ap.add_argument("--events", type=int, default=config.N_EVENTS)
    ap.add_argument("--budget", type=float, default=config.TOTAL_BUDGET)
    ap.add_argument("--seed", type=int, default=config.GLOBAL_SEED)
    args = ap.parse_args()

    df = data.generate_events(args.events, args.seed)
    X = features.build_feature_matrix(df)
    env = RecoveryEnvironment(df, args.seed)
    policy = build_policy(args.policy, args.seed, args.budget, len(df))

    log = run_policy(policy, df, X, env, args.budget)
    m = compute_metrics(log, args.budget, donothing_net=0.0)

    print(f"\nPolicy: {getattr(policy, 'name', args.policy)}   "
          f"(events={args.events:,}, budget=Rs {args.budget:,.0f}, seed={args.seed})")
    print("-" * 56)
    print(f"  Net revenue       : Rs {m['net_revenue']:>14,.0f}")
    print(f"  Revenue recovered : Rs {m['gross_recovered']:>14,.0f}")
    print(f"  Budget spent      : Rs {m['spend']:>14,.0f}  ({m['budget_used_pct']:.0f}%)")
    print(f"  Recovery rate     : {m['recovery_rate_pct']:>13.1f}%")
    print(f"  Interventions     : {m['n_attempts']:>14,}")
    print(f"  Net per Rs spent  : {m['net_per_rupee_spent']:>14.1f}")

    os.makedirs(DATA_DIR, exist_ok=True)
    slug = getattr(policy, "name", args.policy).lower().replace(" ", "_")
    out = os.path.join(DATA_DIR, f"decision_log_{slug}.csv")
    log.to_csv(out, index=False)
    print(f"\nDecision log -> {out}")


if __name__ == "__main__":
    main()
