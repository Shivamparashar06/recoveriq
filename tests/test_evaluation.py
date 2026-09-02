"""
Tests for the Stage 2 Evaluation Engine (src/evaluation.py), including a
regression guard on the canonical RecoverIQ headline numbers.
"""
import numpy as np

from src import config, data, features
from src.environment import RecoveryEnvironment
from src.bandit import ThompsonSamplingBandit
from src.baselines import RandomPolicy, FixedRetryPolicy, DoNothingPolicy
from src.evaluation import (run_policy, compute_metrics, calibrate_oracle_lambda,
                            run_oracle)

EXPECTED_COLS = {"event_id", "failure_type", "amount", "action_id", "action",
                 "cost", "recovered", "gross_recovered", "net", "exp_net",
                 "remaining_budget", "cum_net", "cum_spend"}


def _canonical():
    df = data.generate_events(config.N_EVENTS, config.GLOBAL_SEED)
    X = features.build_feature_matrix(df)
    env = RecoveryEnvironment(df, config.GLOBAL_SEED)
    return df, X, env


def test_run_policy_log_schema_and_budget():
    df, X, env = _canonical()
    log = run_policy(DoNothingPolicy(), df, X, env, config.TOTAL_BUDGET)
    assert EXPECTED_COLS.issubset(set(log.columns))
    assert len(log) == len(df)
    # Budget is never exceeded.
    assert log["cost"].sum() <= config.TOTAL_BUDGET + 1e-6


def test_donothing_spends_nothing():
    df, X, env = _canonical()
    log = run_policy(DoNothingPolicy(), df, X, env, config.TOTAL_BUDGET)
    assert log["cost"].sum() == 0.0


def test_metrics_basic_identities():
    df, X, env = _canonical()
    log = run_policy(FixedRetryPolicy(), df, X, env, config.TOTAL_BUDGET)
    m = compute_metrics(log, config.TOTAL_BUDGET, donothing_net=0.0)
    assert 0.0 <= m["recovery_rate_pct"] <= 100.0
    assert np.isclose(m["net_revenue"], log["net"].sum())
    assert m["spend"] <= config.TOTAL_BUDGET + 1e-6


def test_policy_ordering_recoveriq_beats_baselines():
    df, X, env = _canonical()
    budget = config.TOTAL_BUDGET
    riq = run_policy(ThompsonSamplingBandit(seed=42, budget=budget, horizon=len(df)),
                     df, X, env, budget)["net"].sum()
    fixed = run_policy(FixedRetryPolicy(), df, X, env, budget)["net"].sum()
    rand = run_policy(RandomPolicy(), df, X, env, budget)["net"].sum()
    nothing = run_policy(DoNothingPolicy(), df, X, env, budget)["net"].sum()
    assert riq > fixed > rand > nothing


def test_feasible_oracle_is_upper_bound():
    df, X, env = _canonical()
    budget = config.TOTAL_BUDGET
    lam = calibrate_oracle_lambda(env, budget)
    oracle = run_oracle(env, df, X, budget, lam)
    riq = run_policy(ThompsonSamplingBandit(seed=42, budget=budget, horizon=len(df)),
                     df, X, env, budget)
    # Oracle stays within budget and is at least as good as RecoverIQ.
    assert oracle["cost"].sum() <= budget + 1.0
    assert oracle["net"].sum() >= riq["net"].sum()


def test_canonical_recoveriq_regression():
    # Locks in the verified Stage 2 headline number. If refactors change the
    # learned behavior, this catches it. (Deterministic given the seed.)
    df, X, env = _canonical()
    log = run_policy(
        ThompsonSamplingBandit(seed=42, budget=config.TOTAL_BUDGET, horizon=len(df)),
        df, X, env, config.TOTAL_BUDGET)
    net = log["net"].sum()
    recovery = 100.0 * log["recovered"].sum() / len(log)
    assert abs(net - 1_446_302) < 200, f"net revenue drifted: {net:,.2f}"
    assert abs(recovery - 37.1) < 0.5, f"recovery rate drifted: {recovery:.2f}%"
