"""Tests for the ground-truth environment (src/environment.py)."""
import numpy as np

from src import config, data
from src.environment import RecoveryEnvironment


def _env(n=300, seed=42):
    df = data.generate_events(n, seed)
    return df, RecoveryEnvironment(df, seed)


def test_true_probabilities_are_valid():
    _, env = _env()
    assert env.P.shape == (env.n, config.N_ACTIONS)
    assert (env.P >= 0).all() and (env.P <= 1).all()


def test_simulate_is_reproducible_via_common_random_numbers():
    _, env = _env()
    a = env.simulate(10, 3)
    b = env.simulate(10, 3)
    assert a == b  # same event+action -> identical outcome (CRN)


def test_no_action_has_zero_cost_and_no_gross():
    _, env = _env()
    no_action = config.ACTION_NAMES.index("no_action")
    recovered, gross, cost, net = env.simulate(5, no_action)
    assert cost == 0.0
    # no_action never spends; net == gross (which is 0 unless a spontaneous recovery)
    assert net == gross


def test_expected_value_matches_formula():
    _, env = _env()
    i, a = 7, 2
    expected = env.true_prob(i, a) * env.amounts[i] - config.ACTION_COSTS[a]
    assert np.isclose(env.expected_value(i, a), expected)


def test_oracle_is_argmax_of_value():
    _, env = _env()
    a, v = env.oracle(3)
    assert a == int(env.value[3].argmax())
    assert np.isclose(v, float(env.value[3].max()))


def test_domain_structure_network_error_favors_retry():
    # Network errors are transient: a plain retry should beat doing nothing.
    df = data.generate_events(1, seed=1)
    df.loc[0, "failure_type"] = "network_error"
    env = RecoveryEnvironment(df, seed=1)
    retry_now = config.ACTION_NAMES.index("retry_now")
    no_action = config.ACTION_NAMES.index("no_action")
    assert env.true_prob(0, retry_now) > env.true_prob(0, no_action)
