"""Tests for the contextual Thompson Sampling bandit (src/bandit.py)."""
import numpy as np

from src import config, data, features
from src.bandit import ThompsonSamplingBandit


def _bandit(**kw):
    return ThompsonSamplingBandit(seed=42, **kw)


def test_posterior_shapes():
    b = _bandit()
    assert b.m.shape == (config.N_ACTIONS, config.FEATURE_DIM)
    assert b.q.shape == (config.N_ACTIONS, config.FEATURE_DIM)


def test_select_action_respects_affordable_set():
    b = _bandit()
    x = features.to_features("network_error", 500.0, 0, 12, "new", "card")
    affordable = [0, 1]  # only no_action + retry_now affordable
    for _ in range(50):
        a = b.select_action(x, 500.0, affordable)
        assert a in affordable


def test_update_changes_posterior_of_pulled_arm_only():
    b = _bandit()
    x = features.to_features("expired_card", 2000.0, 1, 10, "vip", "card")
    before_m = b.m.copy()
    before_q = b.q.copy()
    b.update(x, action=3, reward=1)
    assert not np.allclose(b.m[3], before_m[3])   # pulled arm moved
    assert not np.allclose(b.q[3], before_q[3])   # precision grew
    other = [a for a in range(config.N_ACTIONS) if a != 3]
    np.testing.assert_allclose(b.m[other], before_m[other])  # others untouched
    assert b.pulls[3] == 1


def test_precision_is_non_decreasing():
    b = _bandit()
    x = features.to_features("do_not_honor", 1500.0, 0, 9, "returning", "upi")
    q0 = b.q[2].copy()
    for r in (1, 0, 1, 1, 0):
        b.update(x, 2, r)
    assert (b.q[2] >= q0 - 1e-12).all()


def test_note_spend_raises_lambda_when_overspending():
    b = _bandit(budget=1000.0, horizon=1000)   # rho = 1.0 per event
    lam0 = b.lam
    for _ in range(100):
        b.note_spend(cost=90.0)   # way above rho -> price should climb
    assert b.lam > lam0
    assert b.lam <= b.lam_max


def test_note_spend_lowers_lambda_when_underspending():
    b = _bandit(budget=1000.0, horizon=1000, lam_init=5.0)
    for _ in range(200):
        b.note_spend(cost=0.0)    # spending nothing -> price should fall
    assert b.lam < 5.0
    assert b.lam >= 0.0


def test_learns_network_error_prefers_retry():
    # Train one bandit on repeated network-error events; it should learn that a
    # cheap retry recovers with high probability and score it well.
    b = _bandit()
    x = features.to_features("network_error", 500.0, 0, 12, "new", "upi")
    retry_now = config.ACTION_NAMES.index("retry_now")
    for _ in range(300):
        b.update(x, retry_now, reward=1)   # retry almost always works here
    probs = b.predict_prob_mean(x)
    assert probs[retry_now] > 0.5
