"""Tests for the AI Explainer (src/explainer.py)."""
import numpy as np

from src import config, features, explainer
from src.bandit import ThompsonSamplingBandit

HUMAN = config.ACTION_NAMES.index("human_outreach")
NO_ACTION = config.ACTION_NAMES.index("no_action")


def _bandit():
    return ThompsonSamplingBandit(seed=42, budget=config.TOTAL_BUDGET, horizon=5000)


def _ctx(ft="insufficient_funds", amount=1800.0, seg="returning", method="card", retries=1):
    return {"failure_type": ft, "amount": amount, "customer_segment": seg,
            "payment_method": method, "retry_count": retries}


def test_action_scores_shapes_and_formula():
    b = _bandit()
    x = features.to_features("network_error", 500.0, 0, 12, "new", "upi")
    s = explainer.action_scores(b, x, 500.0)
    assert s["probs"].shape == (config.N_ACTIONS,)
    assert (s["probs"] >= 0).all() and (s["probs"] <= 1).all()
    # priced_value = p*amount - (1+lam)*cost
    expected = s["probs"] * 500.0 - (1.0 + s["lam"]) * s["costs"]
    np.testing.assert_allclose(s["priced_value"], expected)


def test_explanation_is_deterministic_offline():
    b = _bandit()
    x = features.to_features("expired_card", 8000.0, 0, 20, "vip", "card")
    t1 = explainer.explain_decision(b, x, _ctx("expired_card", 8000.0, "vip"),
                                    HUMAN, use_llm=False)["text"]
    t2 = explainer.explain_decision(b, x, _ctx("expired_card", 8000.0, "vip"),
                                    HUMAN, use_llm=False)["text"]
    assert t1 == t2
    assert isinstance(t1, str) and len(t1) > 40


def test_explanation_reports_chosen_action_and_grounded_numbers():
    b = _bandit()
    amount = 8000.0
    x = features.to_features("expired_card", amount, 0, 20, "vip", "card")
    facts = explainer.explain_decision(b, x, _ctx("expired_card", amount, "vip"),
                                       HUMAN, use_llm=False)
    assert facts["chosen_action"] == "human_outreach"
    # The probability quoted is exactly the model's posterior mean (no invention).
    s = explainer.action_scores(b, x, amount)
    assert np.isclose(facts["chosen_prob"], s["probs"][HUMAN])
    assert np.isclose(facts["chosen_expected_net"], s["raw_value"][HUMAN])
    assert "human outreach" in facts["text"]


def test_no_action_branch_reads_naturally():
    b = _bandit()
    x = features.to_features("risk_block", 60.0, 0, 3, "new", "card")
    facts = explainer.explain_decision(b, x, _ctx("risk_block", 60.0, "new"),
                                       NO_ACTION, use_llm=False)
    assert facts["chosen_action"] == "no_action"
    assert "spend nothing" in facts["text"] or "hold off" in facts["text"]


def test_rank_is_consistent_with_priced_value():
    b = _bandit()
    amount = 2000.0
    x = features.to_features("do_not_honor", amount, 1, 10, "returning", "upi")
    s = explainer.action_scores(b, x, amount)
    top = int(s["priced_value"].argmax())
    facts = explainer.explain_decision(b, x, _ctx("do_not_honor", amount), top,
                                       use_llm=False)
    assert facts["chosen_rank"] == 1
    assert facts["best_action"] == config.ACTION_NAMES[top]
