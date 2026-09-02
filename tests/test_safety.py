"""Tests for safety guardrails + the tamper-evident audit trail (src/safety.py)."""
import numpy as np
import pandas as pd

from src import config, data, features
from src.environment import RecoveryEnvironment
from src.bandit import ThompsonSamplingBandit
from src.safety import (SafetyConfig, SafetyGuard, AuditTrail, run_with_safety,
                        CONTACT_ACTIONS)

HUMAN = config.ACTION_NAMES.index("human_outreach")
DISCOUNT = config.ACTION_NAMES.index("offer_discount")
SMS = config.ACTION_NAMES.index("sms_nudge")
NO_ACTION = config.ACTION_NAMES.index("no_action")


def test_no_action_is_never_disallowed():
    guard = SafetyGuard(SafetyConfig())
    assert guard.reasons_for(NO_ACTION, amount=10.0, customer_id="C1") == []
    assert NO_ACTION not in guard.disallowed(amount=10.0, customer_id="C1")


def test_cost_fraction_floor_blocks_expensive_on_small_amount():
    guard = SafetyGuard(SafetyConfig())
    # ₹90 human outreach on a ₹150 charge exceeds the 50% cost floor.
    reasons = guard.reasons_for(HUMAN, amount=150.0, customer_id="C1")
    assert "cost_exceeds_amount_fraction" in reasons


def test_min_amount_gates():
    guard = SafetyGuard(SafetyConfig(human_min_amount=1500.0, discount_min_amount=500.0))
    assert "below_min_amount_for_human" in guard.reasons_for(HUMAN, 1000.0, "C1")
    assert "below_min_amount_for_discount" in guard.reasons_for(DISCOUNT, 300.0, "C1")


def test_do_not_contact_list_blocks_contact_actions():
    guard = SafetyGuard(SafetyConfig(suppression_list={"C9"}))
    # High amount so amount gates don't fire; the suppression must still block.
    assert "customer_on_do_not_contact_list" in guard.reasons_for(SMS, 5000.0, "C9")
    assert guard.reasons_for(SMS, 5000.0, "C1") == []


def test_contact_frequency_cap():
    guard = SafetyGuard(SafetyConfig(max_contacts_per_customer=2))
    for _ in range(2):
        guard.commit(SMS, "C1")
    assert "contact_frequency_cap_reached" in guard.reasons_for(SMS, 5000.0, "C1")


def test_global_volume_caps():
    guard = SafetyGuard(SafetyConfig(max_human_outreach=1, max_discount=1))
    guard.commit(HUMAN, "C1")
    guard.commit(DISCOUNT, "C2")
    assert "human_outreach_cap_reached" in guard.reasons_for(HUMAN, 9000.0, "C3")
    assert "discount_cap_reached" in guard.reasons_for(DISCOUNT, 9000.0, "C4")


def test_audit_chain_verifies_and_detects_tampering():
    audit = AuditTrail()
    for i in range(20):
        audit.record(event_id=i, customer_id=f"C{i}", failure_type="network_error",
                     amount=100.0 + i, action="retry_now", cost=2.0, recovered=1,
                     net=98.0 + i, overridden=False, rules=[])
    assert audit.verify() is True
    # Tamper with a past row -> chain must break.
    audit.rows[5]["amount"] = "999999.00"
    assert audit.verify() is False


def test_audit_chain_survives_csv_roundtrip(tmp_path):
    audit = AuditTrail()
    for i in range(50):
        audit.record(event_id=i, customer_id=f"C{i%7}", failure_type="risk_block",
                     amount=1234.56, action="human_outreach", cost=90.0,
                     recovered=i % 2, net=(1234.56 if i % 2 else 0.0) - 90.0,
                     overridden=bool(i % 3), rules=["x"] if i % 3 else [])
    path = tmp_path / "audit.csv"
    audit.to_frame().to_csv(path, index=False)
    assert AuditTrail.verify_csv(str(path)) is True


def test_run_with_safety_overrides_and_stays_in_budget():
    df = data.generate_events(800, config.GLOBAL_SEED)
    X = features.build_feature_matrix(df)
    env = RecoveryEnvironment(df, config.GLOBAL_SEED)
    guard = SafetyGuard(SafetyConfig(suppression_list={df["customer_id"].iloc[0]}))
    bandit = ThompsonSamplingBandit(seed=42, budget=config.TOTAL_BUDGET, horizon=len(df))
    log, overrides, audit = run_with_safety(bandit, guard, df, X, env,
                                            config.TOTAL_BUDGET)
    assert len(log) == len(df)
    assert {"overridden", "proposed_action", "safety_rules", "customer_id"}.issubset(log.columns)
    assert log["cost"].sum() <= config.TOTAL_BUDGET + 1e-6
    # Every override must actually differ from what was proposed and cite a rule.
    for _, r in overrides.iterrows():
        assert r["action"] != r["proposed_action"]
        assert str(r["safety_rules"]) != ""
    assert audit.verify() is True
    assert len(audit.rows) == len(df)
