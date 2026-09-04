"""
Tests for the agentic execution layer (src/agent_messaging.py,
src/agent_timing.py, src/agent.py).

These cover the layer's own contract only. The existing suite already locks in
the bandit, environment, evaluation and safety behaviour, and this layer does
not modify any of it.
"""
import json

import numpy as np
import pytest

from src import config, data, features
from src import agent_messaging as msg
from src import agent_timing as timing
from src import agent as agent_mod
from src.agent import RecoveryAgent, TOOLS, TOOL_SPECS
from src.bandit import ThompsonSamplingBandit
from src.environment import RecoveryEnvironment
from src.safety import AuditTrail, SafetyConfig, SafetyGuard

SLOTS = dict(amount="1,000", merchant="Acme Store",
             link="https://rzp.io/i/abc", last4="4242")


# ===========================================================================
# agent_messaging
# ===========================================================================
def test_every_failure_type_maps_to_a_family():
    """A new failure type in config must not silently lose its messaging."""
    assert set(msg.FAMILY_OF_FAILURE) == set(config.FAILURE_TYPES)


def test_template_ids_are_unique():
    ids = [t.template_id for t in msg.TEMPLATES]
    assert len(ids) == len(set(ids))


def test_every_template_renders_with_the_standard_slots():
    """No template may reference a slot the composer does not supply."""
    for t in msg.TEMPLATES:
        body = t.render(**SLOTS)
        assert "{" not in body and "}" not in body, t.template_id
        assert body.strip()


def test_pick_language_is_deterministic_and_valid():
    for cid in ("C000001", "C000042", "C001234"):
        first = msg.pick_language(cid)
        assert first in msg.LANGUAGES
        assert msg.pick_language(cid) == first     # stable across calls


def test_language_distribution_uses_all_three():
    langs = {msg.pick_language(f"C{i:06d}") for i in range(200)}
    assert langs == set(msg.LANGUAGES)


def test_get_template_falls_back_to_english():
    """Hindi has no email template; the resolver must degrade, not raise."""
    t = msg.get_template("needs_funds", "hi-Latn", "email")
    assert t.language == "en" and t.channel == "email"


def test_compose_substitutes_slots_for_every_failure_type():
    for failure in config.FAILURE_TYPES:
        out = msg.compose(failure_type=failure, channel="sms",
                          customer_id="C000007", amount=2500.0,
                          link="https://rzp.io/i/xyz")
        assert "2,500" in out["body"]
        assert "https://rzp.io/i/xyz" in out["body"]
        assert out["template_id"] in {t.template_id for t in msg.TEMPLATES}
        assert out["family"] == msg.FAMILY_OF_FAILURE[failure]


def test_compose_respects_an_explicit_language():
    out = msg.compose(failure_type="insufficient_funds", channel="sms",
                      customer_id="C000007", amount=100.0, language="hi-Latn")
    assert out["language"] == "hi-Latn"


def test_romanized_templates_do_not_actually_use_devanagari():
    """
    The `hi-Latn` tag claims Latin script, so it had better be Latin script.
    A Devanagari codepoint would also silently flip the SMS from GSM-7 (160
    chars) to UCS-2 (70), turning a one-part message into three billable parts.
    """
    devanagari = range(0x0900, 0x0980)
    for t in msg.TEMPLATES:
        if t.language in ("hi-Latn", "hinglish", "en"):
            assert not any(ord(c) in devanagari for c in t.body), t.template_id


def test_sms_templates_fit_a_single_gsm7_segment():
    """An SMS that silently splits costs 2-3x per send."""
    for t in msg.TEMPLATES:
        if t.channel != "sms":
            continue
        body = t.render(**SLOTS)
        assert len(body) <= 160, (t.template_id, len(body))


def test_card_failures_on_non_card_methods_use_neutral_wording():
    """A UPI customer must not be told to update a card they never used."""
    for method in ("upi", "netbanking", "wallet"):
        out = msg.compose(failure_type="expired_card", channel="sms",
                          customer_id="C000007", amount=100.0,
                          payment_method=method, last4="5672")
        assert out["family"] == "needs_instrument_update"
        assert "5672" not in out["body"]
        assert "card" not in out["body"].lower()

    out = msg.compose(failure_type="expired_card", channel="sms",
                      customer_id="C000007", amount=100.0,
                      payment_method="card", last4="5672", language="en")
    assert out["family"] == "needs_card_update"
    assert "5672" in out["body"]


def test_family_for_only_reroutes_card_failures():
    """Non-card failure types must be unaffected by the payment method."""
    for failure in config.FAILURE_TYPES:
        if failure in ("expired_card", "invalid_cvv"):
            continue
        assert (msg.family_for(failure, "upi")
                == msg.family_for(failure, "card")
                == msg.FAMILY_OF_FAILURE[failure])


def test_every_family_has_a_template_for_every_channel_and_language():
    families = {msg.family_for(f, m)
                for f in config.FAILURE_TYPES
                for m in config.PAYMENT_METHODS}
    channels = {"sms", "whatsapp", "email", "voice_script"}
    for family in families:
        for language in msg.LANGUAGES:
            for channel in channels:
                t = msg.get_template(family, language, channel)
                assert t.family == family, (family, language, channel)


# ===========================================================================
# agent_timing
# ===========================================================================
@pytest.mark.parametrize("hour,quiet", [(0, True), (2, True), (8, True),
                                        (9, False), (12, False), (20, False),
                                        (21, True), (23, True)])
def test_quiet_hours_window(hour, quiet):
    assert timing.in_quiet_hours(hour) is quiet


def test_contactable_wait_is_zero_in_daytime_and_lands_civilly():
    assert timing.hours_until_contactable(12) == 0
    # 23:00 -> next morning at CONTACT_RESUME_HOUR
    wait = timing.hours_until_contactable(23)
    assert wait > 0
    assert timing.at_hour(23, wait) == timing.CONTACT_RESUME_HOUR
    # 02:00 -> later the same morning
    wait = timing.hours_until_contactable(2)
    assert timing.at_hour(2, wait) == timing.CONTACT_RESUME_HOUR


def test_contact_action_in_quiet_hours_is_deferred_not_dropped():
    d = timing.schedule(action="sms_nudge", failure_type="expired_card",
                        hour_of_day=23, day_of_month=15)
    assert d.deferred_for_quiet_hours is True
    assert d.delay_hours > 0
    assert d.strategy == "quiet_hours_defer"


def test_contact_action_in_daytime_fires_now():
    d = timing.schedule(action="sms_nudge", failure_type="expired_card",
                        hour_of_day=14, day_of_month=15)
    assert d.delay_hours == 0 and d.deferred_for_quiet_hours is False


def test_insufficient_funds_waits_for_payday_when_it_is_close():
    d = timing.schedule(action="retry_smart_delay",
                        failure_type="insufficient_funds",
                        hour_of_day=10, day_of_month=28)
    assert d.strategy == "payday_wait"
    assert d.delay_hours >= 24                      # genuinely waits days
    assert "payday" in d.rationale


def test_insufficient_funds_does_not_hold_the_receivable_for_weeks():
    """Mid-month, payday is too far away to be worth waiting for."""
    d = timing.schedule(action="retry_smart_delay",
                        failure_type="insufficient_funds",
                        hour_of_day=10, day_of_month=10)
    assert d.strategy == "standard_delay"
    assert d.delay_hours == timing.STANDARD_DELAY_HOURS


def test_just_after_payday_retries_soon():
    d = timing.schedule(action="retry_smart_delay",
                        failure_type="insufficient_funds",
                        hour_of_day=10, day_of_month=2)
    assert d.strategy == "post_payday"
    assert d.delay_hours == timing.POST_PAYDAY_WAIT_HOURS


def test_bank_downtime_backs_off():
    d = timing.schedule(action="retry_now", failure_type="bank_downtime",
                        hour_of_day=10, day_of_month=15)
    assert d.strategy == "downtime_backoff"
    assert d.delay_hours == timing.BANK_DOWNTIME_WAIT_HOURS


def test_futile_retry_is_flagged():
    """No retry can fix an expired card; the layer must say so."""
    for failure in ("expired_card", "invalid_cvv"):
        d = timing.schedule(action="retry_now", failure_type=failure,
                            hour_of_day=10, day_of_month=15)
        assert d.retry_is_futile is True
    d = timing.schedule(action="retry_now", failure_type="network_error",
                        hour_of_day=10, day_of_month=15)
    assert d.retry_is_futile is False


def test_days_until_payday_wraps_the_month():
    assert timing.days_until_payday(1) == 0
    assert timing.days_until_payday(timing.DAYS_IN_MONTH) == 1


def test_assign_day_of_month_is_deterministic_and_in_range():
    days = [timing.assign_day_of_month(i) for i in range(300)]
    assert all(1 <= d <= timing.DAYS_IN_MONTH for d in days)
    assert days == [timing.assign_day_of_month(i) for i in range(300)]
    assert len(set(days)) > 1                       # not a constant


def test_schedule_covers_every_action_and_failure_type():
    for action in config.ACTION_NAMES:
        for failure in config.FAILURE_TYPES:
            d = timing.schedule(action=action, failure_type=failure,
                                hour_of_day=13, day_of_month=15)
            assert d.delay_hours >= 0
            assert d.strategy and d.rationale


# ===========================================================================
# agent — tools
# ===========================================================================
def test_every_tool_result_is_marked_simulated():
    """The whole point: nobody can mistake this for a live integration."""
    calls = {
        "create_payment_link": dict(event_id=1, customer_id="C1", amount=500.0),
        "send_sms": dict(customer_id="C1", template_id="T", body="hi"),
        "send_whatsapp": dict(customer_id="C1", template_id="T", body="hi"),
        "send_email": dict(customer_id="C1", template_id="T", body="hi"),
        "schedule_retry": dict(event_id=1, delay_hours=3, at_hour=11,
                               strategy="s", reason="r"),
        "apply_discount": dict(event_id=1, amount=500.0, discount=40.0),
        "escalate_to_human": dict(event_id=1, customer_id="C1",
                                  script_template_id="T", script="s"),
        "no_op": dict(event_id=1, reason="r"),
    }
    assert set(calls) == set(TOOLS), "a tool was added without a test"
    for name, kwargs in calls.items():
        result = TOOLS[name](**kwargs)
        assert result["simulated"] is True, name
        assert result["ok"] is True, name


def test_tools_are_deterministic():
    a = TOOLS["create_payment_link"](event_id=7, customer_id="C9", amount=100.0)
    b = TOOLS["create_payment_link"](event_id=7, customer_id="C9", amount=100.0)
    assert a == b


def test_tool_specs_cover_every_tool():
    assert {s["name"] for s in TOOL_SPECS} == set(TOOLS)
    assert all(s["description"] for s in TOOL_SPECS)


def test_no_real_contact_details_leak():
    """Adapters must synthesize masked, unusable placeholders."""
    sms = TOOLS["send_sms"](customer_id="C000001", template_id="T", body="hi")
    email = TOOLS["send_email"](customer_id="C000001", template_id="T", body="hi")
    assert "X" in sms["to"]
    assert email["to"].endswith(".invalid")


def test_discount_face_value_matches_the_priced_action_cost():
    """A discount the ledger did not account for would be a hidden spend."""
    idx = config.ACTION_NAMES.index("offer_discount")
    assert agent_mod.DISCOUNT_RUPEES == pytest.approx(config.ACTION_COSTS[idx])


# ===========================================================================
# agent — end to end
# ===========================================================================
def _tiny_setup(n=60, seed=11, suppression=None, budget=2000.0):
    events = data.generate_events(n, seed=seed)
    X = features.build_feature_matrix(events)
    env = RecoveryEnvironment(events, seed=seed)
    policy = ThompsonSamplingBandit(seed=seed, budget=budget, horizon=n)
    guard = SafetyGuard(SafetyConfig(suppression_list=suppression or set()))
    agent = RecoveryAgent(policy=policy, guard=guard, env=env, X=X,
                          events_df=events, budget=budget, audit=AuditTrail())
    return agent, events


def test_agent_handles_a_shift_and_records_every_step():
    agent, events = _tiny_setup()
    for i in range(len(events)):
        agent.handle(i)

    assert len(agent.decisions) == len(events)
    expected_steps = ["OBSERVE", "DECIDE", "GUARDRAIL", "SCHEDULE",
                      "COMPOSE", "EXECUTE", "OUTCOME"]
    for d in agent.decisions:
        assert [s.step for s in d.steps] == expected_steps
        assert d.final_action in config.ACTION_NAMES
        assert len(d.tool_calls) >= 1               # always does *something*


def test_agent_never_exceeds_its_budget():
    agent, events = _tiny_setup(budget=50.0)
    for i in range(len(events)):
        agent.handle(i)
    assert agent.spent <= 50.0 + 1e-9


def test_agent_audit_chain_verifies():
    agent, events = _tiny_setup()
    for i in range(len(events)):
        agent.handle(i)
    assert agent.audit.verify() is True
    assert len(agent.audit.rows) == len(events)


def test_agent_audit_chain_detects_tampering():
    agent, events = _tiny_setup(n=20)
    for i in range(len(events)):
        agent.handle(i)
    assert agent.audit.verify() is True
    agent.audit.rows[5]["amount"] = "999999.00"     # rewrite history
    assert agent.audit.verify() is False


def test_guardrail_blocks_contact_for_suppressed_customers():
    """The agent must refuse to contact anyone on the do-not-contact list."""
    events = data.generate_events(200, seed=5)
    everyone = set(events["customer_id"].astype(str))
    agent, events = _tiny_setup(n=200, seed=5, suppression=everyone)
    for i in range(len(events)):
        agent.handle(i)

    contact = {"sms_nudge", "email_nudge", "human_outreach"}
    assert not any(d.final_action in contact for d in agent.decisions)
    blocked = [d for d in agent.decisions
               if "customer_on_do_not_contact_list" in d.safety_rules]
    assert blocked, "expected at least one suppression override"
    for d in blocked:
        assert d.overridden is True
        assert d.proposed_action in contact
        assert d.final_action not in contact


def test_messages_only_ever_use_registered_templates():
    """
    The agent must not be able to originate outbound text. Every message body
    has to be reproducible by re-rendering its own registered template with the
    slots the composer used.
    """
    agent, events = _tiny_setup(n=150, seed=3)
    for i in range(len(events)):
        agent.handle(i)
    registered = {t.template_id: t for t in msg.TEMPLATES}
    sent = [(d, d.message) for d in agent.decisions if d.message]
    assert sent, "expected some outbound messages in the shift"

    for d, m in sent:
        assert m["template_id"] in registered
        assert "{" not in m["body"] and "}" not in m["body"]
        # Re-render from the registry and require an exact match.
        payable = (d.amount - agent_mod.DISCOUNT_RUPEES
                   if d.final_action == "offer_discount" else d.amount)
        rebuilt = msg.compose(
            failure_type=d.failure_type,
            channel=agent_mod.CHANNEL_OF_ACTION[d.final_action],
            customer_id=d.customer_id, amount=payable,
            payment_method=d.payment_method,
            merchant=agent.merchant,
            link=agent_mod.create_payment_link(
                event_id=d.event_id, customer_id=d.customer_id,
                amount=payable)["url"],
            last4=agent_mod._card_last4(d.customer_id))
        assert rebuilt["body"] == m["body"]
        assert rebuilt["template_id"] == m["template_id"]


def test_non_card_payments_never_get_card_wording():
    """
    The generator draws failure type and payment method independently, so a
    card failure can land on a UPI payment. Telling a UPI customer to update
    "the card ending 5672" would be plainly wrong.
    """
    agent, events = _tiny_setup(n=250, seed=8)
    for i in range(len(events)):
        agent.handle(i)
    for d in agent.decisions:
        if d.message and d.payment_method not in msg.CARD_METHODS:
            assert "card" not in d.message["body"].lower(), d.message["body"]


def test_only_message_bearing_actions_compose_text():
    agent, events = _tiny_setup(n=150, seed=4)
    for i in range(len(events)):
        agent.handle(i)
    for d in agent.decisions:
        has_channel = d.final_action in agent_mod.CHANNEL_OF_ACTION
        assert (d.message is not None) is has_channel, d.final_action


def test_decisions_are_json_serializable():
    """results/agent_trace.json must be writable without custom encoders."""
    agent, events = _tiny_setup(n=30)
    for i in range(len(events)):
        agent.handle(i)
    blob = json.dumps([d.to_dict() for d in agent.decisions])
    assert json.loads(blob)


def test_summary_totals_agree_with_the_decisions():
    agent, events = _tiny_setup(n=80)
    for i in range(len(events)):
        agent.handle(i)
    s = agent.summary()
    assert s["events"] == len(agent.decisions)
    assert s["recovered"] == sum(d.outcome["recovered"] for d in agent.decisions)
    assert s["tool_calls"] == sum(len(d.tool_calls) for d in agent.decisions)
    assert s["spent"] == pytest.approx(agent.spent, abs=0.01)
    assert s["audit_chain_valid"] is True


def test_agent_is_reproducible():
    """Same seed, same trace — a demo that shifts between takes is useless."""
    def run():
        agent, events = _tiny_setup(n=40, seed=21)
        for i in range(len(events)):
            agent.handle(i)
        return [(d.final_action, d.schedule["strategy"],
                 d.message["template_id"] if d.message else None)
                for d in agent.decisions]
    assert run() == run()


def test_agent_does_not_mutate_the_core_pipeline_numbers():
    """
    The canonical seed-42 evaluation must be byte-identical whether or not the
    agent layer has been imported and run. This is the guarantee that lets the
    new layer sit alongside the existing 44 tests.
    """
    from src.evaluation import run_policy

    def canonical():
        events = data.generate_events(500, seed=config.GLOBAL_SEED)
        X = features.build_feature_matrix(events)
        env = RecoveryEnvironment(events, seed=config.GLOBAL_SEED)
        policy = ThompsonSamplingBandit(seed=config.GLOBAL_SEED,
                                        budget=2500.0, horizon=500)
        return run_policy(policy, events, X, env, budget=2500.0)["net"].sum()

    before = canonical()
    agent, events = _tiny_setup(n=50, seed=99)
    for i in range(len(events)):
        agent.handle(i)
    assert canonical() == before
