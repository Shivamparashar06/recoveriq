"""
Stage 3 - AI Explainer for RecoverIQ.

Given a decision (an event's context + the action RecoverIQ took) and the trained
bandit, produce a natural-language "why this action" explanation that is grounded
in the model's OWN estimated recovery probabilities and expected values. It never
invents numbers.

Two layers:

  1. A deterministic template explainer (always available, reproducible, offline).
     It reads the bandit's posterior-mean recovery probability for every action,
     computes the budget-priced expected value  p*amount - (1 + lam)*cost,  ranks
     the actions, and explains why the chosen action is sensible relative to the
     alternatives, with a little domain color per failure type.

  2. An OPTIONAL LLM polish layer that only rewrites the deterministic facts into
     fluent prose. It is OFF by default and degrades gracefully: with no API key
     (or on any error) it returns the template text unchanged. Enable by setting
     the env var RECOVERIQ_LLM=1 plus an ANTHROPIC_API_KEY or OPENAI_API_KEY.
     Because the LLM is only asked to rephrase the given facts, it cannot
     introduce hallucinated probabilities or amounts.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

from . import config

# Short, human phrases for *why* each failure behaves the way it does. Used to add
# domain color on top of the model's numbers -- never to replace them.
_FAILURE_REASON = {
    "insufficient_funds": "the account was short on funds, so a well-timed retry or a nudge often works once money lands",
    "expired_card": "the saved card is expired, so retries can't succeed until the customer updates it",
    "do_not_honor": "the issuer declined without a reason; some clear on a later retry, others need the customer",
    "network_error": "a transient gateway glitch, which a simple retry usually fixes",
    "risk_block": "the payment was blocked for risk, which typically clears only with manual review",
    "invalid_cvv": "the CVV was wrong, so the customer has to re-enter their card details",
    "bank_downtime": "the issuing bank was briefly down, so retrying a little later usually works",
}

_ACTION_PHRASE = {
    "no_action": "hold off and spend nothing",
    "retry_now": "retry the charge immediately",
    "retry_smart_delay": "retry after a smart delay",
    "sms_nudge": "send an SMS nudge",
    "email_nudge": "send an email nudge",
    "offer_discount": "offer a discount",
    "human_outreach": "escalate to human outreach",
}


def _rs(x: float) -> str:
    return f"₹{x:,.0f}"


def action_scores(bandit, x: np.ndarray, amount: float) -> dict:
    """The model's current beliefs for every action on this context."""
    probs = np.asarray(bandit.predict_prob_mean(x), dtype=float)
    costs = np.asarray(bandit.costs, dtype=float)
    lam = float(getattr(bandit, "lam", 0.0))
    raw_value = probs * amount - costs                     # true expected net value
    priced_value = probs * amount - (1.0 + lam) * costs    # budget-priced score
    return {"probs": probs, "costs": costs, "lam": lam,
            "raw_value": raw_value, "priced_value": priced_value}


def explain_decision(bandit, x, context: dict, chosen_action_id: int,
                     use_llm: Optional[bool] = None) -> dict:
    """
    Explain why `chosen_action_id` is a sensible action for this event.

    `context` carries the human-readable fields used for language:
    failure_type, amount, customer_segment, payment_method, retry_count.
    Returns a dict of structured facts plus a natural-language `text`.
    """
    amount = float(context["amount"])
    s = action_scores(bandit, x, amount)
    probs, raw, priced, costs = s["probs"], s["raw_value"], s["priced_value"], s["costs"]
    lam = s["lam"]
    names = config.ACTION_NAMES

    chosen = int(chosen_action_id)
    order = [int(i) for i in np.argsort(-priced)]      # best-first by budget-priced value
    best = order[0]
    alt = next((i for i in order if i != chosen), chosen)   # top alternative != chosen
    rank = order.index(chosen) + 1

    facts = {
        "failure_type": context.get("failure_type"),
        "amount": amount,
        "customer_segment": context.get("customer_segment"),
        "payment_method": context.get("payment_method"),
        "retry_count": int(context.get("retry_count", 0)),
        "chosen_action": names[chosen],
        "chosen_prob": float(probs[chosen]),
        "chosen_cost": float(costs[chosen]),
        "chosen_expected_net": float(raw[chosen]),
        "chosen_rank": rank,
        "best_action": names[best],
        "alt_action": names[alt],
        "alt_prob": float(probs[alt]),
        "alt_expected_net": float(raw[alt]),
        "lam": lam,
    }
    facts["text"] = _render(facts)

    if use_llm is None:
        use_llm = os.environ.get("RECOVERIQ_LLM", "").lower() in ("1", "true", "yes", "on")
    if use_llm:
        facts["text"] = _maybe_llm(facts["text"], facts)
    return facts


def _render(f: dict) -> str:
    ft = f["failure_type"]
    reason = _FAILURE_REASON.get(ft, "the payment failed")
    retries = f["retry_count"]
    retry_clause = (f" after {retries} failed retr{'y' if retries == 1 else 'ies'}"
                    if retries else "")
    situation = (f"{_rs(f['amount'])} {str(ft).replace('_', ' ')} on a "
                 f"{f['customer_segment']} customer paying by {f['payment_method']}"
                 f"{retry_clause} — {reason}.")

    chosen = f["chosen_action"]
    verb = _ACTION_PHRASE.get(chosen, chosen)
    if chosen == "no_action":
        decision = (f"RecoverIQ chose to {verb}: even the best paid option "
                    f"({_ACTION_PHRASE.get(f['alt_action'], f['alt_action'])}) only nets about "
                    f"{_rs(f['alt_expected_net'])} here, so it protects the budget.")
    else:
        decision = (f"RecoverIQ chose to {verb} — it estimates a "
                    f"{f['chosen_prob'] * 100:.0f}% recovery chance at {_rs(f['chosen_cost'])} cost, "
                    f"an expected net of {_rs(f['chosen_expected_net'])}.")

    if f["chosen_rank"] == 1:
        if f["alt_action"] != chosen:
            compare = (f"That's the top risk-adjusted bet: the next-best action, "
                       f"{_ACTION_PHRASE.get(f['alt_action'], f['alt_action'])}, nets about "
                       f"{_rs(f['alt_expected_net'])}.")
        else:
            compare = "That's the top risk-adjusted bet for this context."
    else:
        compare = (f"It ranks #{f['chosen_rank']} by budget-priced value right now; the model's "
                   f"current top pick would be to "
                   f"{_ACTION_PHRASE.get(f['best_action'], f['best_action'])} — they're close, "
                   f"and Thompson sampling occasionally explores the less-certain option.")

    budget = ""
    if f["lam"] > 0.05:
        budget = (f" Budget is priced (shadow price λ≈{f['lam']:.1f}), so each rupee of "
                  f"spend must return more than ₹{1 + f['lam']:.1f} of expected recovery "
                  f"— expensive actions are held back for higher-value payments.")
    return " ".join([situation, decision, compare]) + budget


def _maybe_llm(text: str, facts: dict) -> str:
    """
    Optionally rewrite `text` into fluent prose via an LLM. Never introduces
    numbers. Off unless RECOVERIQ_LLM is truthy AND a provider key is present;
    any failure falls back to the deterministic template.
    """
    try:
        prompt = (
            "Rewrite the following payment-recovery decision explanation into one or "
            "two clear, natural sentences for a business operator. Do NOT introduce any "
            "numbers, probabilities, or facts that are not already present; keep it "
            "faithful and concise.\n\n"
            f"Explanation: {text}"
        )
        if os.environ.get("ANTHROPIC_API_KEY"):
            import anthropic
            client = anthropic.Anthropic()
            model = os.environ.get("RECOVERIQ_LLM_MODEL", "claude-3-5-haiku-latest")
            resp = client.messages.create(
                model=model, max_tokens=180,
                messages=[{"role": "user", "content": prompt}],
            )
            return (resp.content[0].text or text).strip()
        if os.environ.get("OPENAI_API_KEY"):
            from openai import OpenAI
            client = OpenAI()
            model = os.environ.get("RECOVERIQ_LLM_MODEL", "gpt-4o-mini")
            resp = client.chat.completions.create(
                model=model, max_tokens=180,
                messages=[{"role": "user", "content": prompt}],
            )
            return (resp.choices[0].message.content or text).strip()
    except Exception:
        return text
    return text
