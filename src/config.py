"""
Central configuration for RecoverIQ.

Everything the whole system agrees on lives here: the recovery actions and
their costs, the failure taxonomy, budget, and the global random seed. Keeping
it in one place means the bandit, the baselines, and the environment can never
silently disagree about "what action 3 is".
"""

# ----------------------------------------------------------------------------
# Recovery actions (the bandit's "arms")
# ----------------------------------------------------------------------------
# Each action is something we can do to try to recover a failed payment.
# `cost` is what it costs us to *attempt* the action (SMS fee, gateway retry
# fee, discount we eat, human agent time, etc.), in the same currency units as
# payment amounts (INR here). Cost is charged whether or not we recover.
ACTIONS = [
    {"id": 0, "name": "no_action",        "cost": 0.0},
    {"id": 1, "name": "retry_now",        "cost": 2.0},
    {"id": 2, "name": "retry_smart_delay","cost": 3.0},
    {"id": 3, "name": "sms_nudge",        "cost": 5.0},
    {"id": 4, "name": "email_nudge",      "cost": 1.5},
    {"id": 5, "name": "offer_discount",   "cost": 40.0},
    {"id": 6, "name": "human_outreach",   "cost": 90.0},
]

N_ACTIONS = len(ACTIONS)
ACTION_NAMES = [a["name"] for a in ACTIONS]
ACTION_COSTS = [a["cost"] for a in ACTIONS]

# ----------------------------------------------------------------------------
# Failure taxonomy
# ----------------------------------------------------------------------------
# Why a payment failed. This is the single most important piece of context:
# different failure reasons respond to completely different recovery actions.
# e.g. "insufficient_funds" responds to a smart-delayed retry + nudge, whereas
# "expired_card" needs the customer to actually do something (nudge / outreach).
FAILURE_TYPES = [
    "insufficient_funds",
    "expired_card",
    "do_not_honor",
    "network_error",
    "risk_block",
    "invalid_cvv",
    "bank_downtime",
]
N_FAILURE_TYPES = len(FAILURE_TYPES)

CUSTOMER_SEGMENTS = ["new", "returning", "vip"]
PAYMENT_METHODS = ["card", "upi", "netbanking", "wallet"]

# ----------------------------------------------------------------------------
# Budget
# ----------------------------------------------------------------------------
# The total we are allowed to spend on recovery attempts across the whole run.
# This is the constraint that makes the problem interesting: a policy can't just
# fire "human_outreach" at everything. Every policy in the evaluation is given
# the *same* budget so comparisons are fair.
TOTAL_BUDGET = 25_000.0

# ----------------------------------------------------------------------------
# Data / experiment sizing
# ----------------------------------------------------------------------------
N_EVENTS = 5_000
GLOBAL_SEED = 42

# ----------------------------------------------------------------------------
# Feature spec (built in features.py). Declared here so everyone agrees on the
# input dimensionality of the contextual bandit.
# ----------------------------------------------------------------------------
# amount (log-scaled), retry_count, hour_sin, hour_cos,
# one-hot failure type, one-hot segment, one-hot method, bias term
FEATURE_DIM = 4 + N_FAILURE_TYPES + len(CUSTOMER_SEGMENTS) + len(PAYMENT_METHODS) + 1
