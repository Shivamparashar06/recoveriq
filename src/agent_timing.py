"""
Agent layer — *when* to act.

The bandit in ``src/bandit.py`` decides **what** action to take. It does not
decide when, because the event stream has no calendar: it carries
``hour_of_day`` but no day of month. That gap is exactly where a lot of real
recovery value sits, so this module owns timing as a separate, explicit concern.

Three rules, in order of how much they matter:

1. **Payday awareness (the big one).** ``insufficient_funds`` is not a permanent
   condition — it is a *cash-flow* condition. In India salaries land on or
   around the 1st, so a retry attempted on the 28th is fighting an empty account
   while the same retry on the 1st is not. If payday is close, we wait for it;
   if it is three weeks out, we do not hold the receivable hostage and fall back
   to the standard delay.

2. **Quiet hours.** No outbound contact between 21:00 and 09:00. Messaging
   someone at 2am is both a bad conversion bet and a good way to get reported.
   A contact action that lands in quiet hours is *deferred*, never dropped.

3. **Downtime backoff.** ``bank_downtime`` means the issuer is down. Retrying
   immediately burns an attempt on a guaranteed failure; a few hours later the
   window has usually cleared.

There is also an honesty check the bandit cannot express: for
``expired_card`` / ``invalid_cvv`` **no retry can ever succeed** until the
customer updates the instrument. We flag that rather than silently scheduling a
doomed retry.

Assumptions are stated, not hidden
----------------------------------
* Payday is modelled as the 1st of the month; ``DAYS_IN_MONTH = 30``.
* The calendar day is *derived* here (see ``assign_day_of_month``) rather than
  added to ``src/data.py`` — touching the generator would change the canonical
  seed-42 numbers the whole project is validated against. The agent layer adds
  its own calendar and leaves the core untouched.
* These are hand-set rules, **not** a learned timing model. A learned version is
  the obvious next step; calling a rule a model would be dishonest.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, asdict

# ---------------------------------------------------------------------------
# Tunables (all explicit, all defensible)
# ---------------------------------------------------------------------------
QUIET_START_HOUR = 21          # 21:00 onwards: no outbound contact
QUIET_END_HOUR = 9             # ...until 09:00
CONTACT_RESUME_HOUR = 10       # when deferred, send at a civil hour

PAYDAY_DAY = 1                 # salaries assumed to land on the 1st
DAYS_IN_MONTH = 30
MAX_PAYDAY_WAIT_DAYS = 5       # beyond this, waiting costs more than it gains
PAYDAY_RETRY_HOUR = 11         # after salary has cleared into the account
POST_PAYDAY_GRACE_DAYS = 3     # 1st-3rd: money is already in, retry soon
POST_PAYDAY_WAIT_HOURS = 6

BANK_DOWNTIME_WAIT_HOURS = 3
NETWORK_ERROR_WAIT_HOURS = 1
STANDARD_DELAY_HOURS = 24

RETRY_ACTIONS = frozenset({"retry_now", "retry_smart_delay"})
CONTACT_ACTIONS = frozenset({"sms_nudge", "email_nudge", "human_outreach"})
FUTILE_RETRY_FAILURES = frozenset({"expired_card", "invalid_cvv"})


# ---------------------------------------------------------------------------
# Calendar derivation
# ---------------------------------------------------------------------------
def assign_day_of_month(event_id, seed: int = 42) -> int:
    """
    Deterministically assign a calendar day (1..30) to an event.

    Hash-based rather than RNG-based so it depends only on the event id: the
    same event always gets the same day regardless of iteration order, batching,
    or how many events were processed before it.
    """
    digest = hashlib.sha256(f"{seed}:{event_id}".encode()).hexdigest()
    return (int(digest[:8], 16) % DAYS_IN_MONTH) + 1


def days_until_payday(day_of_month: int) -> int:
    """Whole days from ``day_of_month`` to the next payday (0 if today)."""
    if day_of_month == PAYDAY_DAY:
        return 0
    return DAYS_IN_MONTH - day_of_month + PAYDAY_DAY


# ---------------------------------------------------------------------------
# Quiet hours
# ---------------------------------------------------------------------------
def in_quiet_hours(hour: int) -> bool:
    """True if ``hour`` falls in the do-not-disturb window (wraps midnight)."""
    return hour >= QUIET_START_HOUR or hour < QUIET_END_HOUR


def hours_until_contactable(hour: int) -> int:
    """
    How many hours to wait before an outbound contact is allowed.
    0 when the current hour is already fine.
    """
    if not in_quiet_hours(hour):
        return 0
    if hour >= QUIET_START_HOUR:            # tonight -> tomorrow morning
        return (24 - hour) + CONTACT_RESUME_HOUR
    return max(CONTACT_RESUME_HOUR - hour, 0)   # early morning -> later today


# ---------------------------------------------------------------------------
# Schedule decision
# ---------------------------------------------------------------------------
@dataclass
class ScheduleDecision:
    delay_hours: int
    strategy: str          # payday_wait | post_payday | downtime_backoff | ...
    rationale: str
    deferred_for_quiet_hours: bool = False
    retry_is_futile: bool = False

    @property
    def send_hour(self) -> int:
        return -1          # filled by ``schedule`` via ``at_hour``

    def to_dict(self) -> dict:
        return asdict(self)


def schedule(
    *,
    action: str,
    failure_type: str,
    hour_of_day: int,
    day_of_month: int,
) -> ScheduleDecision:
    """
    Decide *when* an already-chosen action should fire.

    Returns a delay in hours plus the reason, so the trace can show why the
    agent chose to wait instead of firing immediately — the interesting part.
    """
    futile = action in RETRY_ACTIONS and failure_type in FUTILE_RETRY_FAILURES

    # --- outbound contact: respect quiet hours -----------------------------
    if action in CONTACT_ACTIONS:
        wait = hours_until_contactable(hour_of_day)
        if wait > 0:
            return ScheduleDecision(
                delay_hours=wait,
                strategy="quiet_hours_defer",
                rationale=(
                    f"{hour_of_day:02d}:00 is inside quiet hours "
                    f"({QUIET_START_HOUR:02d}:00-{QUIET_END_HOUR:02d}:00); "
                    f"deferring {wait}h to {CONTACT_RESUME_HOUR:02d}:00"
                ),
                deferred_for_quiet_hours=True,
            )
        return ScheduleDecision(
            delay_hours=0,
            strategy="send_now",
            rationale=f"{hour_of_day:02d}:00 is inside contactable hours",
        )

    # --- no_action: nothing to schedule ------------------------------------
    if action == "no_action":
        return ScheduleDecision(
            delay_hours=0,
            strategy="none",
            rationale="no action selected, nothing to schedule",
        )

    # --- discounts go out immediately (they are an offer, not a message) ---
    if action == "offer_discount":
        return ScheduleDecision(
            delay_hours=0,
            strategy="send_now",
            rationale="discount offer applied immediately",
        )

    # --- retries: this is where timing earns its keep ---------------------
    if failure_type == "bank_downtime":
        return ScheduleDecision(
            delay_hours=BANK_DOWNTIME_WAIT_HOURS,
            strategy="downtime_backoff",
            rationale=(
                f"issuer is down; retrying now would spend an attempt on a "
                f"certain failure, so backing off {BANK_DOWNTIME_WAIT_HOURS}h"
            ),
            retry_is_futile=futile,
        )

    if failure_type == "network_error":
        return ScheduleDecision(
            delay_hours=NETWORK_ERROR_WAIT_HOURS,
            strategy="transient_backoff",
            rationale=(
                f"transient network failure; a short "
                f"{NETWORK_ERROR_WAIT_HOURS}h backoff is usually enough"
            ),
            retry_is_futile=futile,
        )

    if failure_type == "insufficient_funds":
        if day_of_month <= POST_PAYDAY_GRACE_DAYS:
            return ScheduleDecision(
                delay_hours=POST_PAYDAY_WAIT_HOURS,
                strategy="post_payday",
                rationale=(
                    f"day {day_of_month} is just after payday, so salary has "
                    f"likely landed; retrying in {POST_PAYDAY_WAIT_HOURS}h "
                    f"rather than waiting a full cycle"
                ),
            )
        wait_days = days_until_payday(day_of_month)
        if wait_days <= MAX_PAYDAY_WAIT_DAYS:
            delay = wait_days * 24 + (PAYDAY_RETRY_HOUR - hour_of_day)
            delay = max(delay, 1)
            return ScheduleDecision(
                delay_hours=delay,
                strategy="payday_wait",
                rationale=(
                    f"insufficient funds on day {day_of_month}; payday is "
                    f"{wait_days}d away, so waiting {delay}h to retry at "
                    f"{PAYDAY_RETRY_HOUR:02d}:00 on day {PAYDAY_DAY} when "
                    f"salary has cleared"
                ),
            )
        return ScheduleDecision(
            delay_hours=STANDARD_DELAY_HOURS,
            strategy="standard_delay",
            rationale=(
                f"insufficient funds on day {day_of_month}; payday is "
                f"{wait_days}d away which is beyond the "
                f"{MAX_PAYDAY_WAIT_DAYS}d wait cap, so using the standard "
                f"{STANDARD_DELAY_HOURS}h delay instead of holding the "
                f"receivable"
            ),
        )

    if futile:
        return ScheduleDecision(
            delay_hours=STANDARD_DELAY_HOURS,
            strategy="standard_delay",
            rationale=(
                f"'{failure_type}' cannot be fixed by a retry at any time; the "
                f"customer must update the instrument first"
            ),
            retry_is_futile=True,
        )

    return ScheduleDecision(
        delay_hours=0 if action == "retry_now" else STANDARD_DELAY_HOURS,
        strategy="immediate" if action == "retry_now" else "standard_delay",
        rationale=(
            "issuer declined without a timing signal; "
            + ("retrying immediately" if action == "retry_now"
               else f"using the standard {STANDARD_DELAY_HOURS}h delay")
        ),
    )


def at_hour(hour_of_day: int, delay_hours: int) -> int:
    """Clock hour a delay lands on."""
    return (hour_of_day + delay_hours) % 24
