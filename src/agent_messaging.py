"""
Agent layer — customer messaging from *registered templates*.

Why templates instead of free-form generation
---------------------------------------------
In India, promotional/transactional SMS content must be sent against templates
registered with the operator (the TRAI DLT regime). A dunning system therefore
cannot invent message text at send time — it can only fill approved slots in an
approved template. That constraint is a feature, not an obstacle: it makes every
outbound message auditable, reviewable by a compliance team, and impossible to
hallucinate.

So this module is a **template registry**, not a text generator:

  * every template has a stable ``template_id`` (what you would register),
  * the only thing that varies at send time is slot substitution,
  * an optional LLM layer may *rephrase within a registered variant* — it is
    never allowed to originate the text that goes out.

Language
--------
Recovery messaging converts better in the customer's own language, so templates
come in three variants, picked per customer deterministically from
``customer_id`` (the same customer always gets the same language across
attempts — switching mid-dunning looks broken):

  ``en``        English
  ``hi-Latn``   Hindi, **romanized** (BCP 47: Hindi in Latin script)
  ``hinglish``  Hindi-English code-mixing, the register most urban Indian
                customers actually text in

``hi-Latn`` is romanized rather than Devanagari on purpose, and the tag says so
rather than claiming a script it does not use. An SMS in GSM-7 carries 160
characters; the moment a single Devanagari codepoint appears the whole message
switches to UCS-2 and the limit drops to 70, which turns a one-part dunning SMS
into three billable parts. Indian transactional SMS is overwhelmingly romanized
for exactly this reason. Devanagari is the right call on WhatsApp and email,
where the limit does not apply — that is a real gap here, not a design choice.

The distinction between ``hi-Latn`` and ``hinglish`` is register, not script:
``hi-Latn`` keeps Hindi vocabulary ("balance kam hone ke kaaran"), ``hinglish``
leans on English loanwords ("balance ki kami se fail ho gaya").

Failure families
----------------
The 7 failure types collapse into families that need genuinely different things
said to the customer:

  ``needs_funds``              the money was not there          -> ask to retry later
  ``needs_card_update``        the card is bad                  -> ask to update it
  ``needs_instrument_update``  same, but not a card             -> neutral wording
  ``issuer_declined``          the bank said no, reason unclear -> ask to authorize
  ``transient``                nothing is wrong with the customer -> reassure

Nothing in this module touches the bandit, the environment, or the Stage 1-7
pipeline; it only turns an already-made decision into words.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

# --------------------------------------------------------------------------
# Failure taxonomy -> message family
# --------------------------------------------------------------------------
FAMILY_OF_FAILURE = {
    "insufficient_funds": "needs_funds",
    "expired_card":       "needs_card_update",
    "invalid_cvv":        "needs_card_update",
    "do_not_honor":       "issuer_declined",
    "risk_block":         "issuer_declined",
    "network_error":      "transient",
    "bank_downtime":      "transient",
}

# The event generator draws ``failure_type`` and ``payment_method``
# independently, so a card-shaped failure can land on a UPI or wallet payment.
# Telling a UPI customer to "update the card ending 5672" would be visibly
# wrong, and the generator cannot be changed without moving the canonical
# seed-42 numbers. So the messaging layer resolves it: card-instrument failures
# on a non-card method fall back to instrument-neutral wording.
CARD_METHODS = frozenset({"card"})
_CARD_FAMILY = "needs_card_update"
_GENERIC_INSTRUMENT_FAMILY = "needs_instrument_update"

LANGUAGES = ("en", "hi-Latn", "hinglish")


def family_for(failure_type: str, payment_method: str = "card") -> str:
    """Message family for a failure, adjusted for the instrument actually used."""
    family = FAMILY_OF_FAILURE[failure_type]
    if family == _CARD_FAMILY and str(payment_method) not in CARD_METHODS:
        return _GENERIC_INSTRUMENT_FAMILY
    return family


def pick_language(customer_id: str) -> str:
    """
    Deterministic per-customer language choice.

    Stable across runs and across repeat attempts for the same customer, which
    matters: switching a customer's language between two nudges looks broken.
    """
    digest = hashlib.sha256(str(customer_id).encode()).hexdigest()
    return LANGUAGES[int(digest[:8], 16) % len(LANGUAGES)]


# --------------------------------------------------------------------------
# Registered templates
# --------------------------------------------------------------------------
# Slots: {amount} {merchant} {link} {last4}
# Template ids follow a readable convention:  RIQ-<FAMILY>-<LANG>-<CHANNEL><nn>
@dataclass(frozen=True)
class Template:
    template_id: str
    family: str
    language: str
    channel: str          # sms | whatsapp | email | voice_script
    body: str

    def render(self, **slots) -> str:
        """Fill the approved slots. Missing slots are an error, not a blank."""
        try:
            return self.body.format(**slots)
        except KeyError as exc:  # pragma: no cover - guards template/registry drift
            raise KeyError(
                f"template {self.template_id} needs slot {exc.args[0]!r}"
            ) from exc


_T = Template

TEMPLATES: tuple[Template, ...] = (
    # ---------------- needs_funds ----------------
    _T("RIQ-FUNDS-EN-SMS01", "needs_funds", "en", "sms",
       "Your Rs {amount} payment to {merchant} did not go through due to "
       "insufficient balance. Complete it here: {link}"),
    _T("RIQ-FUNDS-HI-SMS01", "needs_funds", "hi-Latn", "sms",
       "{merchant} ko Rs {amount} ka aapka payment balance kam hone ke kaaran "
       "poora nahi hua. Yahan complete karein: {link}"),
    _T("RIQ-FUNDS-HN-SMS01", "needs_funds", "hinglish", "sms",
       "Aapka Rs {amount} ka payment {merchant} ko balance ki kami se fail ho "
       "gaya. Yahan se complete karein: {link}"),
    _T("RIQ-FUNDS-EN-WA01", "needs_funds", "en", "whatsapp",
       "Hi! Your Rs {amount} payment to {merchant} failed because of a low "
       "balance. No charge was made. When you are ready, pay here: {link}"),
    _T("RIQ-FUNDS-HI-WA01", "needs_funds", "hi-Latn", "whatsapp",
       "Namaste! {merchant} ko Rs {amount} ka payment balance kam hone se fail "
       "hua. Koi paisa nahi kata. Jab suvidha ho, yahan payment karein: {link}"),
    _T("RIQ-FUNDS-HN-WA01", "needs_funds", "hinglish", "whatsapp",
       "Hi! Rs {amount} ka payment {merchant} ko fail ho gaya — balance kam "
       "tha. Paisa nahi kata hai. Ready ho to yahan pay karein: {link}"),

    # ------------- needs_card_update -------------
    _T("RIQ-CARD-EN-SMS01", "needs_card_update", "en", "sms",
       "Your card ending {last4} could not be charged Rs {amount} by "
       "{merchant}. Update your card here: {link}"),
    _T("RIQ-CARD-HI-SMS01", "needs_card_update", "hi-Latn", "sms",
       "{last4} par khatam hone waale card se {merchant} Rs {amount} charge "
       "nahi kar paaya. Card update karein: {link}"),
    _T("RIQ-CARD-HN-SMS01", "needs_card_update", "hinglish", "sms",
       "Aapka {last4} wala card Rs {amount} ke liye kaam nahi kiya. Card "
       "update kar dein: {link}"),
    _T("RIQ-CARD-EN-WA01", "needs_card_update", "en", "whatsapp",
       "Hi! Your saved card ending {last4} is no longer usable, so the Rs "
       "{amount} payment to {merchant} could not complete. Retrying will not "
       "help until the card is updated: {link}"),
    _T("RIQ-CARD-HI-WA01", "needs_card_update", "hi-Latn", "whatsapp",
       "Namaste! {last4} waala saved card ab use nahi ho sakta, isliye "
       "{merchant} ko Rs {amount} ka payment poora nahi hua. Card update karne "
       "tak retry se kaam nahi banega: {link}"),
    _T("RIQ-CARD-HN-WA01", "needs_card_update", "hinglish", "whatsapp",
       "Hi! {last4} wala card expire/invalid hai, isliye Rs {amount} ka payment "
       "{merchant} ko nahi hua. Retry se fayda nahi — card update karein: {link}"),

    # -------- needs_instrument_update (non-card methods) --------
    # Same failure, but the customer never had a card — so no "{last4}".
    _T("RIQ-INSTR-EN-SMS01", "needs_instrument_update", "en", "sms",
       "Your Rs {amount} payment to {merchant} could not be completed with "
       "your saved payment method. Retry or update it here: {link}"),
    _T("RIQ-INSTR-HI-SMS01", "needs_instrument_update", "hi-Latn", "sms",
       "{merchant} ko Rs {amount} ka payment aapke saved payment method se "
       "poora nahi ho paaya. Yahan retry ya update karein: {link}"),
    _T("RIQ-INSTR-HN-SMS01", "needs_instrument_update", "hinglish", "sms",
       "Rs {amount} ka payment {merchant} ko aapke saved method se nahi ho "
       "paaya. Yahan retry ya update karein: {link}"),
    _T("RIQ-INSTR-EN-WA01", "needs_instrument_update", "en", "whatsapp",
       "Hi! Your Rs {amount} payment to {merchant} could not be completed with "
       "your saved payment method. Nothing was charged. Retry or switch method "
       "here: {link}"),
    _T("RIQ-INSTR-HI-WA01", "needs_instrument_update", "hi-Latn", "whatsapp",
       "Namaste! {merchant} ko Rs {amount} ka payment aapke saved payment "
       "method se poora nahi hua. Koi paisa nahi kata. Yahan retry karein ya "
       "method badlein: {link}"),
    _T("RIQ-INSTR-HN-WA01", "needs_instrument_update", "hinglish", "whatsapp",
       "Hi! Rs {amount} ka payment {merchant} ko aapke saved method se nahi "
       "hua. Paisa nahi kata. Yahan retry karein ya method change karein: {link}"),
    _T("RIQ-INSTR-EN-EM01", "needs_instrument_update", "en", "email",
       "Subject: Your Rs {amount} payment could not be completed\n\n"
       "Your Rs {amount} payment to {merchant} could not be completed with the "
       "payment method saved on your account. Nothing has been charged. You can "
       "retry, or use a different method, here: {link}"),
    _T("RIQ-INSTR-EN-VO01", "needs_instrument_update", "en", "voice_script",
       "Confirm identity. Explain the saved payment method could not be "
       "charged Rs {amount}. Offer to retry, or to switch method, at {link}."),

    # ------------- issuer_declined ---------------
    _T("RIQ-DECL-EN-SMS01", "issuer_declined", "en", "sms",
       "Your bank declined the Rs {amount} payment to {merchant}. You can "
       "authorize and retry here: {link}"),
    _T("RIQ-DECL-HI-SMS01", "issuer_declined", "hi-Latn", "sms",
       "Aapke bank ne {merchant} ko Rs {amount} ka payment decline kar diya. "
       "Authorize karke dobara koshish karein: {link}"),
    _T("RIQ-DECL-HN-SMS01", "issuer_declined", "hinglish", "sms",
       "Bank ne Rs {amount} ka payment {merchant} ko decline kar diya. "
       "Authorize karke retry karein: {link}"),
    _T("RIQ-DECL-EN-WA01", "issuer_declined", "en", "whatsapp",
       "Hi! Your bank declined the Rs {amount} payment to {merchant} without a "
       "specific reason. Approving it with your bank, or paying by another "
       "method, usually works: {link}"),
    _T("RIQ-DECL-HI-WA01", "issuer_declined", "hi-Latn", "whatsapp",
       "Namaste! Bank ne {merchant} ko Rs {amount} ka payment bina kaaran "
       "decline kiya. Bank se approve karne par ya doosre method se payment "
       "karne par aksar ho jaata hai: {link}"),
    _T("RIQ-DECL-HN-WA01", "issuer_declined", "hinglish", "whatsapp",
       "Hi! Bank ne Rs {amount} ka payment decline kar diya, reason nahi diya. "
       "Bank se approve karein ya dusre method se try karein: {link}"),

    # ----------------- transient -----------------
    _T("RIQ-TRANS-EN-SMS01", "transient", "en", "sms",
       "A temporary bank error stopped your Rs {amount} payment to {merchant}. "
       "We will retry automatically. Or pay now: {link}"),
    _T("RIQ-TRANS-HI-SMS01", "transient", "hi-Latn", "sms",
       "Bank ki temporary dikkat se {merchant} ko Rs {amount} ka payment ruk "
       "gaya. Hum khud dobara koshish karenge. Ya abhi karein: {link}"),
    _T("RIQ-TRANS-HN-SMS01", "transient", "hinglish", "sms",
       "Temporary bank issue se Rs {amount} ka payment ruk gaya. Hum auto-retry "
       "karenge. Ya abhi pay karein: {link}"),
    _T("RIQ-TRANS-EN-WA01", "transient", "en", "whatsapp",
       "Hi! Your Rs {amount} payment to {merchant} hit a temporary bank issue — "
       "nothing is wrong with your account and no money was deducted. We will "
       "retry shortly, or you can pay now: {link}"),
    _T("RIQ-TRANS-HI-WA01", "transient", "hi-Latn", "whatsapp",
       "Namaste! {merchant} ko Rs {amount} ka payment bank ki temporary dikkat "
       "se ruka. Aapke account mein koi problem nahi hai aur paisa nahi kata. "
       "Hum thodi der mein retry karenge, ya abhi pay karein: {link}"),
    _T("RIQ-TRANS-HN-WA01", "transient", "hinglish", "whatsapp",
       "Hi! Rs {amount} ka payment temporary bank issue se ruk gaya. Account "
       "mein koi dikkat nahi, paisa bhi nahi kata. Hum retry karenge, ya abhi "
       "pay kar dein: {link}"),

    # ------------------- email -------------------
    # One email template per family; email is long-form and language-neutral
    # English here to keep the registry small.
    _T("RIQ-FUNDS-EN-EM01", "needs_funds", "en", "email",
       "Subject: Your Rs {amount} payment to {merchant} did not complete\n\n"
       "We tried to collect Rs {amount} and your bank reported insufficient "
       "balance. Nothing has been charged. You can complete the payment here: "
       "{link}"),
    _T("RIQ-CARD-EN-EM01", "needs_card_update", "en", "email",
       "Subject: Please update your card ending {last4}\n\n"
       "Your Rs {amount} payment to {merchant} could not be processed because "
       "the saved card ending {last4} is expired or invalid. Update it here: "
       "{link}"),
    _T("RIQ-DECL-EN-EM01", "issuer_declined", "en", "email",
       "Subject: Your bank declined the Rs {amount} payment\n\n"
       "Your Rs {amount} payment to {merchant} was declined by your bank. "
       "Authorizing the payment with your bank, or using another method, "
       "usually resolves it: {link}"),
    _T("RIQ-TRANS-EN-EM01", "transient", "en", "email",
       "Subject: We could not complete your Rs {amount} payment (temporary issue)\n\n"
       "A temporary bank or network problem interrupted your Rs {amount} "
       "payment to {merchant}. No money was deducted. We will retry "
       "automatically, or you can pay now: {link}"),

    # --------------- voice scripts ---------------
    # What the human agent is told to say. Same discipline: an approved script,
    # not improvisation.
    _T("RIQ-FUNDS-EN-VO01", "needs_funds", "en", "voice_script",
       "Confirm identity. Explain that the Rs {amount} payment to {merchant} "
       "failed on balance, not on their card. Offer to send the payment link "
       "{link} and to retry on a date they choose."),
    _T("RIQ-CARD-EN-VO01", "needs_card_update", "en", "voice_script",
       "Confirm identity. Explain the card ending {last4} is expired/invalid, "
       "so retries cannot succeed. Walk them through updating it at {link}."),
    _T("RIQ-DECL-EN-VO01", "issuer_declined", "en", "voice_script",
       "Confirm identity. Explain the bank declined Rs {amount} without a "
       "reason. Ask them to authorize with their bank or try another method; "
       "offer {link}."),
    _T("RIQ-TRANS-EN-VO01", "transient", "en", "voice_script",
       "Confirm identity. Reassure: a temporary bank issue, no money deducted. "
       "Confirm we will retry, and offer {link} if they prefer to pay now."),
)

# Index for fast lookup.
_BY_KEY = {(t.family, t.language, t.channel): t for t in TEMPLATES}
_BY_ID = {t.template_id: t for t in TEMPLATES}


def get_template(family: str, language: str, channel: str) -> Template:
    """
    Resolve a template, degrading predictably rather than failing:
    exact match -> English in the same channel -> English SMS for the family.
    """
    for key in ((family, language, channel),
                (family, "en", channel),
                (family, "en", "sms")):
        if key in _BY_KEY:
            return _BY_KEY[key]
    raise KeyError(f"no template for family={family!r} channel={channel!r}")


def by_id(template_id: str) -> Template:
    return _BY_ID[template_id]


def compose(
    *,
    failure_type: str,
    channel: str,
    customer_id: str,
    amount: float,
    payment_method: str = "card",
    merchant: str = "Acme Store",
    link: str = "https://rzp.io/i/DEMO",
    last4: str = "4242",
    language: str | None = None,
) -> dict:
    """
    Produce the exact outbound message for one contact attempt.

    Returns a dict carrying the template id and language alongside the body, so
    the trace and the audit log record *which registered template* was used —
    which is the part a compliance reviewer actually asks about.
    """
    family = family_for(failure_type, payment_method)
    lang = language or pick_language(customer_id)
    template = get_template(family, lang, channel)
    body = template.render(
        amount=f"{amount:,.0f}", merchant=merchant, link=link, last4=last4
    )
    return {
        "template_id": template.template_id,
        "language": template.language,
        "channel": template.channel,
        "family": family,
        "body": body,
        "chars": len(body),
    }
