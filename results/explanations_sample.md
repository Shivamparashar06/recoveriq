# RecoverIQ — AI Explainer samples

Each explanation is generated from RecoverIQ's *own* learned recovery probabilities and budget-priced expected values — no invented numbers. (Deterministic; an optional LLM layer can rephrase them into prose.)

### Insufficient Funds — ₹7,393 — action: `offer_discount`

*Event #1550 · vip · card · 0 prior retries · outcome: recovered ✅ (net ₹7,353)*

> ₹7,393 insufficient funds on a vip customer paying by card — the account was short on funds, so a well-timed retry or a nudge often works once money lands. RecoverIQ chose to offer a discount — it estimates a 58% recovery chance at ₹40 cost, an expected net of ₹4,223. That's the top risk-adjusted bet: the next-best action, retry after a smart delay, nets about ₹2,909. Budget is priced (shadow price λ≈4.2), so each rupee of spend must return more than ₹5.2 of expected recovery — expensive actions are held back for higher-value payments.

### Expired Card — ₹5,740 — action: `offer_discount`

*Event #974 · vip · upi · 0 prior retries · outcome: recovered ✅ (net ₹5,700)*

> ₹5,740 expired card on a vip customer paying by upi — the saved card is expired, so retries can't succeed until the customer updates it. RecoverIQ chose to offer a discount — it estimates a 29% recovery chance at ₹40 cost, an expected net of ₹1,605. It ranks #3 by budget-priced value right now; the model's current top pick would be to send an SMS nudge — they're close, and Thompson sampling occasionally explores the less-certain option. Budget is priced (shadow price λ≈4.2), so each rupee of spend must return more than ₹5.2 of expected recovery — expensive actions are held back for higher-value payments.

### Do Not Honor — ₹11,919 — action: `human_outreach`

*Event #2661 · vip · card · 1 prior retries · outcome: not recovered (net ₹-90)*

> ₹11,919 do not honor on a vip customer paying by card after 1 failed retry — the issuer declined without a reason; some clear on a later retry, others need the customer. RecoverIQ chose to escalate to human outreach — it estimates a 23% recovery chance at ₹90 cost, an expected net of ₹2,672. It ranks #2 by budget-priced value right now; the model's current top pick would be to offer a discount — they're close, and Thompson sampling occasionally explores the less-certain option. Budget is priced (shadow price λ≈4.2), so each rupee of spend must return more than ₹5.2 of expected recovery — expensive actions are held back for higher-value payments.

### Network Error — ₹7,761 — action: `human_outreach`

*Event #1291 · vip · card · 2 prior retries · outcome: not recovered (net ₹-90)*

> ₹7,761 network error on a vip customer paying by card after 2 failed retries — a transient gateway glitch, which a simple retry usually fixes. RecoverIQ chose to escalate to human outreach — it estimates a 16% recovery chance at ₹90 cost, an expected net of ₹1,151. It ranks #5 by budget-priced value right now; the model's current top pick would be to retry the charge immediately — they're close, and Thompson sampling occasionally explores the less-certain option. Budget is priced (shadow price λ≈4.2), so each rupee of spend must return more than ₹5.2 of expected recovery — expensive actions are held back for higher-value payments.

### Risk Block — ₹8,258 — action: `human_outreach`

*Event #1839 · vip · card · 2 prior retries · outcome: recovered ✅ (net ₹8,168)*

> ₹8,258 risk block on a vip customer paying by card after 2 failed retries — the payment was blocked for risk, which typically clears only with manual review. RecoverIQ chose to escalate to human outreach — it estimates a 37% recovery chance at ₹90 cost, an expected net of ₹2,946. That's the top risk-adjusted bet: the next-best action, offer a discount, nets about ₹1,148. Budget is priced (shadow price λ≈4.2), so each rupee of spend must return more than ₹5.2 of expected recovery — expensive actions are held back for higher-value payments.

### Invalid Cvv — ₹3,720 — action: `sms_nudge`

*Event #4498 · vip · card · 1 prior retries · outcome: not recovered (net ₹-5)*

> ₹3,720 invalid cvv on a vip customer paying by card after 1 failed retry — the CVV was wrong, so the customer has to re-enter their card details. RecoverIQ chose to send an SMS nudge — it estimates a 45% recovery chance at ₹5 cost, an expected net of ₹1,686. It ranks #2 by budget-priced value right now; the model's current top pick would be to escalate to human outreach — they're close, and Thompson sampling occasionally explores the less-certain option. Budget is priced (shadow price λ≈4.2), so each rupee of spend must return more than ₹5.2 of expected recovery — expensive actions are held back for higher-value payments.

### Bank Downtime — ₹7,184 — action: `offer_discount`

*Event #576 · vip · upi · 0 prior retries · outcome: not recovered (net ₹-40)*

> ₹7,184 bank downtime on a vip customer paying by upi — the issuing bank was briefly down, so retrying a little later usually works. RecoverIQ chose to offer a discount — it estimates a 26% recovery chance at ₹40 cost, an expected net of ₹1,852. It ranks #2 by budget-priced value right now; the model's current top pick would be to retry after a smart delay — they're close, and Thompson sampling occasionally explores the less-certain option. Budget is priced (shadow price λ≈4.2), so each rupee of spend must return more than ₹5.2 of expected recovery — expensive actions are held back for higher-value payments.

### Risk Block — ₹4,935 — action: `no_action`

*Event #1028 · vip · card · 1 prior retries · outcome: not recovered (net ₹0)*

> ₹4,935 risk block on a vip customer paying by card after 1 failed retry — the payment was blocked for risk, which typically clears only with manual review. RecoverIQ chose to hold off and spend nothing: even the best paid option (escalate to human outreach) only nets about ₹2,541 here, so it protects the budget. It ranks #7 by budget-priced value right now; the model's current top pick would be to escalate to human outreach — they're close, and Thompson sampling occasionally explores the less-certain option. Budget is priced (shadow price λ≈4.2), so each rupee of spend must return more than ₹5.2 of expected recovery — expensive actions are held back for higher-value payments.
