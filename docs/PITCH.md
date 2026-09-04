# RecoverIQ — 5-Minute Pitch

*A failed-payment recovery engine that learns which action to take on each declined payment — under a real budget.*

---

## If you only have 60 seconds

Every failed payment is a fork in the road: retry now, retry after a smart delay, send an SMS, send an email, offer a discount, put a human on it, or do nothing. Each option costs a different amount and has a different chance of working — **and that chance depends on *why* the payment failed.** An expired card and a temporary bank outage need completely different treatment.

**RecoverIQ is a contextual multi-armed bandit with a budget constraint.** It learns online — from zero prior knowledge — which action maximizes recovered revenue for each failed payment, while a learned "price of budget" (a shadow price λ) paces spend so it doesn't blow the whole budget on the first few hundred payments.

On 5,000 synthetic failed payments with a ₹25,000 budget, RecoverIQ recovered **₹1.45M in net revenue — about 75% more than a naive "always retry" policy, 3.5× a random policy, and 80% of a probability-omniscient oracle — learning the whole thing from scratch.** And every decision is explainable, guardrailed, and written to a tamper-evident audit log.

---

## [0:00–0:45] The problem — and why Razorpay should care

Payments fail constantly — cards decline, funds fall short, issuers time out, risk engines block. For any business running subscriptions or checkout, a failed payment is **revenue that already wanted to happen and just didn't land.** Recovering even a slice of it is close to pure margin.

That's exactly why smart retries, dunning, and payment recovery are a real product surface at Razorpay — it's revenue you create for merchants without acquiring a single new customer.

But recovery isn't free. Retries cost gateway fees and risk annoying issuers. SMS costs money. A discount costs margin. A human costs the most of all. So the real question isn't *"should we try to recover?"* — it's **"given a limited recovery budget, which action do we take on *each* failed payment to maximize total recovered revenue?"**

## [0:45–1:30] The core insight

Two insights drive the whole system.

**First: different failures need different actions.** Retrying an *expired card* immediately is pointless — nothing changed, so you just burn a retry. But retrying after a *temporary bank outage* is almost free money once the bank is back. "Insufficient funds" might recover on a payday-timed retry; a risk block might need a human. **One-size-fits-all recovery leaves money on the table.**

**Second: budget is the real constraint.** With unlimited money you'd throw a human at everything. In reality you have a fixed budget, so every rupee spent on one payment is a rupee not available for another. The discipline is knowing **when a payment is worth an expensive action and when it isn't** — and pacing that spend across the whole stream.

## [1:30–2:30] The approach, in plain language

RecoverIQ has **7 actions** — from *do nothing* (₹0) and *retry now* (₹2), up through *SMS* (₹5) and *email* (₹1.50), to *offer a discount* (₹40) and *human outreach* (₹90). For each failed payment it sees the **context**: failure type, amount, how many times we've already retried, customer segment, payment method, hour of day.

**The learner is a contextual bandit using Thompson Sampling.** Each action owns a small online Bayesian model that predicts "probability this action recovers *this* payment." Because it's Bayesian, each model carries not just a best guess but its *uncertainty.* At every payment, RecoverIQ **samples** from each action's belief, turns that into a recovery probability, and scores actions by **expected net value = probability × amount − cost.** It plays the best affordable action, sees whether it worked, and updates. Sampling is what drives exploration: when it's unsure, it naturally tries things; as evidence piles up, its beliefs sharpen and it exploits.

**Then the budget.** A hard budget turns this into what the literature calls *bandit-with-knapsacks.* RecoverIQ handles it by **learning a shadow price λ — the price of a rupee of budget — online.** If it's spending too fast, λ rises and expensive actions get suppressed; too slow, λ falls and it opens up. This one mechanism paces spend across the entire stream and reserves the expensive actions for the high-value payments that justify them. **Turning λ off drops net revenue by about 35% — it is load-bearing, not a nice-to-have.**

## [2:30–3:30] The results

Same 5,000 failed payments. Same ₹25,000 budget. Every policy evaluated on the identical event stream with **common random numbers**, so the comparison is genuinely apples-to-apples.

| Policy | Net revenue | Recovery rate | % of oracle |
|---|---|---|---|
| **RecoverIQ (Thompson Sampling)** | **₹1.45M** | **37.1%** | **80.3%** |
| Oracle (feasible, knows true probabilities) | ₹1.80M | 44.0% | 100% |
| Fixed Retry (always retry now) | ₹0.82M | 21.5% | 45.7% |
| Random | ₹0.41M | 11.9% | 22.6% |
| Do Nothing | ₹0.27M | 7.0% | 15.0% |

Headline: **₹1.45M net revenue — about 75% more than just retrying, 3.5× random, and 80% of an oracle that already knows the true recovery probabilities — all learned from zero.** This holds across five random seeds (₹1.38M–1.55M, 36–40% recovery, consistently ~1.7× Fixed Retry).

And you can *watch* it learn: cumulative regret bends and flattens after about 1,000 payments, while the baselines accrue regret in a straight line forever. The learned λ climbs from zero and settles around 4.2, against the oracle's optimal price of about 5.9 — the right region, and it paces the budget correctly, but it doesn't fully close on the oracle's price, and that's part of the remaining gap.

**One honest nuance I love talking about:** Fixed Retry actually has a *higher* net-per-rupee than RecoverIQ — 82.3 versus 57.9 — because retrying is nearly free, so it only ever scoops up the cheap "free lunch" wins. RecoverIQ *deliberately* spends budget on harder, higher-value recoveries, trading a bit of efficiency ratio for **far more absolute revenue.** When the goal is total recovered revenue, that's exactly the right trade — and knowing *why* it's the right trade is the point.

## [3:30–4:15] The demo

The flow is short and it tells the whole story:

1. **Run `evaluate.py`** — all five policies race over the same stream under the same budget; the results table and regret curves print out.
2. **Open the dashboard** — recovery rate, budget burn-down, and the learned λ climbing over time.
3. **Click into a single decision** — see the context, every action's estimated probability and expected net value, and which one was chosen.
4. **Read the AI explanation** — a plain-English "why this action" grounded in the model's *real* estimated numbers — no invented figures.
5. **Open the safety & audit panel** — the guardrails that fired and the hash-chained audit entry for that exact decision.
6. **Run `agent_demo.py`** — and watch it actually *do* the thing, including the moment it refuses to.

## [4:00–4:15] Deciding isn't acting

Everything so far **decides**. It picks an action id and asks the environment what would have happened. Nothing composes a message, schedules anything, or records what was sent to whom. So there's an execution layer on top — one command, about two seconds, no API key and no network — that runs seven visible steps per payment: observe, decide, **guardrail**, schedule, compose, execute, outcome.

Three things in it are worth thirty seconds each. **It can refuse:** when the model asks for human outreach on a customer who's on the do-not-contact list, the agent doesn't do it, names the rule that stopped it, and falls back. An agent you hand a budget to has to be able to say no. **It decides when, not just what:** insufficient funds on the 28th isn't a permanent state — if payday is inside five days it waits for the money instead of burning a retry on an empty account; issuer downtime gets a backoff; nothing goes out between nine at night and nine in the morning. **It can't write its own text:** every message comes from one of 40 registered templates with an ID, so only approved slots vary and a wrong amount is structurally impossible — which is also just how India's DLT regime works.

All eight tools are simulated and stamped as such. Nothing calls an LLM, which is why the whole run is byte-for-byte reproducible. And the layer is **additive only** — no existing module was touched, so the numbers I just showed you are unchanged and the original 44 tests still pass. There's a regression test that asserts precisely that.

One thing I want to be straight about: that shift **demonstrates behaviour, not uplift.** There's no real customer in the loop, and the synthetic environment has no notion of payday — so I'm not claiming the timing rules lift recovery by any number. Establishing that needs a live A/B test. They're also hand-set rules, not a learned model; a learned timing policy is the obvious next step.

## [4:15–4:45] Why it's production-credible

This isn't just a notebook with a good number. It ships with **safety guardrails** — cost/benefit floors, minimum-amount thresholds before expensive actions, per-customer contact-frequency caps, a do-not-contact suppression list, and hard caps on human outreach and discounts. It has a **hash-chained, tamper-evident audit trail** of every decision. And it has **explainability, a 93-test pytest suite, CI via GitHub Actions, a Dockerfile, and a dashboard.** The guardrails barely dent revenue while making the thing actually deployable — that's the whole point.

I'm also candid about limits: the environment is synthetic — realistic and learnable, but not fitted to real data — so the absolute rupee figures are directional. **The methodology is the contribution.** On real data you'd learn the reward model and validate with holdout and off-policy evaluation.

## [4:45–5:00] Closing

**Failed payments are revenue that already said yes. RecoverIQ figures out — payment by payment, rupee by rupee, learning as it goes — how to go get it back.** It's the kind of system where a few points of recovery rate is real money for every merchant on the platform. That's why I built it for Razorpay.
