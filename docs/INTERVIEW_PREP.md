# RecoverIQ — Interview Prep

Anticipated questions with model answers. Grouped into **ML / Modeling**, **Systems / Production**, **Business / Product**, and **Behavioral**. A quick-recall cheat-sheet is at the bottom.

> One-line framing to open with: *"RecoverIQ decides which recovery action to take on each failed payment to maximize recovered revenue under a fixed budget. It's a contextual multi-armed bandit with a budget constraint — Thompson Sampling for the decision, a learned shadow price for the budget."*

---

## ML / Modeling

### Why a bandit and not plain supervised learning?
Supervised learning needs labeled outcomes for *every* action, but in recovery I only ever observe the outcome of the action I actually took — if I send an SMS I never learn what the discount would have done. That's **bandit feedback**, and it creates a feedback loop: my policy decides which data I collect. A bandit is built exactly for this — it balances *exploiting* what looks best against *exploring* to keep the estimates honest, and it corrects the sampling bias a naive supervised model trained on logged decisions would inherit.

### Why contextual? Why not just learn the best action per failure type?
Because the best action depends on far more than the failure type. A ₹40 discount is absurd on a ₹120 payment but sensible on a ₹9,000 one. A VIP on their third retry is a different bet than a new customer on their first. The **context** — failure type, amount, prior retry count, segment, payment method, hour of day — is what separates "worth an expensive action" from "leave it alone." A context-free bandit would learn one blurry average per arm and systematically misprice the tails, which is exactly where the money is.

### Why Thompson Sampling over ε-greedy or UCB? When *is* UCB better?
**Thompson Sampling explores in proportion to the probability an action is actually optimal** — it does this for free by sampling from each arm's posterior, so exploration is targeted, not wasteful. ε-greedy explores uniformly at random, which spends probes on obviously-bad actions (like a ₹90 human outreach on a tiny payment); it also needs an ε schedule to tune. TS needs no such knob and empirically matches or beats UCB on real workloads while being trivial to make contextual — I just sample the logistic-regression weights.

**UCB is preferable when you need deterministic, explainable, worst-case-bounded behavior** — its optimism is a closed-form confidence bonus, so decisions are reproducible and easier to certify. TS's randomness is a feature for exploration but a mild headache for audits (I address that by logging the sampled weights and RNG seed, so every decision is replayable).

### How does the online Bayesian logistic regression and the Laplace update actually work?
Each arm has its own logistic regression predicting P(recover | context). I keep a **diagonal-Gaussian posterior** over the weights — a mean vector and a per-weight variance (equivalently precision). That diagonal assumption is what keeps it cheap and streamable.

On each observed outcome I do a **streaming Laplace approximation** (Chapelle & Li, 2011): I take the new data point, update each weight's precision by adding the curvature of the log-likelihood at the current estimate (`p·(1−p)·xᵢ²`), and shift the mean toward the gradient of the log-posterior. The result is a fresh Gaussian posterior after every single event — no batch, no retraining. To make a decision I **sample** a weight vector from each arm's posterior, push the context through the sigmoid to get a probability `p`, and score.

Intuition: the mean is the current best guess; the variance is how unsure the model is. Unseen contexts keep high variance, so sampled probabilities swing wide and the arm gets explored. As evidence accumulates, precision grows, the posterior narrows, and the arm settles into exploitation.

### How is the budget constraint handled?
A hard budget turns this from a plain contextual bandit into **bandit-with-knapsacks** — every action consumes a shared, finite resource, so a greedy "play the highest-value arm each time" policy will happily exhaust the budget early and then go dark for the rest of the stream.

I handle it with a **Lagrangian shadow price λ** — the price of one rupee of budget. Instead of scoring an action by expected net value `p·amount − cost`, I score it by `p·amount − (1+λ)·cost`. λ is learned **online by dual ascent**: I track the target spend rate (budget ÷ number of events) and, whenever I'm spending faster than that pace, I nudge λ *up*, which suppresses expensive actions; when I'm under-pacing, I nudge λ *down* and open up. This paces spend smoothly across the whole stream and naturally reserves human outreach and discounts for the high-value payments that clear the higher bar. **Ablating λ costs ~35% of net revenue** — it's the single most important piece.

### How do you know it's actually learning, and not just lucky?
**Regret.** I measure cumulative regret against a feasible oracle. RecoverIQ's regret curve **bends and flattens after roughly 1,000 events** — the signature of a policy that has learned and is now mostly exploiting. Every baseline (random, fixed retry) accrues regret **linearly**, forever, because they never improve. I also watch λ, which climbs from 0 and settles around **4.2** against the oracle's optimal **5.9** — the right region, and it paces spend correctly, but it's honestly *not* full convergence and it's part of the remaining gap to oracle. And it's stable across five seeds (₹1.38M–1.55M), so it's not one lucky draw.

### Talk me through exploration vs exploitation here specifically.
It's automatic and driven by posterior uncertainty. Early on, or on a rarely-seen context, each arm's posterior is wide, so the *sampled* probabilities vary a lot run-to-run — RecoverIQ tries different actions and gathers evidence. As an arm accumulates outcomes in a region of context space, its posterior there tightens, sampling becomes near-deterministic, and it exploits. I never set an explicit explore rate; Thompson Sampling ties the amount of exploration to how much is still genuinely unknown.

### How do you handle cold-start and brand-new failure types?
Cold-start is handled by the **prior**: every arm starts with a wide Gaussian, so early decisions are exploratory by construction, and cheap actions (retry at ₹2, email at ₹1.50) are safe to probe with. For a genuinely **new failure type**, the context is one-hot-ish, so a new category starts at the prior and gets learned from its first few events — meanwhile the **guardrails** keep exploration safe (no ₹90 outreach on a ₹100 payment while we're clueless). In production I'd also warm-start priors from historical dunning logs so we're not starting from total ignorance.

### Issuer behavior drifts over time — how do you stay adaptive (non-stationarity)?
The vanilla Laplace update assumes a stationary world; real issuers, banks, and fraud patterns drift. The fix is **forgetting**: apply a discount factor that slowly inflates posterior variance each step (or decays precision), so old evidence loses weight and the model stays responsive. Equivalently, a **sliding-window** or exponentially-weighted update. The tuning trade-off is classic — faster forgetting adapts quicker but is noisier. I'd tune the discount against measured drift rate and monitor per-segment recovery to catch regime changes.

### Rewards are delayed — a recovery might land days later. How do you handle that in reality?
In the sim the outcome is immediate; in reality a smart-delay retry or a nudge can convert days later, so I can't block on it. In production I'd (1) define a **recovery-attribution window** per action (e.g. 72 hours for a nudge), (2) update the posterior when the outcome resolves rather than at decision time — the streaming Laplace update doesn't care about ordering, so late updates are fine, (3) treat still-open attempts as **censored** and only count them once resolved, and (4) account for the delay in λ pacing so budget isn't double-committed. Delayed feedback slows learning but doesn't change the mechanism.

### Why measure regret against a *feasible* oracle instead of an unconstrained best-possible?
Because an unconstrained oracle — one that ignores the budget — would let me "beat" the budget rather than beat the *learning problem*, and the reported regret would conflate two very different gaps. My **feasible oracle knows the true recovery probabilities but plays under the exact same budget** (its λ solved offline by bisection). So regret cleanly isolates **the cost of *learning* the probabilities online**, not the cost of the budget itself. That's the honest, informative comparison: "how much did not-knowing cost us?" — and the answer is we captured 80.3% of what perfect knowledge would have gotten.

---

## Systems / Production

### How would you deploy this and serve it at low latency?
Inference is a dot product and a sigmoid per arm — **microseconds**, no GPU. The serving path: featurize the failed-payment event → sample weights per arm → score `p·amount − (1+λ)·cost` → apply guardrails → emit action + audit record. Posteriors are tiny (a mean and variance vector per arm), so they live in memory with a durable backing store. I'd serve it as a stateless scorer reading the current posterior + λ snapshot, with updates applied asynchronously so decisions never block on learning.

### How do you update the posterior online safely?
Two concerns: correctness under concurrency, and blast radius. For correctness, posterior updates are **commutative-friendly** (adding precision and gradient terms), and I apply them through a single-writer or versioned update so concurrent events don't corrupt state; every update is idempotent by event ID. For safety, updates are **bounded** (clip extreme gradients so one weird event can't wreck an arm), λ moves are rate-limited, and I keep the RNG seed + sampled weights in the audit log so any decision is **replayable**. Snapshots let me roll a posterior back if monitoring flags a bad regime.

### How would you A/B test this against Razorpay's current dunning, given it changes its own data?
Because the policy shapes its own data, a naive A/B is fine for the *top-line* comparison but not for learning off it. I'd run a **randomized holdout / switchback**: a fraction of failed payments follow the existing rules, the rest go to RecoverIQ, and I compare **incremental recovered revenue** on the holdout — that's the ground-truth causal estimate. For iterating on the model *before* full rollout I'd use **off-policy evaluation** (inverse-propensity / doubly-robust) on logged data, which is why logging the action propensities matters. **Interleaving** is an option where multiple recovery actions can be sequenced. Start shadow-mode (decisions logged, not executed) to sanity-check, then ramp traffic.

### What do you monitor in production?
Four buckets. **Outcome:** recovery rate and incremental net revenue, sliced per failure type, segment, and payment method (a global number can hide a broken segment). **Budget/λ:** spend pace vs target and the λ trajectory — a λ spike or pin means budget stress. **Guardrails:** how often each fires; a sudden jump signals drift or a data bug. **Model health:** posterior variance per arm (is anything failing to converge?), prediction calibration (predicted vs actual recovery), and feature drift. Plus the usual latency/error SLOs.

### How is it auditable / compliant?
Every decision writes an entry to a **hash-chained, tamper-evident audit log** — each record includes the context, every arm's estimated probability and value, the chosen action, which guardrails fired, and a hash of the previous record. Any after-the-fact tampering breaks the chain and is detectable. Combined with replayable RNG seeds, I can reconstruct and justify *why* any given customer got any given action — which matters for disputes, regulatory review, and internal trust in an autonomous money-moving system.

### What breaks at scale?
A few things I'd watch. **State contention** on hot posteriors under high QPS — solved with sharding/versioned writes and async updates. **The diagonal-Gaussian assumption** ignores weight correlations; at scale I might move to richer posteriors or ensembling, at higher compute cost. **λ is a single global price** — with heterogeneous merchants/segments you'd likely want per-segment or hierarchical budgets, which means multiple coupled λ's. **Delayed-reward bookkeeping** gets heavy at volume (tracking millions of open attribution windows). And **non-stationarity** bites harder at scale because you're averaging over more heterogeneity — per-segment models and forgetting become mandatory, not optional.

---

## Business / Product

### How does this map to Razorpay's business?
Failed-payment recovery is **revenue Razorpay creates for merchants without acquiring a single new customer** — it's a direct product surface (smart retries, dunning, subscription recovery). A few points of recovery rate, multiplied across the platform's payment volume, is real money — and it's sticky, high-margin, and hard for merchants to build themselves. RecoverIQ is the decision brain for that surface: it decides *per payment* how hard to try, and it does it under an explicit budget so the economics always close.

### How do you set the budget?
The budget is a business lever, not a model parameter. Set it where **marginal recovered revenue equals marginal cost** — which is exactly what the learned λ reveals. λ is the shadow price of a rupee of budget: if λ settles high, budget is scarce and the last rupees are working hard, so raising the budget is likely net-positive; if λ sits near zero, you're not budget-constrained and more budget won't help. So the practical loop is: pick a starting budget, watch λ, and let it tell you whether to add or trim. You can also set budgets **per merchant/segment** and let each λ price its own constraint.

### Explain net-per-rupee vs absolute revenue to a non-technical PM.
Imagine two shopkeepers. One only picks up ₹100 notes lying on the floor — every rupee of effort is pure profit, amazing *efficiency*, but he goes home with very little because there aren't many notes on the floor. The other also *works* for sales — spends a bit to close harder deals. His profit-per-effort looks worse, but he goes home with far more money. **Fixed Retry is the first shopkeeper (net-per-rupee 82 but only ₹0.82M); RecoverIQ is the second (net-per-rupee 58 but ₹1.45M).** When the goal is total recovered revenue — which it is — you want the second shopkeeper. Efficiency ratio is a vanity metric here; **absolute recovered revenue is the P&L.** (And if budget ever gets truly scarce, λ automatically shifts RecoverIQ toward the efficient wins — so it's not a fixed choice, it's priced.)

### What are the risks of over-contacting customers, and how do the guardrails address them?
Over-contacting causes **fatigue, brand damage, unsubscribes, and regulatory exposure** (consent, DND registries, messaging regulations). Bandits optimize the metric you give them, so left alone one might spam. The guardrails are the seatbelt: **per-customer contact-frequency caps**, a **do-not-contact suppression list**, **minimum-amount thresholds** before any paid outreach, a **cost/benefit floor** relative to the payment amount, and **hard caps** on the most intrusive/expensive actions (human outreach, discounts). Critically, these **barely dent revenue** — because over-contacting wasn't actually profitable anyway — while making the system safe to point at real customers.

### How would you measure success in production?
The one number that matters is **incremental recovered net revenue** measured causally against a **randomized holdout** running the existing dunning rules — not just RecoverIQ's own recovery rate, which can't tell you what would've happened anyway. Secondary: recovery rate and net-per-rupee per segment, budget utilization vs λ, guardrail firing rates, and customer-health signals (unsubscribe/complaint rates) to make sure we're not buying revenue by burning goodwill.

---

## Behavioral

### What was the hardest bug you hit?
Early on, **Fixed Retry was *beating* RecoverIQ** — which was mortifying, because a smart policy losing to "always retry" means something is fundamentally broken. I dug in and found the failure mode: the greedy bandit, seeing high expected net value on expensive actions, **blew almost the entire ₹25,000 budget on discounts and human outreach in the first few hundred events, then went dark** for the remaining ~4,700 payments — collecting nothing while Fixed Retry quietly kept scooping cheap wins. The bandit was locally rational and globally broke.

The fix was to recognize this as **bandit-with-knapsacks** and introduce the **learned shadow price λ via dual ascent** to *pace* spend across the stream. That one change took net revenue from **~₹0.57M to ~₹1.45M**. It's my favorite story because the bug was conceptual, not a typo — the diagnosis (plot the budget burn-down and you see it flatline early) *led directly to the right piece of theory*, and the ablation proves it's load-bearing.

### What would you do with more time or real data?
Three things. **Real data:** learn the reward model from historical dunning logs instead of a hand-designed simulator, and validate with holdout + off-policy evaluation. **Richer budgeting:** replace the single global λ with **per-segment / hierarchical budgets** and compare the online greedy allocation against a periodic offline LP/knapsack solve. **Non-stationarity and delayed rewards** as first-class citizens: forgetting factors tuned to measured issuer drift, and proper censored-outcome handling for recoveries that land days later. I'd also stress-test the diagonal-Gaussian posterior against a correlated one.

### What are you most proud of?
That it's **honest and complete**, not a cherry-picked demo. It learns from zero to 80% of an oracle; the one mechanism that makes it work (λ) is *proven* load-bearing by ablation; the comparison is fair (common random numbers, feasible oracle); and I can explain the *uncomfortable* result — that Fixed Retry has better net-per-rupee — and why RecoverIQ is still right. On top of that it's genuinely deployable: guardrails, hash-chained audit log, explainability, tests, CI, Docker. It's the difference between "I trained a model" and "I built a system I'd trust with real money."

### What are the honest limitations?
Three, stated plainly. **(1)** The environment is **synthetic** — hand-designed to be realistic and learnable, not fitted to real data — so the absolute rupee figures are *directional*; the methodology is the contribution. **(2)** Budget allocation is **greedy-in-time with an online shadow price**; a full offline knapsack/LP would do slightly better — though because the *feasible oracle uses the same greedy mechanism*, my reported regret is still a fair learning gap. **(3)** The recovery-outcome simulator is a **modeling assumption**; on real data I'd learn the reward model and validate via holdout / off-policy evaluation before trusting it.

---

## The agent layer

### What does the agent layer add that the bandit didn't do?
The bandit **decides**; it never **acts**. `evaluate.py` picks an action id and immediately asks the environment what would have happened — nothing composes a message, creates a payment link, schedules anything, or records what was sent to whom. The agent layer closes that gap with seven visible steps per payment: **OBSERVE → DECIDE → GUARDRAIL → SCHEDULE → COMPOSE → EXECUTE → OUTCOME**. The interesting part isn't the plumbing, it's that three of those steps can *overrule the model*: the guardrail can refuse the action, the scheduler can delay it, and the composer can only say what a registered template already says.

### How much did the agent layer improve recovery?
**I don't claim a number, and that's deliberate.** There's no real customer in the loop — outcomes come from the same synthetic environment the model was evaluated on, and that environment has **no notion of payday**, so it literally cannot measure whether payday-aware timing helps. The shift demonstrates *what the agent does and refuses to do*, not uplift. Establishing uplift needs a live A/B test on real traffic. If I quoted a percentage here I'd be making it up.

### Then why build the timing logic at all, if you can't measure it?
Because the mechanism is the deliverable and the reasoning is checkable even when the outcome isn't. `insufficient_funds` is a cash-flow state, not a permanent one — in India salaries land around the 1st, so a retry on the 28th fights an empty account while the same retry on the 1st doesn't. That's a domain claim a Razorpay reviewer can evaluate on its merits. What I'd *never* do is dress it up as validated: these are **hand-set rules, not a learned model.** A learned timing policy — predict P(recover | when) and pick the send time — is the obvious next step, and calling a rule a model would be dishonest.

### Why templates instead of having an LLM write the messages?
Two reasons, and the compliance one comes first. Under India's DLT regime, transactional message content is sent against templates **registered with the operator**, so a dunning system can't invent text at send time even if you wanted it to. That constraint turns out to be a feature: every outbound message carries a stable `template_id`, only approved slots vary, and a **hallucinated amount becomes structurally impossible**. There's a test that re-renders every sent message from the registry and requires an exact match, so the agent provably cannot originate text. 40 templates cover five failure families across four channels.

### Your Hindi templates aren't in Hindi script.
Correct, and they're tagged `hi-Latn` rather than `hi` for exactly that reason — BCP 47 for Hindi in Latin script. It's an encoding constraint: an SMS in GSM-7 carries 160 characters, but **one Devanagari codepoint flips the whole message to UCS-2 and drops the limit to 70**, turning a one-part dunning SMS into three billable parts. Indian transactional SMS is overwhelmingly romanized for that reason. Two tests enforce it — no template may contain a Devanagari codepoint, and every SMS body must fit one segment. Devanagari *is* the right call on WhatsApp and email where no such limit applies; those are English-only today, and that's a gap I'd name rather than paper over.

### Is there an LLM in the loop?
**No.** Nothing in the agent path calls an LLM, which is why the whole run is deterministic and offline — same seed, byte-identical trace. What I did do is publish the eight tool specs in **function-calling shape** (`src.agent.TOOL_SPECS`), so an LLM planner *could* choose tools instead of the fixed per-action plans, with the guardrail and audit layers still underneath it. That's a design property, not a shipped feature, and I'd describe it that way.

### How do you know the agent layer didn't quietly change your headline numbers?
Because it doesn't touch them: the layer is **additive only** — four new files plus tests, and no existing module was edited. That's testable, so there's a test for it: `test_agent_does_not_mutate_the_core_pipeline_numbers` runs the canonical evaluation, runs a full agent shift, re-runs the evaluation, and asserts the net revenue is identical. Two related traps I hit and had to solve *without* touching the core: the event generator draws failure type and payment method independently (so a card failure can land on a UPI payment — fixed inside the messaging layer with an instrument-neutral family, not by editing `data.py`), and there's no day-of-month field (so `assign_day_of_month` derives one by hashing the event id, deliberately kept out of `data.py`).

### The agent runs on a different stream than the model trained on — why?
Two reasons. Methodologically it's just better: the agent is judged on **400 previously-unseen failed payments** (held-out stream, different seed), not replayed on its own training data. Practically, after `run_policy` spends the full ₹25,000 the only affordable action left is `no_action`, so every demo decision would have been trivially "do nothing" — the agent needs its own execution budget (₹4,000) to have real choices to make.

---

## Cheat-sheet — numbers on the tip of your tongue

**Setup:** 5,000 synthetic failed payments · shared budget **₹25,000** · seed 42 (stable across seeds 7/99/123/2024) · common random numbers · regret vs a feasible (budget-constrained) oracle.

**Results:**

| Policy | Net revenue | Incremental | Recovery rate | Budget spent | Net per ₹ | % of oracle |
|---|---|---|---|---|---|---|
| **RecoverIQ (TS)** | **₹1.45M** (1,446,302) | ₹1,175,629 | **37.1%** | 25,000 | 57.9 | **80.3%** |
| Oracle (feasible) | ₹1.80M (1,801,576) | ₹1,530,903 | 44.0% | 24,934 | 72.3 | 100% |
| Fixed Retry | ₹0.82M (823,489) | ₹552,816 | 21.5% | 10,000 | 82.3 | 45.7% |
| Random | ₹0.41M (407,069) | ₹136,395 | 11.9% | 25,000 | 16.3 | 22.6% |
| Do Nothing | ₹0.27M (270,673) | — | 7.0% | 0 | — | 15.0% |

**One-liners:**
- **~75% more** net revenue than "just retry"; **3.5×** Random; **80.3%** of a probability-omniscient oracle — learned from zero.
- Across 5 seeds: **₹1.38M–1.55M**, **36–40%** recovery, **~1.7×** Fixed Retry.
- Regret **bends and flattens after ~1,000 events**; baselines are linear.
- Learned **λ climbs from 0 → ~4.2**; the oracle's optimal price is **~5.9**. It lands in the right region and paces spend correctly (all ₹25,000 used, none of it front-loaded), but it does **not** fully converge to the oracle's price — part of the 19.7% gap to oracle. Do not claim convergence.
- Turning **λ-adaptation OFF costs ~35%** of net revenue — load-bearing.
- The bug fix: shadow price λ took net revenue **~₹0.57M → ~₹1.45M**.
- Fixed Retry's net-per-rupee (82.3) *beats* RecoverIQ's (57.9) — it only takes free wins; RecoverIQ spends for far more absolute revenue. Right trade for a revenue goal.

**Architecture in one breath:** 7 actions (no_action ₹0, retry_now ₹2, retry_smart_delay ₹3, sms_nudge ₹5, email_nudge ₹1.5, offer_discount ₹40, human_outreach ₹90) · 7 failure types · context = failure type, amount, prior retries, segment, method, hour · contextual **Thompson Sampling**, per-arm online **Bayesian logistic regression** with diagonal-Gaussian posterior via **streaming Laplace** · budget = **bandit-with-knapsacks**, priced by shadow price **λ** learned by **dual ascent** · score = `p·amount − (1+λ)·cost`.

**Agent-layer numbers (a representative shift — behaviour, not uplift):** 400 previously-unseen payments · held-out stream, own ₹4,000 budget · **501** tool calls · **29** guardrail overrides · **17** quiet-hours deferrals · **13** payday-aware waits · **40** registered templates (5 families × 4 channels; `en`/`hi-Latn`/`hinglish` on SMS + WhatsApp, English-only on email + voice) · **8** simulated tools · **93** tests total (44 core + 49 agent) · runs in **~2s**, no network, no API key, no LLM · audit chain verified.
