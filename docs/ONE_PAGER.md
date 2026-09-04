# RecoverIQ — One-Pager

**A failed-payment recovery engine that learns — online, from zero — which recovery action to take on each declined payment to maximize recovered revenue under a fixed budget.**

---

### The problem
When a payment fails (card declined, insufficient funds, bank timeout, risk block…), a business can retry now, retry after a smart delay, send an SMS, send an email, offer a discount, put a human on it, or do nothing. Each action has a **different cost** and a **different success probability that depends on *why* the payment failed** — and the recovery budget is finite. Which action do you take on *each* failed payment to recover the most revenue? For a payments platform like **Razorpay**, this is a real product surface (smart retries / dunning) and near-pure margin: it's revenue that already wanted to happen.

### The approach
RecoverIQ is a **contextual multi-armed bandit with a budget constraint (bandit-with-knapsacks)**. Each of 7 actions owns an online **Bayesian logistic regression** predicting P(recover | context); at every event it uses **Thompson Sampling** — sample each arm's weights, score by expected net value `p·amount − (1+λ)·cost`, play the best affordable action, update the posterior via a streaming Laplace approximation. The budget is priced by a **shadow price λ (Lagrange multiplier) learned online by dual ascent** — spend too fast and λ rises to suppress expensive actions, too slow and it falls — pacing spend across the whole stream and reserving costly actions for high-value payments. **Turning λ off costs ~35% of net revenue.**

### Results
*5,000 synthetic failed payments · shared budget ₹25,000 · seed 42 · common random numbers · regret vs a feasible (budget-constrained) oracle.*

| Policy | Net revenue | Incremental | Recovery rate | Budget spent | Net per ₹ | % of oracle |
|---|---|---|---|---|---|---|
| **RecoverIQ (Thompson Sampling)** | **₹1.45M** | ₹1,175,629 | **37.1%** | 25,000 | 57.9 | **80.3%** |
| Oracle (feasible) | ₹1.80M | ₹1,530,903 | 44.0% | 24,934 | 72.3 | 100% |
| Fixed Retry (always retry) | ₹0.82M | ₹552,816 | 21.5% | 10,000 | 82.3 | 45.7% |
| Random | ₹0.41M | ₹136,395 | 11.9% | 25,000 | 16.3 | 22.6% |
| Do Nothing | ₹0.27M | — | 7.0% | 0 | — | 15.0% |

**~75% more** net revenue than "just retry", **3.5×** Random, and **80% of a probability-omniscient oracle — learned from zero.** Stable across 5 seeds (₹1.38M–1.55M, 36–40% recovery, ~1.7× Fixed Retry). Cumulative regret **flattens after ~1,000 events** while baselines stay linear; learned **λ settles around 4.2** against the oracle's optimal **5.9** — the right region and correctly paced, though not full convergence.

### The agentic execution layer
Everything above **decides**. It never **acts** — it picks an action id and asks the environment what would have happened. On top of it sits an execution layer (`python agent_demo.py`, ~2s, no API key, no network) that carries the decision out for real: **OBSERVE → DECIDE → GUARDRAIL → SCHEDULE → COMPOSE → EXECUTE → OUTCOME**, every step visible in the trace.

- **It can refuse.** The guardrails are consulted *before* acting; when the model asks for something a rule forbids, the agent falls back and records which rule stopped it. An agent you hand a budget to has to be able to say no.
- **It decides *when*.** `insufficient_funds` is a cash-flow state, not a permanent one — if payday is within 5 days it waits for the money rather than burning a retry on an empty account. Issuer downtime gets a backoff; outbound contact never fires 21:00–09:00 (deferred, never dropped).
- **It cannot invent text.** Every message comes from one of 40 **registered templates** with a stable `template_id` — only approved slots vary, so a hallucinated amount is structurally impossible. Variants: `en`, `hi-Latn` (romanized Hindi — one Devanagari codepoint would flip an SMS from GSM-7's 160 chars to UCS-2's 70, tripling billable parts), `hinglish`.
- **Eight tools, all simulated**, each result stamped `"simulated": true`. The specs are published in function-calling shape so an LLM planner could choose them, with the guardrails and audit trail still underneath. **Nothing calls an LLM today** — which is why the whole path is deterministic and offline.

A representative shift — **400 previously-unseen** failed payments (held-out stream, own ₹4,000 budget): 501 tool calls, 29 guardrail overrides, 17 quiet-hours deferrals, 13 payday-aware waits, audit chain verified.

> **This demonstrates behaviour, not uplift.** No real customer is in the loop, and the synthetic environment has no notion of payday — so the shift shows *what the agent does and refuses to do*. It makes no claim that the timing rules lift recovery by any percentage; that needs a live A/B test. The timing rules are also **rules, not a learned model.**

The layer is **additive only** — four new files plus tests, no existing module edited, which is why the seed-42 numbers above are unchanged and the original 44 tests still pass. A regression test asserts exactly that.

### Key differentiators
- **Learns online** from bandit feedback — no labeled dataset, no retraining; posterior updates per event.
- **Budget-aware** via a learned shadow price λ — spends where it pays off, paces across the stream (the load-bearing idea).
- **Explainable** — per-decision "why this action" grounded in the model's *real* estimated probabilities and values (no invented numbers).
- **Safe & auditable** — guardrails (cost/benefit floor, min-amount thresholds, per-customer contact caps, do-not-contact list, hard caps on human/discount) + a **hash-chained, tamper-evident audit log** of every decision.
- **Acts, not just decides** — the execution layer above turns a chosen action into scheduled, composed, tool-called, audited reality.
- **Production-shaped** — 93-test pytest suite, GitHub Actions CI, Dockerfile, Streamlit + self-contained HTML dashboard.
- **Honest about the economics** — Fixed Retry has higher net-per-rupee (82.3 vs 57.9) because it only takes near-free wins; RecoverIQ deliberately deploys budget on harder, higher-value recoveries for **far more absolute revenue** — the right trade when the goal is total recovered revenue.

### Honest limitations
The environment is **synthetic** — realistic and learnable, but not fitted to real data — so absolute rupee figures are *directional*; the **methodology is the contribution.** Budget allocation is greedy-in-time with an online shadow price (a full offline knapsack/LP would do slightly better; the feasible oracle uses the same greedy mechanism, so reported regret is a fair *learning* gap). The recovery-outcome simulator is a modeling assumption — on real data you'd learn the reward model and validate via holdout / off-policy evaluation.
