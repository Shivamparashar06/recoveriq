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
| Oracle (feasible) | ₹1.80M | ₹1,530,903 | 44.0% | 24,935 | 72.3 | 100% |
| Fixed Retry (always retry) | ₹0.82M | ₹552,816 | 21.5% | 10,000 | 82.3 | 45.7% |
| Random | ₹0.41M | ₹136,395 | 11.9% | 25,000 | 16.3 | 22.6% |
| Do Nothing | ₹0.27M | — | 7.0% | 0 | — | 15.0% |

**~75% more** net revenue than "just retry", **3.5×** Random, and **80% of a probability-omniscient oracle — learned from zero.** Stable across 5 seeds (₹1.38M–1.55M, 36–40% recovery, ~1.7× Fixed Retry). Cumulative regret **flattens after ~1,000 events** while baselines stay linear; learned **λ converges to ~5.9**, the oracle's optimal price.

### Key differentiators
- **Learns online** from bandit feedback — no labeled dataset, no retraining; posterior updates per event.
- **Budget-aware** via a learned shadow price λ — spends where it pays off, paces across the stream (the load-bearing idea).
- **Explainable** — per-decision "why this action" grounded in the model's *real* estimated probabilities and values (no invented numbers).
- **Safe & auditable** — guardrails (cost/benefit floor, min-amount thresholds, per-customer contact caps, do-not-contact list, hard caps on human/discount) + a **hash-chained, tamper-evident audit log** of every decision.
- **Production-shaped** — pytest suite, GitHub Actions CI, Dockerfile, Streamlit + self-contained HTML dashboard.
- **Honest about the economics** — Fixed Retry has higher net-per-rupee (82.3 vs 57.9) because it only takes near-free wins; RecoverIQ deliberately deploys budget on harder, higher-value recoveries for **far more absolute revenue** — the right trade when the goal is total recovered revenue.

### Honest limitations
The environment is **synthetic** — realistic and learnable, but not fitted to real data — so absolute rupee figures are *directional*; the **methodology is the contribution.** Budget allocation is greedy-in-time with an online shadow price (a full offline knapsack/LP would do slightly better; the feasible oracle uses the same greedy mechanism, so reported regret is a fair *learning* gap). The recovery-outcome simulator is a modeling assumption — on real data you'd learn the reward model and validate via holdout / off-policy evaluation.
