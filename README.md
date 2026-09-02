# RecoverIQ 💳

[![CI](https://github.com/Shivamparashar06/recoveriq/actions/workflows/ci.yml/badge.svg)](https://github.com/Shivamparashar06/recoveriq/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-44%20passing-brightgreen.svg)](tests/)

**Failed-payment recovery as a contextual bandit.** When a subscription or
checkout payment fails, a business can retry it, nudge the customer (SMS / email),
offer a discount, or put a human on it — each with a different cost and a
different chance of success *depending on why the payment failed*. RecoverIQ
learns, online and under a fixed budget, **which recovery action to take on each
failed payment** to maximize recovered revenue — and it can **explain** and
**police** every decision it makes.

> A dumb "just retry the card" strategy recovers ~21% of failed payments here.
> RecoverIQ recovers **~37%** and generates **~75% more net revenue** on the
> same budget — by spending its money where it actually pays off.

This is one integrated project spanning seven stages: a learning core, a fair
evaluation harness, a grounded natural-language explainer, two dashboards,
operational safety guardrails with a tamper-evident audit trail, deployment
packaging with CI, and a full interview/pitch narrative.

---

## Architecture

```mermaid
flowchart LR
    subgraph Core["Stage 1 · Core Engine"]
        D[data.py<br/>synthetic failed payments] --> F[features.py<br/>context vector]
        F --> B[bandit.py<br/>contextual Thompson Sampling<br/>+ budget shadow price λ]
        E[environment.py<br/>hidden ground truth<br/>+ common random numbers]
    end

    subgraph Eval["Stage 2 · Evaluation"]
        B --> EV[evaluation.py<br/>run under budget + oracle + regret]
        BL[baselines.py<br/>Random · Fixed-Retry · Do-Nothing] --> EV
        E --> EV
        EV --> M[(metrics + charts)]
    end

    B --> X[Stage 3 · explainer.py<br/>grounded 'why this action']
    EV --> S[Stage 5 · safety.py<br/>guardrails + hash-chained audit]

    M --> DASH[Stage 4 · Dashboards<br/>app.py Streamlit + dashboard.html]
    X --> DASH
    S --> DASH

    DASH --> DEP[Stage 6 · Docker + CI + tests]
    DEP --> PITCH[Stage 7 · pitch + interview prep]
```

---

## Results (Stage 2 — Evaluation Engine)

5,000 failed payments, shared budget of **₹25,000**, common random numbers so
every policy is judged on identical luck. (`seed=42`; the pattern holds across
seeds — see below.)

| Policy | Net revenue | Incremental¹ | Recovery rate | Budget spent | Net / ₹ spent | % of oracle² |
|---|--:|--:|--:|--:|--:|--:|
| **RecoverIQ** (Thompson Sampling) | **₹1,446,302** | **₹1,175,629** | **37.1%** | 25,000 | 57.9 | **80.3%** |
| Oracle (feasible, knows truth) | ₹1,801,576 | ₹1,530,903 | 44.0% | 24,935 | 72.3 | 100% |
| Fixed Retry (always retry) | ₹823,489 | ₹552,816 | 21.5% | 10,000 | 82.3 | 45.7% |
| Random | ₹407,069 | ₹136,395 | 11.9% | 25,000 | 16.3 | 22.6% |
| Do Nothing | ₹270,673 | — | 7.0% | 0 | — | 15.0% |

¹ Net revenue above the "Do Nothing" line (only spontaneous recoveries).
² Share of the feasible-oracle net revenue captured.

**Robustness** (5 seeds): RecoverIQ nets ₹1.38M–1.55M (36–40% recovery),
consistently ~1.7× Fixed Retry, ~3.4× Random, and 80–85% of the oracle.

> **Read the efficiency column carefully.** Fixed Retry has a higher *net-per-rupee*
> (82.3) than RecoverIQ (57.9) — because retrying is nearly free, it only ever
> collects the cheap "free lunch" recoveries. RecoverIQ deliberately *deploys* the
> budget on harder cases, generating far more **absolute** net revenue. Efficiency
> vs. total value is a real trade-off, and RecoverIQ wins the one that matters for
> revenue.

---

## The seven stages

### Stage 1 — Core Engine ✅

**The decision.** For each failed payment we observe context — failure reason,
amount, prior retry count, customer segment, payment method, time of day — and
must pick one of 7 actions:

`no_action · retry_now · retry_smart_delay · sms_nudge · email_nudge · offer_discount · human_outreach`

**The learner (`src/bandit.py`).** Contextual **Thompson Sampling**. Each action
owns an online Bayesian logistic regression predicting `P(recover | context)`
(diagonal-Gaussian posterior, streaming Laplace update — Chapelle & Li, 2011).
At each event we *sample* weights from each arm's posterior, convert to a
recovery probability, and score actions by **expected net value**
`p · amount − (1 + λ)·cost`. Sampling is what drives exploration; the posterior
sharpens as evidence accrues.

**The budget (`λ`).** A hard budget makes this a *bandit with knapsacks*
problem. We price the budget with a shadow price **λ** (a Lagrange multiplier)
and learn it online by dual ascent: spend faster than the per-event budget rate
and λ rises (expensive actions get suppressed), slower and it falls. This paces
spend across the whole stream instead of blowing it up front, and reserves
`human_outreach` / `offer_discount` for genuinely high-value payments.
(Turning λ-adaptation off drops net revenue by ~35% — it earns its keep.)

**The environment (`src/environment.py`).** The hidden ground truth. A
`failure_type × action` probability matrix encodes the domain logic (a network
error just needs a retry; an expired card needs the customer to act; a risk
block only clears with a human), then context shifts every probability. The
policies never see it — they must learn it. **Common random numbers** (one
pre-drawn uniform per event×action) make the comparison fair and low-variance.

### Stage 2 — Evaluation Engine ✅

`evaluate.py` runs every policy over the same stream under the same budget, plus
a **feasible oracle** that knows the true probabilities (its λ solved by
bisection). It produces the decision logs, the metrics table above, regret
curves, and seven charts in `results/`. Regret is measured against the feasible
oracle, so it isolates what RecoverIQ loses to *learning*, not to the budget.

### Stage 3 — AI Explainer 🤖

`src/explainer.py` + `explain.py` attach a plain-English **"why this action"** to
every decision, grounded in the model's *own* learned probabilities and
budget-priced values — it never invents numbers. Example (real output):

> ₹8,000 expired card on a vip customer paying by card — the saved card is
> expired, so retries can't succeed until the customer updates it. RecoverIQ
> chose to escalate to human outreach — it estimates a 44% recovery chance at
> ₹90 cost, an expected net of ₹3,436. That's the top risk-adjusted bet…

Two layers: a deterministic template (always on, reproducible, offline) and an
**optional** LLM polish layer that only rephrases the given facts into prose
(`RECOVERIQ_LLM=1` + an API key). With no key, it degrades gracefully to the
template. Because the LLM only rewrites supplied facts, it can't hallucinate
probabilities or amounts. See `results/explanations_sample.md`.

### Stage 4 — Dashboards 📊

Two ways to see the system, both included:

- **Streamlit control room (`app.py`)** — a Razorpay-styled operator UI with five
  tabs: Overview, Decision Explorer (filter + read the grounded explanation for
  any decision), a **Live Explainer** (score a *custom* failed payment through the
  trained model in real time), Safety & Audit (with one-click chain
  re-verification), and Charts. The sidebar can regenerate every artifact.
- **Standalone HTML dashboard (`build_dashboard.py` → `results/dashboard.html`)** —
  a single self-contained file (charts base64-inlined, data inlined as JSON) that
  opens in any browser with **no server, no install, and no network**. Ideal for
  sharing the project or an offline demo.

### Stage 5 — Safety & audit trail 🛡️

`src/safety.py` + `safety_demo.py` wrap any policy in operational guardrails —
a cost/benefit floor, minimum-amount gates on expensive actions, per-customer
contact-frequency caps, a do-not-contact suppression list, and global volume
caps. When the policy's choice is vetoed it re-picks among *allowed* actions, and
every override is logged with the rule that fired. Every decision is also
appended to a **hash-chained audit trail** (`row_hash = sha256(prev_hash +
row)`), so any tampering with a past record breaks the chain — tamper-evident by
construction.

On the canonical run: **107 of 5,000** decisions vetoed (2.14%), 31 customers on
the do-not-contact list, audit chain verified across all 5,000 rows. And the
**cost of safety is negative** — guarded net revenue is **₹1,518,628 vs
₹1,446,302** unguarded (**+₹72,326, +5.0%**, recovery 38.6% vs 37.1%): the
guardrails block low-value expensive spends the greedy learner sometimes
explores, so **safety more than pays for itself here**. See
`results/safety_summary.md`.

### Stage 6 — Deployment + packaging + tests 🚀

`Dockerfile` (bakes all artifacts at build, serves the dashboard on 8501),
`Makefile` (`setup`/`all`/`test`/`app`/…), a GitHub Actions CI workflow
(`.github/workflows/ci.yml`) running the suite on Python 3.10–3.12, and a
**44-test pytest suite** in `tests/` — including a regression guard that locks in
the canonical ₹1,446,302 / 37.1% headline numbers.

### Stage 7 — Pitch + interview prep 🎤

`docs/PITCH.md` (a 5-minute Razorpay-oriented narrative), `docs/INTERVIEW_PREP.md`
(ML / systems / business / behavioral Q&A), and `docs/ONE_PAGER.md` (an exec
summary).

---

## Quickstart

```bash
git clone https://github.com/Shivamparashar06/recoveriq.git
cd recoveriq

pip install -r requirements.txt        # or: make setup   (adds pytest)

# Run the whole pipeline (Stage 2 -> 3 -> 5 -> 4), in order:
make all
#   equivalently:
#   python evaluate.py        # metrics + charts        -> data/, results/
#   python explain.py         # grounded explanations   -> results/explanations_sample.md
#   python safety_demo.py     # guardrails + audit chain-> results/safety_summary.md
#   python build_dashboard.py # standalone HTML         -> results/dashboard.html

# Explore interactively:
streamlit run app.py          # or: make app
open results/dashboard.html   # the zero-dependency dashboard

# Single policy (CLI):
python run_experiment.py --policy recoveriq
python run_experiment.py --policy fixed --seed 7

# Tests:
make test                     # python -m pytest -q  (44 tests)
```

### Docker

```bash
docker build -t recoveriq .
docker run -p 8501:8501 recoveriq     # -> http://localhost:8501
```

Everything is seeded and reproducible. Knobs live in `src/config.py`
(`TOTAL_BUDGET`, `N_EVENTS`, `ACTIONS`/costs, `GLOBAL_SEED`).

---

## Project structure

```
recoveriq/
├── app.py                     # Stage 4: Streamlit control room (5 tabs, live explainer)
├── build_dashboard.py         # Stage 4: standalone self-contained dashboard.html
├── evaluate.py                # Stage 2: run all policies, metrics + charts
├── explain.py                 # Stage 3: attach grounded explanations to every decision
├── safety_demo.py             # Stage 5: guarded vs unguarded run + audit chain
├── run_experiment.py          # run a single policy (CLI)
├── Dockerfile · Makefile      # Stage 6: containerize + task runner
├── requirements.txt · requirements-dev.txt · pytest.ini · LICENSE
├── .github/workflows/ci.yml   # Stage 6: CI (pytest + pipeline smoke test)
├── src/
│   ├── config.py              # actions, costs, failure types, budget, seeds
│   ├── data.py                # synthetic failed-payment generator (+ customer_id)
│   ├── features.py            # event -> context vector
│   ├── environment.py         # ground-truth probabilities + recovery simulator
│   ├── bandit.py              # contextual Thompson Sampling + budget shadow price
│   ├── baselines.py           # Random, Fixed-Retry, Do-Nothing
│   ├── evaluation.py          # run policies under budget, metrics, oracle, regret
│   ├── explainer.py           # Stage 3: grounded NL explanations (+ optional LLM)
│   └── safety.py              # Stage 5: guardrails + hash-chained audit trail
├── tests/                     # Stage 6: 44 pytest tests across all modules
├── docs/                      # Stage 7: PITCH.md, INTERVIEW_PREP.md, ONE_PAGER.md
├── data/                      # generated events + decision logs + audit trail (CSV)
└── results/                   # metrics, charts, explanations, safety, dashboard.html
```

---

## Notes & honest limitations

- The environment is **synthetic**; the probability matrix is hand-designed to be
  realistic and learnable, not fitted to real data. Numbers are directional.
- Budget allocation is greedy-in-time with an online shadow price. A globally
  optimal allocator (offline knapsack / full BwK) would do a little better; the
  feasible oracle here already uses the same greedy mechanism, so the reported
  regret is a fair learning gap, not a budget-scheduling artifact.
- The optional LLM layer in the explainer only *rephrases* model-supplied facts;
  all numbers shown are computed deterministically from the bandit's posterior.

---

## License

MIT — see [LICENSE](LICENSE).
