# RecoverIQ 💳

[![CI](https://github.com/Shivamparashar06/recoveriq/actions/workflows/ci.yml/badge.svg)](https://github.com/Shivamparashar06/recoveriq/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-93%20passing-brightgreen.svg)](tests/)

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

**On top of that sits an agentic execution layer** (`python agent_demo.py`) that
actually *carries out* the decisions: it checks each action against the
guardrails, works out **when** to fire it (payday-aware retries, quiet hours,
issuer-downtime backoff), renders the customer message from a **registered
template** in the customer's own language (romanized Hindi / English /
Hinglish), calls eight simulated tools in order, and writes every step to the
hash-chained audit trail. See [The agent layer](#the-agent-layer) below.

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

    subgraph Agent["Agent Layer · execution (new)"]
        AT[agent_timing.py<br/>payday-aware · quiet hours<br/>· downtime backoff] --> AG
        AM[agent_messaging.py<br/>40 registered templates<br/>hi-Latn · en · hinglish] --> AG
        AG[agent.py<br/>tool-calling executor<br/>8 simulated adapters]
    end

    B -.trained policy.-> AG
    S -.guardrails + audit.-> AG
    AG --> TRACE[(results/agent_trace.md<br/>agent_trace.json<br/>agent_audit.csv)]
```

---

## Results (Stage 2 — Evaluation Engine)

5,000 failed payments, shared budget of **₹25,000**, common random numbers so
every policy is judged on identical luck. (`seed=42`; the pattern holds across
seeds — see below.)

| Policy | Net revenue | Incremental¹ | Recovery rate | Budget spent | Net / ₹ spent | % of oracle² |
|---|--:|--:|--:|--:|--:|--:|
| **RecoverIQ** (Thompson Sampling) | **₹1,446,302** | **₹1,175,629** | **37.1%** | 25,000 | 57.9 | **80.3%** |
| Oracle (feasible, knows truth) | ₹1,801,576 | ₹1,530,903 | 44.0% | 24,934 | 72.3 | 100% |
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
**93-test pytest suite** in `tests/` (44 for Stages 1–7, 49 for the agent layer)
— including a regression guard that locks in the canonical ₹1,446,302 / 37.1%
headline numbers.

### Stage 7 — Pitch + interview prep 🎤

`docs/PITCH.md` (a 5-minute Razorpay-oriented narrative), `docs/INTERVIEW_PREP.md`
(ML / systems / business / behavioral Q&A), and `docs/ONE_PAGER.md` (an exec
summary).

---

## The agent layer

```bash
python agent_demo.py        # one command, no API key, no network, ~2s
```

Stages 1–7 **decide**. They never **act**: `evaluate.py` picks an action id and
immediately asks the environment what would have happened. Nothing composes a
message, creates a payment link, schedules anything, or records what was
actually sent to whom. This layer closes that gap.

For every failed payment it runs seven steps, all of them visible in the trace:

| Step | What happens |
|---|---|
| `OBSERVE` | read the failed payment and its context |
| `DECIDE` | ask the trained bandit for a budget-priced action |
| `GUARDRAIL` | ask the existing `SafetyGuard` if that action is permitted; if not, fall back and record the rule that fired |
| `SCHEDULE` | decide **when** — payday-aware, quiet hours, downtime backoff |
| `COMPOSE` | render the text from a **registered template** in the customer's language |
| `EXECUTE` | call the tools in order, capturing every result |
| `OUTCOME` | simulate the result and append it to the hash-chained audit trail |

**Timing is where the money is** (`src/agent_timing.py`). `insufficient_funds`
is a cash-flow state, not a permanent one — in India salaries land around the
1st, so a retry on the 28th fights an empty account while the same retry on the
1st does not. If payday is within 5 days the agent waits for it; if it is three
weeks out it does not hold the receivable and falls back to the standard delay.
Issuer downtime gets a backoff instead of an attempt burnt on a certain failure,
and outbound contact never fires between 21:00 and 09:00 — deferred, never
dropped.

**Messages come from a registry, not a model** (`src/agent_messaging.py`).
Under India's DLT regime, transactional message content is sent against
templates registered with the operator, so a dunning system cannot invent text
at send time. That constraint is a feature: every outbound message carries a
stable `template_id`, only approved slots vary, and hallucinated amounts are
structurally impossible. 40 templates cover five failure families across four
channels: SMS and WhatsApp in all three language variants, email and voice
script in English only (a gap, not a decision — those two are where the
localization work should go next). Requests for a missing combination degrade to
English on the same channel rather than failing. (Card-shaped failures landing on
a UPI or wallet payment automatically switch to instrument-neutral wording — no
customer is told to update a card they never used.)

The language variants are `en`, **`hi-Latn`** and `hinglish`. `hi-Latn` is Hindi
written in Latin script, and the BCP 47 tag says so rather than claiming a script
the templates do not use: an SMS in GSM-7 carries 160 characters, but a single
Devanagari codepoint switches the whole message to UCS-2 and drops the limit to
70 — turning a one-part dunning SMS into three billable parts. Indian
transactional SMS is romanized for exactly that reason. Devanagari *is* the right
call on WhatsApp and email, where no such limit applies; not having it there is a
real gap, not a design choice. A test asserts no template smuggles a Devanagari
codepoint in, and another asserts every SMS body still fits one segment.

**Eight tools, all simulated** (`src/agent.py`): `create_payment_link`,
`send_sms`, `send_whatsapp`, `send_email`, `schedule_retry`, `apply_discount`,
`escalate_to_human`, `no_op`. Every result is stamped `"simulated": true`. The
tool boundary is real; the far side is a stub, and wiring a live provider means
replacing function bodies and nothing else. The specs are published in
function-calling shape (`src.agent.TOOL_SPECS`) so an LLM planner could choose
them instead of the fixed per-action plans — with the guardrail and audit layers
still underneath. **Nothing here calls an LLM today**, which is why the whole
path is deterministic and runs offline.

### Method, and what the numbers do and do not mean

The bandit is trained on the canonical seed-42 stream (5,000 events, ₹25,000).
The agent then works a shift of **400 previously-unseen failed payments**
(held-out stream, different seed) on its own ₹4,000 execution budget — so it is
judged on events the model has never seen. A representative shift:

| | |
|---|--:|
| Failed payments handled | 400 |
| Tool calls executed | 501 |
| Guardrail overrides | 29 |
| Quiet-hours deferrals | 17 |
| Payday-aware waits | 13 |
| Languages used | en, hi-Latn, hinglish |
| Audit chain verified | ✅ |

> **This demonstrates behaviour, not uplift.** There is no real customer in the
> loop — outcomes come from the same synthetic environment the model was
> evaluated on, and that environment has no notion of payday. So the shift shows
> *what the agent does and refuses to do*; it cannot and does not claim the
> timing rules lift recovery by any particular percentage. Establishing that
> needs a live A/B test. The timing rules are also **rules, not a learned
> model** — a learned timing policy is the obvious next step, and calling a
> hand-set rule a model would be dishonest.

Full output, including five annotated traces (a payday wait, a guardrail
refusing to contact a suppressed customer, a quiet-hours deferral, a Hindi
message, and a downtime backoff), lands in **`results/agent_trace.md`**, with
machine-readable decisions in `results/agent_trace.json` and the shift's audit
chain in `results/agent_audit.csv`.

**Nothing existing was modified.** The layer is four new files plus tests; the
bandit, environment, evaluation and safety modules are imported and used exactly
as they already were — which is why the canonical seed-42 numbers above are
unchanged and the original 44 tests still pass. A regression test
(`test_agent_does_not_mutate_the_core_pipeline_numbers`) asserts precisely that.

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

# The agent layer, end to end (no API key, no network):
python agent_demo.py          # -> results/agent_trace.md / .json / agent_audit.csv

# Explore interactively:
streamlit run app.py          # or: make app
open results/dashboard.html   # the zero-dependency dashboard

# Single policy (CLI):
python run_experiment.py --policy recoveriq
python run_experiment.py --policy fixed --seed 7

# Tests:
make test                     # python -m pytest -q  (93 tests)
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
├── agent_demo.py              # Agent layer: end-to-end execution over a held-out shift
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
│   ├── safety.py              # Stage 5: guardrails + hash-chained audit trail
│   ├── agent.py               # Agent: tool-calling executor (8 simulated adapters)
│   ├── agent_messaging.py     # Agent: registered multilingual template registry
│   └── agent_timing.py        # Agent: payday-aware retries, quiet hours, backoff
├── tests/                     # 93 pytest tests across all modules
├── docs/                      # Stage 7: PITCH.md, INTERVIEW_PREP.md, ONE_PAGER.md
├── data/                      # generated events + decision logs + audit trail (CSV)
└── results/                   # metrics, charts, explanations, safety, dashboard.html,
                               # agent_trace.md / .json, agent_audit.csv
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
