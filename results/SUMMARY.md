# RecoverIQ — Stage 2 Evaluation: Results Read-out

*5,000 synthetic failed payments · shared budget of Rs 25,000 · identical event
stream and common random numbers so every policy is judged on the same luck.
Seed 42; the pattern holds across seeds.*

## The headline

RecoverIQ recovers **37.1%** of failed payments and generates **Rs 1.45M in net
revenue** — versus **Rs 0.82M (21.5%)** for a fixed "always retry" strategy and
**Rs 0.41M (11.9%)** for random action selection. Against a do-nothing baseline
(only spontaneous recoveries, Rs 0.27M), RecoverIQ's **incremental** net revenue
is **Rs 1.18M — more than double** the Rs 0.55M that fixed-retry adds. It captures
**80%** of what a probability-omniscient oracle could achieve under the same
budget, having started knowing nothing.

| Policy | Net revenue | Incremental | Recovery rate | Spend | Net / Rs |
|---|--:|--:|--:|--:|--:|
| **RecoverIQ** | **Rs 1,446,302** | **Rs 1,175,629** | **37.1%** | 25,000 | 57.9 |
| Oracle (feasible) | Rs 1,801,576 | Rs 1,530,903 | 44.0% | 24,935 | 72.3 |
| Fixed Retry | Rs 823,489 | Rs 552,816 | 21.5% | 10,000 | 82.3 |
| Random | Rs 407,069 | Rs 136,395 | 11.9% | 25,000 | 16.3 |
| Do Nothing | Rs 270,673 | — | 7.0% | 0 | — |

## Why RecoverIQ wins

The whole game is that **different failures respond to different actions**, and a
good policy has to (a) figure that out and (b) spend a limited budget where it
earns the most. Fixed-retry only ever rescues the *transient* failures — network
errors, some bank downtime — and is blind to everything else; it recovers 21.5%
essentially for free but leaves most of the money on the table. Random spreads
its budget uniformly, blows through it in ~1,100 events, and then can only sit on
its hands.

RecoverIQ learns the failure→action structure online and allocates accordingly:
it leans heavily on **cheap, high-yield** actions — `retry_smart_delay` (~2,150
events) for insufficient-funds and bank-downtime, `retry_now` (~840) for network
errors — layers in nudges (`sms`/`email`) for cases a customer can fix, and is
**deliberately sparing** with the expensive `offer_discount` (~100) and
`human_outreach` (~90), reserving them for high-value payments where the expected
recovery outweighs the cost. That allocation is visible in `action_mix.png`.

## The two mechanisms that make it work

**Contextual Thompson Sampling** gives each action its own online Bayesian
logistic model of `P(recover | context)`. Sampling from the posterior (rather
than acting on the mean) is what balances exploration and exploitation — uncertain
actions occasionally get their shot, and the posterior tightens with evidence.
The payoff of learning is clearest in `cumulative_regret.png`: RecoverIQ's regret
**bends and flattens** after ~1,000 events, while Fixed-Retry and Random accrue
regret linearly forever.

**A learned budget price (λ).** The budget makes this a bandit-with-knapsacks
problem. RecoverIQ prices a rupee of budget with a shadow price λ and learns it
by online dual ascent — spend too fast and λ rises (expensive actions get
suppressed), too slow and it falls. `budget_shadow_price.png` shows λ climbing
from 0 and then oscillating right around the oracle's optimal price of 5.9. This
matters a lot: with λ-adaptation switched off, net revenue drops ~35%.

## One honest nuance

Fixed-retry posts a *higher net-per-rupee* (82.3) than RecoverIQ (57.9). That's
not RecoverIQ losing — retrying is nearly free, so fixed-retry only ever collects
the cheapest wins and never risks a rupee on anything hard. RecoverIQ chooses to
**deploy** the budget on harder, higher-value recoveries, trading some efficiency
for far more absolute revenue. When the goal is revenue recovered, that's the
right trade.

## Caveats

The environment is synthetic and hand-designed (realistic and learnable, not
fitted to real data), so absolute numbers are directional. Budget allocation is
greedy-in-time with an online shadow price; a full offline knapsack would do
slightly better. Regret is measured against a *feasible* oracle that plays under
the same budget rule, so it reflects the cost of *learning*, not the cost of the
budget.

## What Stage 2 produced

The Evaluation Engine (`evaluate.py` + `src/evaluation.py`) runs all policies
under one budget and emits: the metrics table (`results/summary_metrics.csv`),
seven charts (`results/*.png`), and full auditable per-event decision logs for
every policy (`data/decision_log_*.csv`). All reproducible via `python evaluate.py`.
