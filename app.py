"""
RecoverIQ — Streamlit control room.

A Razorpay-style operator/analyst view over the whole project. Five tabs:

    Overview        headline KPIs + head-to-head + the money charts
    Decision Explorer   filter the decision log and read the AI Explainer's
                        grounded "why this action" for any single decision
    Live Explainer  score a *custom* failed payment through the trained model
                    and see the recommended action + explanation, live
    Safety & Audit  guardrail overrides, the cost of safety, and a one-click
                    tamper-evident re-verification of the hash-chained audit log
    Charts          every chart the Evaluation Engine produced

Run:
    pip install -r requirements.txt
    streamlit run app.py

The sidebar can (re)generate every artifact by calling the same pipelines as
`python evaluate.py`, `python explain.py`, and `python safety_demo.py`.
"""
from __future__ import annotations

import json
import os

import pandas as pd
import streamlit as st

from src import config

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
RESULTS_DIR = os.path.join(BASE, "results")

st.set_page_config(page_title="RecoverIQ", page_icon="💳", layout="wide")

# ----------------------------------------------------------------------------
# Light Razorpay-ish theme (navy + blue), polished metric cards.
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
      :root { --navy:#0d2540; --blue:#2b84ea; }
      .stApp { background:#f5f7fa; }
      section[data-testid="stSidebar"] { background:#0d2540; }
      section[data-testid="stSidebar"] * { color:#eaf1fb !important; }
      section[data-testid="stSidebar"] .stButton>button {
        background:#2b84ea; color:#fff; border:0; font-weight:600; }
      div[data-testid="stMetric"] {
        background:#fff; border:1px solid #e4e9f0; border-radius:12px;
        padding:14px 16px; box-shadow:0 4px 14px rgba(13,37,64,.05); }
      div[data-testid="stMetricLabel"] { color:#5b6b7f; }
      h1,h2,h3 { color:#0d2540; }
      .riq-hero { background:linear-gradient(120deg,#0d2540,#123a63); color:#fff;
        padding:22px 26px; border-radius:14px; margin-bottom:8px; }
      .riq-hero h1 { color:#fff; margin:0; font-size:26px; }
      .riq-hero p { color:#c7d7ea; margin:6px 0 0; font-size:14px; }
      .riq-callout { background:#f0f6ff; border:1px solid #d5e6fb; border-radius:10px;
        padding:16px 18px; font-size:15px; line-height:1.55; }
      .riq-badge-ok { background:#e6f7ee; color:#137a43; padding:4px 12px;
        border-radius:999px; font-weight:700; font-size:13px; }
      .riq-badge-bad { background:#fdecec; color:#b42318; padding:4px 12px;
        border-radius:999px; font-weight:700; font-size:13px; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _rs(x: float) -> str:
    try:
        return f"₹{float(x):,.0f}"
    except (TypeError, ValueError):
        return "–"


def _exists(*paths) -> bool:
    return all(os.path.exists(p) for p in paths)


METRICS_CSV = os.path.join(RESULTS_DIR, "summary_metrics.csv")
EXPLAINED_CSV = os.path.join(DATA_DIR, "decision_log_recoveriq_explained.csv")
PLAIN_LOG_CSV = os.path.join(DATA_DIR, "decision_log_recoveriq.csv")
SAFETY_JSON = os.path.join(RESULTS_DIR, "safety_summary.json")
OVERRIDES_CSV = os.path.join(RESULTS_DIR, "safety_overrides.csv")
AUDIT_CSV = os.path.join(DATA_DIR, "audit_trail.csv")

CHARTS = [
    ("cumulative_net_revenue.png", "Cumulative net revenue"),
    ("cumulative_regret.png", "Cumulative regret vs oracle"),
    ("recovery_rate.png", "Recovery rate"),
    ("budget_efficiency.png", "Budget efficiency"),
    ("spend_vs_revenue.png", "Spend vs revenue recovered"),
    ("action_mix.png", "Action allocation"),
    ("budget_shadow_price.png", "Learned budget price (lambda)"),
]


@st.cache_resource(show_spinner=False)
def _trained_bandit():
    """Reproduce the canonical RecoverIQ run once; reused by the Live Explainer."""
    from src import data, features
    from src.environment import RecoveryEnvironment
    from src.bandit import ThompsonSamplingBandit
    from src.evaluation import run_policy

    df = data.generate_events(config.N_EVENTS, config.GLOBAL_SEED)
    X = features.build_feature_matrix(df)
    env = RecoveryEnvironment(df, config.GLOBAL_SEED)
    bandit = ThompsonSamplingBandit(seed=config.GLOBAL_SEED, budget=config.TOTAL_BUDGET,
                                    horizon=len(df))
    run_policy(bandit, df, X, env, config.TOTAL_BUDGET)
    return bandit


# ----------------------------------------------------------------------------
# Sidebar — brand, pipeline controls, artifact status.
# ----------------------------------------------------------------------------
st.sidebar.title("💳 RecoverIQ")
st.sidebar.caption("Contextual-bandit failed-payment recovery")

st.sidebar.markdown("**Generate / refresh artifacts**")
if st.sidebar.button("▶ Run evaluation (Stage 2)", use_container_width=True):
    with st.spinner("Running RecoverIQ vs baselines + oracle ..."):
        import evaluate
        evaluate.main()
    st.cache_data.clear()
    st.sidebar.success("Evaluation done.")
if st.sidebar.button("🤖 Run explainer (Stage 3)", use_container_width=True):
    with st.spinner("Explaining every decision ..."):
        import explain
        explain.main()
    st.cache_data.clear()
    st.sidebar.success("Explanations done.")
if st.sidebar.button("🛡 Run safety demo (Stage 5)", use_container_width=True):
    with st.spinner("Running guarded vs unguarded + audit chain ..."):
        import safety_demo
        safety_demo.main()
    st.cache_data.clear()
    st.sidebar.success("Safety run done.")

st.sidebar.divider()
st.sidebar.markdown("**Artifacts**")
for label, ok in [
    ("Stage 2 · metrics + charts", _exists(METRICS_CSV)),
    ("Stage 3 · explanations", _exists(EXPLAINED_CSV)),
    ("Stage 5 · safety + audit", _exists(SAFETY_JSON, AUDIT_CSV)),
]:
    st.sidebar.write(("✅ " if ok else "⬜ ") + label)

# ----------------------------------------------------------------------------
# Gate: need at least the Stage 2 metrics to render anything meaningful.
# ----------------------------------------------------------------------------
if not _exists(METRICS_CSV):
    st.markdown('<div class="riq-hero"><h1>RecoverIQ</h1>'
                '<p>Contextual-bandit failed-payment recovery.</p></div>',
                unsafe_allow_html=True)
    st.info("No results yet. Use **Run evaluation (Stage 2)** in the sidebar "
            "(or run `python evaluate.py`) to generate metrics and charts.")
    st.stop()


@st.cache_data(show_spinner=False)
def _load_metrics():
    return pd.read_csv(METRICS_CSV, index_col=0)


@st.cache_data(show_spinner=False)
def _load_log():
    path = EXPLAINED_CSV if os.path.exists(EXPLAINED_CSV) else (
        PLAIN_LOG_CSV if os.path.exists(PLAIN_LOG_CSV) else None)
    return pd.read_csv(path) if path else None


metrics = _load_metrics()
riq = metrics.loc["RecoverIQ"]

# ----------------------------------------------------------------------------
# Hero + KPI row.
# ----------------------------------------------------------------------------
st.markdown(
    '<div class="riq-hero"><h1>RecoverIQ — payment recovery, optimized</h1>'
    '<p>Every policy sees the same failed-payment stream under the same budget. '
    'RecoverIQ learns, online, <i>which</i> recovery action to take on <i>each</i> '
    'payment — and can explain and police every call.</p></div>',
    unsafe_allow_html=True,
)

fixed = metrics.loc["Fixed Retry"] if "Fixed Retry" in metrics.index else None
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Net revenue recovered", _rs(riq["net_revenue"]),
          delta=(f"{_rs(riq['net_revenue'] - fixed['net_revenue'])} vs Fixed Retry"
                 if fixed is not None else None))
k2.metric("Recovery rate", f"{riq['recovery_rate_pct']:.1f}%",
          delta=(f"{riq['recovery_rate_pct'] - fixed['recovery_rate_pct']:+.1f} pts"
                 if fixed is not None else None))
k3.metric("Incremental vs do-nothing",
          _rs(riq.get("incremental_net_revenue", float("nan"))),
          help="Net revenue above doing nothing (spontaneous recoveries only).")
k4.metric("Net per ₹ spent", f"{riq['net_per_rupee_spent']:.1f}",
          help="Budget efficiency: net revenue per rupee of recovery spend.")
if "pct_of_oracle_net" in metrics.columns:
    k5.metric("Share of feasible oracle", f"{riq['pct_of_oracle_net']:.0f}%",
              help="100% = the best any policy could do under the same budget.")
    st.progress(min(1.0, float(riq["pct_of_oracle_net"]) / 100.0),
                text=f"RecoverIQ captures {riq['pct_of_oracle_net']:.0f}% of the "
                     f"feasible-oracle net revenue")

tab_overview, tab_explorer, tab_live, tab_safety, tab_charts = st.tabs(
    ["📊 Overview", "🔎 Decision Explorer", "🧠 Live Explainer",
     "🛡️ Safety & Audit", "📈 Charts"])

# ----------------------------------------------------------------------------
# TAB 1 — Overview
# ----------------------------------------------------------------------------
with tab_overview:
    st.subheader("Head-to-head")
    cols = {
        "net_revenue": "Net revenue (₹)",
        "incremental_net_revenue": "Incremental (₹)",
        "recovery_rate_pct": "Recovery %",
        "spend": "Spend (₹)",
        "net_per_rupee_spent": "Net / ₹ spent",
        "pct_of_oracle_net": "% of oracle",
    }
    show = metrics[[c for c in cols if c in metrics.columns]].rename(columns=cols)
    st.dataframe(
        show.style.format({
            "Net revenue (₹)": "{:,.0f}", "Incremental (₹)": "{:,.0f}",
            "Recovery %": "{:.1f}", "Spend (₹)": "{:,.0f}",
            "Net / ₹ spent": "{:.1f}", "% of oracle": "{:.0f}",
        }),
        use_container_width=True,
    )
    st.caption("RecoverIQ is the contextual bandit; the feasible oracle is the "
               "best achievable under the same budget (100% reference).")
    c1, c2 = st.columns(2)
    for col, fname, cap in [
        (c1, "cumulative_net_revenue.png", "Cumulative net revenue"),
        (c2, "cumulative_regret.png", "Cumulative regret vs the feasible oracle"),
    ]:
        p = os.path.join(RESULTS_DIR, fname)
        if os.path.exists(p):
            col.image(p, caption=cap, use_container_width=True)

# ----------------------------------------------------------------------------
# TAB 2 — Decision Explorer (with grounded explanations)
# ----------------------------------------------------------------------------
with tab_explorer:
    log = _load_log()
    if log is None:
        st.info("No decision log yet. Run the evaluation (Stage 2).")
    else:
        has_expl = "explanation" in log.columns
        if not has_expl:
            st.warning("Explanations not generated yet — run **Run explainer (Stage 3)** "
                       "in the sidebar to enable the grounded 'why this action' text.")
        f1, f2 = st.columns(2)
        fts = f1.multiselect("Failure type", sorted(log["failure_type"].unique()))
        acts = f2.multiselect("Action taken", sorted(log["action"].unique()))
        view = log
        if fts:
            view = view[view["failure_type"].isin(fts)]
        if acts:
            view = view[view["action"].isin(acts)]
        st.caption(f"{len(view):,} events — {int(view['recovered'].sum()):,} recovered, "
                   f"{_rs(view['net'].sum())} net, {_rs(view['cost'].sum())} spent")
        st.dataframe(
            view[["event_id", "failure_type", "amount", "customer_segment",
                  "payment_method", "retry_count", "action", "cost", "recovered",
                  "gross_recovered", "net"]].head(1000),
            use_container_width=True, height=340,
        )
        if has_expl and len(view):
            st.markdown("**Explain a decision** — grounded in the model's own numbers")
            eid = st.selectbox("Event #", view["event_id"].head(1000).tolist())
            row = view[view["event_id"] == eid].iloc[0]
            st.markdown(f'<div class="riq-callout">{row["explanation"]}</div>',
                        unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# TAB 3 — Live Explainer (score a custom payment through the trained model)
# ----------------------------------------------------------------------------
with tab_live:
    from src import features, explainer

    st.subheader("Score a custom failed payment")
    st.caption("Feed any scenario through the trained RecoverIQ model to see the "
               "recommended action and a grounded explanation — computed live.")
    c1, c2, c3 = st.columns(3)
    ft = c1.selectbox("Failure type", list(config.FAILURE_TYPES))
    seg = c2.selectbox("Customer segment", list(config.CUSTOMER_SEGMENTS))
    method = c3.selectbox("Payment method", list(config.PAYMENT_METHODS))
    c4, c5, c6 = st.columns(3)
    amount = c4.number_input("Amount (₹)", min_value=49.0, max_value=25_000.0,
                             value=1800.0, step=50.0)
    retries = c5.slider("Prior retries", 0, 5, 1)
    hour = c6.slider("Hour of day", 0, 23, 13)

    bandit = _trained_bandit()
    x = features.to_features(ft, amount, retries, hour, seg, method)
    s = explainer.action_scores(bandit, x, amount)
    recommended = int(s["priced_value"].argmax())
    ctx = {"failure_type": ft, "amount": amount, "customer_segment": seg,
           "payment_method": method, "retry_count": retries}
    result = explainer.explain_decision(bandit, x, ctx, recommended)

    rec_name = config.ACTION_NAMES[recommended]
    m1, m2, m3 = st.columns(3)
    m1.metric("Recommended action", rec_name.replace("_", " "))
    m2.metric("Est. recovery chance", f"{s['probs'][recommended] * 100:.0f}%")
    m3.metric("Expected net value", _rs(s["raw_value"][recommended]))
    st.markdown(f'<div class="riq-callout">{result["text"]}</div>',
                unsafe_allow_html=True)

    st.markdown("**All actions, ranked by budget-priced value** "
                f"(learned λ ≈ {s['lam']:.2f})")
    table = pd.DataFrame({
        "action": [config.ACTION_NAMES[i] for i in range(config.N_ACTIONS)],
        "recovery_prob": s["probs"],
        "cost": s["costs"],
        "expected_net": s["raw_value"],
        "budget_priced_value": s["priced_value"],
    }).sort_values("budget_priced_value", ascending=False).set_index("action")
    st.dataframe(
        table.style.format({
            "recovery_prob": "{:.0%}", "cost": "₹{:.1f}",
            "expected_net": "₹{:,.0f}", "budget_priced_value": "₹{:,.0f}",
        }),
        use_container_width=True,
    )
    st.bar_chart(table["budget_priced_value"])

# ----------------------------------------------------------------------------
# TAB 4 — Safety & Audit
# ----------------------------------------------------------------------------
with tab_safety:
    if not _exists(SAFETY_JSON):
        st.info("No safety run yet. Use **Run safety demo (Stage 5)** in the sidebar "
                "(or run `python safety_demo.py`).")
    else:
        with open(SAFETY_JSON, encoding="utf-8") as fh:
            s = json.load(fh)
        st.subheader("Guardrails & the cost of safety")
        a, b, c, d = st.columns(4)
        a.metric("Decisions vetoed", f"{s['n_overrides']:,}",
                 delta=f"{s['override_rate_pct']}% of stream")
        # Cost of safety: positive = revenue given up; negative = revenue gained.
        cos = s["cost_of_safety_rs"]
        if cos > 0:
            b.metric("Cost of safety", _rs(cos), delta=f"-{s['cost_of_safety_pct']}%",
                     delta_color="inverse")
        else:
            b.metric("Cost of safety", "none", delta=f"+{_rs(-cos)} gained")
        c.metric("Do-not-contact", f"{s['do_not_contact_customers']} customers")
        d.metric("Recovery (guarded)", f"{s['recovery_rate_guarded_pct']:.1f}%",
                 delta=f"{s['recovery_rate_guarded_pct'] - s['recovery_rate_unguarded_pct']:+.1f} pts vs unguarded")

        st.markdown(f'<div class="riq-callout">Cost of safety: {s["cost_of_safety_note"]}.</div>',
                    unsafe_allow_html=True)

        st.markdown("### Tamper-evident audit trail")
        av1, av2 = st.columns([1, 2])
        if av1.button("🔒 Verify audit chain", use_container_width=True):
            from src.safety import AuditTrail
            ok = AuditTrail.verify_csv(AUDIT_CSV) if os.path.exists(AUDIT_CSV) else False
            if ok:
                av2.markdown(f'<span class="riq-badge-ok">✓ chain intact — '
                             f'{s["audit_rows"]:,} rows verified</span>',
                             unsafe_allow_html=True)
            else:
                av2.markdown('<span class="riq-badge-bad">✗ chain broken / missing</span>',
                             unsafe_allow_html=True)
        else:
            badge = ("riq-badge-ok", "✓ verified at last run") if s.get("audit_chain_verified") \
                else ("riq-badge-bad", "✗ not verified")
            av2.markdown(f'<span class="{badge[0]}">{badge[1]} — {s["audit_rows"]:,} rows</span>',
                         unsafe_allow_html=True)

        cA, cB = st.columns([3, 2])
        img = os.path.join(RESULTS_DIR, "safety_overrides_by_rule.png")
        if os.path.exists(img):
            cA.image(img, caption="Overrides by guardrail", use_container_width=True)
        if s.get("overrides_by_rule"):
            cB.markdown("**Why decisions were vetoed**")
            cB.dataframe(
                pd.DataFrame(
                    sorted(s["overrides_by_rule"].items(), key=lambda kv: -kv[1]),
                    columns=["guardrail", "count"]).set_index("guardrail"),
                use_container_width=True,
            )
        if os.path.exists(OVERRIDES_CSV):
            st.markdown("**Every vetoed decision** (proposed → safe fallback)")
            ov = pd.read_csv(OVERRIDES_CSV)
            st.dataframe(
                ov[["event_id", "failure_type", "amount", "proposed_action",
                    "action", "safety_rules"]].head(500),
                use_container_width=True, height=300,
            )

# ----------------------------------------------------------------------------
# TAB 5 — Charts
# ----------------------------------------------------------------------------
with tab_charts:
    st.subheader("Evaluation charts")
    cols = st.columns(2)
    for i, (fname, caption) in enumerate(CHARTS):
        p = os.path.join(RESULTS_DIR, fname)
        if os.path.exists(p):
            cols[i % 2].image(p, caption=caption, use_container_width=True)

st.divider()
st.caption("Stage 1 Core Engine · Stage 2 Evaluation · Stage 3 AI Explainer · "
           "Stage 4 Dashboard · Stage 5 Safety & Audit — one integrated project.")
