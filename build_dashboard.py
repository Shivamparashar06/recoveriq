"""
Stage 4 (part 2) — build a single, self-contained HTML dashboard.

Reads the artifacts produced by evaluate.py / explain.py / safety_demo.py and
bakes them into ONE portable file, `results/dashboard.html`, that opens in any
browser with no server, no install, and no network access: chart images are
embedded as base64 and all data is inlined as JSON. Handy for sharing the project
or demoing it offline.

Run (after the other stages have produced their outputs):
    python evaluate.py && python explain.py && python safety_demo.py
    python build_dashboard.py
"""
from __future__ import annotations

import base64
import json
import os

import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
RESULTS_DIR = os.path.join(BASE, "results")

CHARTS = [
    ("cumulative_net_revenue.png", "Cumulative net revenue"),
    ("cumulative_regret.png", "Cumulative regret vs oracle"),
    ("budget_shadow_price.png", "Learned budget price (λ)"),
    ("action_mix.png", "Action allocation"),
    ("recovery_rate.png", "Recovery rate"),
    ("budget_efficiency.png", "Budget efficiency"),
    ("spend_vs_revenue.png", "Spend vs revenue"),
]


def _b64(path: str) -> str | None:
    if not os.path.exists(path):
        return None
    with open(path, "rb") as fh:
        return "data:image/png;base64," + base64.b64encode(fh.read()).decode("ascii")


def _load_data() -> dict:
    metrics = pd.read_csv(os.path.join(RESULTS_DIR, "summary_metrics.csv"), index_col=0)
    metrics_records = [{"policy": idx, **{k: (None if pd.isna(v) else v) for k, v in row.items()}}
                       for idx, row in metrics.iterrows()]

    riq = metrics.loc["RecoverIQ"]
    kpis = {
        "net_revenue": float(riq["net_revenue"]),
        "recovery_rate_pct": float(riq["recovery_rate_pct"]),
        "incremental": float(riq.get("incremental_net_revenue", float("nan"))),
        "pct_of_oracle": float(riq.get("pct_of_oracle_net", float("nan"))),
        "net_per_rupee": float(riq["net_per_rupee_spent"]),
    }

    # Decision explorer: a representative sample WITH explanations if available.
    explained_path = os.path.join(DATA_DIR, "decision_log_recoveriq_explained.csv")
    log_path = os.path.join(DATA_DIR, "decision_log_recoveriq.csv")
    decisions = []
    src = explained_path if os.path.exists(explained_path) else (
        log_path if os.path.exists(log_path) else None)
    if src:
        log = pd.read_csv(src)
        keep = min(400, len(log))
        sample = log.sample(n=keep, random_state=42).sort_values("event_id")
        cols = ["event_id", "failure_type", "amount", "customer_segment", "payment_method",
                "retry_count", "action", "cost", "recovered", "net"]
        if "explanation" in sample.columns:
            cols.append("explanation")
        for _, r in sample.iterrows():
            decisions.append({c: (None if pd.isna(r[c]) else (
                float(r[c]) if c in ("amount", "cost", "net") else
                int(r[c]) if c in ("event_id", "retry_count", "recovered") else r[c]))
                for c in cols})

    # Safety.
    safety = {}
    sj = os.path.join(RESULTS_DIR, "safety_summary.json")
    if os.path.exists(sj):
        with open(sj, encoding="utf-8") as fh:
            safety = json.load(fh)
    overrides = []
    ov = os.path.join(RESULTS_DIR, "safety_overrides.csv")
    if os.path.exists(ov):
        odf = pd.read_csv(ov)
        for _, r in odf.head(60).iterrows():
            overrides.append({
                "event_id": int(r["event_id"]), "failure_type": r["failure_type"],
                "amount": float(r["amount"]), "proposed_action": r.get("proposed_action", ""),
                "action": r["action"], "safety_rules": r.get("safety_rules", ""),
            })

    images = {name: _b64(os.path.join(RESULTS_DIR, name)) for name, _ in CHARTS}
    images["safety_overrides_by_rule.png"] = _b64(
        os.path.join(RESULTS_DIR, "safety_overrides_by_rule.png"))

    return {
        "kpis": kpis,
        "metrics": metrics_records,
        "decisions": decisions,
        "safety": safety,
        "overrides": overrides,
        "images": images,
        "charts": CHARTS,
    }


# ----------------------------------------------------------------------------
# Static shell (CSS + JS). Kept out of f-strings so braces need no escaping.
# ----------------------------------------------------------------------------
_CSS = """
:root { color-scheme: light; --navy:#0d2540; --blue:#2b84ea; --blue2:#3395ff;
  --ink:#0d2540; --muted:#5b6b7f; --line:#e4e9f0; --bg:#f5f7fa; --card:#ffffff; }
* { box-sizing: border-box; }
body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  background:var(--bg); color:var(--ink); }
header { background:linear-gradient(120deg,var(--navy),#123a63); color:#fff; padding:28px 34px; }
header h1 { margin:0; font-size:26px; letter-spacing:.2px; }
header p { margin:6px 0 0; color:#c7d7ea; max-width:820px; font-size:14px; }
.wrap { max-width:1180px; margin:0 auto; padding:22px 22px 60px; }
.kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:14px; margin:-38px 0 26px; }
.kpi { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px;
  box-shadow:0 6px 20px rgba(13,37,64,.06); }
.kpi .label { color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.6px; }
.kpi .value { font-size:26px; font-weight:700; margin-top:6px; color:var(--navy); }
.kpi .sub { font-size:12px; color:var(--blue); margin-top:4px; font-weight:600; }
h2 { font-size:18px; margin:30px 0 12px; color:var(--navy); }
.card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px;
  box-shadow:0 4px 14px rgba(13,37,64,.05); }
table { width:100%; border-collapse:collapse; font-size:13px; }
th,td { text-align:right; padding:9px 10px; border-bottom:1px solid var(--line); white-space:nowrap; }
th:first-child,td:first-child { text-align:left; }
thead th { color:var(--muted); font-weight:600; font-size:11px; text-transform:uppercase; letter-spacing:.5px; }
tbody tr.riq { background:#eaf3fe; }
tbody tr.riq td:first-child { font-weight:700; color:var(--navy); }
.tabs { display:flex; gap:8px; flex-wrap:wrap; margin-bottom:12px; }
.tab { padding:8px 14px; border:1px solid var(--line); border-radius:999px; background:#fff; cursor:pointer;
  font-size:13px; color:var(--muted); }
.tab.active { background:var(--blue); color:#fff; border-color:var(--blue); }
.chartbox { text-align:center; }
.chartbox img { max-width:100%; height:auto; border-radius:8px; }
.controls { display:flex; gap:10px; flex-wrap:wrap; margin-bottom:12px; }
.controls select,.controls input { padding:8px 10px; border:1px solid var(--line); border-radius:8px;
  font-size:13px; background:#fff; color:var(--ink); }
.explist { max-height:360px; overflow:auto; border:1px solid var(--line); border-radius:8px; }
.explist table { font-size:12.5px; }
.explist tbody tr { cursor:pointer; }
.explist tbody tr:hover { background:#f0f6ff; }
.explist tbody tr.sel { background:#eaf3fe; }
.pill { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; }
.pill.ok { background:#e6f7ee; color:#137a43; } .pill.no { background:#fdecec; color:#b42318; }
.detail { margin-top:14px; padding:16px; border-radius:10px; background:#f0f6ff; border:1px solid #d5e6fb;
  font-size:14px; line-height:1.55; min-height:56px; }
.detail .muted { color:var(--muted); }
.grid2 { display:grid; grid-template-columns:1.1fr .9fr; gap:18px; }
.badge { display:inline-block; padding:4px 10px; border-radius:999px; font-size:12px; font-weight:700; }
.badge.ok { background:#e6f7ee; color:#137a43; } .badge.bad { background:#fdecec; color:#b42318; }
.small { font-size:12.5px; color:var(--muted); }
code { background:#eef2f7; padding:1px 5px; border-radius:4px; font-size:12px; }
@media (max-width:860px){ .grid2{grid-template-columns:1fr;} }
footer { color:var(--muted); font-size:12px; text-align:center; padding:24px; }
"""

_JS = """
const D = window.DASH;
const rs = x => x==null||isNaN(x) ? "–" : "₹" + Math.round(x).toLocaleString("en-IN");
const pct = x => x==null||isNaN(x) ? "–" : x.toFixed(1) + "%";

// KPI cards
(function(){
  const k=D.kpis, el=document.getElementById("kpis");
  const cards=[
    ["Net revenue recovered", rs(k.net_revenue), "RecoverIQ"],
    ["Recovery rate", pct(k.recovery_rate_pct), "of failed payments"],
    ["Incremental vs do-nothing", rs(k.incremental), "added revenue"],
    ["Share of oracle", pct(k.pct_of_oracle), "feasible best = 100%"],
    ["Net per ₹ spent", (k.net_per_rupee||0).toFixed(1), "budget efficiency"],
  ];
  el.innerHTML = cards.map(c=>`<div class="kpi"><div class="label">${c[0]}</div>
    <div class="value">${c[1]}</div><div class="sub">${c[2]}</div></div>`).join("");
})();

// Comparison table
(function(){
  const cols=[["policy","Policy"],["net_revenue","Net revenue"],["incremental_net_revenue","Incremental"],
    ["recovery_rate_pct","Recovery %"],["spend","Spend"],["net_per_rupee_spent","Net / ₹"],
    ["pct_of_oracle_net","% of oracle"]];
  const fmt=(k,v)=>{ if(v==null) return "–";
    if(k==="policy") return v;
    if(k==="recovery_rate_pct"||k==="pct_of_oracle_net") return pct(v);
    if(k==="net_per_rupee_spent") return (+v).toFixed(1);
    return rs(v); };
  const head="<thead><tr>"+cols.map(c=>`<th>${c[1]}</th>`).join("")+"</tr></thead>";
  const body="<tbody>"+D.metrics.map(r=>{
    const cls = r.policy==="RecoverIQ" ? ' class="riq"' : '';
    return `<tr${cls}>`+cols.map(c=>`<td>${fmt(c[0], r[c[0]])}</td>`).join("")+"</tr>";
  }).join("")+"</tbody>";
  document.getElementById("cmp").innerHTML=head+body;
})();

// Charts with tabs
(function(){
  const tabsEl=document.getElementById("charttabs"), box=document.getElementById("chartbox");
  D.charts.forEach((c,i)=>{
    const t=document.createElement("div"); t.className="tab"+(i===0?" active":""); t.textContent=c[1];
    t.onclick=()=>{ [...tabsEl.children].forEach(x=>x.classList.remove("active")); t.classList.add("active");
      show(c[0]); };
    tabsEl.appendChild(t);
  });
  function show(name){ const src=D.images[name];
    box.innerHTML = src ? `<img src="${src}" alt="chart">` : '<p class="small">Chart not found.</p>'; }
  if(D.charts.length) show(D.charts[0][0]);
})();

// Decision explorer
(function(){
  const rows=D.decisions||[];
  const ftSel=document.getElementById("ftSel"), acSel=document.getElementById("acSel"),
        q=document.getElementById("q"), list=document.getElementById("explist"),
        detail=document.getElementById("detail");
  const uniq=(arr)=>[...new Set(arr)].sort();
  uniq(rows.map(r=>r.failure_type)).forEach(v=>ftSel.add(new Option(v,v)));
  uniq(rows.map(r=>r.action)).forEach(v=>acSel.add(new Option(v,v)));
  function render(){
    const ft=ftSel.value, ac=acSel.value, text=q.value.toLowerCase();
    const f=rows.filter(r=>(!ft||r.failure_type===ft)&&(!ac||r.action===ac)&&
      (!text|| (r.explanation||"").toLowerCase().includes(text)));
    const head="<thead><tr><th>#</th><th>Failure</th><th>Amount</th><th>Action</th><th>Outcome</th><th>Net</th></tr></thead>";
    const body="<tbody>"+f.slice(0,250).map((r,i)=>{
      const out = r.recovered? '<span class="pill ok">recovered</span>':'<span class="pill no">missed</span>';
      return `<tr data-i="${rows.indexOf(r)}"><td>${r.event_id}</td><td>${r.failure_type}</td>
        <td>${rs(r.amount)}</td><td><code>${r.action}</code></td><td>${out}</td><td>${rs(r.net)}</td></tr>`;
    }).join("")+"</tbody>";
    list.innerHTML="<table>"+head+body+"</table>";
    list.querySelectorAll("tbody tr").forEach(tr=>tr.onclick=()=>{
      list.querySelectorAll("tr").forEach(x=>x.classList.remove("sel")); tr.classList.add("sel");
      const r=rows[+tr.dataset.i];
      detail.innerHTML = r.explanation ? r.explanation
        : '<span class="muted">No explanation stored for this row (run <code>python explain.py</code>).</span>';
    });
    document.getElementById("expcount").textContent = f.length+" decisions";
  }
  [ftSel,acSel].forEach(e=>e.onchange=render); q.oninput=render; render();
  detail.innerHTML='<span class="muted">Select a decision above to see why RecoverIQ chose that action.</span>';
})();

// Safety panel
(function(){
  const s=D.safety||{}, el=document.getElementById("safetykpis");
  if(!s.n_events){ document.getElementById("safetywrap").innerHTML=
    '<p class="small">Run <code>python safety_demo.py</code> to populate the safety panel.</p>'; return; }
  const verified = s.audit_chain_verified;
  el.innerHTML = [
    ["Decisions vetoed", (s.n_overrides||0).toLocaleString()+" ("+(s.override_rate_pct||0)+"%)"],
    ["Cost of safety", s.cost_of_safety_note ? "" : rs(s.cost_of_safety_rs)],
    ["Do-not-contact", (s.do_not_contact_customers||0)+" customers"],
    ["Audit chain", (verified?'<span class="badge ok">verified ✓</span>':'<span class="badge bad">broken</span>')+
      ' <span class="small">'+(s.audit_rows||0).toLocaleString()+" rows</span>"],
  ].map(c=>`<div class="kpi"><div class="label">${c[0]}</div><div class="value" style="font-size:19px">${c[1]}</div></div>`).join("");
  document.getElementById("costnote").innerHTML = s.cost_of_safety_note || "";
  const img=D.images["safety_overrides_by_rule.png"];
  document.getElementById("safetyimg").innerHTML = img?`<img src="${img}" style="max-width:100%;border-radius:8px">`:"";
  const ov=D.overrides||[];
  if(ov.length){
    const head="<thead><tr><th>#</th><th>Failure</th><th>Amount</th><th>Wanted</th><th>Did</th><th>Rule</th></tr></thead>";
    const body="<tbody>"+ov.map(r=>`<tr><td>${r.event_id}</td><td>${r.failure_type}</td>
      <td>${rs(r.amount)}</td><td><code>${r.proposed_action}</code></td><td><code>${r.action}</code></td>
      <td class="small" style="text-align:left">${(r.safety_rules||"").replace(/;/g,", ")}</td></tr>`).join("")+"</tbody>";
    document.getElementById("ovtable").innerHTML="<table>"+head+body+"</table>";
  }
})();
"""


def build() -> str:
    data = _load_data()
    body = """
<header>
  <h1>RecoverIQ — payment recovery, optimized</h1>
  <p>A contextual bandit that learns, online and under a fixed budget, which recovery action to take
     on each failed payment. Every policy sees the same stream under the same budget; this dashboard is
     fully self-contained (no server, no network).</p>
</header>
<div class="wrap">
  <div class="kpis" id="kpis"></div>

  <h2>Head-to-head</h2>
  <div class="card"><table id="cmp"></table></div>

  <h2>Charts</h2>
  <div class="card">
    <div class="tabs" id="charttabs"></div>
    <div class="chartbox" id="chartbox"></div>
  </div>

  <h2>Decision explorer — why did RecoverIQ do that?</h2>
  <div class="card">
    <div class="controls">
      <select id="ftSel"><option value="">All failure types</option></select>
      <select id="acSel"><option value="">All actions</option></select>
      <input id="q" placeholder="search explanations…" size="26"/>
      <span class="small" id="expcount" style="align-self:center"></span>
    </div>
    <div class="explist" id="explist"></div>
    <div class="detail" id="detail"></div>
  </div>

  <h2>Safety &amp; audit</h2>
  <div id="safetywrap" class="card">
    <div class="kpis" id="safetykpis" style="margin:0 0 12px"></div>
    <p class="small" id="costnote"></p>
    <div class="grid2">
      <div id="ovtable"></div>
      <div id="safetyimg" class="chartbox"></div>
    </div>
  </div>

  <footer>RecoverIQ · Stages 1–5 · reproducible via <code>python evaluate.py &amp;&amp; python explain.py &amp;&amp; python safety_demo.py</code></footer>
</div>
"""
    html = (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"/>"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"/>"
        "<title>RecoverIQ dashboard</title><style>" + _CSS + "</style></head><body>"
        + body
        + "<script>window.DASH=" + json.dumps(data) + ";</script>"
        + "<script>" + _JS + "</script>"
        + "</body></html>"
    )
    out = os.path.join(RESULTS_DIR, "dashboard.html")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(html)
    size_kb = os.path.getsize(out) / 1024
    print(f"Wrote {out}  ({size_kb:,.0f} KB, self-contained)")
    return out


if __name__ == "__main__":
    build()
