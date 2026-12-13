"""FraudSense dashboard.

    streamlit run app.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve

from fraudsense import config, dtrs
from fraudsense.config import CostModel

st.set_page_config(page_title="FraudSense", page_icon="🛡️", layout="wide")

# Palette (validated categorical order + reserved status colours)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
STATUS = {"Approve": "#0aac23", "Review": "#fbb315", "Block": "#dc3c3d"}
STRATEGY_COLORS = {"Baseline": BLUE, "SMOTE": ORANGE, "Cost-sensitive": AQUA,
                   "Unsupervised": VIOLET}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
POLICY_COLORS = {"Binary @ 0.5": BLUE, "Binary, cost-tuned": ORANGE,
                 "Three-way, tuned global": AQUA, "DTRS, amount-aware": VIOLET}

st.markdown(
    """
    <style>
    .block-container {padding-top: 3.2rem; max-width: 1400px;}
    .fs-title {font-size: 2.1rem; font-weight: 700; letter-spacing: -0.02em; margin: 0;}
    .fs-title span {color: #257de0;}
    .fs-sub {color: #666; margin-top: 0.1rem; margin-bottom: 1rem;}
    div[data-testid="stMetric"] {background: #fff; border: 1px solid #e7e7e7;
        border-radius: 10px; padding: 14px 16px;}
    div[data-testid="stMetricLabel"] p {color: #666; font-size: 0.85rem;}
    .fs-kpi {background:#fff; border:1px solid #e7e7e7; border-radius:10px; padding:14px 16px; min-height:122px;}
    .fs-kpi .l {color:#666; font-size:0.85rem; margin-bottom:4px;}
    .fs-kpi .v {font-size:1.9rem; font-weight:650; color:#191919; line-height:1.15;}
    .fs-kpi .s {color:#666; font-size:0.82rem; margin-top:4px;}
    .fs-kpi .s.good {color:#006c10; font-weight:600;}
    .fs-pill {display:inline-block; padding:2px 10px; border-radius:999px; font-weight:600;
        font-size:0.85rem; color:#fff;}
    </style>
    """,
    unsafe_allow_html=True,
)


def style(fig, height=360, title=None, **kw):
    if title:
        kw["title"] = dict(text=f"<b>{title}</b>", x=0.01, xanchor="left", y=0.98, yanchor="top",
                           font=dict(size=15, color=INK))
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=10, t=80 if title else 40, b=10),
        font=dict(color=INK, size=13), paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0, font=dict(color=INK2)),
        hoverlabel=dict(bgcolor="#ffffff", font_color=INK), **kw)
    fig.update_xaxes(gridcolor=GRID, linecolor=GRID, tickfont=dict(color=INK2), title_font=dict(color=INK2))
    fig.update_yaxes(gridcolor=GRID, linecolor=GRID, tickfont=dict(color=INK2), title_font=dict(color=INK2))
    return fig


def euro(x, d=0):
    return f"€{x:,.{d}f}"


def kpi(col, label, value, sub="", good=False):
    cls = "s good" if good else "s"
    col.markdown(f'<div class="fs-kpi"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="{cls}">{sub}</div></div>', unsafe_allow_html=True)


def pill(action):
    fg = "#0b0b0b" if action == "Review" else "#ffffff"
    return f'<span class="fs-pill" style="background:{STATUS[action]};color:{fg}">{action}</span>'


# ---------------------------------------------------------------- data
@st.cache_data
def load_artifacts():
    d = config.ARTIFACT_DIR
    summary = json.loads((d / "summary.json").read_text())
    metrics = pd.read_csv(d / "model_metrics.csv")
    decisions = pd.read_csv(d / "decision_results.csv")
    test = pd.read_parquet(d / "test_predictions.parquet")
    val = pd.read_parquet(d / "val_predictions.parquet")
    return summary, metrics, decisions, test, val


@st.cache_data
def load_full_data():
    from fraudsense import data
    return data.load()[["Time", "Hour", "Amount", "Class"]]


if not (config.ARTIFACT_DIR / "summary.json").exists():
    st.error("No trained models found. Run `python train.py` first, then reload this page.")
    st.stop()

summary, metrics, decisions, test, val = load_artifacts()
MODELS = metrics["model"].tolist()
champion = summary["champion"]

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Business costs")
    st.caption("These feed the DTRS loss matrix. Change them and every decision "
               "on the Decision Lab and Risk Scoring tabs updates.")
    d = summary["costs"]
    costs = CostModel(
        fraud_handling_fee=st.slider("Chargeback handling fee (€)", 0.0, 100.0, d["fraud_handling_fee"], 5.0),
        false_block_cost=st.slider("Cost of blocking a genuine customer (€)", 1.0, 150.0, d["false_block_cost"], 1.0),
        review_cost=st.slider("Review / step-up cost (€)", 0.0, 50.0, d["review_cost"], 0.5),
        review_friction=st.slider("Review friction for a genuine customer (€)", 0.0, 30.0, d["review_friction"], 0.5),
        review_leakage=st.slider("Share of fraud amount lost after review", 0.0, 0.5, d["review_leakage"], 0.01),
    )
    st.divider()
    model_choice = st.selectbox("Model for decisions", MODELS, index=MODELS.index(champion))
    st.caption(f"Champion picked on validation cost: **{champion}**")


# ---------------------------------------------------------------- header
st.markdown('<div class="fs-title">Fraud<span>Sense</span></div>', unsafe_allow_html=True)
st.markdown('<div class="fs-sub">Banking fraud detection and risk analytics: '
            'Logistic Regression, Random Forest, XGBoost and Isolation Forest, '
            'SMOTE and cost-sensitive learning, and DTRS three-way decisions.</div>',
            unsafe_allow_html=True)

tabs = st.tabs(["Overview", "Model comparison", "DTRS decision lab",
                "Transaction risk scoring", "Anomaly explorer", "About"])

y_t = test["Class"].values
amt_t = test["Amount"].values
p_sel = test[f"p::{model_choice}"].values


@st.cache_data
def tuned_params(model, cost_tuple):
    c = CostModel(*cost_tuple)
    vp = val[f"p::{model}"].values
    yv, av = val["Class"].values, val["Amount"].values
    grid = np.unique(np.concatenate([np.linspace(0.02, 0.98, 25), np.geomspace(1e-4, 0.02, 10)]))
    return (dtrs.tune_binary_threshold(vp, yv, av, c, grid),
            *dtrs.tune_fixed_thresholds(vp, yv, av, c, grid))


cost_key = tuple(costs.to_dict().values())


def policy_table(model):
    p = test[f"p::{model}"].values
    t_bin, a_fix, b_fix = tuned_params(model, cost_key)
    pols = {
        "Approve everything": np.zeros(len(p), dtype=int),
        "Binary @ 0.5": dtrs.decide_binary(p, 0.5),
        "Binary, cost-tuned": dtrs.decide_binary(p, t_bin),
        "Three-way, tuned global": dtrs.decide_fixed(p, a_fix, b_fix),
        "DTRS, amount-aware": dtrs.decide(p, amt_t, costs),
    }
    rows = []
    for k, a in pols.items():
        s = dtrs.outcome_summary(a, y_t, amt_t, costs)
        rows.append({"Policy": k, **s})
    return pd.DataFrame(rows), pols, (t_bin, a_fix, b_fix)


pol_df, pol_actions, tuned = policy_table(model_choice)

# ================================================================ Overview
with tabs[0]:
    ds = summary["dataset"]
    base = pol_df.set_index("Policy").loc["Approve everything"]
    best = pol_df.set_index("Policy").loc["DTRS, amount-aware"]
    c1, c2, c3, c4, c5 = st.columns(5)
    kpi(c1, "Transactions", f"{ds['rows']:,}", f"{ds['fraud']:,} fraud ({ds['fraud_rate']:.3%})")
    kpi(c2, "Fraud in the test period", euro(best["fraud_amount_total"]), f"{int(y_t.sum())} fraud payments")
    kpi(c3, "Fraud value stopped", f"{best['fraud_amount_stopped_rate']:.1%}",
        f"{best['fraud_caught_rate']:.1%} of fraud payments")
    kpi(c4, "Customers disturbed", f"{int(best['genuine_disturbed']):,}",
        f"{best['genuine_disturbed_rate']:.3%} of genuine")
    kpi(c5, "Total cost with DTRS", euro(best["total_cost"]),
        f"{euro(base['total_cost'] - best['total_cost'])}  saved vs approving all", good=True)
    st.caption(f"Test period = newest 20% of transactions, never seen in training or tuning. "
               f"Model: **{model_choice}** with amount-aware DTRS decisions.")

    full = load_full_data()
    l, r = st.columns(2)
    with l:
        h = full.groupby("Hour")["Class"].agg(["mean", "sum", "count"]).reset_index()
        fig = go.Figure(go.Bar(x=h["Hour"], y=h["mean"] * 100, marker_color=BLUE,
                               marker_line_width=0,
                               customdata=np.stack([h["sum"], h["count"]], axis=1),
                               hovertemplate="Hour %{x}:00<br>Fraud rate %{y:.3f}%<br>"
                                             "%{customdata[0]} fraud of %{customdata[1]:,}<extra></extra>"))
        style(fig, title="Fraud rate by hour of day (%)")
        fig.update_xaxes(title="Hour since the first transaction, mod 24", dtick=2)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Night hours carry few payments but a much higher fraud share.")
    with r:
        bins = np.array([0, 1, 5, 10, 25, 50, 100, 250, 500, 1000, 30000])
        labels = ["<1", "1-5", "5-10", "10-25", "25-50", "50-100", "100-250", "250-500", "500-1k", "1k+"]
        full["band"] = pd.cut(full["Amount"], bins, labels=labels, include_lowest=True)
        g = full.groupby(["band", "Class"], observed=False).size().unstack(fill_value=0)
        share = g.div(g.sum(axis=0), axis=1) * 100
        fig = go.Figure()
        fig.add_bar(x=labels, y=share[0], name="Genuine", marker_color=BLUE, marker_line_width=0)
        fig.add_bar(x=labels, y=share[1], name="Fraud", marker_color=ORANGE, marker_line_width=0)
        style(fig, title="Where payments fall by amount (% of each class)", barmode="group", bargap=0.25)
        fig.update_xaxes(title="Amount (€)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Fraudsters favour tiny test charges and mid-sized amounts, so amount matters for cost.")

    st.markdown("#### Cost of each decision policy on the test period")
    show = pol_df[["Policy", "total_cost", "fraud_loss", "customer_cost", "fraud_caught_rate",
                   "false_block_rate", "review_rate"]].copy()
    fig = go.Figure()
    fig.add_bar(y=show["Policy"], x=show["fraud_loss"], name="Fraud losses", orientation="h",
                marker_color=ORANGE, marker_line_color="#fff", marker_line_width=2)
    fig.add_bar(y=show["Policy"], x=show["customer_cost"], name="Customer and review costs",
                orientation="h", marker_color=BLUE, marker_line_color="#fff", marker_line_width=2)
    style(fig, height=300, barmode="stack")
    fig.update_xaxes(title="Total cost on the test period (€)")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, use_container_width=True)

# ================================================================ Model comparison
with tabs[1]:
    st.markdown("#### How each learner and imbalance strategy performs on the test period")
    m = metrics.copy()
    dd = decisions[decisions.policy == "DTRS, amount-aware"].set_index("model")
    m["DTRS cost (val)"] = m["model"].map(dd["val_cost"])
    m["DTRS cost (test)"] = m["model"].map(dd["test_total_cost"])
    tbl = m[["model", "strategy", "test_pr_auc", "test_roc_auc", "test_recall@0.1%fpr",
             "test_brier", "DTRS cost (val)", "DTRS cost (test)"]].rename(columns={
        "model": "Model", "strategy": "Strategy", "test_pr_auc": "PR-AUC",
        "test_roc_auc": "ROC-AUC", "test_recall@0.1%fpr": "Recall at 0.1% FPR",
        "test_brier": "Brier"}).sort_values("DTRS cost (val)")
    st.dataframe(
        tbl.style.format({"PR-AUC": "{:.3f}", "ROC-AUC": "{:.3f}", "Recall at 0.1% FPR": "{:.1%}",
                          "Brier": "{:.5f}", "DTRS cost (val)": "€{:,.0f}", "DTRS cost (test)": "€{:,.0f}"})
        .highlight_min(subset=["DTRS cost (val)"], color="#cce3fd"),
        use_container_width=True, hide_index=True)
    st.caption("Sorted by validation cost, which is how the champion is chosen. PR-AUC suits rare-event "
               "problems better than ROC-AUC, which looks great for almost any model when 99.8% of "
               "payments are genuine.")

    l, r = st.columns(2)
    with l:
        sup = metrics[metrics.family.isin(["Logistic Regression", "Random Forest", "XGBoost"])]
        fig = go.Figure()
        for strat in ["Baseline", "SMOTE", "Cost-sensitive"]:
            s = sup[sup.strategy == strat]
            fig.add_bar(x=s["family"], y=s["test_pr_auc"], name=strat, marker_color=STRATEGY_COLORS[strat],
                        marker_line_color="#fff", marker_line_width=2,
                        hovertemplate="%{x}<br>" + strat + "<br>PR-AUC %{y:.3f}<extra></extra>")
        style(fig, title="Test PR-AUC by learner and imbalance strategy", barmode="group")
        fig.update_yaxes(range=[0, 1], title="PR-AUC")
        st.plotly_chart(fig, use_container_width=True)
    with r:
        pick = st.multiselect("Precision-recall curves", MODELS,
                              default=[champion, "Logistic Regression (Baseline)", "Isolation Forest"][:3])
        fig = go.Figure()
        palette = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET]
        for i, mm in enumerate(pick):
            pr, rc, _ = precision_recall_curve(y_t, test[f"p::{mm}"].values)
            fig.add_scatter(x=rc, y=pr, mode="lines", name=mm, line=dict(width=2, color=palette[i % 7]),
                            hovertemplate="Recall %{x:.2f}<br>Precision %{y:.2f}<extra></extra>")
        style(fig, title="Precision against recall (test)")
        fig.update_xaxes(title="Recall (share of fraud caught)", range=[0, 1])
        fig.update_yaxes(title="Precision (share of flags that are fraud)", range=[0, 1.02])
        st.plotly_chart(fig, use_container_width=True)

    fi = summary["feature_importance"].get("XGBoost + Isolation Forest (hybrid)")
    if fi:
        s = pd.Series(fi).sort_values(ascending=True).tail(12)
        fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=BLUE,
                               hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        style(fig, height=380, title="Top features in the hybrid XGBoost (gain share)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("V1 to V28 are anonymised PCA components released by the bank, so they can't be "
                   "named. AnomalyScore is the Isolation Forest output fed in as a feature.")

# ================================================================ DTRS lab
with tabs[2]:
    st.markdown("#### Three-way decisions: approve, review or block")
    st.markdown(
        "Each payment gets a calibrated fraud probability *p*. DTRS compares the expected loss of "
        "every action and picks the cheapest. Because missing a big fraud costs more than missing a "
        "small one, the thresholds **α** (block at or above) and **β** (approve at or below) fall "
        "as the amount rises. Payments in between go to review.")

    lm_amt = st.number_input("Show the loss matrix for a payment of (€)", 1.0, 25000.0, 120.0, 10.0)
    L = dtrs.loss_matrix(np.array([lm_amt]), costs)
    lm = pd.DataFrame({
        "Action": ["Block (POS)", "Review (BND)", "Approve (NEG)"],
        "Loss if fraud (€)": [L["PP"][0], L["BP"][0], L["NP"][0]],
        "Loss if genuine (€)": [L["PN"][0], L["BN"][0], L["NN"][0]],
    })
    a_, b_, g_ = dtrs.thresholds(np.array([lm_amt]), costs)
    l, r = st.columns([1, 1])
    with l:
        st.dataframe(lm.style.format({"Loss if fraud (€)": "{:,.2f}", "Loss if genuine (€)": "{:,.2f}"}),
                     hide_index=True, use_container_width=True)
        st.markdown(f"For **{euro(lm_amt, 2)}**: α = **{a_[0]:.4f}**, β = **{b_[0]:.4f}**"
                    + ("" if a_[0] > b_[0] else "  (no review region, two-way at γ)"))
        st.latex(r"\alpha=\frac{\lambda_{PN}-\lambda_{BN}}{(\lambda_{PN}-\lambda_{BN})+(\lambda_{BP}-\lambda_{PP})}")
        st.latex(r"\beta=\frac{\lambda_{BN}-\lambda_{NN}}{(\lambda_{BN}-\lambda_{NN})+(\lambda_{NP}-\lambda_{BP})}")
    with r:
        grid = np.geomspace(1, 5000, 200)
        aa, bb, _ = dtrs.thresholds(grid, costs)
        fig = go.Figure()
        fig.add_scatter(x=grid, y=aa, name="α: block at or above", line=dict(color=STATUS["Block"], width=2))
        fig.add_scatter(x=grid, y=bb, name="β: approve at or below", line=dict(color=GREEN, width=2))
        style(fig, title="Thresholds by payment amount")
        fig.update_xaxes(type="log", title="Payment amount (€, log scale)")
        fig.update_yaxes(type="log", title="Fraud probability p (log scale)")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown(f"#### Policy comparison on the test period ({model_choice})")
    t_bin, a_fix, b_fix = tuned
    st.caption(f"Tuned on validation only: cost-tuned binary threshold {t_bin:.4f}; "
               f"global three-way α {a_fix:.4f}, β {b_fix:.4f}.")
    pt = pol_df.copy()
    disp = pt[["Policy", "total_cost", "fraud_loss", "customer_cost", "fraud_caught_rate",
               "fraud_amount_stopped_rate", "false_block_rate", "review_rate", "genuine_disturbed"]]
    disp.columns = ["Policy", "Total cost", "Fraud losses", "Customer + review cost", "Fraud caught",
                    "Fraud € stopped", "False block rate", "Review rate", "Genuine customers disturbed"]
    st.dataframe(disp.style.format({
        "Total cost": "€{:,.0f}", "Fraud losses": "€{:,.0f}", "Customer + review cost": "€{:,.0f}",
        "Fraud caught": "{:.1%}", "Fraud € stopped": "{:.1%}", "False block rate": "{:.3%}",
        "Review rate": "{:.3%}", "Genuine customers disturbed": "{:,}"})
        .highlight_min(subset=["Total cost"], color="#cce3fd"),
        hide_index=True, use_container_width=True)

    st.markdown("#### The trade-off: fraud caught against customers disturbed")
    st.caption("Every point is one policy. Lines sweep a single global threshold from strict to lenient; "
               "the dots show the policies in the table above.")
    p = p_sel
    sweep = np.unique(np.concatenate([np.geomspace(1e-4, 0.05, 40), np.linspace(0.05, 0.99, 40)]))
    xs, ys = [], []
    for t in sweep:
        a = dtrs.decide_binary(p, t)
        s = dtrs.outcome_summary(a, y_t, amt_t, costs)
        xs.append(s["genuine_disturbed"]); ys.append(s["fraud_amount_stopped_rate"])
    fig = go.Figure()
    fig.add_scatter(x=xs, y=ys, mode="lines", name="Binary threshold sweep", line=dict(color="#9c9c9c", width=2),
                    hovertemplate="%{x} genuine disturbed<br>%{y:.1%} of fraud € stopped<extra></extra>")
    for _, row in pol_df.iterrows():
        if row["Policy"] == "Approve everything":
            continue
        fig.add_scatter(x=[row["genuine_disturbed"]], y=[row["fraud_amount_stopped_rate"]], mode="markers",
                        name=row["Policy"], marker=dict(size=12, color=POLICY_COLORS[row["Policy"]],
                                                        line=dict(color="#fff", width=2)),
                        hovertemplate=row["Policy"] + "<br>%{x} genuine disturbed<br>"
                                      "%{y:.1%} of fraud € stopped<br>cost " + euro(row["total_cost"]) +
                                      "<extra></extra>")
    style(fig, height=420)
    fig.update_xaxes(title="Genuine customers blocked or reviewed (test period)", type="log")
    fig.update_yaxes(title="Share of fraud value stopped", tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

# ================================================================ Risk scoring
with tabs[3]:
    st.markdown("#### Transaction risk queue")
    actions = dtrs.decide(p_sel, amt_t, costs)
    el = dtrs.expected_losses(p_sel, amt_t, costs)
    iso_cut = np.quantile(test["anomaly"], 0.99)
    q = pd.DataFrame({
        "Txn": test["TxnId"].values, "Hour": test["Hour"].values.astype(int), "Amount (€)": amt_t,
        "Fraud probability": p_sel, "Risk score": np.round(100 * p_sel ** 0.5, 1),
        "Expected loss if approved (€)": el[:, 0],
        "Anomaly flag": np.where(test["anomaly"].values >= iso_cut, "Unusual", ""),
        "Decision": dtrs.ACTIONS[actions], "Actually fraud": np.where(y_t == 1, "Yes", "No"),
    })
    c1, c2, c3 = st.columns(3)
    kpi(c1, "Blocked", f"{(actions == 2).sum():,}", f"{((actions == 2) & (y_t == 1)).sum()} of them fraud")
    kpi(c2, "Sent to review", f"{(actions == 1).sum():,}", f"{((actions == 1) & (y_t == 1)).sum()} of them fraud")
    kpi(c3, "Approved", f"{(actions == 0).sum():,}", f"{((actions == 0) & (y_t == 1)).sum()} missed fraud")
    filt = st.multiselect("Show decisions", list(dtrs.ACTIONS), default=["Block", "Review"])
    view = q[q["Decision"].isin(filt)].sort_values("Expected loss if approved (€)", ascending=False)
    st.dataframe(view.head(500).style.format({
        "Amount (€)": "€{:,.2f}", "Fraud probability": "{:.4f}", "Risk score": "{:.1f}",
        "Expected loss if approved (€)": "€{:,.2f}"}),
        hide_index=True, use_container_width=True, height=320)
    st.caption("Risk score = 100 × √p, a 0 to 100 scale that spreads out the very small probabilities "
               "most payments have. Ranking uses expected loss, so a likely fraud on a big payment "
               "comes first. Unusual = top 1% Isolation Forest anomaly score.")

    st.markdown("#### Explain one decision")
    l, r = st.columns([1, 1.3])
    with l:
        default_id = int(view["Txn"].iloc[0]) if len(view) else int(q["Txn"].iloc[0])
        tid = st.number_input("Transaction id", int(q["Txn"].min()), int(q["Txn"].max()), default_id)
        idx = int(np.searchsorted(test["TxnId"].values, tid))
        p0, a0 = float(p_sel[idx]), float(amt_t[idx])
        what_if = st.slider("What if the amount were (€)", 0.0, 5000.0, float(min(a0, 5000.0)), 1.0)
        act = dtrs.ACTIONS[dtrs.decide(np.array([p0]), np.array([what_if]), costs)[0]]
        al, be, _ = dtrs.thresholds(np.array([what_if]), costs)
        st.markdown(f"Fraud probability **{p0:.4f}** · actual amount **{euro(a0, 2)}** · "
                    f"truth: **{'fraud' if y_t[idx] else 'genuine'}**")
        st.markdown(f"At **{euro(what_if, 2)}**: α = {al[0]:.4f}, β = {be[0]:.4f} → {pill(act)}",
                    unsafe_allow_html=True)
    with r:
        e = dtrs.expected_losses(np.array([p0]), np.array([what_if]), costs)[0]
        fig = go.Figure(go.Bar(x=["Approve", "Review", "Block"], y=e,
                               marker_color=[STATUS[a] for a in ["Approve", "Review", "Block"]],
                               text=[euro(v, 2) for v in e], textposition="outside",
                               hovertemplate="%{x}: expected loss %{y:.2f} €<extra></extra>"))
        style(fig, height=320, title="Expected loss of each action (lowest wins)")
        fig.update_yaxes(title="€")
        st.plotly_chart(fig, use_container_width=True)

# ================================================================ Anomaly explorer
with tabs[4]:
    st.markdown("#### Isolation Forest: anomaly detection without labels")
    st.markdown("The Isolation Forest never sees a fraud label. It learns what normal traffic looks like "
                "and scores how easy each payment is to isolate. Fraud stands out, but so do plenty of "
                "unusual genuine payments, which is why it works best as a signal for the supervised "
                "models rather than on its own.")
    an = test["anomaly"].values
    fig = go.Figure()
    fig.add_histogram(x=an[y_t == 0], name="Genuine", marker_color=BLUE, histnorm="probability density",
                      nbinsx=80, opacity=0.75)
    fig.add_histogram(x=an[y_t == 1], name="Fraud", marker_color=ORANGE, histnorm="probability density",
                      nbinsx=40, opacity=0.75)
    style(fig, title="Anomaly score distribution (test)", barmode="overlay")
    fig.update_xaxes(title="Anomaly score (higher = more unusual)")
    fig.update_yaxes(title="Density")
    st.plotly_chart(fig, use_container_width=True)

    l, r = st.columns(2)
    pct = [90, 95, 99, 99.5, 99.9]
    rows = []
    for pc in pct:
        cut = np.percentile(an, pc)
        flag = an >= cut
        rows.append({"Flag the top": f"{100 - pc:.1f}%", "Payments flagged": int(flag.sum()),
                     "Fraud caught": flag[y_t == 1].mean(), "Precision": y_t[flag].mean()})
    with l:
        st.dataframe(pd.DataFrame(rows).style.format({"Fraud caught": "{:.1%}", "Precision": "{:.2%}"}),
                     hide_index=True, use_container_width=True)
    with r:
        m = metrics.set_index("model")
        hy = m.loc['XGBoost + Isolation Forest (hybrid)', 'test_pr_auc']
        xg = m.loc['XGBoost (Cost-sensitive)', 'test_pr_auc']
        a1, a2 = st.columns(2)
        kpi(a1, "Isolation Forest alone, PR-AUC", f"{m.loc['Isolation Forest', 'test_pr_auc']:.3f}",
            f"ROC-AUC {m.loc['Isolation Forest', 'test_roc_auc']:.3f}")
        kpi(a2, "Hybrid XGBoost + IF, PR-AUC", f"{hy:.3f}", f"{hy - xg:+.3f} against XGBoost without it")

# ================================================================ About
with tabs[5]:
    ds = summary["dataset"]
    st.markdown(f"""
#### Data
The [ULB credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud):
{ds['rows']:,} card payments by European cardholders over two days in September 2013, of which
{ds['fraud']} ({ds['fraud_rate']:.3%}) are fraud. Features V1 to V28 are PCA components released by the
bank for privacy, plus Time and Amount.

#### Method
1. **Chronological split** {ds['split']}: train {ds['train'][0]:,} ({ds['train'][1]} fraud),
   validation {ds['val'][0]:,} ({ds['val'][1]} fraud), test {ds['test'][0]:,} ({ds['test'][1]} fraud).
   The test period is never used for any choice.
2. **Models**: Logistic Regression, Random Forest and XGBoost, each trained three ways:
   baseline, SMOTE oversampling (fraud raised to 10% of genuine), and cost-sensitive
   (class weights or scale_pos_weight). Isolation Forest runs unsupervised, and a hybrid feeds its
   anomaly score into cost-sensitive XGBoost.
3. **Calibration**: every model's score is Platt-calibrated on the validation period, so expected
   losses use honest probabilities. SMOTE and class weights otherwise inflate them.
4. **DTRS decisions**: a loss matrix per payment turns *p* into approve, review or block.
5. **Champion**: the model with the lowest validation cost under DTRS, not the highest AUC.

#### Limitations
Only 57 fraud cases fall in validation and 75 in test, so cost figures move a lot with a handful of
cases. The costs are assumptions, not a real bank's numbers. Two days of data can't show seasonal drift.
""")
