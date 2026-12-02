"""
Operator-facing explainability dashboard for anomalyMLDS.
Run from the repository root:
    streamlit run operator_dashboard.py

This is an additive dashboard; it reuses model.py and does not change the
trained detector. Feature explanations are one-feature counterfactuals, not
SHAP values and not additive attributions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import data_generator as dg
import model as M

st.set_page_config(page_title="Grid Operator XAI", page_icon="⚡", layout="wide")

FEATURE_HELP = {
    "log_ratio_rolling_mean": "Current reading vs. the previous 24-hour average.",
    "log_ratio_prev": "Change from the immediately previous reading.",
    "z_same_hour": "Robust deviation from this meter's same-hour history over the prior 7 days.",
    "log_cv_short": "Short-window variability; helps reveal frozen or erratic readings.",
    "rolling_cv_24h": "Variability over the previous 24 hours.",
    "log_ratio_profile": "Current reading vs. this meter's learned typical value for this hour.",
    "log_level_24h_vs_profile": "Recent 24-hour level vs. the meter's training-period typical level.",
}

@st.cache_resource(show_spinner="Loading the data and trained detector…")
def load_pipeline():
    if not M.DATA_PATH.exists():
        dg.save_dataset(dg.generate_dataset(dg.GeneratorConfig()), M.DATA_PATH)
    if M.MODEL_PATH.exists():
        artifact = M.load_artifact()
        cfg = M.ModelConfig(**artifact["config"])
        df, report = M.clean_data(M.load_data())
        df["split"] = M.chronological_split(df, cfg.train_fraction, cfg.gap_days)
        feat = M.engineer_features(df, artifact["meter_profiles"], artifact["periods_per_hour"])
        scored = M.score_frame(feat, artifact)
        train = scored[(scored["split"] == "train") & scored["scored"]]
        metrics = M.evaluate(scored, train["anomaly_score"].to_numpy())
        metrics["cleaning_report"] = report
        return artifact, scored, metrics
    return M.run_training_pipeline(save=True)

def get_train_reference(scored: pd.DataFrame) -> pd.Series:
    train = scored[(scored["split"] == "train") & scored["scored"]]
    normal = train[train["if_flag"] == 0]
    if normal.empty:
        normal = train
    return normal[M.MODEL_FEATURES].median()

def explain_row(row: pd.Series, artifact: dict, reference: pd.Series) -> pd.DataFrame:
    """Single-feature replacement test: replace a feature with its normal-train median."""
    x = row[M.MODEL_FEATURES].astype(float).copy()
    base = float(M.anomaly_scores(artifact["model"], pd.DataFrame([x], columns=M.MODEL_FEATURES))[0])
    records = []
    for feature in M.MODEL_FEATURES:
        changed = x.copy()
        changed[feature] = float(reference[feature])
        counterfactual = float(M.anomaly_scores(
            artifact["model"], pd.DataFrame([changed], columns=M.MODEL_FEATURES))[0])
        delta = base - counterfactual
        records.append({
            "feature": feature,
            "observed": float(x[feature]),
            "normal_reference": float(reference[feature]),
            "score_if_replaced": counterfactual,
            "score_change": delta,
            "interpretation": "raises anomaly score" if delta > 0 else
                              "reduces anomaly score" if delta < 0 else "little score change",
        })
    return pd.DataFrame(records).sort_values("score_change", ascending=False)

def binary_metrics(y_true, y_pred):
    from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
    p = float(precision_score(y_true, y_pred, zero_division=0))
    r = float(recall_score(y_true, y_pred, zero_division=0))
    f = float(f1_score(y_true, y_pred, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return p, r, f, (int(tn), int(fp), int(fn), int(tp))

artifact, scored, metrics = load_pipeline()
scored = scored.copy()
valid = scored[scored["scored"]].copy()
train = valid[valid["split"] == "train"]
test = valid[valid["split"] == "test"]
reference = get_train_reference(scored)

st.title("⚡ Grid Operator — Anomaly Investigation")
st.caption("Detection remains in model.py. This interface explains model scores and lets operators inspect alert-budget trade-offs.")
st.warning("A statistical anomaly is a prompt to investigate—not proof of theft, equipment failure, or a reason to automatically disconnect a customer.")

# Sidebar filters
st.sidebar.header("Filters")
meters = sorted(valid["meter_id"].astype(str).unique())
selected_meters = st.sidebar.multiselect("Meters", meters, default=[])
levels = st.sidebar.multiselect("Alert level", ["high", "watch", "normal"], default=["high", "watch"])
filtered = valid.copy()
if selected_meters:
    filtered = filtered[filtered["meter_id"].astype(str).isin(selected_meters)]
if levels:
    filtered = filtered[filtered["alert_level"].isin(levels)]

tab_overview, tab_investigate, tab_threshold, tab_ask = st.tabs(
    ["Grid overview", "Investigate a reading", "Precision / recall lab", "Ask the operator assistant"])

with tab_overview:
    k = st.columns(4)
    k[0].metric("Readings scored", f"{len(filtered):,}")
    k[1].metric("Meters in view", f"{filtered['meter_id'].nunique():,}")
    k[2].metric("Flagged in view", f"{int(filtered['if_flag'].sum()):,}",
                 f"{filtered['if_flag'].mean():.1%} of scored" if len(filtered) else "—")
    k[3].metric("High alerts", f"{int((filtered['alert_level']=='high').sum()):,}")
    left, right = st.columns(2)
    with left:
        daily = filtered.set_index("timestamp").resample("D")["if_flag"].sum().reset_index()
        st.plotly_chart(px.bar(daily, x="timestamp", y="if_flag", title="Flagged readings by day",
                               labels={"if_flag": "Flags", "timestamp": ""}), use_container_width=True)
    with right:
        top = (filtered.groupby("meter_id").agg(flags=("if_flag","sum"),
                 max_score=("anomaly_score","max"), readings=("if_flag","size"))
               .sort_values(["flags","max_score"], ascending=False).head(15).reset_index())
        st.plotly_chart(px.bar(top, x="meter_id", y="flags", hover_data=["max_score","readings"],
                               title="Meters requiring review (ranked by flag count)"),
                        use_container_width=True)
    st.subheader("Highest-scoring readings")
    cols = ["timestamp","meter_id","consumption_kwh","anomaly_score","alert_level",
            "z_same_hour","log_ratio_profile","log_ratio_prev"]
    st.dataframe(filtered.nlargest(100, "anomaly_score")[cols].round(4),
                 use_container_width=True, hide_index=True)

with tab_investigate:
    candidates = filtered.sort_values("anomaly_score", ascending=False).head(500)
    if candidates.empty:
        st.info("No scored readings match the current filters.")
    else:
        options = candidates.index.tolist()
        chosen = st.selectbox("Select a flagged reading", options,
            format_func=lambda i: (
                f"{candidates.loc[i,'timestamp']} | {candidates.loc[i,'meter_id']} | "
                f"score {candidates.loc[i,'anomaly_score']:.4f} | "
                f"{candidates.loc[i,'consumption_kwh']:.3f} kWh"))
        row = scored.loc[chosen]
        c = st.columns(4)
        c[0].metric("Model decision", "ANOMALY" if row["anomaly_score"] > 0 else "NORMAL")
        c[1].metric("Anomaly score", f"{row['anomaly_score']:.4f}")
        c[2].metric("Consumption", f"{row['consumption_kwh']:.3f} kWh")
        c[3].metric("Alert tier", str(row["alert_level"]).upper())
        meter_frame = scored[scored["meter_id"] == row["meter_id"]].sort_values("timestamp")
        fig = px.line(meter_frame, x="timestamp", y="consumption_kwh",
                      title=f"{row['meter_id']} — consumption history")
        fig.add_scatter(x=[row["timestamp"]], y=[row["consumption_kwh"]],
                        mode="markers", marker={"size": 13, "symbol": "x"},
                        name="Selected reading")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Why did the model score this reading as unusual?")
        explanation = explain_row(row, artifact, reference)
        st.caption("These are one-feature counterfactual score changes: each feature is replaced individually by its median among unflagged training readings. They are model-specific sensitivity checks; effects are not additive and are not causal.")
        st.dataframe(explanation[["feature","observed","normal_reference","score_if_replaced",
                                  "score_change","interpretation"]].round(4),
                     use_container_width=True, hide_index=True)
        top = explanation.iloc[0]
        st.markdown(f"**Largest score-increasing feature:** `{top['feature']}` — {FEATURE_HELP.get(top['feature'],'')}")
        st.markdown("**Feature glossary**")
        for f in M.MODEL_FEATURES:
            st.write(f"- `{f}`: {FEATURE_HELP.get(f,'Model input feature.')}")
        if "is_anomaly" in scored.columns:
            st.caption("Ground-truth label is shown only for offline synthetic evaluation; it is not used to create the explanation.")
            if pd.notna(row.get("is_anomaly")):
                st.write("Evaluation label:", "Injected anomaly" if int(row["is_anomaly"]) == 1 else "Normal")

with tab_threshold:
    st.subheader("Choose an alert budget")
    st.write("The forest is unchanged. This control moves the score threshold using only training-score quantiles, then reports how that operating point performs on the chronological test split (if labels exist).")
    budget = st.slider("Target share of training readings to flag", 0.5, 10.0, 3.0, 0.5) / 100
    train_scores = train["anomaly_score"].dropna().to_numpy()
    threshold = float(np.quantile(train_scores, 1 - budget))
    st.metric("Score threshold", f"{threshold:.5f}")
    st.caption("At inference, flag when anomaly_score ≥ this threshold. This is a threshold adjustment, not retraining.")
    if "is_anomaly" in test.columns and test["is_anomaly"].nunique() > 1:
        pred = (test["anomaly_score"] >= threshold).astype(int)
        p, r, f, (tn, fp, fn, tp) = binary_metrics(test["is_anomaly"].astype(int), pred)
        m = st.columns(4)
        m[0].metric("Precision", f"{p:.3f}")
        m[1].metric("Recall", f"{r:.3f}")
        m[2].metric("F1", f"{f:.3f}")
        m[3].metric("Flagged share", f"{pred.mean():.1%}")
        st.write(f"Confusion matrix — TN **{tn}**, FP **{fp}**, FN **{fn}**, TP **{tp}**")
        sweep = []
        for b in np.arange(0.005, 0.101, 0.005):
            t = float(np.quantile(train_scores, 1-b))
            pr = (test["anomaly_score"] >= t).astype(int)
            pp, rr, ff, _ = binary_metrics(test["is_anomaly"].astype(int), pr)
            sweep.append({"alert budget": b, "precision": pp, "recall": rr, "F1": ff})
        sw = pd.DataFrame(sweep)
        st.plotly_chart(px.line(sw.melt(id_vars="alert budget", var_name="metric", value_name="value"),
                                x="alert budget", y="value", color="metric", markers=True,
                                title="Test-set trade-off (thresholds determined from training scores)"),
                         use_container_width=True)
        best = sw.loc[sw["F1"].idxmax()]
        st.info(f"Best F1 in this sweep: alert budget {best['alert budget']:.1%}, "
                f"precision {best['precision']:.3f}, recall {best['recall']:.3f}. "
                "Treat this as diagnostic on synthetic labels—not as a production threshold chosen from the test set.")
    else:
        st.warning("No ground-truth labels in the test split. Precision and recall cannot be measured. Use operator review outcomes or confirmed incident labels.")
    st.subheader("Next model improvements to validate")
    st.markdown("- Add a persistent-change / change-point feature to address gradual sustained shifts.\n"
                "- Tune alert threshold on a separate chronological validation window, never on the final test set.\n"
                "- Evaluate precision@K using confirmed inspection outcomes; synthetic injected labels can overstate real performance.\n"
                "- Compare Isolation Forest with a calibrated ensemble or supervised model only after obtaining trustworthy labels.")

with tab_ask:
    st.write("Ask about a selected reading, meter, alert pattern, or the current precision/recall trade-off.")
    q = st.text_input("Question", placeholder="Why was this reading flagged? Which feature contributed most?")
    if st.button("Answer", disabled=not q.strip()):
        if "explanation" in locals() and "row" in locals():
            facts = {
                "selected_reading": {
                    "timestamp": str(row["timestamp"]), "meter_id": str(row["meter_id"]),
                    "consumption_kwh": float(row["consumption_kwh"]),
                    "anomaly_score": float(row["anomaly_score"]),
                    "decision": "anomaly" if row["anomaly_score"] > 0 else "normal",
                    "feature_sensitivity": explanation[["feature","observed","normal_reference","score_change"]].round(4).to_dict("records"),
                },
                "instruction": "Explain only these computed facts. Do not claim causality or confirmed theft/fault."
            }
            local = (f"Reading {facts['selected_reading']['timestamp']} for meter "
                     f"{facts['selected_reading']['meter_id']} received anomaly score "
                     f"{facts['selected_reading']['anomaly_score']:.4f} and was classified as "
                     f"{facts['selected_reading']['decision']}. The largest score-increasing "
                     f"feature in the one-at-a-time sensitivity test was "
                     f"{explanation.iloc[0]['feature']}. This is a statistical alert requiring review.")
        else:
            facts = {"overview": {"readings": int(len(filtered)),
                    "flagged": int(filtered["if_flag"].sum()),
                    "meters": int(filtered["meter_id"].nunique())}}
            local = (f"In the current filtered view, {facts['overview']['flagged']} of "
                     f"{facts['overview']['readings']} scored readings are flagged across "
                     f"{facts['overview']['meters']} meters.")
        st.markdown("**Computed answer**")
        st.write(local)
        st.caption("Natural-language interpretation is optional. The numbers and model decision above come from the detector, not the language model.")
        try:
            import assistant as A
            ok, reason = A.llm_status()
            if ok:
                st.markdown("**AI explanation**")
                st.write(A.ask(q, facts))
            else:
                st.caption("LLM is not enabled; the deterministic answer above works without an API key.")
        except Exception as exc:
            st.caption(f"LLM unavailable ({exc}); showing computed explanation only.")

st.sidebar.markdown("---")
st.sidebar.caption("Prototype for investigation and decision support. Do not use scores for automated customer disconnection or protection actions.")
