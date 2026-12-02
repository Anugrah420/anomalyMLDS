
"""
Real-data Smart Grid Anomaly Detection Dashboard

Run from the project root:
    streamlit run real_data_streamlit_app.py

Uses:
    datasetsmall.csv
    outputs/real_data_metrics.json
    outputs/real_data_predictions.csv

Does not use synthetic data or hypothetical result files.
"""

from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
)

# --------------------------------------------------
# Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Smart Grid Anomaly Detection",
    page_icon="⚡",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "datasetsmall.csv"
METRICS_PATH = ROOT / "outputs" / "real_data_metrics.json"
PRED_PATH = ROOT / "outputs" / "real_data_predictions.csv"


# --------------------------------------------------
# Header
# --------------------------------------------------

st.title("⚡ Smart Grid Anomaly Detection")

st.caption(
    "Real consumer-level daily readings | "
    "FLAG is a reference label"
)

st.warning(
    "FLAG is not proof of confirmed electricity theft. "
    "This dashboard evaluates agreement with the dataset "
    "label and displays statistical anomalies for investigation."
)


# --------------------------------------------------
# Check files
# --------------------------------------------------

if not DATA_PATH.exists():
    st.error(f"Dataset not found: {DATA_PATH}")
    st.stop()

if not METRICS_PATH.exists():
    st.error(f"Metrics file not found: {METRICS_PATH}")
    st.info("Run: python real_data_pipeline.py")
    st.stop()

if not PRED_PATH.exists():
    st.error(f"Predictions file not found: {PRED_PATH}")
    st.info("Run: python real_data_pipeline.py")
    st.stop()


# --------------------------------------------------
# Load files
# --------------------------------------------------

@st.cache_data
def load_data():
    dataset = pd.read_csv(DATA_PATH)

    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    predictions = pd.read_csv(PRED_PATH)

    return dataset, metrics, predictions


try:
    raw, metrics, pred = load_data()
except Exception as e:
    st.error(f"Could not load files: {e}")
    st.stop()


# --------------------------------------------------
# Detect columns
# --------------------------------------------------

date_pattern = re.compile(
    r"^\d{1,2}/\d{1,2}/\d{4}$"
)

date_cols = [
    c for c in raw.columns
    if date_pattern.match(str(c).strip())
]

date_cols = sorted(
    date_cols,
    key=lambda c: pd.to_datetime(
        str(c),
        format="%m/%d/%Y",
        errors="coerce"
    )
)

label_candidates = [
    "FLAG", "flag", "label", "y_true", "target"
]

label_col = next(
    (c for c in label_candidates if c in raw.columns),
    None
)

pred_label_col = next(
    (c for c in label_candidates if c in pred.columns),
    None
)

prediction_candidates = [
    "predicted_anomaly",
    "prediction",
    "pred",
    "y_pred",
    "is_anomaly",
    "anomaly_prediction",
]

pred_col = next(
    (c for c in prediction_candidates if c in pred.columns),
    None
)

score_candidates = [
    "anomaly_score",
    "score",
    "decision_score",
    "negative_decision_function",
    "outlier_score",
]

score_col = next(
    (c for c in score_candidates if c in pred.columns),
    None
)

id_candidates = [
    "CONS_NO", "cons_no", "consumer_id",
    "customer_id", "ID", "id"
]

id_col = next(
    (c for c in id_candidates if c in raw.columns),
    None
)


# --------------------------------------------------
# Metrics helper
# --------------------------------------------------

def get_metric(*names):
    sections = [metrics]

    for section_name in [
        "evaluation", "test", "metrics", "results"
    ]:
        section = metrics.get(section_name)

        if isinstance(section, dict):
            sections.append(section)

            if isinstance(section.get("metrics"), dict):
                sections.append(section["metrics"])

    for section in sections:
        for name in names:
            value = section.get(name)

            if isinstance(value, (int, float)):
                return float(value)

    return None


def read_confusion_matrix():
    sections = [metrics]

    for section_name in ["evaluation", "test", "results"]:
        section = metrics.get(section_name)

        if isinstance(section, dict):
            sections.append(section)

    for section in sections:
        cm = section.get("confusion_matrix")

        if isinstance(cm, list) and len(cm) == 2:
            return np.asarray(cm, dtype=int)

        if isinstance(cm, dict):
            if all(k in cm for k in ["tn", "fp", "fn", "tp"]):
                return np.asarray([
                    [cm["tn"], cm["fp"]],
                    [cm["fn"], cm["tp"]]
                ], dtype=int)

    # Fallback: calculate from prediction CSV
    if pred_label_col and pred_col:
        y = pd.to_numeric(
            pred[pred_label_col], errors="coerce"
        )

        p = pd.to_numeric(
            pred[pred_col], errors="coerce"
        )

        valid = y.notna() & p.notna()

        y = y[valid].astype(int)
        p = p[valid]

        # IsolationForest: -1 = anomaly, +1 = normal
        if set(p.unique()).issubset({-1, 1}):
            p = (p == -1).astype(int)
        else:
            p = p.astype(int)

        return confusion_matrix(
            y, p, labels=[0, 1]
        )

    return None


cm = read_confusion_matrix()


# --------------------------------------------------
# Daily consumption data
# --------------------------------------------------

daily = None
daily_mean = None

if date_cols:
    daily = raw[date_cols].apply(
        pd.to_numeric, errors="coerce"
    )

    daily_mean = daily.mean(axis=0)

    daily_mean.index = pd.to_datetime(
        daily_mean.index,
        format="%m/%d/%Y",
        errors="coerce"
    )


# --------------------------------------------------
# Consumer-level features for exploration
# --------------------------------------------------

explorer = raw.copy()

if date_cols:
    values = raw[date_cols].apply(
        pd.to_numeric, errors="coerce"
    )

    explorer["daily_mean"] = values.mean(axis=1)
    explorer["daily_std"] = values.std(axis=1)
    explorer["daily_median"] = values.median(axis=1)
    explorer["daily_min"] = values.min(axis=1)
    explorer["daily_max"] = values.max(axis=1)

    explorer["daily_range"] = (
        explorer["daily_max"] - explorer["daily_min"]
    )

    explorer["zero_fraction"] = (
        (values == 0).sum(axis=1) / len(date_cols)
    )

    explorer["missing_fraction"] = (
        values.isna().sum(axis=1) / len(date_cols)
    )

    midpoint = max(1, len(date_cols) // 2)

    explorer["first_half_mean"] = (
        values.iloc[:, :midpoint].mean(axis=1)
    )

    explorer["second_half_mean"] = (
        values.iloc[:, midpoint:].mean(axis=1)
    )

    explorer["mean_daily_change"] = (
        values.diff(axis=1).abs().mean(axis=1)
    )


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.header("Dataset")

st.sidebar.write(f"Dataset: `{DATA_PATH.name}`")
st.sidebar.write(f"Consumers: {len(raw):,}")
st.sidebar.write(f"Daily readings: {len(date_cols)}")
st.sidebar.write(f"Prediction rows: {len(pred):,}")

if label_col:
    flags = pd.to_numeric(
        raw[label_col], errors="coerce"
    )

    flagged = int((flags == 1).sum())

    st.sidebar.metric(
        "FLAG = 1 consumers",
        f"{flagged:,}"
    )

st.sidebar.divider()

st.sidebar.caption(
    "This dashboard uses the saved real-data "
    "pipeline outputs."
)


# --------------------------------------------------
# Tabs
# --------------------------------------------------

overview, evaluation, curves, consumers, dataset_tab = st.tabs([
    "Overview",
    "Model Evaluation",
    "ROC & PR Curves",
    "Consumer Explorer",
    "Dataset",
])


# ==================================================
# OVERVIEW
# ==================================================

with overview:

    st.subheader("Dataset overview")

    total = len(raw)

    flagged_count = None

    if label_col:
        flags = pd.to_numeric(
            raw[label_col], errors="coerce"
        )

        flagged_count = int((flags == 1).sum())

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Consumers", f"{total:,}")
    c2.metric("Daily reading days", len(date_cols))

    c3.metric(
        "FLAG = 1",
        f"{flagged_count:,}"
        if flagged_count is not None else "N/A"
    )

    c4.metric(
        "FLAG percentage",
        f"{100 * flagged_count / total:.2f}%"
        if flagged_count is not None and total else "N/A"
    )

    st.markdown("### Average daily consumption")

    if daily_mean is not None:
        daily_frame = pd.DataFrame({
            "Date": daily_mean.index,
            "Average reading": daily_mean.values
        })

        fig = px.line(
            daily_frame,
            x="Date",
            y="Average reading",
            markers=True,
            title="Mean daily reading across consumers"
        )

        st.plotly_chart(
            fig, use_container_width=True
        )

    if label_col and daily is not None:

        st.markdown("### Daily mean by FLAG label")

        flags = pd.to_numeric(
            raw[label_col], errors="coerce"
        )

        rows = []

        for flag_value, group_name in [
            (0, "FLAG = 0"),
            (1, "FLAG = 1")
        ]:

            subset = daily.loc[flags == flag_value]

            if not subset.empty:
                means = subset.mean(axis=0)

                for date, value in zip(
                    date_cols, means.values
                ):
                    rows.append({
                        "Date": pd.to_datetime(
                            date,
                            format="%m/%d/%Y",
                            errors="coerce"
                        ),
                        "Group": group_name,
                        "Mean reading": value
                    })

        if rows:
            group_df = pd.DataFrame(rows)

            fig = px.line(
                group_df,
                x="Date",
                y="Mean reading",
                color="Group",
                markers=True,
                title="Consumption by reference label"
            )

            st.plotly_chart(
                fig, use_container_width=True
            )

    st.markdown("### Actual pipeline metrics")

    metric_items = [
        ("Precision", ("precision", "precision_score")),
        ("Recall", ("recall", "recall_score")),
        ("F1-score", ("f1", "f1_score")),
        ("Average Precision", (
            "average_precision",
            "average_precision_score",
            "ap"
        )),
        ("ROC-AUC", (
            "roc_auc",
            "roc_auc_score",
            "auc"
        )),
    ]

    cols = st.columns(5)

    for col, (name, aliases) in zip(
        cols, metric_items
    ):
        value = get_metric(*aliases)

        col.metric(
            name,
            f"{value:.4f}"
            if value is not None else "N/A"
        )


# ==================================================
# MODEL EVALUATION
# ==================================================

with evaluation:

    st.subheader("Model evaluation")

    if cm is not None and cm.shape == (2, 2):

        tn, fp, fn, tp = cm.ravel()

        left, right = st.columns([1.3, 1])

        with left:

            fig = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=[
                        "Predicted normal",
                        "Predicted anomaly"
                    ],
                    y=[
                        "Actual normal",
                        "Actual flagged"
                    ],
                    text=cm,
                    texttemplate="%{text}",
                    colorscale="Blues"
                )
            )

            fig.update_layout(
                title="Confusion Matrix"
            )

            st.plotly_chart(
                fig, use_container_width=True
            )

        with right:

            st.metric("True Negatives", f"{tn:,}")
            st.metric("False Positives", f"{fp:,}")
            st.metric("False Negatives", f"{fn:,}")
            st.metric("True Positives", f"{tp:,}")

        actual_df = pd.DataFrame({
            "Actual label": ["FLAG = 0", "FLAG = 1"],
            "Consumers": [tn + fp, fn + tp]
        })

        predicted_df = pd.DataFrame({
            "Prediction": [
                "Predicted normal",
                "Predicted anomaly"
            ],
            "Consumers": [tn + fn, fp + tp]
        })

        c1, c2 = st.columns(2)

        with c1:
            fig = px.bar(
                actual_df,
                x="Actual label",
                y="Consumers",
                title="Actual label counts"
            )

            st.plotly_chart(
                fig, use_container_width=True
            )

        with c2:
            fig = px.bar(
                predicted_df,
                x="Prediction",
                y="Consumers",
                title="Predicted class counts"
            )

            st.plotly_chart(
                fig, use_container_width=True
            )

    else:
        st.info(
            "Could not find a readable confusion matrix "
            "in the metrics JSON."
        )

    st.markdown("### Performance metrics")

    metric_data = {
        "Precision": get_metric(
            "precision", "precision_score"
        ),
        "Recall": get_metric(
            "recall", "recall_score"
        ),
        "F1-score": get_metric(
            "f1", "f1_score"
        ),
        "Average Precision": get_metric(
            "average_precision",
            "average_precision_score",
            "ap"
        ),
        "ROC-AUC": get_metric(
            "roc_auc", "roc_auc_score", "auc"
        ),
    }

    metric_df = pd.DataFrame([
        {"Metric": name, "Value": value}
        for name, value in metric_data.items()
        if value is not None
    ])

    if not metric_df.empty:

        fig = px.bar(
            metric_df,
            x="Metric",
            y="Value",
            range_y=[0, 1],
            text_auto=".3f",
            title="Model performance metrics"
        )

        st.plotly_chart(
            fig, use_container_width=True
        )


# ==================================================
# ROC AND PRECISION-RECALL CURVES
# ==================================================

with curves:

    st.subheader("ROC and Precision–Recall")

    if pred_label_col and score_col:

        y = pd.to_numeric(
            pred[pred_label_col], errors="coerce"
        )

        scores = pd.to_numeric(
            pred[score_col], errors="coerce"
        )

        valid = y.notna() & scores.notna()

        y = y[valid].astype(int)
        scores = scores[valid].astype(float)

        if y.nunique() == 2:

            # ROC curve
            fpr, tpr, _ = roc_curve(y, scores)

            auc_value = roc_auc_score(y, scores)

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"ROC-AUC = {auc_value:.3f}"
            ))

            fig.add_trace(go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random baseline",
                line=dict(dash="dash")
            ))

            fig.update_layout(
                title="ROC Curve",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                xaxis=dict(range=[0, 1]),
                yaxis=dict(range=[0, 1])
            )

            st.plotly_chart(
                fig, use_container_width=True
            )

            # Precision-Recall curve
            precision, recall, _ = (
                precision_recall_curve(y, scores)
            )

            ap = average_precision_score(y, scores)

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=recall,
                y=precision,
                mode="lines",
                name=f"Average Precision = {ap:.3f}"
            ))

            prevalence = y.mean()

            fig.add_trace(go.Scatter(
                x=[0, 1],
                y=[prevalence, prevalence],
                mode="lines",
                name="Positive prevalence",
                line=dict(dash="dash")
            ))

            fig.update_layout(
                title="Precision–Recall Curve",
                xaxis_title="Recall",
                yaxis_title="Precision",
                xaxis=dict(range=[0, 1]),
                yaxis=dict(range=[0, 1])
            )

            st.plotly_chart(
                fig, use_container_width=True
            )

        else:
            st.info(
                "Both FLAG classes are needed to plot curves."
            )

    else:
        st.info(
            "A continuous anomaly score and reference "
            "label are required for ROC and PR curves."
        )

        st.write("Prediction CSV columns:")
        st.write(list(pred.columns))

        st.write("Detected label:", pred_label_col)
        st.write("Detected score:", score_col)

    if score_col:

        score_values = pd.to_numeric(
            pred[score_col], errors="coerce"
        ).dropna()

        if not score_values.empty:

            st.markdown("### Anomaly score distribution")

            fig = px.histogram(
                x=score_values,
                nbins=50,
                title="Distribution of anomaly scores",
                labels={"x": score_col}
            )

            st.plotly_chart(
                fig, use_container_width=True
            )


# ==================================================
# CONSUMER EXPLORER
# ==================================================

with consumers:

    st.subheader("Consumer-level feature explorer")

    st.caption(
        "Features are descriptive statistics calculated "
        "from daily readings."
    )

    feature_options = [
        "daily_mean",
        "daily_std",
        "daily_median",
        "daily_min",
        "daily_max",
        "daily_range",
        "zero_fraction",
        "missing_fraction",
        "first_half_mean",
        "second_half_mean",
        "mean_daily_change",
    ]

    feature_options = [
        f for f in feature_options
        if f in explorer.columns
    ]

    if feature_options:

        feature = st.selectbox(
            "Select feature",
            feature_options
        )

        if label_col:

            plot_data = explorer.copy()

            plot_data["FLAG group"] = (
                pd.to_numeric(
                    plot_data[label_col],
                    errors="coerce"
                )
                .map({
                    0: "FLAG = 0",
                    1: "FLAG = 1"
                })
            )

            fig = px.histogram(
                plot_data,
                x=feature,
                color="FLAG group",
                nbins=50,
                barmode="overlay",
                opacity=0.65,
                title=f"{feature} by FLAG"
            )

        else:

            fig = px.histogram(
                explorer,
                x=feature,
                nbins=50,
                title=f"{feature} distribution"
            )

        st.plotly_chart(
            fig, use_container_width=True
        )

        st.markdown("### Consumer feature table")

        display_cols = []

        if id_col:
            display_cols.append(id_col)

        if label_col:
            display_cols.append(label_col)

        display_cols += feature_options

        display_cols = list(dict.fromkeys(display_cols))

        st.dataframe(
            explorer[display_cols].head(500),
            use_container_width=True,
            height=350
        )

        st.caption("Showing up to 500 consumers.")

    else:
        st.info(
            "No daily reading columns were detected."
        )


# ==================================================
# DATASET
# ==================================================

with dataset_tab:

    st.subheader("Dataset inspection")

    c1, c2, c3 = st.columns(3)

    c1.metric("Rows", f"{len(raw):,}")
    c2.metric("Columns", f"{len(raw.columns):,}")
    c3.metric("Daily columns", len(date_cols))

    if label_col:

        flags = pd.to_numeric(
            raw[label_col], errors="coerce"
        )

        label_df = pd.DataFrame({
            "Label": [
                "FLAG = 0",
                "FLAG = 1",
                "Missing / other"
            ],
            "Count": [
                int((flags == 0).sum()),
                int((flags == 1).sum()),
                int((~flags.isin([0, 1])).sum())
            ]
        })

        fig = px.bar(
            label_df,
            x="Label",
            y="Count",
            title="Reference label distribution"
        )

        st.plotly_chart(
            fig, use_container_width=True
        )

    if daily is not None:

        st.markdown("### Daily data quality")

        missing_fraction = daily.isna().mean(axis=0)
        zero_fraction = (daily == 0).mean(axis=0)

        quality_df = pd.DataFrame({
            "Date": pd.to_datetime(
                date_cols,
                format="%m/%d/%Y",
                errors="coerce"
            ),
            "Missing fraction": missing_fraction.values,
            "Zero fraction": zero_fraction.values
        })

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=quality_df["Date"],
            y=quality_df["Missing fraction"],
            mode="lines+markers",
            name="Missing fraction"
        ))

        fig.add_trace(go.Scatter(
            x=quality_df["Date"],
            y=quality_df["Zero fraction"],
            mode="lines+markers",
            name="Zero fraction"
        ))

        fig.update_layout(
            title="Missing and zero readings by date",
            yaxis_title="Fraction of consumers"
        )

        st.plotly_chart(
            fig, use_container_width=True
        )

    st.markdown("### Raw dataset preview")

    st.dataframe(
        raw.head(100),
        use_container_width=True,
        height=350
    )

    st.caption("Showing the first 100 rows.")


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Research dashboard • Results are based on the "
    "dataset and saved real-data pipeline outputs. "
    "FLAG and model predictions are not verified "
    "electricity theft findings."
)
