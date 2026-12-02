"""
Generates every chart you'd want for a slide deck, as standalone PNG files.

Run AFTER run_pipeline.py (it reuses the saved models + train/test splits).

Usage:
    python -m theft_detection.run_pipeline --data datasetsmall.csv
    python -m theft_detection.make_report_plots

Output: theft_detection/outputs/plots/*.png  (one file per chart, 150 dpi,
titled, so each can be dropped straight into a PowerPoint slide.)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from theft_detection import explain, modeling, preprocessing
from theft_detection.features import FEATURE_DOCS, build_features

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "outputs"
PLOTS = OUT / "plots"
ARTIFACTS = HERE / "artifacts"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
})


def _save(fig, name: str):
    PLOTS.mkdir(parents=True, exist_ok=True)
    path = PLOTS / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"saved {path}")


# ---------------------------------------------------------------------------
# 1. Dataset / EDA plots
# ---------------------------------------------------------------------------

def plot_class_distribution(feat_df: pd.DataFrame):
    counts = feat_df["FLAG"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(["Not flagged (0)", "Flagged (1)"], counts.values,
                   color=["#4C72B0", "#C44E52"])
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v}\n({v/counts.sum():.1%})",
                ha="center", va="bottom")
    ax.set_title("Class distribution (FLAG)")
    ax.set_ylabel("Number of consumers")
    _save(fig, "01_class_distribution")


def plot_zero_and_missing(report: preprocessing.CleaningReport):
    labels = ["Zero-consumption\ncells", "Missing\ncells", "Normal\nreadings"]
    total = report.n_rows_out * report.n_date_cols
    normal = total - report.zero_cells - report.missing_cells
    values = [report.zero_cells, report.missing_cells, normal]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.pie(values, labels=labels, autopct="%1.1f%%",
           colors=["#DD8452", "#8172B2", "#55A868"], startangle=90)
    ax.set_title("Daily reading composition")
    _save(fig, "02_reading_composition")


def plot_feature_distributions(feat_df: pd.DataFrame, features: list[str]):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, feat in zip(axes.ravel(), features):
        for flag, color, label in [(0, "#4C72B0", "Not flagged"),
                                    (1, "#C44E52", "Flagged")]:
            vals = feat_df.loc[feat_df["FLAG"] == flag, feat].dropna()
            lo, hi = vals.quantile(0.01), vals.quantile(0.99)
            vals = vals.clip(lo, hi)
            ax.hist(vals, bins=30, alpha=0.55, density=True, color=color, label=label)
        ax.set_title(feat)
        ax.legend(fontsize=8)
    fig.suptitle("Feature distributions: flagged vs not flagged", fontweight="bold")
    fig.tight_layout()
    _save(fig, "03_feature_distributions_by_class")


# ---------------------------------------------------------------------------
# 2. Model comparison plots
# ---------------------------------------------------------------------------

def plot_model_comparison(metrics: list[dict]):
    metric_names = ["precision", "recall", "f1", "pr_auc", "roc_auc"]
    models = [m["model"] for m in metrics]
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(metric_names))
    width = 0.8 / len(models)
    for i, m in enumerate(metrics):
        vals = [m[k] for k in metric_names]
        ax.bar(x + i * width, vals, width, label=m["model"])
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(["Precision", "Recall", "F1", "PR-AUC", "ROC-AUC"])
    ax.set_ylim(0, 1)
    ax.set_title("Model comparison (test set)")
    ax.legend(fontsize=8)
    _save(fig, "04_model_comparison")


def plot_confusion_matrices(metrics: list[dict]):
    n = len(metrics)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, m in zip(axes, metrics):
        cm = np.array(m["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["True 0", "True 1"])
        ax.set_title(m["model"], fontsize=10)
    fig.suptitle("Confusion matrices", fontweight="bold")
    fig.tight_layout()
    _save(fig, "05_confusion_matrices")


def plot_threshold_sweep(tm: modeling.TrainedModel, test_df: pd.DataFrame, model_name: str):
    """Precision & recall vs. decision threshold - shows the trade-off
    explicitly, instead of only reporting one fixed threshold (0.5)."""
    y_true = test_df["FLAG"].to_numpy()
    scores = modeling.predict_proba(tm, test_df)
    thresholds = np.linspace(0.1, 0.9, 17)
    precisions, recalls, f1s = [], [], []
    for t in thresholds:
        r = modeling.evaluate(model_name, y_true, scores, threshold=t)
        precisions.append(r.precision); recalls.append(r.recall); f1s.append(r.f1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, precisions, marker="o", label="Precision", color="#4C72B0")
    ax.plot(thresholds, recalls, marker="o", label="Recall", color="#C44E52")
    ax.plot(thresholds, f1s, marker="o", label="F1", color="#55A868", linestyle="--")
    ax.axvline(0.5, color="gray", linewidth=0.8, linestyle=":")
    ax.text(0.5, 0.02, "default\nthreshold", fontsize=8, ha="center", color="gray")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_title(f"Precision/recall trade-off vs. threshold - {model_name}")
    ax.legend(fontsize=9)
    _save(fig, "11_threshold_sweep")


def plot_roc_pr_curves(models: dict, test_df: pd.DataFrame):
    y_true = test_df["FLAG"].to_numpy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
    for name, tm in models.items():
        scores = modeling.predict_proba(tm, test_df)
        fpr, tpr, _ = roc_curve(y_true, scores)
        prec, rec, _ = precision_recall_curve(y_true, scores)
        ax1.plot(fpr, tpr, label=name)
        ax2.plot(rec, prec, label=name)
    ax1.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Chance")
    ax1.set_xlabel("False positive rate"); ax1.set_ylabel("True positive rate")
    ax1.set_title("ROC curve"); ax1.legend(fontsize=8)
    base_rate = y_true.mean()
    ax2.axhline(base_rate, color="k", linestyle="--", linewidth=0.8, label="Chance")
    ax2.set_xlabel("Recall"); ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall curve"); ax2.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, "06_roc_pr_curves")


# ---------------------------------------------------------------------------
# 3. Explainability plots
# ---------------------------------------------------------------------------

def plot_global_shap(sv: np.ndarray, feature_cols: list[str], model_name: str):
    rank = explain.global_importance(sv, feature_cols).head(12)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(rank["feature"][::-1], rank["mean_abs_shap"][::-1], color="#4C72B0")
    ax.set_title(f"Global feature importance (SHAP) - {model_name}")
    ax.set_xlabel("Mean |SHAP value|")
    _save(fig, "07_global_shap_importance")


def plot_shap_vs_builtin(sv: np.ndarray, feature_cols: list[str], tm: modeling.TrainedModel):
    shap_rank = explain.global_importance(sv, feature_cols)
    builtin_rank = explain.builtin_importance(tm)
    cmp = explain.compare_importances(shap_rank, builtin_rank).head(12)
    fig, ax = plt.subplots(figsize=(8, 6))
    y = np.arange(len(cmp))
    ax.barh(y - 0.2, cmp["mean_abs_shap"], height=0.4, label="SHAP (mean |value|)", color="#4C72B0")
    ax2 = ax.twiny()
    ax2.barh(y + 0.2, cmp["builtin_importance"], height=0.4, label="Built-in importance", color="#DD8452")
    ax.set_yticks(y); ax.set_yticklabels(cmp["feature"])
    ax.set_title(f"SHAP vs. built-in importance - {tm.name}")
    fig.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    _save(fig, "08_shap_vs_builtin_importance")


def plot_local_waterfall(sv_row: np.ndarray, feature_cols: list[str], base_value: float,
                          proba: float, cons_no, top_n: int = 10):
    order = np.argsort(-np.abs(sv_row))[:top_n]
    feats = [feature_cols[i] for i in order][::-1]
    vals = [sv_row[i] for i in order][::-1]
    colors = ["#C44E52" if v > 0 else "#4C72B0" for v in vals]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(feats, vals, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(f"Why was consumer {cons_no} flagged?\n"
                 f"predicted probability = {proba:.0%}")
    ax.set_xlabel("SHAP contribution (-> normal   |   flagged <-)")
    _save(fig, "09_local_shap_waterfall")


def plot_consumption_timeline(long_df: pd.DataFrame, cons_no, flag: int, pred_proba: float):
    sub = long_df[long_df["CONS_NO"] == cons_no].sort_values("date")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(sub["date"], sub["consumption"], marker="o", markersize=3, color="#4C72B0")
    roll = sub["consumption"].rolling(5, min_periods=1).mean()
    ax.plot(sub["date"], roll, color="#C44E52", linewidth=2, label="5-day rolling mean")
    ax.fill_between(sub["date"], 0, sub["consumption"].max() * 1.05,
                     where=(sub["consumption"] == 0), color="gray", alpha=0.15,
                     label="Zero-consumption day")
    ax.set_title(f"Consumer {cons_no} - daily consumption "
                 f"(actual label={flag}, predicted probability={pred_proba:.0%})")
    ax.set_ylabel("Consumption")
    ax.legend(fontsize=8)
    fig.autofmt_xdate()
    _save(fig, "10_consumption_timeline_example")


# ---------------------------------------------------------------------------
def main():
    print("Loading saved models + splits produced by run_pipeline.py ...")
    models, feature_cols = modeling.load_models(ARTIFACTS / "theft_models.joblib")
    train_df = pd.read_csv(OUT / "train_split.csv")
    test_df = pd.read_csv(OUT / "test_split.csv")
    with open(OUT / "metrics.json") as f:
        metrics = json.load(f)

    # Re-run cleaning once more just for the EDA-stage plots (cheap, and
    # keeps this script runnable independently of run_pipeline's internals).
    raw = preprocessing.load_wide_data(ROOT / "datasetsmall.csv")
    cleaned, date_cols, report = preprocessing.clean_wide_data(raw)
    feat_df = build_features(cleaned, date_cols)

    plot_class_distribution(feat_df)
    plot_zero_and_missing(report)
    top_feats = ["zero_ratio", "pct_change_half", "longest_zero_run",
                 "cv", "rolling_mean_volatility", "max_sudden_drop"]
    plot_feature_distributions(feat_df, top_feats)

    plot_model_comparison(metrics)
    plot_confusion_matrices(metrics)
    ml_models = {k: v for k, v in models.items()}
    plot_roc_pr_curves(ml_models, test_df)

    best_name_for_sweep = max((m for m in metrics if m["model"] != "rule_based_baseline"),
                               key=lambda m: m["pr_auc"])["model"]
    plot_threshold_sweep(models[best_name_for_sweep], test_df, best_name_for_sweep)

    best_name = max((m for m in metrics if m["model"] != "rule_based_baseline"),
                     key=lambda m: m["pr_auc"])["model"]
    best_tm = models[best_name]
    sv, X, _ = explain.compute_shap_values(best_tm, test_df)
    plot_global_shap(sv, feature_cols, best_name)
    plot_shap_vs_builtin(sv, feature_cols, best_tm)

    probs = modeling.predict_proba(best_tm, test_df)
    idx = int(np.argmax(probs))
    base_value = float(np.mean(probs))
    plot_local_waterfall(sv[idx], feature_cols, base_value, probs[idx],
                          test_df.iloc[idx]["CONS_NO"])

    long_df = preprocessing.melt_to_long(cleaned, date_cols)
    plot_consumption_timeline(long_df, test_df.iloc[idx]["CONS_NO"],
                               int(test_df.iloc[idx]["FLAG"]), probs[idx])

    print(f"\nAll plots saved to {PLOTS}")


if __name__ == "__main__":
    main()
