"""
Baseline supervised models, a transparent rule-based baseline, and honest
evaluation for the CONS_NO/FLAG consumer-level classification experiment.

This is a SEPARATE, static, consumer-level classification experiment from
the existing `model.py` (unsupervised, hourly, real-time Isolation Forest
pipeline). See README_theft_detection.md for why the two are kept apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:  # pragma: no cover - exercised only when xgboost missing
    HAS_XGBOOST = False

ID_COL = "CONS_NO"
LABEL_COL = "FLAG"


def get_feature_columns(feat_df: pd.DataFrame, id_col: str = ID_COL,
                         label_col: str = LABEL_COL) -> list[str]:
    return [c for c in feat_df.columns if c not in (id_col, label_col)]


def stratified_split(
    feat_df: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
    label_col: str = LABEL_COL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Stratified consumer-level split (default for this static experiment -
    there is one label per consumer, not a time series to respect order
    in). Use `chronological_split_for_realtime` instead for any real-time /
    as-of-date variant.
    """
    train, test = train_test_split(
        feat_df, test_size=test_size, random_state=random_state,
        stratify=feat_df[label_col],
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


@dataclass
class TrainedModel:
    name: str
    estimator: object
    scaler: StandardScaler | None
    feature_cols: list[str]
    imputer_medians: pd.Series


def _prep_X(df: pd.DataFrame, feature_cols: list[str],
            medians: pd.Series | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Median-impute (fit on train only) - models used here don't all handle
    NaN natively, and this keeps the comparison fair across models."""
    X = df[feature_cols].copy()
    if medians is None:
        medians = X.median(numeric_only=True)
    X = X.fillna(medians)
    return X, medians


def train_models(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str = LABEL_COL,
    random_state: int = 42,
    include_xgboost: bool = True,
) -> dict[str, TrainedModel]:
    """Train Logistic Regression, Random Forest, and (if available) XGBoost.
    class_weight='balanced' / scale_pos_weight used throughout since FLAG is
    imbalanced - see README for why accuracy alone is not reported."""
    X_train, medians = _prep_X(train_df, feature_cols)
    y_train = train_df[label_col].to_numpy()

    models: dict[str, TrainedModel] = {}

    scaler = StandardScaler().fit(X_train)
    lr = LogisticRegression(max_iter=1000, class_weight="balanced",
                             random_state=random_state)
    lr.fit(scaler.transform(X_train), y_train)
    models["logistic_regression"] = TrainedModel(
        "logistic_regression", lr, scaler, feature_cols, medians)

    rf = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=5,
        class_weight="balanced", random_state=random_state, n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    models["random_forest"] = TrainedModel(
        "random_forest", rf, None, feature_cols, medians)

    if include_xgboost and HAS_XGBOOST:
        n_pos = max(1, int(y_train.sum()))
        n_neg = len(y_train) - n_pos
        xgb = XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=n_neg / n_pos,
            random_state=random_state, eval_metric="logloss",
            n_jobs=-1,
        )
        xgb.fit(X_train, y_train)
        models["xgboost"] = TrainedModel("xgboost", xgb, None, feature_cols, medians)

    return models


def predict_proba(tm: TrainedModel, df: pd.DataFrame) -> np.ndarray:
    X, _ = _prep_X(df, tm.feature_cols, tm.imputer_medians)
    if tm.scaler is not None:
        X = tm.scaler.transform(X)
    return tm.estimator.predict_proba(X)[:, 1]


def rule_based_baseline(feat_df: pd.DataFrame) -> np.ndarray:
    """
    Transparent, non-ML baseline for comparison (Section 5 of the brief).

    Flags a consumer if they are in the worse (suspicious-direction) tail
    on at least 2 of 3 simple, literature-motivated rules:
      - high zero-consumption ratio (top 10% of the training distribution)
      - large sustained drop across the window (pct_change_half very negative)
      - long run of near-zero consumption (longest_low_run in the top 10%)
    Returns a probability-like score in [0, 1] = (rules triggered) / 3, so
    it can be compared with the ML models using the same metrics.
    """
    score = np.zeros(len(feat_df))
    n_rules = 0
    if "zero_ratio" in feat_df:
        thresh = feat_df["zero_ratio"].quantile(0.90)
        score += (feat_df["zero_ratio"] >= thresh).to_numpy(dtype=float)
        n_rules += 1
    if "pct_change_half" in feat_df:
        thresh = feat_df["pct_change_half"].quantile(0.10)
        score += (feat_df["pct_change_half"] <= thresh).to_numpy(dtype=float)
        n_rules += 1
    if "longest_low_run" in feat_df:
        thresh = feat_df["longest_low_run"].quantile(0.90)
        score += (feat_df["longest_low_run"] >= thresh).to_numpy(dtype=float)
        n_rules += 1
    return score / max(1, n_rules)


@dataclass
class EvalResult:
    name: str
    threshold: float
    precision: float
    recall: float
    f1: float
    pr_auc: float
    roc_auc: float
    false_positive_rate: float
    false_negative_rate: float
    confusion: np.ndarray

    def to_dict(self) -> dict:
        return {
            "model": self.name, "threshold": self.threshold,
            "precision": self.precision, "recall": self.recall, "f1": self.f1,
            "pr_auc": self.pr_auc, "roc_auc": self.roc_auc,
            "false_positive_rate": self.false_positive_rate,
            "false_negative_rate": self.false_negative_rate,
            "confusion_matrix": self.confusion.tolist(),
        }


def evaluate(name: str, y_true: np.ndarray, scores: np.ndarray,
             threshold: float = 0.5) -> EvalResult:
    """
    Computes the full metric set requested in the brief. PR-AUC and ROC-AUC
    use the continuous score; everything else uses `scores >= threshold`.
    Guards against the single-class edge case (AUC undefined) by returning
    NaN rather than raising, so a sweep over subgroups can't crash.
    """
    y_true = np.asarray(y_true)
    preds = (scores >= threshold).astype(int)

    if len(np.unique(y_true)) < 2:
        pr_auc = roc_auc = float("nan")
    else:
        pr_auc = average_precision_score(y_true, scores)
        roc_auc = roc_auc_score(y_true, scores)

    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) else float("nan")
    fnr = fn / (fn + tp) if (fn + tp) else float("nan")

    return EvalResult(
        name=name, threshold=threshold,
        precision=precision_score(y_true, preds, zero_division=0),
        recall=recall_score(y_true, preds, zero_division=0),
        f1=f1_score(y_true, preds, zero_division=0),
        pr_auc=pr_auc, roc_auc=roc_auc,
        false_positive_rate=fpr, false_negative_rate=fnr, confusion=cm,
    )


def save_models(models: dict[str, TrainedModel], feature_cols: list[str],
                 out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "theft_models.joblib"
    joblib.dump({"models": models, "feature_cols": feature_cols}, path)
    return path


def load_models(path: Path) -> tuple[dict[str, TrainedModel], list[str]]:
    data = joblib.load(path)
    return data["models"], data["feature_cols"]
