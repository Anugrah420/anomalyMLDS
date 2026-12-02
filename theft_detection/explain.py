"""
Explainability for the CONS_NO/FLAG classifiers: global (model-level),
local (one consumer), and temporal (connecting a feature back to the
actual daily readings it was computed from).

Nothing here claims causality or confirms theft - see README_theft_detection.md
and the wording rules enforced in `caution_note()` / `describe_flag()`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from theft_detection.modeling import TrainedModel, _prep_X

CAUTION_NOTE = (
    "This is a statistical flag for investigation, not a confirmed finding. "
    "SHAP values explain what the model responded to; they do not prove the "
    "underlying cause, and FLAG's own real-world meaning is not independently "
    "verified in this project (see README_theft_detection.md)."
)


def make_explainer(tm: TrainedModel, background_df: pd.DataFrame):
    """
    Tree models -> shap.TreeExplainer (fast, exact for RF/XGBoost).
    Logistic regression -> shap.LinearExplainer on the scaled features.
    """
    X_bg, _ = _prep_X(background_df, tm.feature_cols, tm.imputer_medians)
    if tm.scaler is not None:
        X_bg_t = pd.DataFrame(tm.scaler.transform(X_bg), columns=tm.feature_cols,
                               index=X_bg.index)
        return shap.LinearExplainer(tm.estimator, X_bg_t), X_bg_t
    return shap.TreeExplainer(tm.estimator), X_bg


def compute_shap_values(tm: TrainedModel, df: pd.DataFrame):
    """Returns (shap_values for class 1, X used (post-impute/scale), explainer)."""
    X, _ = _prep_X(df, tm.feature_cols, tm.imputer_medians)
    if tm.scaler is not None:
        X_t = pd.DataFrame(tm.scaler.transform(X), columns=tm.feature_cols, index=X.index)
        explainer = shap.LinearExplainer(tm.estimator, X_t)
        sv = explainer.shap_values(X_t)
        return sv, X_t, explainer
    explainer = shap.TreeExplainer(tm.estimator)
    sv = explainer.shap_values(X)
    if isinstance(sv, list):  # some sklearn tree wrappers return [class0, class1]
        sv = sv[1]
    elif sv.ndim == 3:  # (n_samples, n_features, n_classes)
        sv = sv[:, :, 1]
    return sv, X, explainer


def global_importance(shap_values: np.ndarray, feature_cols: list[str]) -> pd.DataFrame:
    """Mean |SHAP| ranking - 'what generally influences predictions'."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    out = pd.DataFrame({"feature": feature_cols, "mean_abs_shap": mean_abs})
    return out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def builtin_importance(tm: TrainedModel) -> pd.DataFrame | None:
    """Model's own feature_importances_ / |coef_|, for comparison with SHAP."""
    est = tm.estimator
    if hasattr(est, "feature_importances_"):
        vals = est.feature_importances_
    elif hasattr(est, "coef_"):
        vals = np.abs(est.coef_[0])
    else:
        return None
    out = pd.DataFrame({"feature": tm.feature_cols, "builtin_importance": vals})
    return out.sort_values("builtin_importance", ascending=False).reset_index(drop=True)


def compare_importances(shap_rank: pd.DataFrame, builtin_rank: pd.DataFrame) -> pd.DataFrame:
    """
    Side-by-side rank comparison. The two can legitimately differ because:
      - built-in tree importance counts how often/effectively a feature is
        used to SPLIT the data (global, structural), while SHAP measures
        each feature's actual marginal contribution to THIS set of
        predictions (can down-weight a feature that splits often but with
        small, cancelling effects on the output probability);
      - logistic-regression |coef_| ignores feature scale interactions and
        correlation between features, which SHAP (via the data covariance
        it is computed against) partially accounts for;
      - SHAP importances are computed on a specific dataset (e.g. the test
        set) and can shift if the input distribution shifts, whereas
        built-in importance is fixed once the model is trained.
    """
    merged = shap_rank.merge(builtin_rank, on="feature", how="outer")
    merged["shap_rank"] = merged["mean_abs_shap"].rank(ascending=False)
    merged["builtin_rank"] = merged["builtin_importance"].rank(ascending=False)
    merged["rank_diff"] = (merged["shap_rank"] - merged["builtin_rank"]).abs()
    return merged.sort_values("shap_rank")


def local_explanation(
    row_idx: int,
    shap_values: np.ndarray,
    X: pd.DataFrame,
    feature_cols: list[str],
    predicted_proba: float,
    actual_label: int | None,
    top_n: int = 5,
) -> dict:
    """
    Structured per-consumer explanation (Section 6D of the brief): separates
    features pushing toward 'flagged' (positive SHAP) from those pushing
    toward 'normal' (negative SHAP), in plain language, with the caution
    note attached.
    """
    sv_row = shap_values[row_idx]
    order = np.argsort(-np.abs(sv_row))
    toward_flagged = [(feature_cols[i], sv_row[i], X.iloc[row_idx][feature_cols[i]])
                       for i in order if sv_row[i] > 0][:top_n]
    toward_normal = [(feature_cols[i], sv_row[i], X.iloc[row_idx][feature_cols[i]])
                      for i in order if sv_row[i] < 0][:top_n]

    def _fmt(items):
        return [{"feature": f, "shap_value": float(v), "feature_value": float(val)}
                for f, v, val in items]

    return {
        "predicted_probability": float(predicted_proba),
        "predicted_label": int(predicted_proba >= 0.5),
        "actual_label": None if actual_label is None else int(actual_label),
        "features_pushing_toward_flagged": _fmt(toward_flagged),
        "features_pushing_toward_normal": _fmt(toward_normal),
        "caution": CAUTION_NOTE,
    }


def plain_language_summary(explanation: dict, feature_docs: dict[str, str]) -> str:
    """
    Turns the structured explanation into a sentence a non-ML audience can
    read, in the style requested by the brief: describes the PATTERN, never
    a verdict.
    """
    top = explanation["features_pushing_toward_flagged"]
    if not top:
        return ("The model did not find a strong pattern pushing this consumer "
                f"toward 'flagged'. {CAUTION_NOTE}")
    reasons = []
    for item in top[:3]:
        doc = feature_docs.get(item["feature"], item["feature"])
        reasons.append(doc[0].lower() + doc[1:] if doc else item["feature"])
    reason_text = "; ".join(reasons)
    prob = explanation["predicted_probability"]
    return (
        f"The model flagged this consumer with an estimated probability of "
        f"{prob:.0%}, mainly because of: {reason_text}. {CAUTION_NOTE}"
    )
