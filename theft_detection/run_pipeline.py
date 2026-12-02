"""
CLI entry point for the consumer-level (CONS_NO/FLAG) pipeline.

Usage:
    python -m theft_detection.run_pipeline --data datasetsmall.csv
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from theft_detection import modeling, preprocessing
from theft_detection.features import build_features

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent.parent
MODELS_DIR = HERE / "theft_detection" / "artifacts"
OUTPUTS_DIR = HERE / "theft_detection" / "outputs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "datasetsmall.csv"))
    ap.add_argument("--test-size", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    logger.info("Loading %s", args.data)
    raw = preprocessing.load_wide_data(args.data)
    cleaned, date_cols, report = preprocessing.clean_wide_data(raw)
    logger.info("\n%s", report.summary())

    logger.info("Engineering features from %d date columns...", len(date_cols))
    feat_df = build_features(cleaned, date_cols)
    feature_cols = modeling.get_feature_columns(feat_df)
    logger.info("Built %d features: %s", len(feature_cols), feature_cols)

    train_df, test_df = modeling.stratified_split(
        feat_df, test_size=args.test_size, random_state=args.seed)
    logger.info("Train: %d rows (%.2f%% positive) | Test: %d rows (%.2f%% positive)",
                len(train_df), 100 * train_df["FLAG"].mean(),
                len(test_df), 100 * test_df["FLAG"].mean())

    models = modeling.train_models(train_df, feature_cols, random_state=args.seed)

    results = []
    y_test = test_df["FLAG"].to_numpy()

    baseline_scores = modeling.rule_based_baseline(test_df)
    results.append(modeling.evaluate("rule_based_baseline", y_test, baseline_scores,
                                      threshold=2 / 3))

    for name, tm in models.items():
        scores = modeling.predict_proba(tm, test_df)
        results.append(modeling.evaluate(name, y_test, scores, threshold=0.5))

    print("\nmodel                     precision   recall      F1     PR-AUC   ROC-AUC     FPR     FNR")
    for r in results:
        print(f"{r.name:<25} {r.precision:9.3f} {r.recall:8.3f} {r.f1:8.3f} "
              f"{r.pr_auc:8.3f} {r.roc_auc:9.3f} {r.false_positive_rate:8.3f} "
              f"{r.false_negative_rate:8.3f}")

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUTS_DIR / "metrics.json", "w") as f:
        json.dump([r.to_dict() for r in results], f, indent=2)

    path = modeling.save_models(models, feature_cols, MODELS_DIR)
    feat_df.to_parquet(OUTPUTS_DIR / "features.parquet", index=False) \
        if _has_parquet_support() else feat_df.to_csv(OUTPUTS_DIR / "features.csv", index=False)
    test_df.to_csv(OUTPUTS_DIR / "test_split.csv", index=False)
    train_df.to_csv(OUTPUTS_DIR / "train_split.csv", index=False)
    logger.info("Saved models -> %s", path)
    logger.info("Saved metrics -> %s", OUTPUTS_DIR / "metrics.json")


def _has_parquet_support() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
