"""Consumer-level Isolation Forest for daily smart-meter data.

Separate from model.py, which expects hourly readings and reading-level labels.
FLAG is used only for stratified splitting and evaluation, never as a feature.
Run: python real_data_pipeline.py
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                            precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = r"C:\Users\anugr\OneDrive\Desktop\5th sem\AnomalyMLDS\MLDS-\dataset.csv"


def find_date_columns(columns):
    result = []
    for col in columns:
        text = str(col).strip()
        if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", text):
            date = pd.to_datetime(text, format="%m/%d/%Y", errors="coerce")
            if not pd.isna(date):
                result.append((col, date))
    return sorted(result, key=lambda pair: pair[1])


def load_features(csv_path):
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    raw = pd.read_csv(csv_path)
    if not {"CONS_NO", "FLAG"}.issubset(raw.columns):
        raise ValueError("Dataset must contain CONS_NO and FLAG columns")
    date_cols = find_date_columns(raw.columns)
    if len(date_cols) < 7:
        raise ValueError(f"Only {len(date_cols)} daily columns found")

    values = (raw[[c for c, _ in date_cols]].apply(pd.to_numeric, errors="coerce")
              .replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float))
    valid = np.isfinite(values)
    safe = np.where(valid, values, np.nan)
    n, d = safe.shape
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nanmean(safe, axis=1)
        std = np.nanstd(safe, axis=1)
        median = np.nanmedian(safe, axis=1)
        minimum = np.nanmin(safe, axis=1)
        maximum = np.nanmax(safe, axis=1)
        q10 = np.nanquantile(safe, .10, axis=1)
        q90 = np.nanquantile(safe, .90, axis=1)

    mid = max(1, d // 2)
    first = np.nanmean(safe[:, :mid], axis=1)
    second = np.nanmean(safe[:, mid:], axis=1)
    days = np.arange(d, dtype=float)
    trend = np.full(n, np.nan)
    avg_change = np.full(n, np.nan)
    max_change = np.full(n, np.nan)
    for i, row in enumerate(safe):
        present = np.isfinite(row)
        if present.sum() >= 2:
            trend[i] = np.polyfit(days[present], row[present], 1)[0]
        diffs = np.diff(row)
        diffs = diffs[np.isfinite(diffs)]
        if diffs.size:
            avg_change[i] = np.mean(np.abs(diffs))
            max_change[i] = np.max(np.abs(diffs))

    X = pd.DataFrame({
        "mean": mean, "std": std, "median": median, "min": minimum, "max": maximum,
        "q10": q10, "q90": q90, "coefficient_of_variation": std / (np.abs(mean) + 1e-8),
        "zero_fraction": (valid & (values == 0)).sum(axis=1) / np.maximum(valid.sum(axis=1), 1),
        "missing_fraction": 1 - valid.mean(axis=1),
        "first_half_mean": first, "second_half_mean": second,
        "half_period_ratio": (second + 1e-8) / (first + 1e-8),
        "trend_per_day": trend, "mean_absolute_daily_change": avg_change,
        "max_absolute_daily_change": max_change, "range": maximum - minimum,
    })
    y = pd.to_numeric(raw["FLAG"], errors="coerce")
    keep = y.isin([0, 1]) & X.notna().any(axis=1)
    X = X.loc[keep].reset_index(drop=True)
    y = y.loc[keep].astype(int).reset_index(drop=True)
    ids = raw.loc[keep, "CONS_NO"].astype(str).reset_index(drop=True)
    metadata = {"rows_in": len(raw), "rows_used": len(X), "daily_columns": len(date_cols),
                "date_start": date_cols[0][1].strftime("%Y-%m-%d"),
                "date_end": date_cols[-1][1].strftime("%Y-%m-%d"),
                "flagged_consumers": int(y.sum()), "flag_rate": float(y.mean())}
    return X, y, ids, metadata



def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate Isolation Forest on daily smart-meter data"
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="Path to datasetsmall.csv",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.30,
        help="Fraction of consumers used for testing",
    )
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.08,
        help="Expected anomaly proportion for Isolation Forest",
    )
    args = parser.parse_args()

    print("1. Loading dataset and creating consumer features...")
    X, y, ids, metadata = load_features(args.data)

    print(f"   Consumers used: {len(X):,}")
    print(f"   Features: {X.shape[1]}")
    print(f"   Flagged consumers: {int(y.sum()):,}")

    # Split consumers before fitting preprocessing or model.
    X_train, X_test, y_train, y_test, id_train, id_test = (
        train_test_split(
            X,
            y,
            ids,
            test_size=args.test_size,
            random_state=42,
            stratify=y,
        )
    )

    print("\n2. Imputing missing feature values...")
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)

    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)

    print("\n3. Training Isolation Forest...")
    model = IsolationForest(
        n_estimators=300,
        contamination=args.contamination,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train_imputed)

    print("\n4. Evaluating on held-out consumers...")
    # Isolation Forest returns -1 for anomalies and 1 for normal.
    raw_predictions = model.predict(X_test_imputed)
    predictions = (raw_predictions == -1).astype(int)

    # Higher score means more anomalous.
    anomaly_scores = -model.decision_function(X_test_imputed)

    metrics = {
        **metadata,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "contamination": args.contamination,
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_test, predictions, zero_division=0)
        ),
        "average_precision": float(
            average_precision_score(y_test, anomaly_scores)
        ),
        "roc_auc": float(
            roc_auc_score(y_test, anomaly_scores)
        ),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist(),
        "predicted_anomaly_rate": float(predictions.mean()),
    }

    # Save outputs.
    output_dir = ROOT / "outputs"
    model_dir = ROOT / "models"

    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "real_data_metrics.json"
    predictions_path = output_dir / "real_data_predictions.csv"
    model_path = model_dir / "real_dataset_isolation_forest.joblib"

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    prediction_df = pd.DataFrame({
        "CONS_NO": id_test.to_numpy(),
        "FLAG": y_test.to_numpy(),
        "predicted_anomaly": predictions,
        "anomaly_score": anomaly_scores,
    })

    prediction_df.to_csv(predictions_path, index=False)

    joblib.dump(
        {
            "model": model,
            "imputer": imputer,
            "feature_columns": list(X.columns),
        },
        model_path,
    )

    print("\n5. Results")
    print("-" * 40)
    print(f"Precision:        {metrics['precision']:.4f}")
    print(f"Recall:           {metrics['recall']:.4f}")
    print(f"F1-score:         {metrics['f1']:.4f}")
    print(f"Average precision:{metrics['average_precision']:.4f}")
    print(f"ROC-AUC:          {metrics['roc_auc']:.4f}")
    print(f"Confusion matrix:  {metrics['confusion_matrix']}")

    print("\nFiles saved:")
    print(f"Metrics:     {metrics_path}")
    print(f"Predictions:{predictions_path}")
    print(f"Model:       {model_path}")

    print(
        "\nNote: These metrics measure agreement with the dataset's FLAG "
        "labels. FLAG is not proof of confirmed electricity theft."
    )


if __name__ == "__main__":
    main()
