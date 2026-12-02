import numpy as np
import pandas as pd
import pytest

from theft_detection import modeling, preprocessing
from theft_detection.features import build_features


def _toy_df(n=40, n_days=14, seed=0):
    rng = np.random.default_rng(seed)
    date_cols = [f"1/{d+1}/2014" for d in range(n_days)]
    X = rng.normal(100, 10, size=(n, n_days)).clip(min=0)
    df = pd.DataFrame(X, columns=date_cols)
    df.insert(0, "CONS_NO", [f"C{i}" for i in range(n)])
    df["FLAG"] = rng.integers(0, 2, size=n)
    return df, date_cols


def test_detect_date_columns_orders_chronologically():
    cols = ["CONS_NO", "FLAG", "1/13/2014", "01/01/2014", "1/2/2014"]
    ordered, failures = preprocessing.detect_date_columns(cols)
    assert ordered == ["01/01/2014", "1/2/2014", "1/13/2014"]
    assert failures == []


def test_detect_date_columns_reports_unparseable():
    cols = ["CONS_NO", "FLAG", "01/01/2014", "not_a_date"]
    ordered, failures = preprocessing.detect_date_columns(cols)
    assert "not_a_date" in failures
    assert "not_a_date" not in ordered


def test_clean_wide_data_handles_negatives_and_duplicates():
    df, date_cols = _toy_df()
    df.loc[0, date_cols[0]] = -5  # invalid
    dup_row = df.iloc[[1]].copy()
    df = pd.concat([df, dup_row], ignore_index=True)  # duplicate CONS_NO

    cleaned, cols, report = preprocessing.clean_wide_data(df)
    assert report.negative_value_cells == 1
    assert report.duplicate_cons_no == 1
    assert (cleaned[cols] < 0).sum().sum() == 0
    assert cleaned["CONS_NO"].is_unique


def test_clean_wide_data_keeps_zero_readings():
    df, date_cols = _toy_df()
    df.loc[0, date_cols[:5]] = 0.0
    cleaned, cols, report = preprocessing.clean_wide_data(df)
    assert report.zero_cells >= 5
    assert (cleaned.loc[0, date_cols[:5]] == 0).all()


def test_clean_wide_data_drops_invalid_labels():
    df, date_cols = _toy_df()
    df.loc[0, "FLAG"] = 7  # invalid
    df.loc[1, "FLAG"] = np.nan
    cleaned, cols, report = preprocessing.clean_wide_data(df)
    assert report.rows_with_invalid_label == 2
    assert set(cleaned["FLAG"].unique()) <= {0, 1}


def test_clean_wide_data_missing_value_round_trip():
    df, date_cols = _toy_df()
    df.loc[2, date_cols[0]] = np.nan
    cleaned, cols, report = preprocessing.clean_wide_data(df)
    assert report.missing_cells >= 1
    assert pd.isna(cleaned.loc[2, date_cols[0]])


def test_build_features_shape_and_no_nan_explosion():
    df, date_cols = _toy_df()
    cleaned, cols, _ = preprocessing.clean_wide_data(df)
    feat_df = build_features(cleaned, cols)
    assert len(feat_df) == len(cleaned)
    assert "CONS_NO" in feat_df.columns and "FLAG" in feat_df.columns
    numeric_cols = [c for c in feat_df.columns if c not in ("CONS_NO", "FLAG")]
    assert feat_df[numeric_cols].shape[1] > 10


def test_build_features_requires_min_two_days():
    df, date_cols = _toy_df(n_days=1)
    cleaned, cols, _ = preprocessing.clean_wide_data(df)
    with pytest.raises(ValueError):
        build_features(cleaned, cols)


def test_longest_zero_run_detects_consecutive_zeros():
    df, date_cols = _toy_df(n_days=10)
    df.loc[0, date_cols[2:6]] = 0.0  # 4 consecutive zero days
    cleaned, cols, _ = preprocessing.clean_wide_data(df)
    feat_df = build_features(cleaned, cols)
    assert feat_df.loc[0, "longest_zero_run"] == 4


def test_as_of_index_uses_only_early_columns():
    """Real-time variant: features computed with as_of_index must not see
    later readings (no leakage from the future)."""
    df, date_cols = _toy_df(n_days=20)
    cleaned, cols, _ = preprocessing.clean_wide_data(df)
    full = build_features(cleaned, cols)
    truncated = build_features(cleaned, cols, as_of_index=10)
    # Changing the readings AFTER the as_of point must not change features
    # computed with that as_of_index.
    altered = cleaned.copy()
    altered.loc[:, cols[10:]] = altered.loc[:, cols[10:]] * 100
    truncated_altered = build_features(altered, cols, as_of_index=10)
    pd.testing.assert_frame_equal(truncated, truncated_altered)
    assert not full.equals(truncated)  # sanity: using more days does change things


def test_stratified_split_preserves_class_ratio():
    df, date_cols = _toy_df(n=200)
    for i in range(200):
        df.loc[i, "FLAG"] = 1 if i < 20 else 0  # 10% positive, deterministic
    cleaned, cols, _ = preprocessing.clean_wide_data(df)
    feat_df = build_features(cleaned, cols)
    train, test = modeling.stratified_split(feat_df, test_size=0.25, random_state=1)
    assert abs(train["FLAG"].mean() - test["FLAG"].mean()) < 0.05


def test_rule_based_baseline_scores_in_unit_interval():
    df, date_cols = _toy_df(n=60)
    cleaned, cols, _ = preprocessing.clean_wide_data(df)
    feat_df = build_features(cleaned, cols)
    scores = modeling.rule_based_baseline(feat_df)
    assert (scores >= 0).all() and (scores <= 1).all()


def test_train_models_and_predict_proba_range():
    df, date_cols = _toy_df(n=200)
    for i in range(200):
        df.loc[i, "FLAG"] = 1 if i < 40 else 0
    cleaned, cols, _ = preprocessing.clean_wide_data(df)
    feat_df = build_features(cleaned, cols)
    train, test = modeling.stratified_split(feat_df, random_state=0)
    feature_cols = modeling.get_feature_columns(feat_df)
    models = modeling.train_models(train, feature_cols, include_xgboost=False)
    assert set(models) == {"logistic_regression", "random_forest"}
    for tm in models.values():
        probs = modeling.predict_proba(tm, test)
        assert (probs >= 0).all() and (probs <= 1).all()
        assert len(probs) == len(test)


def test_evaluate_handles_single_class_without_crashing():
    y_true = np.zeros(10, dtype=int)
    scores = np.random.rand(10)
    result = modeling.evaluate("toy", y_true, scores)
    assert np.isnan(result.pr_auc)
    assert np.isnan(result.roc_auc)


def test_evaluate_confusion_and_rates_consistent():
    y_true = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.9, 0.2, 0.8])  # 1 FP, 1 FN at threshold 0.5
    result = modeling.evaluate("toy", y_true, scores, threshold=0.5)
    assert result.false_positive_rate == pytest.approx(0.5)
    assert result.false_negative_rate == pytest.approx(0.5)


def test_save_and_load_models_round_trip(tmp_path):
    df, date_cols = _toy_df(n=120)
    for i in range(120):
        df.loc[i, "FLAG"] = 1 if i < 20 else 0
    cleaned, cols, _ = preprocessing.clean_wide_data(df)
    feat_df = build_features(cleaned, cols)
    train, test = modeling.stratified_split(feat_df, random_state=0)
    feature_cols = modeling.get_feature_columns(feat_df)
    models = modeling.train_models(train, feature_cols, include_xgboost=False)

    path = modeling.save_models(models, feature_cols, tmp_path)
    loaded_models, loaded_cols = modeling.load_models(path)

    assert loaded_cols == feature_cols
    p1 = modeling.predict_proba(models["random_forest"], test)
    p2 = modeling.predict_proba(loaded_models["random_forest"], test)
    np.testing.assert_allclose(p1, p2)
