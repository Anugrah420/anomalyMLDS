"""
Consumer-level feature engineering from the daily consumption history.

Every feature here is computed independently per consumer (row) from that
consumer's own date-ordered readings. All of them are "whole-history"
features for the baseline classification experiment (Section 5 of the
project brief): there is no future prediction target that a feature could
leak into for THIS experiment, because the label FLAG is static per
consumer, not per day. The leakage rule that matters here is different from
a real-time/streaming setting: see `docstring note on leakage` below.

Leakage note
------------
Because FLAG is one label per consumer (not one label per day), there is no
"future" relative to a prediction timestamp in this experiment - the whole
history is the input and FLAG is the output, for every consumer alike. This
is explicitly flagged as a DIFFERENT setting from a true real-time detector:
if this pipeline is ever extended to flag a consumer AS OF a given day
(e.g. for monitoring), every feature must be recomputed using only
`date <= as_of_date`, exactly as the existing Isolation Forest pipeline in
`model.py` already does for its hourly data. The helper
`build_features(..., as_of_index=k)` below supports that by truncating the
reading matrix to the first `k` columns before computing anything, so the
same function serves both the static classification baseline and a
real-time variant.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

EPS = 1e-6


def _weekday_mask(date_cols: list[str]) -> np.ndarray | None:
    """True where a date column falls on Mon-Fri; None if dates unparseable."""
    try:
        dates = pd.to_datetime(date_cols, format="%m/%d/%Y", errors="coerce")
        bad = dates.isna()
        if bad.any():
            dates2 = pd.to_datetime(pd.Series(date_cols)[bad], errors="coerce")
            dates = dates.where(~bad, pd.DatetimeIndex(dates2))
        if dates.isna().any():
            return None
        return dates.day_of_week.to_numpy() < 5
    except Exception:
        return None


def build_features(
    df: pd.DataFrame,
    date_cols: list[str],
    id_col: str = "CONS_NO",
    label_col: str = "FLAG",
    as_of_index: int | None = None,
) -> pd.DataFrame:
    """
    Build one feature row per consumer.

    Parameters
    ----------
    df : cleaned wide-format frame (output of preprocessing.clean_wide_data)
    date_cols : date columns in chronological order
    as_of_index : if given, only use date_cols[:as_of_index] (real-time /
        backtesting variant - see module docstring).

    Returns
    -------
    DataFrame indexed the same as df, with id_col, label_col and the
    engineered feature columns. Original NaNs (true missing readings) are
    preserved as NaN going into the statistics below; pandas' nan-aware
    reductions (nanmean, nanstd, ...) are used throughout so a missing
    reading contributes to `missing_ratio` but does not silently become a 0.
    """
    cols = date_cols if as_of_index is None else date_cols[:as_of_index]
    if len(cols) < 2:
        raise ValueError("Need at least 2 date columns to engineer features.")

    X = df[cols].to_numpy(dtype=float)  # shape (n_consumers, n_days)
    n_days = X.shape[1]
    half = n_days // 2
    weekday_mask = _weekday_mask(cols)

    feats: dict[str, np.ndarray] = {}

    # Some per-consumer windows (e.g. a short rolling window landing on an
    # all-missing stretch) legitimately have no valid values; numpy warns
    # ("Mean of empty slice") and correctly returns NaN, which is exactly
    # what we want downstream (NaN -> flows into missing_ratio / gets
    # median-imputed at modeling time, never silently a fabricated 0).
    # The warning is expected here, not a bug, so it is suppressed locally.
    warnings.filterwarnings("ignore", message="Mean of empty slice")
    warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")
    # On the full ~1,034-day dataset, a handful of consumers have NO valid
    # reading at all in some window (a run of missing days covering the
    # whole window) - nanmin/nanmax/nanmedian correctly return NaN for
    # those rows, which numpy warns about ("All-NaN slice encountered").
    # That NaN is the right answer (not a bug) and is handled later by
    # median-imputation at modeling time, so the warning is suppressed here.
    warnings.filterwarnings("ignore", message="All-NaN slice encountered")
    warnings.filterwarnings("ignore", message="All-NaN axis encountered")

    # ---- Statistical features -------------------------------------------------
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nanmean(X, axis=1)
        median = np.nanmedian(X, axis=1)
        std = np.nanstd(X, axis=1)
        vmin = np.nanmin(X, axis=1)
        vmax = np.nanmax(X, axis=1)
        q1 = np.nanpercentile(X, 25, axis=1)
        q3 = np.nanpercentile(X, 75, axis=1)

    feats["mean"] = mean
    feats["median"] = median
    feats["std"] = std
    feats["min"] = vmin
    feats["max"] = vmax
    feats["cv"] = std / (mean + EPS)  # coefficient of variation: volatility relative to level
    feats["iqr"] = q3 - q1
    feats["range"] = vmax - vmin
    feats["zero_ratio"] = np.mean(X == 0, axis=1)
    feats["missing_ratio"] = np.mean(np.isnan(X), axis=1)

    # ---- Temporal features ------------------------------------------------
    first_half_mean = np.nanmean(X[:, :half], axis=1)
    last_half_mean = np.nanmean(X[:, half:], axis=1)
    feats["first_half_mean"] = first_half_mean
    feats["last_half_mean"] = last_half_mean
    # Signed % change from first half of the window to the last half.
    # Negative => consumption fell over the window (the pattern most
    # associated with under-reporting / bypass in the literature).
    feats["pct_change_half"] = (last_half_mean - first_half_mean) / (
        np.abs(first_half_mean) + EPS
    )

    # Rolling mean/std over a short window (default 7 days, capped to series
    # length), then summarised: how much does the rolling mean itself move?
    win = min(7, max(2, n_days // 4))
    roll_means = _rolling_nanmean(X, win)
    roll_stds = _rolling_nanstd(X, win)
    feats["rolling_mean_volatility"] = np.nanstd(roll_means, axis=1)
    feats["rolling_std_mean"] = np.nanmean(roll_stds, axis=1)

    # Day-to-day differences -> used for "abrupt change" features below.
    diffs = np.diff(X, axis=1)
    abs_diffs = np.abs(diffs)
    rel_diffs = abs_diffs / (np.abs(X[:, :-1]) + EPS)

    feats["max_abs_day_to_day_change"] = np.nanmax(abs_diffs, axis=1)
    feats["max_rel_day_to_day_change"] = np.nanmax(rel_diffs, axis=1)

    # "Sudden drop/increase": largest single-day drop or rise relative to
    # the consumer's own mean level, so it is comparable across consumers
    # of very different sizes.
    signed_rel = diffs / (np.abs(X[:, :-1]) + EPS)
    feats["max_sudden_drop"] = np.nanmin(signed_rel, axis=1)   # most negative
    feats["max_sudden_increase"] = np.nanmax(signed_rel, axis=1)  # most positive

    # Longest run of unusually low consumption: below 25% of the consumer's
    # own median for several consecutive days.
    feats["longest_low_run"] = _longest_run_below(
        X, threshold=0.25 * (median[:, None] + EPS)
    )
    # Longest run of exact zeros (distinct from "low": captures meter-off /
    # vacant-property / tamper-bypass patterns specifically).
    feats["longest_zero_run"] = _longest_run_below(X, threshold=EPS)

    # ---- Pattern-based features --------------------------------------------
    # Frequency of "abrupt" day-to-day changes: fraction of transitions
    # where the relative change exceeds 50%.
    feats["abrupt_change_freq"] = np.nanmean(rel_diffs > 0.5, axis=1)

    # Simple change-point proxy: largest difference between the mean of the
    # readings before day k and after day k, maximised over k (scaled by
    # overall std so it is comparable across consumers). This flags a
    # sustained level shift rather than a single-day blip.
    feats["max_sustained_shift"] = _max_mean_shift(X)

    if weekday_mask is not None and weekday_mask.any() and (~weekday_mask).any():
        wk_mean = np.nanmean(X[:, weekday_mask], axis=1)
        we_mean = np.nanmean(X[:, ~weekday_mask], axis=1)
        feats["weekday_weekend_ratio"] = wk_mean / (we_mean + EPS)
    # else: dataset window too short / dates unparseable -> feature omitted
    # rather than filled with a meaningless constant.

    feat_df = pd.DataFrame(feats, index=df.index)
    feat_df.insert(0, id_col, df[id_col].to_numpy())
    feat_df.insert(1, label_col, df[label_col].to_numpy())
    return feat_df


def _rolling_nanmean(X: np.ndarray, win: int) -> np.ndarray:
    n, d = X.shape
    out = np.full((n, d), np.nan)
    for j in range(d):
        lo = max(0, j - win + 1)
        with np.errstate(invalid="ignore"):
            out[:, j] = np.nanmean(X[:, lo:j + 1], axis=1)
    return out


def _rolling_nanstd(X: np.ndarray, win: int) -> np.ndarray:
    n, d = X.shape
    out = np.full((n, d), np.nan)
    for j in range(d):
        lo = max(0, j - win + 1)
        with np.errstate(invalid="ignore"):
            out[:, j] = np.nanstd(X[:, lo:j + 1], axis=1)
    return out


def _longest_run_below(X: np.ndarray, threshold) -> np.ndarray:
    """Longest run of consecutive days where X <= threshold (per row).
    threshold may be a scalar or a per-row (n,1) array. NaN counts as not-below."""
    below = (X <= threshold) & ~np.isnan(X)
    n, d = X.shape
    longest = np.zeros(n, dtype=int)
    run = np.zeros(n, dtype=int)
    for j in range(d):
        run = np.where(below[:, j], run + 1, 0)
        longest = np.maximum(longest, run)
    return longest


def _max_mean_shift(X: np.ndarray) -> np.ndarray:
    """For each row, max over split point k of |mean(X[:k]) - mean(X[k:])|,
    scaled by the row's overall std. A simple, transparent sustained-shift
    proxy (not a full CUSUM/change-point model)."""
    n, d = X.shape
    best = np.zeros(n)
    overall_std = np.nanstd(X, axis=1) + EPS
    # Evaluate a modest number of split points for speed on wide datasets.
    k_min, k_max = max(2, d // 10), d - max(2, d // 10)
    step = max(1, (k_max - k_min) // 30)
    for k in range(k_min, k_max, step):
        with np.errstate(invalid="ignore"):
            before = np.nanmean(X[:, :k], axis=1)
            after = np.nanmean(X[:, k:], axis=1)
        shift = np.abs(after - before) / overall_std
        best = np.maximum(best, np.nan_to_num(shift, nan=0.0))
    return best


FEATURE_DOCS: dict[str, str] = {
    "mean": "Mean consumption over the window. Overall consumer size/level.",
    "median": "Median consumption. Robust alternative to mean (less sensitive to spikes).",
    "std": "Standard deviation of consumption. Raw volatility.",
    "min": "Minimum reading in the window. Flags near-zero troughs.",
    "max": "Maximum reading in the window. Flags spikes.",
    "cv": "std / (mean + eps): volatility relative to level, comparable across consumers of different sizes.",
    "iqr": "75th minus 25th percentile. Robust spread measure, less sensitive to outliers than std.",
    "range": "max - min. Simple spread measure.",
    "zero_ratio": "Fraction of days with exactly 0 consumption. High values suggest bypass/vacant/meter-off patterns.",
    "missing_ratio": "Fraction of days with a missing reading. Data-quality / meter-reliability signal.",
    "first_half_mean": "Mean consumption in the first half of the window.",
    "last_half_mean": "Mean consumption in the second half of the window.",
    "pct_change_half": "(last_half_mean - first_half_mean) / |first_half_mean|. Sustained drop (negative) or rise (positive) across the window.",
    "rolling_mean_volatility": "Std of the rolling mean itself: how much the local average level moves over time.",
    "rolling_std_mean": "Average of the rolling std: typical short-window volatility.",
    "max_abs_day_to_day_change": "Largest single-day absolute jump.",
    "max_rel_day_to_day_change": "Largest single-day jump relative to the previous day's reading.",
    "max_sudden_drop": "Most negative single-day relative change (vs. consumer's own mean level) - largest sudden drop.",
    "max_sudden_increase": "Most positive single-day relative change - largest sudden spike.",
    "longest_low_run": "Longest run of consecutive days below 25% of the consumer's own median. Sustained under-consumption.",
    "longest_zero_run": "Longest run of consecutive exact-zero days.",
    "abrupt_change_freq": "Fraction of day-to-day transitions with a relative change > 50%. Erratic/noisy meter signal.",
    "max_sustained_shift": "Largest mean-level shift between an early and a late segment of the window, scaled by overall std - simple change-point proxy.",
    "weekday_weekend_ratio": "Mean weekday consumption / mean weekend consumption (only computed if the window spans both and dates parsed).",
}
