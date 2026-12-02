"""
Loading, validation and cleaning for the wide-format consumer dataset.

Expected input shape: one row per consumer, with
  - an identifier column (default name "CONS_NO")
  - a label column (default name "FLAG")
  - one column per calendar date, holding that consumer's consumption on
    that date (column header is a date string, e.g. "1/13/2014").

IMPORTANT — label meaning is NOT assumed here.
The dataset ships with no data dictionary in this repository. `FLAG` is
treated throughout this package as an opaque binary label ("flagged" vs
"not flagged"); nothing in this module or the ones built on top of it
claims FLAG == confirmed electricity theft. See README_theft_detection.md.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ID_COL = "CONS_NO"
LABEL_COL = "FLAG"


@dataclass
class CleaningReport:
    """Everything the audit step found, so nothing is silently dropped."""

    n_rows_in: int = 0
    n_date_cols: int = 0
    date_col_parse_failures: list[str] = field(default_factory=list)
    duplicate_cons_no: int = 0
    duplicate_full_rows: int = 0
    negative_value_cells: int = 0
    infinite_value_cells: int = 0
    missing_cells: int = 0
    missing_fraction: float = 0.0
    zero_cells: int = 0
    zero_fraction: float = 0.0
    rows_with_invalid_label: int = 0
    label_counts: dict = field(default_factory=dict)
    n_rows_out: int = 0

    def summary(self) -> str:
        lines = [
            f"Rows in / out: {self.n_rows_in} -> {self.n_rows_out}",
            f"Date columns found: {self.n_date_cols} "
            f"(unparseable: {len(self.date_col_parse_failures)})",
            f"Duplicate CONS_NO: {self.duplicate_cons_no}",
            f"Fully duplicate rows: {self.duplicate_full_rows}",
            f"Negative consumption cells converted to NaN: {self.negative_value_cells}",
            f"Infinite consumption cells converted to NaN: {self.infinite_value_cells}",
            f"Missing cells: {self.missing_cells} ({self.missing_fraction:.2%})",
            f"Zero-consumption cells: {self.zero_cells} ({self.zero_fraction:.2%}) "
            f"- kept, NOT treated as missing",
            f"Rows with invalid/missing label dropped: {self.rows_with_invalid_label}",
            f"Label distribution (kept rows): {self.label_counts}",
        ]
        return "\n".join(lines)


def detect_date_columns(columns: list[str], id_col: str = ID_COL,
                         label_col: str = LABEL_COL) -> tuple[list[str], list[str]]:
    """
    Split columns into (date_columns_in_chronological_order, unparseable_columns).

    Any column that is not id_col/label_col is treated as a candidate date
    column. We try a handful of common formats (dataset uses inconsistent
    "01/13/2014" vs "1/13/2014" style headers) before giving up on a column.
    """
    candidates = [c for c in columns if c not in (id_col, label_col)]
    parsed: dict[str, pd.Timestamp] = {}
    failures: list[str] = []
    for c in candidates:
        ts = pd.to_datetime(c, format="%m/%d/%Y", errors="coerce")
        if pd.isna(ts):
            ts = pd.to_datetime(c, errors="coerce")
        if pd.isna(ts):
            failures.append(c)
        else:
            parsed[c] = ts
    ordered = sorted(parsed, key=lambda c: parsed[c])
    return ordered, failures


def load_wide_data(path: str, id_col: str = ID_COL,
                    label_col: str = LABEL_COL) -> pd.DataFrame:
    """Read the raw CSV. No cleaning here - cleaning is a separate, auditable step."""
    df = pd.read_csv(path)
    if id_col not in df.columns:
        raise ValueError(f"Expected identifier column '{id_col}' not found in {path}")
    if label_col not in df.columns:
        raise ValueError(f"Expected label column '{label_col}' not found in {path}")
    return df


def clean_wide_data(
    df: pd.DataFrame,
    id_col: str = ID_COL,
    label_col: str = LABEL_COL,
) -> tuple[pd.DataFrame, list[str], CleaningReport]:
    """
    Validate and clean the raw wide-format frame.

    Returns (cleaned_df, date_cols_chronological, report).

    Design decisions (see README_theft_detection.md for rationale):
      - Date columns are auto-detected and sorted chronologically; columns
        that cannot be parsed as dates are reported and dropped from the
        consumption matrix (but the frame itself is not silently truncated
        elsewhere).
      - Duplicate CONS_NO: the first occurrence is kept; duplicates are
        logged, never silently merged.
      - Negative and infinite consumption values are physically impossible
        for a consumption meter -> set to NaN (missing), not dropped as
        rows, and not clipped to zero (clipping would hide the anomaly).
      - Genuine missing readings are LEFT as NaN. They are not imputed here;
        imputation is a feature-engineering-time decision (e.g. "missing
        ratio" is itself a feature) so we never erase the signal we are
        trying to detect.
      - Zero readings are kept as-is. A zero is a real, physically possible
        reading (e.g. a vacant property) and a long run of zeros is one of
        the patterns we want the model to be able to use, not noise to
        remove.
      - Rows with a missing or non-binary label are dropped (supervised
        training needs a usable label), and this is reported explicitly.
    """
    report = CleaningReport(n_rows_in=len(df))

    date_cols, failures = detect_date_columns(df.columns.tolist(), id_col, label_col)
    report.n_date_cols = len(date_cols)
    report.date_col_parse_failures = failures
    if failures:
        logger.warning("Columns not recognised as dates and excluded: %s", failures)

    out = df.copy()

    # Duplicate CONS_NO
    dup_id_mask = out[id_col].duplicated(keep="first")
    report.duplicate_cons_no = int(dup_id_mask.sum())
    if report.duplicate_cons_no:
        logger.warning("%d duplicate CONS_NO found; keeping first occurrence.",
                        report.duplicate_cons_no)

    # Fully duplicate rows (same id AND same readings) - subset of the above
    report.duplicate_full_rows = int(out.duplicated(keep="first").sum())

    out = out.loc[~dup_id_mask].copy()

    cons = out[date_cols].apply(pd.to_numeric, errors="coerce")

    neg_mask = cons < 0
    report.negative_value_cells = int(neg_mask.sum().sum())
    cons = cons.mask(neg_mask)

    inf_mask = np.isinf(cons.to_numpy(dtype=float))
    report.infinite_value_cells = int(inf_mask.sum())
    cons = cons.mask(pd.DataFrame(inf_mask, index=cons.index, columns=cons.columns))

    report.missing_cells = int(cons.isna().sum().sum())
    report.missing_fraction = report.missing_cells / cons.size if cons.size else 0.0
    report.zero_cells = int((cons == 0).sum().sum())
    report.zero_fraction = report.zero_cells / cons.size if cons.size else 0.0

    out[date_cols] = cons

    # Label validation: keep only rows where FLAG is parseable as 0/1.
    label_numeric = pd.to_numeric(out[label_col], errors="coerce")
    valid_label = label_numeric.isin([0, 1])
    report.rows_with_invalid_label = int((~valid_label).sum())
    if report.rows_with_invalid_label:
        logger.warning("%d rows with missing/non-binary FLAG dropped.",
                        report.rows_with_invalid_label)
    out = out.loc[valid_label].copy()
    out[label_col] = label_numeric.loc[valid_label].astype(int)

    report.label_counts = out[label_col].value_counts().to_dict()
    report.n_rows_out = len(out)

    cols_in_order = [id_col, label_col] + date_cols
    out = out[cols_in_order].reset_index(drop=True)
    return out, date_cols, report


def melt_to_long(df: pd.DataFrame, date_cols: list[str], id_col: str = ID_COL,
                  label_col: str = LABEL_COL) -> pd.DataFrame:
    """
    Optional helper: wide -> long (CONS_NO, FLAG, date, consumption), sorted
    chronologically per consumer. Useful for the temporal-explainability
    plots, which read more naturally in long form.
    """
    long_df = df.melt(id_vars=[id_col, label_col], value_vars=date_cols,
                       var_name="date_raw", value_name="consumption")
    long_df["date"] = pd.to_datetime(long_df["date_raw"], format="%m/%d/%Y", errors="coerce")
    long_df.loc[long_df["date"].isna(), "date"] = pd.to_datetime(
        long_df.loc[long_df["date"].isna(), "date_raw"], errors="coerce"
    )
    long_df = long_df.drop(columns="date_raw")
    long_df = long_df.sort_values([id_col, "date"]).reset_index(drop=True)
    return long_df
