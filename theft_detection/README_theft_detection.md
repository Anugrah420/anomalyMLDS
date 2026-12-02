# Consumer-level theft/anomaly classification (`theft_detection/`)

This is a **second, separate** pipeline added alongside the original
synthetic/Isolation Forest project (`model.py`, `app.py`, `data_generator.py`,
`assistant.py` at the repo root). It is kept in its own package, with its
own requirements file, so neither pipeline interferes with the other.

## Why a second pipeline?

The repository audit found `datasetsmall.csv` committed at the repo root:
one row per consumer, with `CONS_NO` (hashed id), `FLAG` (0/1 label) and one
column per calendar date holding that consumer's consumption on that date.
No code in the original project reads this file - it uses a completely
different, synthetic, hourly, long-format dataset instead. This package
builds the supervised, wide-format pipeline the dataset actually calls for.

## What `FLAG` means — explicitly not assumed

**There is no data dictionary for `datasetsmall.csv` in this repository.**
Based on the column names (`CONS_NO`, `FLAG`) and format, this looks like a
sample of the publicly known State Grid Corporation of China (SGCC)
electricity-theft dataset, where `FLAG=1` is commonly described in papers
as "abnormal" / theft-suspected users. **That interpretation is not
independently verified here** - no documentation file accompanies this
CSV in the repo, and the SGCC labels themselves are known in the literature
to be noisy/not independently audited. Accordingly, everywhere in this
package and its outputs, `FLAG` is called **"flagged"**, never "theft" or
"thief", and every generated explanation carries a caution note
(`explain.CAUTION_NOTE`) to that effect. If you have the actual data
dictionary for this file, share it and this note (and the dashboard
wording) should be updated accordingly.

## Dataset facts found during the audit (`datasetsmall.csv` as committed)

- 25,863 consumer rows x 26 daily columns (`1/1/2014` … `1/26/2014`) + `CONS_NO` + `FLAG`.
  This is a **much smaller slice** than the ~42,372 x ~1,034 columns described
  in the original project brief - likely a prototyping subset. The code
  below auto-detects date columns and makes no assumption about how many
  there are, so it will work unchanged on the full-size file once provided.
- No duplicate `CONS_NO`, no fully-duplicate rows.
- 125 missing cells (0.02%), 0 negative or infinite values.
- 192,197 zero-consumption cells (28.6%) - kept as real data, not treated as missing.
- Label distribution: 23,741 FLAG=0 vs 2,122 FLAG=1 (~8.2% positive) - imbalanced,
  which is why accuracy is never reported as the headline metric here.

## Module layout

| File | Responsibility |
|---|---|
| `preprocessing.py` | Load, auto-detect date columns, clean (dedupe, invalid values, label validation), with a `CleaningReport` that states exactly what was changed and why. Nothing is silently dropped. |
| `features.py` | Per-consumer feature engineering from the daily history (statistical, temporal, pattern-based). Each feature is documented in `FEATURE_DOCS` with its formula and rationale. |
| `modeling.py` | Stratified train/test split, Logistic Regression / Random Forest / XGBoost baselines, a transparent rule-based baseline, and an `evaluate()` that reports precision/recall/F1/PR-AUC/ROC-AUC/FPR/FNR (no reliance on accuracy), with single-class-safe edge-case handling. |
| `explain.py` | SHAP global importance (+ comparison with each model's built-in importance), local per-consumer explanations split into "pushing toward flagged" vs "pushing toward normal", and a plain-language summary generator. All outputs carry `CAUTION_NOTE`. |
| `run_pipeline.py` | CLI: runs the whole thing end to end and writes `outputs/metrics.json`, `outputs/*.csv`, `artifacts/theft_models.joblib`. |
| `tests/test_theft_pipeline.py` | 16 tests: date detection, cleaning (dedup/negative/zero/label handling), feature shape, a **no-future-leakage** test for the real-time (`as_of_index`) variant, split stratification, rule baseline range, model training/prediction range, evaluation edge cases (single class, confusion-matrix-derived rates), and save/load round-trip. |

## How to run it

```bash
pip install -r requirements-theft.txt
python -m theft_detection.run_pipeline --data datasetsmall.csv
pytest theft_detection/tests -q
```

## Current results on the committed `datasetsmall.csv` slice

```
model                     precision   recall      F1     PR-AUC   ROC-AUC     FPR     FNR
rule_based_baseline           0.055    0.098    0.071    0.081     0.506    0.149    0.902
logistic_regression           0.132    0.542    0.212    0.201     0.647    0.319    0.458
random_forest                 0.160    0.446    0.236    0.235     0.664    0.209    0.554
xgboost                       0.173    0.418    0.244    0.230     0.660    0.179    0.582
```

Read honestly: all three ML models beat the rule-based baseline by a good
margin on PR-AUC/ROC-AUC, but absolute precision is still low (~0.13-0.17) -
expected with only 26 days of history, an ~8% positive rate, and an
unverified label. This is reported as a starting baseline, not a finished
detector. More history (the full ~1,034-day file) should help the temporal
features substantially once available.

## What is NOT done yet (next stages, pending your review of this stage)

- Temporal explainability plots connecting a SHAP-important feature back to
  the actual daily reading window it was computed from (Section 6C).
- Dashboard integration (Section 7) - a new tab/page, not a new app.
- Optional LLM assistant wiring for this pipeline (Section 8) - the existing
  `assistant.py` pattern (no RAG/LangChain, structured context only) will be
  reused rather than duplicated.
- Full-size dataset (~1,034 columns) once you provide/upload it - nothing in
  this code needs to change, but `FEATURE_DOCS`-level results (and runtime,
  e.g. `max_sustained_shift`'s split-point loop) should be re-checked at
  that scale.
