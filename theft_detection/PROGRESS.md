# PROGRESS LOG — Smart Grid Anomaly Detection (theft_detection module)

**Purpose of this file:** give any assistant (human or LLM) full context on
this project without re-reading the whole chat history. Update it at the
end of every work session. Most recent entries at the top of each section.

---

## 0. One-paragraph summary (read this first)

Original repo (`MLDS-` on GitHub) contained a *different, already-built*
project: a synthetic/hourly/unsupervised Isolation Forest anomaly detector
(`model.py`, `app.py`, `data_generator.py`, `assistant.py`). The *actual*
dataset the student needs to work with — `dataset.csv` (full) /
`datasetsmall.csv` (26-day prototyping slice) — is a wide-format,
consumer-level, labeled dataset (`CONS_NO`, `FLAG`, ~1,034 daily
consumption columns) that none of the existing code touched. Decision made
(see Decision Log): build a **new, separate** package, `theft_detection/`,
implementing a supervised classification pipeline for this real dataset,
without touching the existing synthetic pipeline. That package now has
working preprocessing, feature engineering, 3 baseline models + a
rule-based baseline, full evaluation, SHAP explainability (global + local),
16 passing tests, and a plotting script for slides. Dashboard integration,
temporal-explainability plots tied to the dashboard, and an optional LLM
assistant are NOT built yet.

---

## 1. Decision log (chronological, don't re-litigate these without new info)

1. **Repo audit mismatch found.** Brief described CONS_NO/FLAG wide-format
   data; repo code was built for a different synthetic dataset. Flagged to
   student; they chose: *"Pivot to the real dataset — add a new supervised
   pipeline, keep the existing synthetic pipeline intact but separate."*
   → New package `theft_detection/` created at repo root, own
   `requirements-theft.txt`, nothing in the existing files touched.
2. **FLAG's meaning is NOT assumed.** No data dictionary exists in the repo
   for this CSV. Column names/format resemble the publicly known SGCC
   electricity-theft dataset, where papers describe FLAG=1 as
   "abnormal"/theft-suspected, but this is **not independently verified**
   here. All code/docs/explanations call it "flagged", never "theft",
   and SHAP explanations carry a fixed caution note
   (`explain.CAUTION_NOTE`). **If a real data dictionary is found, update
   this.**
3. **Zeros and missing values are kept, not imputed away at cleaning time.**
   A zero is a real possible reading (vacant property, meter off) and a
   core signal for this task; a missing reading becomes a feature
   (`missing_ratio`), not a filled-in guess. Median-imputation only happens
   later, at modeling time, per-feature, fit on train only.
4. **Stratified split chosen over chronological**, because FLAG is one
   static label per consumer, not a time-varying target — there is no
   "future" to leak from in this experiment. A `as_of_index` parameter in
   `build_features()` exists and is tested specifically so a *future*
   real-time/chronological variant can reuse the same feature code without
   leakage, if ever needed.
5. **Accuracy is never reported as a primary metric.** ~8.5% positive rate
   makes accuracy misleading (predicting all-zero scores ~91%). Precision/
   recall/F1/PR-AUC/ROC-AUC/FPR/FNR are the standard metric set used
   everywhere in this package.
6. **No RAG/LangChain used anywhere yet.** Explainability (done) is pure
   SHAP — no LLM involved. An optional LLM assistant (brief Section 8) is
   not yet built; if built, the existing repo's `assistant.py` pattern
   (direct API call, no RAG/LangChain, LLM receives structured
   SHAP/metric output and must not invent its own numbers) should be
   reused rather than duplicated, per the brief's own instruction to
   prefer the simplest sufficient approach.
7. **pandas 4.x compat fix applied**: `DatetimeIndex.dayofweek` →
   `.day_of_week` in `features.py` (deprecation warning on student's
   pandas version, not on the sandbox's older version — caught from a
   terminal log, not from my own test run).
8. **RuntimeWarning "All-NaN slice encountered" suppressed (not fixed by
   changing behavior)** in `features.py`, once the student ran the full
   1,034-day dataset: a handful of consumers have zero valid readings in
   some window, so NaN is the CORRECT output there, just noisy to print.
   Confirmed via the existing test suite still passing after the change.

---

## 2. Current file manifest (theft_detection/)

```
theft_detection/
├── __init__.py
├── preprocessing.py     - load_wide_data, detect_date_columns, clean_wide_data
│                          (CleaningReport), melt_to_long
├── features.py           - build_features() -> 24 features, FEATURE_DOCS
│                          dict with formula+rationale per feature
├── modeling.py            - stratified_split, train_models (LR/RF/XGBoost),
│                          rule_based_baseline, evaluate (EvalResult),
│                          save_models/load_models
├── explain.py             - SHAP global/local explainability, caution note,
│                          plain_language_summary
├── run_pipeline.py        - CLI: runs everything end to end, writes
│                          outputs/metrics.json, outputs/*.csv,
│                          artifacts/theft_models.joblib
├── make_report_plots.py   - generates 11 presentation-ready PNGs into
│                          outputs/plots/ (see Section 4 below)
├── README_theft_detection.md - detailed rationale doc (less chat-log-y
│                          than this file; good for a methods section)
├── PROGRESS.md            - this file
└── tests/
    └── test_theft_pipeline.py   - 16 tests, all passing as of last run
```

Not yet created: a `dashboard.py` / Streamlit tab, temporal-explainability
plot functions wired into a dashboard (vs. the standalone PNG script),
`theft_assistant.py` (optional LLM piece).

---

## 3. Results log (keep every run, don't overwrite - append)

### Run 1 — `datasetsmall.csv` (26-day prototyping slice)
- 25,863 consumers x 26 days. Missing 0.02%, zero 28.58%. Label: 23,741 / 2,122 (8.2% positive).
- Test set: 6,466 rows, threshold 0.5.

| model | precision | recall | F1 | PR-AUC | ROC-AUC | FPR | FNR |
|---|---|---|---|---|---|---|---|
| rule_based_baseline | 0.055 | 0.098 | 0.071 | 0.081 | 0.506 | 0.149 | 0.902 |
| logistic_regression | 0.132 | 0.542 | 0.212 | 0.201 | 0.647 | 0.319 | 0.458 |
| random_forest | 0.160 | 0.446 | 0.236 | 0.235 | 0.664 | 0.209 | 0.554 |
| xgboost | 0.165-0.173 | 0.414-0.418 | 0.236-0.244 | 0.230-0.231 | 0.656-0.660 | 0.179-0.187 | 0.582-0.586 |

(xgboost shows a small range because of run-to-run randomness on the
student's machine vs. sandbox; not investigated further, not meaningful.)

### Run 2 — `dataset.csv` (FULL dataset, 1,034 days) — run by student on their machine
- 42,372 consumers x 1,034 days. Missing 25.64%, zero 13.21%. Label: 38,757 / 3,615 (8.53% positive).
- Test set: 10,593 rows, threshold 0.5.

| model | precision | recall | F1 | PR-AUC | ROC-AUC | FPR | FNR |
|---|---|---|---|---|---|---|---|
| rule_based_baseline | 0.025 | 0.025 | 0.025 | 0.081 | 0.455 | 0.091 | 0.975 |
| logistic_regression | 0.168 | 0.606 | 0.264 | 0.263 | 0.728 | 0.279 | 0.394 |
| random_forest | 0.200 | 0.666 | 0.308 | 0.347 | 0.789 | 0.248 | 0.334 |
| xgboost | 0.228 | 0.667 | 0.340 | **0.391** | **0.805** | 0.211 | 0.333 |

**Takeaway**: full history roughly doubled PR-AUC and pushed ROC-AUC from
~0.66 to ~0.805 for XGBoost - the temporal features (which need a long
window to mean anything) are doing real work once there's enough history.
Rule-based baseline got WORSE on the full data (0.455, below chance) -
good contrast point: simple thresholds don't scale, the ML models
generalized.

**Precision/recall trade-off (XGBoost, Run 1's test set — NOT yet re-run on
the full dataset's model; re-run `make_report_plots.py` on the student's
machine to get the Run-2 version of this table and plot 11):**

| threshold | precision | recall | F1 |
|---|---|---|---|
| 0.3 | 0.097 | 0.838 | 0.174 |
| 0.4 | 0.110 | 0.693 | 0.190 |
| 0.5 | 0.173 | 0.418 | 0.244 |
| 0.6 | 0.229 | 0.252 | 0.240 |
| 0.7 | 0.367 | 0.156 | 0.219 |
| 0.8 | 0.551 | 0.102 | 0.172 |

### [NEXT RUN GOES HERE]
Student should re-run `make_report_plots.py` on the full-dataset model to
regenerate all 11 plots (including new plot `11_threshold_sweep.png`) with
Run-2 numbers, and paste the new precision/recall-vs-threshold table here.

---

## 4. Plots currently produced by `make_report_plots.py` (11 total)

01 class_distribution · 02 reading_composition (zero/missing/normal pie) ·
03 feature_distributions_by_class · 04 model_comparison (bar) ·
05 confusion_matrices · 06 roc_pr_curves · 07 global_shap_importance ·
08 shap_vs_builtin_importance · 09 local_shap_waterfall (one consumer) ·
10 consumption_timeline_example · **11 threshold_sweep (NEW, precision/
recall/F1 vs. decision threshold — added specifically to show the
precision/recall trade-off is structural, not a bug)**.

Run: `python -m theft_detection.run_pipeline --data dataset.csv` then
`python -m theft_detection.make_report_plots`. Output in
`theft_detection/outputs/plots/`.

---

## 5. Open questions / things NOT yet resolved

- **`FLAG`'s true meaning** — unresolved, no data dictionary found. Ask the
  student if their course/dataset source provides one.
- **Why is precision capped around 0.2-0.23 even on the full dataset?**
  Current working theory (not proven): imbalance (8.5% positive) + possible
  label noise. Not yet tested: calibration curve, per-subgroup error
  analysis, or comparing against literature benchmarks on the same/similar
  SGCC-style dataset.
- **`data set.csv` vs `dataset.csv` vs `datasetsmall.csv`** — the student's
  repo had a file literally named "data set.csv" (with a space) which was
  never confirmed to be distinct from `dataset.csv` (no space, used in Run
  2 above). ASSUME they are the same file unless the student says
  otherwise; if different, Run 2 needs to be redone on whichever is the
  real full dataset.
- **requirements-theft.txt pin versions** are loose (`xgboost>=2.0`,
  `shap>=0.45`); student's machine pulled xgboost 3.2.0 and shap 0.51.0
  without issue so far - no need to pin tighter unless a future break
  happens.

## 6. Next steps (in priority order, per the original brief's workflow)

1. Re-run `make_report_plots.py` on the Run-2 (full dataset) model/splits;
   update Section 3's threshold table with real Run-2 numbers.
2. Temporal explainability: connect a SHAP-important feature back to the
   actual date range it was computed from, for a specific flagged consumer
   (brief Section 6C) - partially done via plot `10`, but not yet
   generalized into a reusable function that takes any consumer + any
   feature and highlights the relevant window.
3. Dashboard integration (brief Section 7): add a tab/page to the existing
   `app.py` OR build a small separate Streamlit page under
   `theft_detection/` - **not decided yet, ask the student which they
   prefer** given the existing app.py is for the unrelated synthetic
   pipeline.
4. Optional LLM assistant (brief Section 8) - lowest priority, core system
   must and does work without it.
5. Pre-existing repo bug (not part of this package): `pytest.ini` points
   `testpaths` at a `tests/` directory that does not exist in the repo, so
   the original project's "17 tests" the README describes cannot currently
   run. Not fixed (out of scope / student's existing code), just flagged
   again here so it isn't forgotten.
