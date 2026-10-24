# Presentation plan (10 min talk + 5 min Q&A)

Working file for the oral defence. We fill it as results come in, and the final slides are built from it.
Rules: one message per slide. Numbers come only from the facts bank below (so slides and speech always agree).

## What the defence must prove (course brief)

1. **Evidence**: distribution analysis, hypothesis tests, confidence intervals; explain the imbalance and what it implies for evaluation.
2. **Comparison**: Logistic Regression, SVM, XGBoost and stacking under one protocol; quantify uncertainty before naming a winner.
3. **Reproducibility**: scikit-learn Pipeline, MLflow, a repository another team can rerun.
4. **Decision**: calibration, weak slices, operating threshold, SHAP, FastAPI.

## Slide plan

| # | Min | Message (one sentence) | Source | Status |
|---|---|---|---|---|
| 1 | 1 | We help claims handlers choose which claims to investigate. | `reports/problem_framing.md` | To do |
| 2 | 1.5 | The file is complete but not clean: we found 8 issues and kept every row. | `reports/data_audit.md`, notebook 01 | **Draft below** |
| 3 | 1 | Only 6% of claims are fraud, so accuracy is useless: we use Average Precision and fixed stratified folds. | notebook 02 | To do |
| 4 | 1 | Same data, same folds, same metric: only the model changes. | `src/` protocol, notebooks | To do |
| 5 | 1.5 | Results with their uncertainty, and which differences are real. | model comparison notebook | To do |
| 6 | 1.5 | A score is not an action: calibration, threshold from costs and capacity, weak slices. | decision notebook | To do |
| 7 | 1 | What drives the model's decisions (SHAP). | explanation notebook | To do |
| 8 | 0.5 | Anyone can rerun it: pipeline, MLflow, API. | repository | To do |
| 9 | 1 | Our choice, its trade-offs, its limits. | all | To do |

Owner column to add once the three of us split the work.

## Slide 2 draft: what we checked in the data and what we found

**Title:** The data is complete, but not clean.

- 15,420 claims, 33 columns, 923 frauds (5.99%). 0 missing values, 0 duplicates.
- Issues found (all checked in the raw file):
  1. `Age` = 0 on 320 rows; they are exactly the rows of the bracket "16 to 17".
  2. Age brackets look shifted: 6,922 rows have an age outside their bracket.
  3. `PolicyType` and `VehicleCategory` contradict each other on 4,987 rows (every "Sedan - Liability" is labelled "Sport").
  4. Claim month earlier than accident month on 528 rows (387 are December accidents, probably a year wrap).
  5. Claim before accident in the "days since policy start" columns on 4 rows; one row has an invalid day and month "0".
  6. "none" in the Days columns (56 rows) is ambiguous; the 55 accident rows have a 16.4% fraud rate.
  7. `PolicyNumber` is only the row number, sorted by year.
  8. The fraud rate drifts: 6.7% (1994), 5.8% (1995), 5.2% (1996).
- What we did: raw file untouched, all rows kept, every fix written in code (see decisions log).
- Visuals to use: the age vs bracket heatmap and the PolicyType vs VehicleCategory table (notebook 01, sections 2.3 and 2.4).
- Open questions for the teacher: meaning of `Age` = 0 and of the age brackets; which of `PolicyType` / `VehicleCategory` is wrong.

## Decisions log

| Issue | Proposed decision | Status |
|---|---|---|
| Age = 0 | Set `Age` to missing, add a "missing" flag, keep the bracket as its own category (9.7% fraud) | Proposed |
| Age vs bracket | Use only one of the two in the model; compare both in an experiment | Proposed |
| PolicyType vs VehicleCategory | Drop `VehicleCategory` (fully determined by `PolicyType`) | Proposed |
| Month order | Feature "months between accident and claim" = (claim month - accident month) mod 12 | Proposed |
| Claim before accident (4 rows), row 1517 | Keep; set the impossible values to missing | Proposed |
| "none" in Days columns | Keep as its own category | Proposed |
| Make spelling | No impact on the model; fix only for the slides; rare makes grouped as "Other" | Proposed |
| PolicyNumber | Exclude from features (row id that encodes time) | Proposed |
| Year drift | Add a robustness check: train on 1994-1995, test on 1996 | Proposed |
| All of the above | Compare results with and without the fixes to show they do not drive the outcome | To do |

## Facts bank (verified numbers)

| Fact | Value | Source |
|---|---|---|
| Claims / columns | 15,420 / 33 (including the target) | `data/raw/carclaims.csv` |
| Frauds | 923 = 5.99% | audit |
| No-skill Average Precision | about 0.06 (equals the fraud rate) | to confirm in notebook 02 |
| Fraud rate by year | 6.7% / 5.8% / 5.2% | audit |
| Fraud rate when Age = 0 | 9.7% | audit |
| Fraud rate when PolicyType = Sedan - Liability | 0.7% | audit |
| Fraud rate when Deductible = 500 | 17.9% (263 claims) | notebook 01 |

## Likely questions in the 5-minute Q&A

- Why Average Precision and not accuracy or ROC AUC?
- Why did you keep the anomalous rows? Did the results change without them?
- How did you avoid leakage? Which columns are known when the claim is filed?
- Why this threshold, and which costs did you assume (the file has no claim amounts)?
- Would the model still work on a later year (drift)?
- What does `Age` = 0 mean? (answer once the teacher replies)
