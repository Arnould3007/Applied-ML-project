# Context for AI assistants working on this repository

Read this first, then `README.md`. Update the "Where we are" section and the README roadmap when you finish a step.

## Project

Claims fraud project for the Applied ML course (Albert School), done by a team of three.
Data: `data/raw/carclaims.csv`, 15,420 insurance claims, 32 predictors and the target `FraudFound` (923 frauds = 5.99%).
Graded on: a fair comparison of models under one protocol (Logistic Regression, SVM, XGBoost, stacking), reproducibility (scikit-learn Pipeline, MLflow, Git history), the decision (calibration, threshold, weak slices, SHAP; FastAPI is out of scope, confirmed by the teacher), a PyTorch MLP for the Neural Networks course compared on the same protocol, and a 10-minute oral defence followed by 5 minutes of questions.

## Where we are

- Done: data audit (`reports/data_audit.md`), exploration notebook 01, evidence notebook 02 with its report (`reports/evidence.md`), a draft of the problem framing (`reports/problem_framing.md`: the decision is which claims to investigate; costs are illustrative assumptions, the break-even threshold is `c / L`).
- Done: the shared base in `src/` (`clean.py`, `preprocessing.py`, `protocol.py`) and notebook 03, which tests the two cleaning switches. The reference Logistic Regression scores an Average Precision of about 0.159 (mean of 5 folds, std 0.015); the no-skill floor is 0.06. The switches do not change the score, so the choice is open.
- Done: SVM (notebook 04, merged): linear SVM AP 0.151 (below the reference on all 5 folds); RBF SVM AP 0.157 (std 0.010), level with the Logistic Regressions (+0.003 against the tuned one, p = 0.64). With all columns it scored 0.166: its small lead came with the three dropped columns. `src/tracking.py` is the shared MLflow helper.
- Done: decision (notebook 05, `05_decision.ipynb`, replaces the first threshold lab): out-of-fold calibrated scores, threshold `c / (d x L)` from four cost scenarios, capacity in investigators (200 cases a year each), paired bootstrap, weak slices. Team decision: `Fault` is kept, read as the fault presumed when the claim is filed (main scenario, XGBoost); the results without `Fault` are the sensitivity analysis. Base scenario, 2 investigators: about 82 frauds and 210,000 a year with `Fault`, 125,000 without; random selection would lose about 80,000.
- Done: XGBoost (notebook 06): nested AP 0.223 (std 0.039), above every other model on 5 folds out of 5; against the tuned Logistic Regression +0.069 (95% interval +0.003 to +0.134, corrected p = 0.043, Holm 0.11). `scale_pos_weight` = 1 in every fold; most frequent configuration `max_depth=3`, `learning_rate=0.05`, 200 trees. `src/compare.py` gives the paired test, its interval and the Holm adjustment.
- Done: `DROP_COLS` and `drop_cols` in `src/protocol.py` remove columns from every model. Of the four leakage suspects (`Fault`, `PoliceReportFiled`, `NumberOfSuppliments`, `RepNumber`), team decision: `PoliceReportFiled`, `NumberOfSuppliments` and `RepNumber` are in the list; `Fault` is kept, read as the fault presumed when the claim is filed (assumption written in `reports/problem_framing.md`, results without it in notebooks 05 and 08).
- Done: PyTorch MLP (notebook 07, `src/mlp.py`, a scikit-learn compatible estimator scored with `evaluate`). Final configuration, chosen by a written rule (three-seed mean within 0.01 of the best, then the smallest seed spread): (64, 32) ReLU, dropout 0.5, Adam 1e-3 with weight decay 1e-3, no class weighting, 100 epochs, no early stopping. Final single-store run: AP 0.167 (0.166 over three seeds, spread 0.003), level with the Logistic Regressions and the RBF SVM (+0.008 to +0.013, p 0.43 to 0.50), below XGBoost on 5 folds out of 5 (-0.056, 95% interval -0.090 to -0.022, Holm p = 0.041). Class weighting was rejected (no AP gain, worse probabilities).
- Done: stacking (notebook 10): Logistic Regression, RBF SVM and XGBoost with their retained fixed parameters, meta-model `StandardScaler` + `LogisticRegression` (the MLP is left out to keep the classical versus deep learning comparison clear). Final single-store run: AP 0.2277 against 0.2273 for XGBoost with the same fixed parameters (+0.0003, 95% interval -0.0056 to +0.0062, better on 3 folds out of 5, p = 0.89): the meta-model puts almost all its weight on XGBoost (+0.85, against +0.19 for the SVM), so XGBoost alone is kept.
- Done: time check (notebook 11): trained on the 1994-1995 development claims only, XGBoost with `Fault` ranks the 1996 claims with AP 0.140, against 0.187 for the same claims through the random folds (-0.048, 95% interval -0.072 to -0.029; final single-store run). Every model loses, with intervals that exclude 0: the strongest patterns weaken in 1996 (All Perils policies 11.4% fraud in 1994-1995, 6.6% in 1996). XGBoost still beats the Logistic Regression with `Fault` (+0.047, +0.015 to +0.084). The random-fold results, and the locked test set (same three years), are likely optimistic for next year's claims.
- Done: explanations (notebook 09, Session 7) of the main-scenario XGBoost on the validation folds, with the reference Logistic Regression as a cross-check: permutation importance, exact SHAP values (`pred_contribs`, linear SHAP), gain, correlated columns, two local cases, GDPR article 22. Five drivers agree across methods (`Fault`, `BasePolicy`, `PolicyType`, `AddressChange-Claim`, `Age`); XGBoost's lead comes from the 500 deductible x address change 2 to 3 years combination, which the linear model cannot capture; the third-party pattern holds 28 of the 201 frauds found at 2 investigators. `Sex` and `MaritalStatus` barely count, `Age` is 5th.
- Done: final evaluation on the locked test set (notebook 12), run once on 2026-12-08 after every decision was frozen. XGBoost (configuration of notebook 05) and the MLP (final configuration of notebook 07) are fitted on the whole development set and score the 3,084 locked claims (185 frauds). Frauds found per 100 claims investigated with 1, 2 and 3 investigators (120, 240, 360 claims): XGBoost 26.7, 20.0 and 20.8; MLP 21.7, 21.2 and 17.8; random selection 6.0. Both beat random selection in every bootstrap resample; XGBoost and the MLP are not separated at a fixed capacity (all intervals include 0 or touch it). AP: XGBoost 0.232 (95% interval 0.183 to 0.288) and MLP 0.179, in line with the five folds (0.227 and 0.167). XGBoost with `Fault` stays the final model; the numbers are likely optimistic for next year's claims (notebook 11). PyTorch runs on one thread there: trained in the same process as XGBoost, it crashes or hangs on macOS (two OpenMP runtimes).
- Done: final run of all twelve notebooks in one MLflow store (2026-12-07, about 3 h 40 on a Windows laptop, CPU), with `DROP_COLS` set; notebook 12 kept `RUN_LOCKED_TEST = False`. Notebooks 05, 08 and 09 give the same numbers as before; the texts of notebooks 03, 04 and 06 were updated with the new numbers.
- Done: the texts of notebooks 07, 10 and 11 give the final-run numbers. The selection rule of notebook 07, applied to the final run, changed the MLP to dropout 0.5 + weight decay 1e-3 (`FINAL` in notebook 07, `MLP_FINAL` in notebook 12); notebook 07 was re-run in the same store with it (2026-12-07, 131.6 minutes).
- Next: the oral defence (`reports/presentation_plan.md`). The locked test set has been used; it must not be used again to change a model. `RUN_LOCKED_TEST` is back to `False` in notebook 12, so that running every notebook again does not score it a second time; never set it to `True` again.

## Rules

- Write everything in English: code, comments, notebooks, commit messages.
- One branch per task, merged through a Pull Request with "Create a merge commit" (not squash: individual history is graded).
- Commit notebooks without outputs (only the read-only copies in `executed/` keep theirs). Use `git add <file>`, never `git add .`.
- Keep new documentation short. Do not add planning files unless asked.
- The raw data is read-only. Cleaning lives in code, never in an edited copy of the CSV.
- Protocol shared by every model: locked test set of 20% (`random_state=42`, stratified) that is never used to choose a model; `StratifiedKFold(5, shuffle=True, random_state=42)` on the rest; metric Average Precision.
- Do not judge with accuracy: "never fraud" already scores 94%. A model with no skill has an AP of about 0.06.
- Learned steps (imputation, scaling, encoding) must stay inside the Pipeline so they are refit on each fold.

## Use the shared code

```python
import sys
sys.path.append("..")  # only from a notebook in notebooks/
from src.clean import load_xy

X, y = load_xy()  # cleaned predictors and 0/1 target

from src.protocol import split_dev_locked, cv_scores
from src.preprocessing import build_pipeline

X_dev, X_locked, y_dev, y_locked = split_dev_locked(X, y)
scores = cv_scores(build_pipeline(your_model, X_dev), X_dev, y_dev)  # 5 Average Precision scores

# Same folds, and the run is logged in the shared MLflow experiment "fraud-claims":
from src.tracking import evaluate
scores, best_params = evaluate("my_model", your_model, X_dev, y_dev, grid={"model__max_depth": [2, 3]})  # grid optional, nested
```

MLflow stores live in `mlruns/` (ignored by git), so each person has their own. Compare models through the printed fold scores, and re-run every model in one store at the end.

Two cleaning decisions are still open and are switches: `age_zero` ("flag" by default, or "keep") and `drop_vehicle_category` (False by default). We will choose by comparing the 5-fold AP of a Logistic Regression under each variant. Do not change the defaults without telling the team.

## Things to know before modelling

- Data issues are listed in `reports/data_audit.md`: Age = 0 on 320 rows, age brackets shifted, `PolicyType` contradicting `VehicleCategory`, `PolicyNumber` being a row number, fraud rate drifting by year (6.7% in 1994 to 5.2% in 1996).
- The strongest columns are the coverage columns (`BasePolicy`, `PolicyType`) and `Fault`; they overlap. See `reports/evidence.md`.
- Open questions, still unanswered by the teacher: the meaning of `Age` = 0 and of the age brackets; which of `PolicyType` and `VehicleCategory` is wrong; whether `Year` is the accident or claim year; which columns are known when a claim is filed (`Fault`, `PoliceReportFiled`, `NumberOfSuppliments`, `RepNumber` are suspects for leakage).
