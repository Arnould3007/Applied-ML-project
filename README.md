# Claims fraud project (Applied ML, Albert School)

Goal: build a fraud model on `carclaims.csv` (15,420 insurance claims, 33 columns, target `FraudFound`) and defend the whole decision: problem framing, evaluation protocol, model choice, threshold, explanation.

## Layout

- `AGENTS.md`: context and rules for AI assistants (read it first).
- `data/raw/carclaims.csv`: original file, never edited.
- `src/`: reusable code (audit, preprocessing, models).
- `reports/`: written findings.
- `notebooks/`: experiments, numbered 01 to 12 in reading order (12 scores the locked test set and must not be run again).
- `executed/`: notebooks 01 to 11 with their outputs (figures and tables) from the final run, to read on GitHub.

## Roadmap

| Step | What | Status |
|---|---|---|
| 0 | Repository, data audit, exploration notebook | Done |
| 1 | Problem framing ([`reports/problem_framing.md`](reports/problem_framing.md)), costs are illustrative | Draft |
| 2 | Evidence: imbalance, confidence intervals and chi-squared tests (notebook 02), results in [`reports/evidence.md`](reports/evidence.md) | Done |
| 3 | Cleaning code and evaluation protocol (`src/`) | Done |
| 4 | Model comparison: Logistic Regression, SVM, XGBoost, stacking, PyTorch MLP; final evaluation on the locked test set | Done (SVM notebook 04, XGBoost notebook 06, MLP notebook 07, stacking notebook 10; locked test set scored once, notebook 12) |
| 5 | Decision: calibration, threshold, weak slices, time check | Done (notebook 05; time check, notebook 11) |
| 6 | Explanation with SHAP | Done (notebook 09) |
| 7 | Pipeline and MLflow (FastAPI is out of scope) | Done (`src/preprocessing.py`, `src/tracking.py`; every notebook re-run in one MLflow store) |
| 8 | Oral defence (`reports/presentation_plan.md`) | Started |

## Reproduce

**You do not need to run anything to read the results.** Every notebook states its numbers in its text, [`executed/`](executed/) shows notebooks 01 to 11 with their figures and tables, and the final run is summarised in `AGENTS.md`.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python src/data_audit.py
```

Before running the notebooks:

- **Notebook 12 has already been run, once, on 2026-12-08.** It scores the locked test set; its result is written in its section 3. Its flag `RUN_LOCKED_TEST` is `False`, so running it only prints a message. Do not set it to `True`: the locked test set must be used only once.
- **Running every notebook takes about 4 hours** on a laptop CPU (2026-12-07 final run: about 3 h 40). Notebook 07 (MLP) alone takes about 2 hours and notebook 04 (nested RBF SVM) about 20 minutes; the others take a few minutes each.
- Run them in order (01 to 11). They log to a local MLflow store (`mlruns/`, not in the repository); notebook 07 reads the scores of notebooks 04 and 06 from it.

## Working rules

- Everything in the repository is written in English: code, comments, notebooks, reports and commit messages.
- One logical step per commit, with a message that says why.
- The locked test set is not used to choose between models.
- Raw data is read-only; every cleaning step lives in code.
