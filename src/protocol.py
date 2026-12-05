"""Evaluation protocol shared by every model: one locked test set, five fixed stratified folds, Average Precision."""
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

SEED = 42
TEST_SIZE = 0.20
N_FOLDS = 5
SCORING = "average_precision"

# Columns that may only be known after the claim is filed (see the teacher's data dictionary).
LEAKAGE_SUSPECTS = ["Fault", "PoliceReportFiled", "NumberOfSuppliments", "RepNumber"]

# Columns removed from every model: the suspects only known after the claim is filed. `Fault` is kept, read as the
# fault presumed when the claim is filed (team decision, reports/problem_framing.md); notebooks 05 and 08 show the
# results without it, as a sensitivity analysis.
DROP_COLS = ["PoliceReportFiled", "NumberOfSuppliments", "RepNumber"]


def drop_cols(X, cols=None):
    """Return X without the columns in `cols` (DROP_COLS by default). Rows and their order are unchanged."""
    cols = DROP_COLS if cols is None else list(cols)
    unknown = sorted(set(cols) - set(X.columns))
    if unknown:
        raise KeyError(f"Columns not in X: {unknown}")
    return X.drop(columns=cols)


def split_dev_locked(X, y):
    """Return X_dev, X_locked, y_dev, y_locked. The locked part is never used to choose a model."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)


def get_folds(X_dev, y_dev):
    return list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(X_dev, y_dev))


def cv_scores(estimator, X_dev, y_dev):
    """Average Precision on each of the five validation folds (array of 5 values)."""
    return cross_val_score(estimator, X_dev, y_dev, cv=get_folds(X_dev, y_dev), scoring=SCORING)
