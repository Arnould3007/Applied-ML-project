"""Evaluation protocol shared by every model: one locked test set, five fixed stratified folds, Average Precision."""
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

SEED = 42
TEST_SIZE = 0.20
N_FOLDS = 5
SCORING = "average_precision"


def split_dev_locked(X, y):
    """Return X_dev, X_locked, y_dev, y_locked. The locked part is never used to choose a model."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)


def get_folds(X_dev, y_dev):
    return list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(X_dev, y_dev))


def cv_scores(estimator, X_dev, y_dev):
    """Average Precision on each of the five validation folds (array of 5 values)."""
    return cross_val_score(estimator, X_dev, y_dev, cv=get_folds(X_dev, y_dev), scoring=SCORING)
