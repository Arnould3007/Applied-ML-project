"""Shared MLflow tracking: every model is scored on the same folds and logged the same way, in one experiment."""
from pathlib import Path

import mlflow
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.preprocessing import build_pipeline
from src.protocol import LEAKAGE_SUSPECTS, N_FOLDS, SCORING, SEED, cv_scores

EXPERIMENT = "fraud-claims"
DEFAULT_DIR = Path(__file__).resolve().parent.parent / "mlruns"  # local store, ignored by git
INNER_FOLDS = 3

_configured = False


def setup_tracking(directory=DEFAULT_DIR):
    """Point MLflow to a local SQLite store and select the shared experiment (safe to call many times)."""
    global _configured
    directory = Path(directory)
    directory.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(directory / 'mlflow.db').resolve()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(directory / "artifacts").resolve().as_uri())
    mlflow.set_experiment(EXPERIMENT)
    _configured = True


def log_run(run_name, model, scores, grid=None, best_params=None, dropped=None):
    """Log one model: its parameters, the dropped leakage suspects, the five fold scores, their mean and std."""
    if not _configured:
        setup_tracking()
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(model.get_params())
        mlflow.log_params({"grid": str(grid), "inner_folds": INNER_FOLDS, "outer_folds": N_FOLDS, "seed": SEED})
        mlflow.log_param("dropped_suspects", ",".join(dropped or []) or "none")
        mlflow.log_params({f"best_{key}": value for key, value in (best_params or {}).items()})
        for fold, score in enumerate(scores, start=1):
            mlflow.log_metric("ap_fold", score, step=fold)
        mlflow.log_metric("ap_mean", scores.mean())
        mlflow.log_metric("ap_std", scores.std(ddof=1))


def evaluate(run_name, model, X_dev, y_dev, grid=None, n_jobs=-1):
    """Score a model on the shared five folds, log it in MLflow, and return (scores, best_params).

    With a grid, hyperparameters are searched inside each outer training part (nested), so the five scores are not
    inflated by tuning. Grid keys must be prefixed with the pipeline step name, e.g. {"model__C": [0.1, 1]}.
    """
    estimator = build_pipeline(model, X_dev)
    if grid:
        inner_cv = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=SEED)
        estimator = GridSearchCV(estimator, grid, scoring=SCORING, cv=inner_cv, n_jobs=n_jobs)
    scores = cv_scores(estimator, X_dev, y_dev)
    best_params = estimator.fit(X_dev, y_dev).best_params_ if grid else {}
    dropped = [c for c in LEAKAGE_SUSPECTS if c not in X_dev.columns]
    log_run(run_name, model, scores, grid, best_params, dropped=dropped)
    return scores, best_params
