"""Paired comparison of models scored on the shared five folds (corrected resampled t-test and Holm adjustment)."""
import numpy as np
import pandas as pd
from scipy import stats

from src.protocol import N_FOLDS

# Each validation fold is a quarter of its training part (5 folds: 1 part out, 4 parts in).
TEST_TRAIN_RATIO = 1 / (N_FOLDS - 1)


def compare(scores, baseline_scores):
    """Compare two models fold by fold with the Nadeau-Bengio corrected paired t-test.

    The training parts of the folds overlap, so a plain paired t-test is too optimistic: the variance of the
    differences is inflated by 1/k + n_test/n_train. With five folds the test has little power, so the p-value is
    reported, not used as a pass/fail rule, and the 95% interval of the mean difference is reported with it.
    """
    delta = np.asarray(scores) - np.asarray(baseline_scores)
    k = len(delta)
    std_error = np.sqrt((1 / k + TEST_TRAIN_RATIO) * delta.var(ddof=1))
    t_stat = delta.mean() / std_error
    half_width = stats.t.ppf(0.975, df=k - 1) * std_error
    return {
        "mean difference": delta.mean(),
        "95% CI low": delta.mean() - half_width,
        "95% CI high": delta.mean() + half_width,
        "folds better": int((delta > 0).sum()),
        "corrected t": t_stat,
        "two-sided p-value": 2 * stats.t.sf(abs(t_stat), df=k - 1),
    }


def holm(p_values):
    """Holm step-down adjustment: controls the family-wise error rate over all comparisons."""
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, i in enumerate(np.argsort(p_values)):
        running_max = max(running_max, (m - rank) * p_values[i])
        adjusted[i] = min(1.0, running_max)
    return adjusted


def compare_table(results, pairs):
    """One row per (model, baseline) pair, with the Holm adjustment computed over all the pairs given.

    results: dict {model name: five fold scores}; pairs: list of (model name, baseline name).
    """
    table = pd.DataFrame({f"{m} vs {b}": compare(results[m], results[b]) for m, b in pairs}).T
    table["Holm p-value"] = holm(table["two-sided p-value"])
    return table
