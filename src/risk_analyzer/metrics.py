"""Classification metrics for credit risk model evaluation."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Kolmogorov-Smirnov statistic between good and bad cumulative distributions."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    good = y_prob[y_true == 0]
    bad = y_prob[y_true == 1]
    if len(good) == 0 or len(bad) == 0:
        return 0.0

    thresholds = np.sort(np.unique(y_prob))
    good_cdf = np.searchsorted(np.sort(good), thresholds, side="right") / len(good)
    bad_cdf = np.searchsorted(np.sort(bad), thresholds, side="right") / len(bad)
    return float(np.max(np.abs(good_cdf - bad_cdf)))


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute all six PRD evaluation metrics."""
    y_pred = (y_prob >= threshold).astype(int)

    return {
        "auc_roc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "ks": ks_statistic(y_true, y_prob),
    }


def summarize_cv_scores(fold_scores: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Aggregate per-fold metrics into mean and std."""
    metrics = fold_scores[0].keys()
    summary: dict[str, dict[str, float]] = {}

    for metric in metrics:
        values = [fold[metric] for fold in fold_scores]
        summary[metric] = {
            "mean": round(float(np.mean(values)), 4),
            "std": round(float(np.std(values)), 4),
        }

    return summary
