"""Probability calibration: Platt scaling vs isotonic regression."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold

from risk_analyzer.config import CV_FOLDS, RANDOM_STATE

CalibrationMethod = Literal["sigmoid", "isotonic"]


def compare_calibration_methods(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict[str, Any]:
    """
    Compare Platt (sigmoid) and isotonic calibration via cross-validated Brier score.

    Lower Brier score indicates better calibration.
    """
    results: dict[str, Any] = {}

    for method in ("sigmoid", "isotonic"):
        calibrated = CalibratedClassifierCV(model, method=method, cv=CV_FOLDS)
        calibrated.fit(X, y)

        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        brier_scores: list[float] = []

        for train_idx, val_idx in cv.split(X, y):
            from sklearn.base import clone

            fold_model = CalibratedClassifierCV(
                clone(model),
                method=method,
                cv=3,
            )
            fold_model.fit(X.iloc[train_idx], y.iloc[train_idx])
            probs = fold_model.predict_proba(X.iloc[val_idx])[:, 1]
            brier_scores.append(float(brier_score_loss(y.iloc[val_idx], probs)))

        results[method] = {
            "brier_mean": round(float(np.mean(brier_scores)), 6),
            "brier_std": round(float(np.std(brier_scores)), 6),
        }

    best_method = min(results, key=lambda m: results[m]["brier_mean"])
    results["best_method"] = best_method

    return results


def plot_calibration_curve(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    method: CalibrationMethod,
    output_path,
) -> None:
    """Save calibration curve for the chosen method."""
    import matplotlib.pyplot as plt

    calibrated = CalibratedClassifierCV(model, method=method, cv=CV_FOLDS)
    calibrated.fit(X, y)
    probs = calibrated.predict_proba(X)[:, 1]

    fraction_pos, mean_pred = calibration_curve(y, probs, n_bins=10, strategy="quantile")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(mean_pred, fraction_pos, marker="o", label=method)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title(f"Calibration Curve — {method}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
