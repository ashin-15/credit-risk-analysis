"""Shared cross-validation utilities for model evaluation."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from risk_analyzer.config import CV_FOLDS, RANDOM_STATE
from risk_analyzer.metrics import compute_metrics, summarize_cv_scores

ImbalanceStrategy = Literal["none", "class_weight", "smote", "threshold"]


def _fit_predict_proba(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    imbalance: ImbalanceStrategy,
) -> np.ndarray:
    estimator = clone(model)

    if imbalance == "smote":
        pipeline = ImbPipeline([("smote", SMOTE(random_state=RANDOM_STATE)), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        return pipeline.predict_proba(X_val)[:, 1]

    estimator.fit(X_train, y_train)
    return estimator.predict_proba(X_val)[:, 1]


def _optimal_threshold_f1(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in np.linspace(0.05, 0.95, 19):
        y_pred = (y_prob >= threshold).astype(int)
        from sklearn.metrics import f1_score

        score = f1_score(y_true, y_pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)
    return best_threshold


def cross_validate_model(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = CV_FOLDS,
    imbalance: ImbalanceStrategy = "class_weight",
) -> dict[str, Any]:
    """Stratified k-fold CV with optional imbalance handling."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    fold_scores: list[dict[str, float]] = []
    strategy = "none" if imbalance == "class_weight" else imbalance

    for train_idx, val_idx in cv.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        y_prob = _fit_predict_proba(model, X_train, y_train, X_val, strategy)

        if imbalance == "threshold":
            threshold = _optimal_threshold_f1(y_val.to_numpy(), y_prob)
            fold_scores.append(compute_metrics(y_val.to_numpy(), y_prob, threshold=threshold))
        else:
            fold_scores.append(compute_metrics(y_val.to_numpy(), y_prob))

    return {
        "fold_scores": fold_scores,
        "summary": summarize_cv_scores(fold_scores),
        "imbalance_strategy": imbalance,
    }


def cv_mean_auc(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = CV_FOLDS,
    imbalance: ImbalanceStrategy = "class_weight",
) -> float:
    """Return mean AUC-ROC across CV folds (for Optuna objective)."""
    result = cross_validate_model(model, X, y, n_splits=n_splits, imbalance=imbalance)
    return result["summary"]["auc_roc"]["mean"]
