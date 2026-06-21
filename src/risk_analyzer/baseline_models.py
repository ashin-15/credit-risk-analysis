"""Baseline model definitions and stratified cross-validation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from risk_analyzer.config import CV_FOLDS, RANDOM_STATE
from risk_analyzer.metrics import compute_metrics, summarize_cv_scores


def get_baseline_models() -> dict[str, Any]:
    """Return baseline estimators per PRD §6.3A."""
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        C=1.0,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }


def cross_validate_model(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = CV_FOLDS,
) -> dict[str, Any]:
    """Run stratified k-fold CV and return per-fold and summary metrics."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    fold_scores: list[dict[str, float]] = []

    for train_idx, val_idx in cv.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_val)[:, 1]
        fold_scores.append(compute_metrics(y_val.to_numpy(), y_prob))

    return {
        "fold_scores": fold_scores,
        "summary": summarize_cv_scores(fold_scores),
    }


def evaluate_baselines(
    X: pd.DataFrame,
    y: pd.Series,
) -> dict[str, Any]:
    """Evaluate all baseline models with stratified CV."""
    results: dict[str, Any] = {}

    for name, model in get_baseline_models().items():
        results[name] = cross_validate_model(model, X, y)

    return results
