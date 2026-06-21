"""Compare class imbalance handling strategies."""

from __future__ import annotations

from typing import Any

import pandas as pd

from risk_analyzer.model_evaluation import cross_validate_model


def compare_imbalance_strategies(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict[str, Any]:
    """Compare class_weight (default), SMOTE, and threshold moving."""
    strategies = ["class_weight", "smote", "threshold"]
    results: dict[str, Any] = {}

    for strategy in strategies:
        results[strategy] = cross_validate_model(model, X, y, imbalance=strategy)

    best = max(
        strategies,
        key=lambda s: results[s]["summary"]["auc_roc"]["mean"],
    )

    return {
        "results": results,
        "best_strategy": best,
        "best_auc_roc": results[best]["summary"]["auc_roc"]["mean"],
    }
