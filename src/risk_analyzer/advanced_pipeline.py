"""Phase 5 orchestration: advanced models, tuning, imbalance, calibration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV

from risk_analyzer.baseline_pipeline import load_feature_matrix
from risk_analyzer.advanced_models import (
    build_tuned_model,
    evaluate_tuned_models,
    tune_all_models,
    try_stacking,
)
from sklearn.ensemble import VotingClassifier
from risk_analyzer.calibration import compare_calibration_methods, plot_calibration_curve
from risk_analyzer.config import MODELS_DIR
from risk_analyzer.imbalance import compare_imbalance_strategies


def _comparison_table(results: dict[str, Any]) -> pd.DataFrame:
    rows = []
    metric_names = ["auc_roc", "pr_auc", "f1", "precision", "recall", "ks"]

    for model_name, result in results.items():
        row: dict[str, Any] = {"model": model_name}
        for metric in metric_names:
            stats = result["summary"][metric]
            row[f"{metric}_mean"] = stats["mean"]
            row[f"{metric}_std"] = stats["std"]
        rows.append(row)

    return pd.DataFrame(rows).sort_values("auc_roc_mean", ascending=False)


def _write_comparison_markdown(table: pd.DataFrame, path: Path, title: str) -> None:
    lines = [
        f"# {title}",
        "",
        "Stratified 5-fold cross-validation. Metrics reported as mean ± std.",
        "",
        "| Model | AUC-ROC | PR-AUC | F1 | Precision | Recall | KS |",
        "|-------|---------|--------|-----|-----------|--------|-----|",
    ]

    for _, row in table.iterrows():
        lines.append(
            f"| {row['model']} "
            f"| {row['auc_roc_mean']:.4f} ± {row['auc_roc_std']:.4f} "
            f"| {row['pr_auc_mean']:.4f} ± {row['pr_auc_std']:.4f} "
            f"| {row['f1_mean']:.4f} ± {row['f1_std']:.4f} "
            f"| {row['precision_mean']:.4f} ± {row['precision_std']:.4f} "
            f"| {row['recall_mean']:.4f} ± {row['recall_std']:.4f} "
            f"| {row['ks_mean']:.4f} ± {row['ks_std']:.4f} |"
        )

    path.write_text("\n".join(lines), encoding="utf-8")


def run_phase5(models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    """Run advanced modeling pipeline with Optuna tuning and calibration."""
    models_dir.mkdir(parents=True, exist_ok=True)
    advanced_dir = models_dir / "advanced"
    advanced_dir.mkdir(parents=True, exist_ok=True)

    X, y, feature_columns = load_feature_matrix()

    best_params = tune_all_models(X, y)
    (advanced_dir / "best_hyperparameters.json").write_text(
        json.dumps(best_params, indent=2),
        encoding="utf-8",
    )

    cv_results = evaluate_tuned_models(X, y, best_params)
    stack_result = try_stacking(X, y, best_params, cv_results)
    if stack_result:
        cv_results["stacked_ensemble"] = stack_result["cv_result"]
        cv_results["stacked_ensemble"]["best_params"] = {
            "members": stack_result["models"],
        }

    comparison = _comparison_table(cv_results)
    comparison.to_csv(advanced_dir / "advanced_comparison.csv", index=False)
    _write_comparison_markdown(
        comparison,
        advanced_dir / "advanced_comparison.md",
        "Advanced Model Comparison — Phase 5",
    )
    (advanced_dir / "advanced_results.json").write_text(
        json.dumps(
            {name: {k: v for k, v in res.items() if k != "fold_scores"} for name, res in cv_results.items()},
            indent=2,
        ),
        encoding="utf-8",
    )

    best_model_name = comparison.iloc[0]["model"]

    if best_model_name == "stacked_ensemble" and stack_result:
        estimators = [
            (name, build_tuned_model(name, best_params[name], y))
            for name in stack_result["models"]
        ]
        winner = VotingClassifier(estimators=estimators, voting="soft", n_jobs=-1)
        winner_params = {"members": stack_result["models"]}
    else:
        winner = build_tuned_model(best_model_name, best_params[best_model_name], y)
        winner_params = best_params[best_model_name]

    imbalance_comparison = compare_imbalance_strategies(winner, X, y)
    (advanced_dir / "imbalance_comparison.json").write_text(
        json.dumps(
            {
                "best_strategy": imbalance_comparison["best_strategy"],
                "best_auc_roc": imbalance_comparison["best_auc_roc"],
                "summaries": {
                    strategy: result["summary"]
                    for strategy, result in imbalance_comparison["results"].items()
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    calibration = compare_calibration_methods(winner, X, y)
    best_cal_method = calibration["best_method"]
    plot_calibration_curve(
        winner,
        X,
        y,
        best_cal_method,
        advanced_dir / f"calibration_curve_{best_cal_method}.png",
    )
    (advanced_dir / "calibration_results.json").write_text(
        json.dumps({k: v for k, v in calibration.items() if k != "best_method"}, indent=2),
        encoding="utf-8",
    )

    final_model = CalibratedClassifierCV(winner, method=best_cal_method, cv=5)
    final_model.fit(X, y)
    joblib.dump(final_model, advanced_dir / "final_model.joblib")

    final_config = {
        "model_name": best_model_name,
        "hyperparameters": winner_params,
        "imbalance_strategy": imbalance_comparison["best_strategy"],
        "calibration_method": best_cal_method,
        "feature_columns": feature_columns,
        "stacked": best_model_name == "stacked_ensemble",
    }
    (advanced_dir / "final_model_config.json").write_text(
        json.dumps(final_config, indent=2),
        encoding="utf-8",
    )

    summary = {
        "phase": 5,
        "inputs": {
            "train_rows": int(len(X)),
            "feature_count": len(feature_columns),
            "optuna_trials_per_model": 20,
            "tuning_cv_folds": 3,
            "evaluation_cv_folds": 5,
        },
        "best_hyperparameters": best_params,
        "advanced_models": {
            name: result["summary"] for name, result in cv_results.items()
        },
        "best_advanced_model": {
            "name": best_model_name,
            "auc_roc_mean": float(comparison.iloc[0]["auc_roc_mean"]),
            "pr_auc_mean": float(comparison.iloc[0]["pr_auc_mean"]),
        },
        "stacking": {
            "used": stack_result is not None,
            "members": stack_result["models"] if stack_result else None,
        },
        "imbalance_comparison": {
            "best_strategy": imbalance_comparison["best_strategy"],
            "best_auc_roc": imbalance_comparison["best_auc_roc"],
        },
        "calibration": {
            "best_method": best_cal_method,
            "sigmoid_brier": calibration["sigmoid"]["brier_mean"],
            "isotonic_brier": calibration["isotonic"]["brier_mean"],
        },
        "artifacts": {
            "advanced_comparison": str(advanced_dir / "advanced_comparison.md"),
            "best_hyperparameters": str(advanced_dir / "best_hyperparameters.json"),
            "imbalance_comparison": str(advanced_dir / "imbalance_comparison.json"),
            "calibration_results": str(advanced_dir / "calibration_results.json"),
            "calibration_curve": str(advanced_dir / f"calibration_curve_{best_cal_method}.png"),
            "final_model": str(advanced_dir / "final_model.joblib"),
            "final_model_config": str(advanced_dir / "final_model_config.json"),
        },
    }
    return summary
