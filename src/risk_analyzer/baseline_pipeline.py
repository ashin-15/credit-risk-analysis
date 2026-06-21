"""Phase 4 orchestration: baseline model cross-validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from risk_analyzer.baseline_models import evaluate_baselines
from risk_analyzer.config import (
    FEATURES_DIR,
    ID_COLUMN,
    MODELS_DIR,
    TARGET_COLUMN,
)


def load_feature_matrix(features_dir: Path = FEATURES_DIR) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Load train features and split X / y."""
    train = pd.read_parquet(features_dir / "train_features.parquet")
    feature_columns = [col for col in train.columns if col not in (ID_COLUMN, TARGET_COLUMN)]
    X = train[feature_columns]
    y = train[TARGET_COLUMN]
    return X, y, feature_columns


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


def _write_comparison_markdown(table: pd.DataFrame, path: Path) -> None:
    lines = [
        "# Baseline Model Comparison — Phase 4",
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


def run_phase4(
    features_dir: Path = FEATURES_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Run baseline modeling with stratified CV and persist comparison artifacts."""
    models_dir.mkdir(parents=True, exist_ok=True)

    X, y, feature_columns = load_feature_matrix(features_dir)
    results = evaluate_baselines(X, y)
    comparison = _comparison_table(results)

    comparison.to_csv(models_dir / "baseline_comparison.csv", index=False)
    _write_comparison_markdown(comparison, models_dir / "baseline_comparison.md")

    results_path = models_dir / "baseline_results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    best_model = comparison.iloc[0]["model"]
    best_auc = float(comparison.iloc[0]["auc_roc_mean"])

    summary = {
        "phase": 4,
        "inputs": {
            "train_rows": int(len(X)),
            "feature_count": len(feature_columns),
            "cv_folds": 5,
            "positive_rate": round(float(y.mean()), 4),
        },
        "models": {
            name: result["summary"] for name, result in results.items()
        },
        "best_baseline": {
            "model": best_model,
            "auc_roc_mean": best_auc,
        },
        "comparison_table": comparison.to_dict(orient="records"),
        "artifacts": {
            "baseline_comparison_csv": str(models_dir / "baseline_comparison.csv"),
            "baseline_comparison_md": str(models_dir / "baseline_comparison.md"),
            "baseline_results_json": str(results_path),
        },
    }
    return summary
