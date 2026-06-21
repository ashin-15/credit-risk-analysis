"""Phase 2 orchestration: EDA and train-test drift analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from risk_analyzer.config import (
    DRIFT_DIR,
    EDA_DIR,
    PROCESSED_DIR,
)
from risk_analyzer.drift_analysis import (
    KEY_DRIFT_FEATURES,
    compute_ks_table,
    compute_psi_table,
    plot_key_drift_features,
    summarize_drift,
    write_drift_report_markdown,
)
from risk_analyzer.eda_analysis import (
    get_categorical_features,
    get_numeric_features,
    identify_risk_factors,
    plot_categorical_bivariate,
    plot_correlation_heatmap,
    plot_numeric_bivariate,
    plot_numeric_univariate,
    plot_target_distribution,
    summarize_target,
)

KEY_NUMERIC_BIVARIATE = [
    "bureau_score",
    "utilization_ratio",
    "total_debt",
    "annual_income",
    "pay_max_dpd",
    "pay_late_frequency",
    "num_defaults",
    "avg_dpd",
]


def load_master_tables(processed_dir: Path = PROCESSED_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_parquet(processed_dir / "train_master.parquet")
    score = pd.read_parquet(processed_dir / "score_master.parquet")
    return train, score


def run_phase2(
    processed_dir: Path = PROCESSED_DIR,
    eda_dir: Path = EDA_DIR,
    drift_dir: Path = DRIFT_DIR,
) -> dict[str, Any]:
    """Run full Phase 2 analysis and persist figures, tables, and summaries."""
    eda_dir.mkdir(parents=True, exist_ok=True)
    drift_dir.mkdir(parents=True, exist_ok=True)

    train, score = load_master_tables(processed_dir)

    target_summary = summarize_target(train)
    plot_target_distribution(train, eda_dir / "target_distribution.png")

    numeric_features = get_numeric_features(train)
    plot_numeric_univariate(train, eda_dir / "univariate", numeric_features)

    categorical_tables = plot_categorical_bivariate(
        train, eda_dir / "bivariate_categorical"
    )
    binned_tables = plot_numeric_bivariate(
        train, eda_dir / "bivariate_numeric", KEY_NUMERIC_BIVARIATE
    )

    high_corr = plot_correlation_heatmap(train, eda_dir / "correlation_heatmap.png")
    high_corr.to_csv(eda_dir / "high_correlation_pairs.csv", index=False)

    risk_factors = identify_risk_factors(train, categorical_tables, binned_tables)
    (eda_dir / "risk_factors.json").write_text(
        json.dumps(risk_factors, indent=2),
        encoding="utf-8",
    )

    psi_table = compute_psi_table(train, score)
    ks_table = compute_ks_table(train, score, KEY_DRIFT_FEATURES)
    drift_summary = summarize_drift(psi_table, ks_table)

    psi_table.to_csv(drift_dir / "psi_table.csv", index=False)
    ks_table.to_csv(drift_dir / "ks_table.csv", index=False)
    plot_key_drift_features(train, score, drift_dir / "kde_plots", KEY_DRIFT_FEATURES)
    write_drift_report_markdown(
        psi_table, ks_table, drift_summary, drift_dir / "drift_report.md"
    )

    for col, table in categorical_tables.items():
        table.to_csv(eda_dir / "bivariate_categorical" / f"table_{col}.csv", index=False)
    for col, table in binned_tables.items():
        table.to_csv(eda_dir / "bivariate_numeric" / f"table_{col}.csv", index=False)

    summary = {
        "phase": 2,
        "inputs": {
            "train_rows": int(len(train)),
            "score_rows": int(len(score)),
            "numeric_features": len(numeric_features),
            "categorical_features": len(get_categorical_features(train)),
        },
        "target": target_summary,
        "risk_factors_top5": risk_factors[:5],
        "high_correlation_pairs": len(high_corr),
        "drift": drift_summary,
        "artifacts": {
            "eda_dir": str(eda_dir),
            "drift_dir": str(drift_dir),
            "target_plot": str(eda_dir / "target_distribution.png"),
            "correlation_heatmap": str(eda_dir / "correlation_heatmap.png"),
            "psi_table": str(drift_dir / "psi_table.csv"),
            "ks_table": str(drift_dir / "ks_table.csv"),
            "drift_report": str(drift_dir / "drift_report.md"),
            "risk_factors": str(eda_dir / "risk_factors.json"),
        },
    }

    return summary
