"""Phase 3 orchestration: feature engineering, preprocessing, selection, leakage audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from risk_analyzer.config import (
    FEATURES_DIR,
    ID_COLUMN,
    PROCESSED_DIR,
    REDUNDANT_COLUMNS,
    TARGET_COLUMN,
)
from risk_analyzer.eda_pipeline import load_master_tables
from risk_analyzer.feature_engineering import create_derived_features
from risk_analyzer.feature_preprocessing import FeaturePreprocessor
from risk_analyzer.feature_selection import (
    remove_constant_features,
    remove_correlated_features,
    remove_redundant_columns,
)
from risk_analyzer.leakage_audit import run_leakage_audit, write_leakage_report_markdown


def _modeling_columns(df: pd.DataFrame) -> list[str]:
    """Columns available for feature engineering and preprocessing (no id/target)."""
    exclude = {ID_COLUMN, TARGET_COLUMN}
    return [col for col in df.columns if col not in exclude]


def _outlier_report(
    train_raw: pd.DataFrame,
    preprocessor: FeaturePreprocessor,
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for col, (low, high) in preprocessor.state.winsor_bounds.items():
        if col not in train_raw.columns:
            continue
        series = train_raw[col].dropna()
        report[col] = {
            "p01": low,
            "p99": high,
            "below_p01": int((series < low).sum()),
            "above_p99": int((series > high).sum()),
        }
    return report


def run_phase3(
    processed_dir: Path = PROCESSED_DIR,
    features_dir: Path = FEATURES_DIR,
) -> dict[str, Any]:
    """Build model-ready feature matrices and run leakage audit."""
    features_dir.mkdir(parents=True, exist_ok=True)

    train_master, score_master = load_master_tables(processed_dir)

    train_eng = create_derived_features(train_master)
    score_eng = create_derived_features(score_master)

    train_eng, dropped_redundant = remove_redundant_columns(train_eng, REDUNDANT_COLUMNS)
    score_eng, _ = remove_redundant_columns(score_eng, REDUNDANT_COLUMNS)

    raw_feature_cols = _modeling_columns(train_eng)

    preprocessor = FeaturePreprocessor()
    preprocessor.fit(train_eng, raw_feature_cols)

    train_pre = preprocessor.transform(train_eng, raw_feature_cols)
    score_pre = preprocessor.transform(score_eng, _modeling_columns(score_eng))

    train_pre, dropped_constant = remove_constant_features(train_pre)
    score_pre = score_pre.drop(columns=dropped_constant, errors="ignore")

    train_pre, dropped_corr = remove_correlated_features(train_pre, threshold=0.90)
    score_pre = score_pre.drop(columns=dropped_corr, errors="ignore")

    feature_columns = train_pre.columns.tolist()
    score_pre = score_pre.reindex(columns=feature_columns, fill_value=0)

    train_out = pd.concat(
        [
            train_master[[ID_COLUMN, TARGET_COLUMN]].reset_index(drop=True),
            train_pre.reset_index(drop=True),
        ],
        axis=1,
    )
    score_out = pd.concat(
        [score_master[[ID_COLUMN]].reset_index(drop=True), score_pre.reset_index(drop=True)],
        axis=1,
    )

    leakage = run_leakage_audit(
        train_out,
        score_pre,
        feature_columns,
        preprocessor_fitted_on_train_only=True,
    )
    write_leakage_report_markdown(leakage, features_dir / "leakage_audit.md")

    outlier = _outlier_report(train_eng, preprocessor)

    train_out.to_parquet(features_dir / "train_features.parquet", index=False)
    score_out.to_parquet(features_dir / "score_features.parquet", index=False)

    manifest = {
        "feature_columns": feature_columns,
        "feature_count": len(feature_columns),
        "dropped_redundant": dropped_redundant,
        "dropped_constant": dropped_constant,
        "dropped_correlated": dropped_corr,
        "preprocessor": preprocessor.to_dict(),
        "outlier_report": outlier,
        "leakage_signed_off": leakage.passed,
    }
    (features_dir / "feature_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    summary = {
        "phase": 3,
        "inputs": {
            "train_rows": int(len(train_master)),
            "score_rows": int(len(score_master)),
            "raw_columns_before_engineering": int(train_master.shape[1]),
        },
        "engineering": {
            "derived_features_added": 16,
            "redundant_dropped": dropped_redundant,
            "constant_dropped": dropped_constant,
            "correlated_dropped": dropped_corr,
            "final_feature_count": len(feature_columns),
        },
        "leakage_audit": leakage.to_dict(),
        "outlier_winsorized_columns": list(outlier.keys()),
        "artifacts": {
            "train_features": str(features_dir / "train_features.parquet"),
            "score_features": str(features_dir / "score_features.parquet"),
            "feature_manifest": str(features_dir / "feature_manifest.json"),
            "leakage_audit": str(features_dir / "leakage_audit.md"),
        },
        "final_features": feature_columns,
    }
    return summary
