"""Command-line entry points."""

from __future__ import annotations

import json
from pathlib import Path

from risk_analyzer.config import ARTIFACTS_DIR, PROJECT_ROOT
from risk_analyzer.advanced_pipeline import run_phase5
from risk_analyzer.baseline_pipeline import run_phase4
from risk_analyzer.data_pipeline import run_phase1
from risk_analyzer.eda_pipeline import run_phase2
from risk_analyzer.feature_pipeline import run_phase3
from risk_analyzer.evaluation_pipeline import run_phase6
from risk_analyzer.interpretation_pipeline import run_phase7
from risk_analyzer.scoring_pipeline import run_phase8

def _write_context_summary(filename: str, summary: dict) -> Path:
    context_dir = PROJECT_ROOT / "docs" / "context"
    context_dir.mkdir(parents=True, exist_ok=True)
    summary_path = context_dir / filename
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary_path


def run_phase1_cli() -> None:
    """Run Phase 1 and persist summary artifacts."""
    summary = run_phase1()
    summary_path = _write_context_summary("phase1_summary.json", summary)

    print("Phase 1 complete.")
    print(f"  Train rows: {summary['modeling_tables']['train_rows']}")
    print(f"  Score rows: {summary['modeling_tables']['score_rows']}")
    print(f"  Default rate: {summary['target']['default_rate']:.2%}")
    print(f"  Validation errors: {summary['validation']['errors']}")
    print(f"  Validation warnings: {summary['validation']['warnings']}")
    print(f"  Summary JSON: {summary_path}")
    print(f"  Validation report: {ARTIFACTS_DIR / 'validation_report.md'}")


def run_phase2_cli() -> None:
    """Run Phase 2 EDA and drift analysis."""
    summary = run_phase2()
    summary_path = _write_context_summary("phase2_summary.json", summary)

    print("Phase 2 complete.")
    print(f"  Default rate: {summary['target']['default_rate']:.2%}")
    print(f"  Top risk factor: {summary['risk_factors_top5'][0]['feature']}")
    print(f"  PSI flagged features: {len(summary['drift']['psi_flagged_features'])}")
    print(f"  KS significant (key features): {summary['drift']['ks_significant_features']}")
    print(f"  Summary JSON: {summary_path}")
    print(f"  Drift report: {summary['artifacts']['drift_report']}")


def run_phase3_cli() -> None:
    """Run Phase 3 feature engineering and leakage audit."""
    summary = run_phase3()
    summary_path = _write_context_summary("phase3_summary.json", summary)

    print("Phase 3 complete.")
    print(f"  Final features: {summary['engineering']['final_feature_count']}")
    print(f"  Redundant dropped: {len(summary['engineering']['redundant_dropped'])}")
    print(f"  Correlated dropped: {len(summary['engineering']['correlated_dropped'])}")
    print(f"  Leakage signed off: {summary['leakage_audit']['signed_off']}")
    print(f"  Summary JSON: {summary_path}")
    print(f"  Leakage report: {summary['artifacts']['leakage_audit']}")


def run_phase4_cli() -> None:
    """Run Phase 4 baseline model evaluation."""
    summary = run_phase4()
    summary_path = _write_context_summary("phase4_summary.json", summary)

    best = summary["best_baseline"]
    print("Phase 4 complete.")
    print(f"  Best baseline: {best['model']} (AUC-ROC {best['auc_roc_mean']:.4f})")
    print(f"  Features: {summary['inputs']['feature_count']}")
    print(f"  CV folds: {summary['inputs']['cv_folds']}")
    print(f"  Summary JSON: {summary_path}")
    print(f"  Comparison table: {summary['artifacts']['baseline_comparison_md']}")


def run_phase5_cli() -> None:
    """Run Phase 5 advanced model tuning and calibration."""
    summary = run_phase5()
    summary_path = _write_context_summary("phase5_summary.json", summary)

    best = summary["best_advanced_model"]
    print("Phase 5 complete.")
    print(f"  Best model: {best['name']} (AUC-ROC {best['auc_roc_mean']:.4f})")
    print(f"  Best imbalance strategy: {summary['imbalance_comparison']['best_strategy']}")
    print(f"  Calibration method: {summary['calibration']['best_method']}")
    print(f"  Stacking used: {summary['stacking']['used']}")
    print(f"  Summary JSON: {summary_path}")
    print(f"  Comparison table: {summary['artifacts']['advanced_comparison']}")


def run_phase6_cli() -> None:
    """Run Phase 6 evaluation and thresholding."""
    run_phase6()
    print("Phase 6 complete.")


def run_phase7_cli() -> None:
    """Run Phase 7 model interpretation."""
    run_phase7()
    print("Phase 7 complete.")


def run_phase8_cli() -> None:
    """Run Phase 8 scoring on holdout set."""
    run_phase8()
    print("Phase 8 complete.")
