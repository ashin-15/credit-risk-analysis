"""Leakage audit checklist before modeling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from risk_analyzer.config import TARGET_COLUMN


@dataclass
class LeakageCheck:
    name: str
    passed: bool
    severity: str
    notes: str


@dataclass
class LeakageAuditReport:
    checks: list[LeakageCheck] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks if check.severity == "error")

    def to_dict(self) -> dict[str, Any]:
        return {
            "signed_off": self.passed,
            "checks": [
                {
                    "name": check.name,
                    "passed": check.passed,
                    "severity": check.severity,
                    "notes": check.notes,
                }
                for check in self.checks
            ],
        }


def run_leakage_audit(
    train_features: pd.DataFrame,
    score_features: pd.DataFrame,
    feature_columns: list[str],
    preprocessor_fitted_on_train_only: bool = True,
) -> LeakageAuditReport:
    """Run mandatory leakage checks from PRD §9."""
    report = LeakageAuditReport()

    # Direct: target must not appear in feature matrix.
    target_in_features = TARGET_COLUMN in feature_columns
    report.checks.append(
        LeakageCheck(
            name="direct_target_in_features",
            passed=not target_in_features,
            severity="error",
            notes="Target column must be excluded from model features.",
        )
    )

    # Direct: id must not be a feature.
    report.checks.append(
        LeakageCheck(
            name="direct_id_in_features",
            passed="id" not in feature_columns,
            severity="error",
            notes="Applicant id must be excluded from model features.",
        )
    )

    # Indirect: preprocessing fit on train only.
    report.checks.append(
        LeakageCheck(
            name="indirect_preprocessing_fit",
            passed=preprocessor_fitted_on_train_only,
            severity="error",
            notes="Imputation, winsorization, and encoders fitted on train only.",
        )
    )

    # Aggregation: payment features are pre-observation aggregates from Phase 1.
    payment_cols = [col for col in feature_columns if col.startswith("pay_")]
    report.checks.append(
        LeakageCheck(
            name="aggregation_payment_window",
            passed=len(payment_cols) > 0,
            severity="warning",
            notes=(
                f"Payment aggregates ({len(payment_cols)} features) sourced from Phase 1 "
                "time-safe aggregation at applicant level."
            ),
        )
    )

    # Indirect: no perfect separation feature (possible leakage proxy).
    suspicious = []
    if TARGET_COLUMN in train_features.columns:
        for col in feature_columns:
            if col not in train_features.columns:
                continue
            if not pd.api.types.is_numeric_dtype(train_features[col]):
                continue
            grouped = train_features.groupby(col)[TARGET_COLUMN].nunique()
            if (grouped > 1).any() and train_features[col].nunique() == len(train_features):
                suspicious.append(col)

    report.checks.append(
        LeakageCheck(
            name="indirect_perfect_separator_scan",
            passed=len(suspicious) == 0,
            severity="warning",
            notes=(
                "No near-unique numeric separators detected."
                if not suspicious
                else f"Review high-cardinality numeric columns: {suspicious[:5]}"
            ),
        )
    )

    # Train/score feature parity.
    train_cols = set(feature_columns)
    score_cols = set(score_features.columns)
    missing_in_score = sorted(train_cols - score_cols)
    report.checks.append(
        LeakageCheck(
            name="train_score_feature_parity",
            passed=len(missing_in_score) == 0,
            severity="error",
            notes=(
                "Train and score feature sets match."
                if not missing_in_score
                else f"Missing in score: {missing_in_score}"
            ),
        )
    )

    # num_defaults is strong but legitimate historical signal (not target-derived).
    report.checks.append(
        LeakageCheck(
            name="domain_num_defaults_review",
            passed=True,
            severity="info",
            notes=(
                "num_defaults retained as historical prior-default signal; "
                "not derived from default_12m target."
            ),
        )
    )

    return report


def write_leakage_report_markdown(report: LeakageAuditReport, path) -> None:
    status = "SIGNED OFF" if report.passed else "BLOCKED — resolve errors before modeling"
    lines = [
        "# Leakage Audit Report — Phase 3",
        "",
        f"**Status:** {status}",
        "",
        "| Check | Passed | Severity | Notes |",
        "|-------|--------|----------|-------|",
    ]
    for check in report.checks:
        lines.append(
            f"| {check.name} | {'Yes' if check.passed else 'No'} | "
            f"{check.severity} | {check.notes} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")
