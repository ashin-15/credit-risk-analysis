"""Schema and business-rule validation for raw data sources."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from risk_analyzer.schemas import TABLE_SCHEMAS


@dataclass
class ValidationIssue:
    table: str
    check: str
    severity: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationReport:
    issues: list[ValidationIssue] = field(default_factory=list)
    profiles: dict[str, dict] = field(default_factory=dict)

    @property
    def error_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity == "warning")

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": {
                "errors": self.error_count,
                "warnings": self.warning_count,
                "tables_profiled": list(self.profiles.keys()),
            },
            "profiles": self.profiles,
            "issues": [
                {
                    "table": issue.table,
                    "check": issue.check,
                    "severity": issue.severity,
                    "message": issue.message,
                    "details": issue.details,
                }
                for issue in self.issues
            ],
        }


def _validate_schema(table_name: str, df: pd.DataFrame, report: ValidationReport) -> None:
    schema = TABLE_SCHEMAS[table_name]
    expected_cols = schema["columns"]

    missing_cols = [col for col in expected_cols if col not in df.columns]
    extra_cols = [col for col in df.columns if col not in expected_cols]

    if missing_cols:
        report.issues.append(
            ValidationIssue(
                table=table_name,
                check="schema_columns",
                severity="error",
                message="Missing expected columns.",
                details={"missing": missing_cols},
            )
        )
    if extra_cols:
        report.issues.append(
            ValidationIssue(
                table=table_name,
                check="schema_columns",
                severity="warning",
                message="Unexpected extra columns found.",
                details={"extra": extra_cols},
            )
        )

    for col, expected_dtype in schema.get("dtypes", {}).items():
        if col not in df.columns:
            continue
        actual = str(df[col].dtype)
        expected_normalized = expected_dtype.replace("object", "str")
        actual_normalized = actual.replace("object", "str")
        if actual_normalized != expected_normalized:
            report.issues.append(
                ValidationIssue(
                    table=table_name,
                    check="schema_dtype",
                    severity="warning",
                    message=f"Column '{col}' dtype mismatch.",
                    details={"expected": expected_dtype, "actual": actual},
                )
            )

    if "id" in df.columns and table_name != "payments":
        dup_count = int(df["id"].duplicated().sum())
        if dup_count > 0:
            report.issues.append(
                ValidationIssue(
                    table=table_name,
                    check="duplicate_ids",
                    severity="error",
                    message=f"Found {dup_count} duplicate id values.",
                    details={"duplicate_count": dup_count},
                )
            )


def _validate_categoricals(table_name: str, df: pd.DataFrame, report: ValidationReport) -> None:
    schema = TABLE_SCHEMAS[table_name]
    for col, allowed in schema.get("categoricals", {}).items():
        if col not in df.columns:
            continue
        values = set(df[col].dropna().unique())
        invalid = sorted(values - allowed)
        if invalid:
            report.issues.append(
                ValidationIssue(
                    table=table_name,
                    check="categorical_domain",
                    severity="warning",
                    message=f"Column '{col}' has unexpected values.",
                    details={"invalid_values": invalid[:20], "invalid_count": len(invalid)},
                )
            )


def _validate_business_rules(table_name: str, df: pd.DataFrame, report: ValidationReport) -> None:
    schema = TABLE_SCHEMAS[table_name]

    for col, minimum in schema.get("min_value_columns", {}).items():
        if col not in df.columns:
            continue
        violations = df[df[col] < minimum]
        if len(violations) > 0:
            report.issues.append(
                ValidationIssue(
                    table=table_name,
                    check="min_value",
                    severity="warning",
                    message=f"Column '{col}' has values below {minimum}.",
                    details={"count": int(len(violations))},
                )
            )

    for col in schema.get("positive_columns", []):
        if col not in df.columns:
            continue
        non_positive = df[df[col] <= 0]
        if len(non_positive) > 0:
            report.issues.append(
                ValidationIssue(
                    table=table_name,
                    check="positive_value",
                    severity="warning",
                    message=f"Column '{col}' has zero or negative values.",
                    details={"count": int(len(non_positive))},
                )
            )

    for col, (low, high) in schema.get("range_columns", {}).items():
        if col not in df.columns:
            continue
        out_of_range = df[(df[col] < low) | (df[col] > high)]
        if len(out_of_range) > 0:
            report.issues.append(
                ValidationIssue(
                    table=table_name,
                    check="range_value",
                    severity="warning",
                    message=f"Column '{col}' has values outside [{low}, {high}].",
                    details={"count": int(len(out_of_range))},
                )
            )


def validate_id_contracts(tables: dict[str, pd.DataFrame], report: ValidationReport) -> None:
    """Verify train/test label id contracts from the PRD."""
    application_ids = set(tables["application"]["id"])
    train_ids = set(tables["train_labels"]["id"])
    test_ids = set(tables["test"]["id"])

    missing_in_application = sorted(train_ids - application_ids)
    if missing_in_application:
        report.issues.append(
            ValidationIssue(
                table="train_labels",
                check="id_contract",
                severity="error",
                message="Train label ids missing from application table.",
                details={
                    "count": len(missing_in_application),
                    "sample_ids": missing_in_application[:10],
                },
            )
        )

    overlap = sorted(train_ids & test_ids)
    if overlap:
        report.issues.append(
            ValidationIssue(
                table="test",
                check="id_contract",
                severity="error",
                message="Train and test ids must not overlap.",
                details={"count": len(overlap), "sample_ids": overlap[:10]},
            )
        )

    for table_name in ("bureau", "previous_loans", "credit_card"):
        table_ids = set(tables[table_name]["id"])
        missing = sorted(application_ids - table_ids)
        if missing:
            report.issues.append(
                ValidationIssue(
                    table=table_name,
                    check="id_coverage",
                    severity="warning",
                    message="Application ids missing from 1:1 source table.",
                    details={"count": len(missing), "sample_ids": missing[:10]},
                )
            )

    payment_ids = set(tables["payments"]["id"])
    missing_payments = sorted(application_ids - payment_ids)
    if missing_payments:
        report.issues.append(
            ValidationIssue(
                table="payments",
                check="id_coverage",
                severity="warning",
                message="Application ids missing from payments table.",
                details={"count": len(missing_payments), "sample_ids": missing_payments[:10]},
            )
        )


def validate_tables(
    tables: dict[str, pd.DataFrame],
    profiles: dict[str, dict] | None = None,
) -> ValidationReport:
    """Run schema, business-rule, and id-contract validation."""
    report = ValidationReport(profiles=profiles or {})

    for table_name, df in tables.items():
        if table_name not in TABLE_SCHEMAS:
            continue
        _validate_schema(table_name, df, report)
        _validate_categoricals(table_name, df, report)
        if table_name != "test":
            _validate_business_rules(table_name, df, report)

    validate_id_contracts(tables, report)
    return report
