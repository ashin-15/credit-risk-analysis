"""Join raw sources into modeling-ready train and score tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from risk_analyzer.config import ARTIFACTS_DIR, PROCESSED_DIR
from risk_analyzer.data_loader import load_raw_tables, profile_table
from risk_analyzer.data_validation import ValidationReport, validate_tables
from risk_analyzer.payments_aggregation import aggregate_payments


def _join_applicant_tables(
    application: pd.DataFrame,
    bureau: pd.DataFrame,
    previous_loans: pd.DataFrame,
    credit_card: pd.DataFrame,
    payments_agg: pd.DataFrame,
) -> pd.DataFrame:
    """Left-join all 1:1 applicant tables from application outward."""
    merged = application.copy()
    for table in (bureau, previous_loans, credit_card, payments_agg):
        merged = merged.merge(table, on="id", how="left", validate="one_to_one")
    return merged


def build_modeling_tables(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Create full applicant, train, and score datasets."""
    payments_agg = aggregate_payments(tables["payments"])
    full_applicants = _join_applicant_tables(
        tables["application"],
        tables["bureau"],
        tables["previous_loans"],
        tables["credit_card"],
        payments_agg,
    )

    train_ids = set(tables["train_labels"]["id"])
    test_ids = set(tables["test"]["id"])

    train = full_applicants[full_applicants["id"].isin(train_ids)].merge(
        tables["train_labels"],
        on="id",
        how="inner",
        validate="one_to_one",
    )
    score = full_applicants[full_applicants["id"].isin(test_ids)].copy()

    assert len(full_applicants) == len(tables["application"])
    assert len(train) == len(tables["train_labels"])
    assert len(score) == len(tables["test"])
    assert set(train["id"]).isdisjoint(set(score["id"]))

    return {
        "payments_aggregated": payments_agg,
        "full_applicants": full_applicants,
        "train": train,
        "score": score,
    }


def _write_validation_markdown(report: ValidationReport, path: Path) -> None:
    lines = [
        "# Data Validation Report — Phase 1",
        "",
        f"- Errors: **{report.error_count}**",
        f"- Warnings: **{report.warning_count}**",
        "",
        "## Table Profiles",
        "",
    ]

    for table_name, profile in report.profiles.items():
        lines.append(f"### {table_name}")
        lines.append(f"- Rows: {profile['rows']}")
        lines.append(f"- Columns: {profile['columns']}")
        if profile.get("duplicate_ids") is not None:
            lines.append(f"- Duplicate ids: {profile['duplicate_ids']}")
        if profile.get("missing_values"):
            lines.append(f"- Missing values: `{profile['missing_values']}`")
        lines.append("")

    if report.issues:
        lines.extend(["## Issues", ""])
        for issue in report.issues:
            lines.append(
                f"- [{issue.severity.upper()}] **{issue.table}** / {issue.check}: "
                f"{issue.message} `{issue.details}`"
            )
    else:
        lines.append("No validation issues detected.")

    path.write_text("\n".join(lines), encoding="utf-8")


def run_phase1(
    data_dir: Path | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """
    Execute Phase 1: load, validate, aggregate payments, join, and persist outputs.

    Returns a summary dictionary used for reporting and downstream phases.
    """
    processed_dir = artifacts_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    tables = load_raw_tables(data_dir) if data_dir else load_raw_tables()
    profiles = {name: profile_table(df, name) for name, df in tables.items()}
    validation = validate_tables(tables, profiles=profiles)

    modeling_tables = build_modeling_tables(tables)

    modeling_tables["payments_aggregated"].to_parquet(
        processed_dir / "payments_aggregated.parquet",
        index=False,
    )
    modeling_tables["full_applicants"].to_parquet(
        processed_dir / "full_applicants.parquet",
        index=False,
    )
    modeling_tables["train"].to_parquet(processed_dir / "train_master.parquet", index=False)
    modeling_tables["score"].to_parquet(processed_dir / "score_master.parquet", index=False)

    validation_json = artifacts_dir / "validation_report.json"
    validation_md = artifacts_dir / "validation_report.md"
    validation_json.write_text(
        json.dumps(validation.to_dict(), indent=2),
        encoding="utf-8",
    )
    _write_validation_markdown(validation, validation_md)

    default_rate = float(modeling_tables["train"]["default_12m"].mean())
    default_count = int(modeling_tables["train"]["default_12m"].sum())
    non_default_count = int(len(modeling_tables["train"]) - default_count)

    summary = {
        "phase": 1,
        "raw_tables": {name: {"rows": int(len(df))} for name, df in tables.items()},
        "validation": {
            "errors": validation.error_count,
            "warnings": validation.warning_count,
            "report_json": str(validation_json),
            "report_md": str(validation_md),
        },
        "payments_aggregation": {
            "input_rows": int(len(tables["payments"])),
            "output_rows": int(len(modeling_tables["payments_aggregated"])),
            "features": list(modeling_tables["payments_aggregated"].columns),
        },
        "modeling_tables": {
            "full_applicants_rows": int(len(modeling_tables["full_applicants"])),
            "train_rows": int(len(modeling_tables["train"])),
            "score_rows": int(len(modeling_tables["score"])),
            "train_columns": int(modeling_tables["train"].shape[1]),
        },
        "target": {
            "default_rate": round(default_rate, 4),
            "default_count": default_count,
            "non_default_count": non_default_count,
            "imbalance_ratio": round(non_default_count / max(default_count, 1), 2),
        },
        "artifacts": {
            "payments_aggregated": str(processed_dir / "payments_aggregated.parquet"),
            "full_applicants": str(processed_dir / "full_applicants.parquet"),
            "train_master": str(processed_dir / "train_master.parquet"),
            "score_master": str(processed_dir / "score_master.parquet"),
        },
    }

    return summary
