"""Train vs test distribution drift analysis (PSI and KS)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ks_2samp

from risk_analyzer.eda_analysis import get_numeric_features

# PRD-mandated drift features.
KEY_DRIFT_FEATURES = [
    "annual_income",
    "loan_amount",
    "bureau_score",
    "total_debt",
]

PSI_THRESHOLDS = {
    "stable": 0.10,
    "moderate": 0.25,
}


def _psi_bucket_counts(
    expected: pd.Series,
    actual: pd.Series,
    bins: int = 10,
) -> float:
    """Population Stability Index between two numeric distributions."""
    expected = expected.dropna()
    actual = actual.dropna()
    if expected.empty or actual.empty:
        return float("nan")

    breakpoints = np.unique(np.percentile(expected, np.linspace(0, 100, bins + 1)))
    if len(breakpoints) < 2:
        return 0.0

    expected_counts = pd.cut(expected, bins=breakpoints, include_lowest=True).value_counts(
        normalize=True
    )
    actual_counts = pd.cut(actual, bins=breakpoints, include_lowest=True).value_counts(
        normalize=True
    )

    all_bins = expected_counts.index.union(actual_counts.index)
    expected_pct = expected_counts.reindex(all_bins, fill_value=0.0001)
    actual_pct = actual_counts.reindex(all_bins, fill_value=0.0001)

    psi = ((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)).sum()
    return float(psi)


def _psi_status(psi: float) -> str:
    if pd.isna(psi):
        return "unknown"
    if psi < PSI_THRESHOLDS["stable"]:
        return "stable"
    if psi < PSI_THRESHOLDS["moderate"]:
        return "moderate_drift"
    return "significant_drift"


def compute_psi_table(
    train: pd.DataFrame,
    score: pd.DataFrame,
    features: list[str] | None = None,
) -> pd.DataFrame:
    features = features or get_numeric_features(train)
    rows = []

    for col in features:
        if col not in score.columns:
            continue
        psi = _psi_bucket_counts(train[col], score[col])
        rows.append(
            {
                "feature": col,
                "psi": round(psi, 4),
                "status": _psi_status(psi),
            }
        )

    table = pd.DataFrame(rows).sort_values("psi", ascending=False)
    return table


def compute_ks_table(
    train: pd.DataFrame,
    score: pd.DataFrame,
    features: list[str] | None = None,
) -> pd.DataFrame:
    features = features or KEY_DRIFT_FEATURES
    rows = []

    for col in features:
        if col not in train.columns or col not in score.columns:
            continue
        train_vals = train[col].dropna()
        score_vals = score[col].dropna()
        if train_vals.empty or score_vals.empty:
            continue

        statistic, p_value = ks_2samp(train_vals, score_vals)
        rows.append(
            {
                "feature": col,
                "ks_statistic": round(float(statistic), 4),
                "p_value": round(float(p_value), 6),
                "significant_5pct": bool(p_value < 0.05),
            }
        )

    return pd.DataFrame(rows).sort_values("ks_statistic", ascending=False)


def plot_train_test_kde(
    train: pd.DataFrame,
    score: pd.DataFrame,
    feature: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.kdeplot(train[feature].dropna(), ax=ax, label="Train", fill=True, alpha=0.35)
    sns.kdeplot(score[feature].dropna(), ax=ax, label="Test", fill=True, alpha=0.35)
    ax.set_title(f"Train vs Test — {feature}")
    ax.set_xlabel(feature)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def plot_key_drift_features(
    train: pd.DataFrame,
    score: pd.DataFrame,
    output_dir: Path,
    features: list[str] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for col in features or KEY_DRIFT_FEATURES:
        if col in train.columns and col in score.columns:
            plot_train_test_kde(train, score, col, output_dir / f"kde_{col}.png")


def summarize_drift(
    psi_table: pd.DataFrame,
    ks_table: pd.DataFrame,
) -> dict[str, Any]:
    return {
        "psi_flagged_features": psi_table[
            psi_table["status"].isin(["moderate_drift", "significant_drift"])
        ]["feature"].tolist(),
        "psi_significant_features": psi_table[
            psi_table["status"] == "significant_drift"
        ]["feature"].tolist(),
        "ks_significant_features": ks_table.loc[
            ks_table["significant_5pct"], "feature"
        ].tolist(),
        "top_psi": psi_table.head(5).to_dict(orient="records"),
        "key_ks": ks_table.to_dict(orient="records"),
    }


def write_drift_report_markdown(
    psi_table: pd.DataFrame,
    ks_table: pd.DataFrame,
    summary: dict[str, Any],
    output_path: Path,
) -> None:
    lines = [
        "# Train vs Test Drift Report — Phase 2",
        "",
        "## PSI Summary",
        "",
        f"- Features with moderate/significant drift: **{len(summary['psi_flagged_features'])}**",
        f"- Features with significant drift (PSI ≥ 0.25): **{len(summary['psi_significant_features'])}**",
        "",
        "### Top PSI Features",
        "",
        "| Feature | PSI | Status |",
        "|---------|-----|--------|",
    ]

    for row in summary["top_psi"]:
        lines.append(f"| {row['feature']} | {row['psi']} | {row['status']} |")

    lines.extend(
        [
            "",
            "## KS Tests (Key Features)",
            "",
            "| Feature | KS Statistic | p-value | Significant (5%) |",
            "|---------|--------------|---------|------------------|",
        ]
    )

    for _, row in ks_table.iterrows():
        lines.append(
            f"| {row['feature']} | {row['ks_statistic']} | {row['p_value']} | "
            f"{'Yes' if row['significant_5pct'] else 'No'} |"
        )

    if summary["psi_flagged_features"]:
        lines.extend(["", "## Flagged Features", ""])
        for feature in summary["psi_flagged_features"]:
            lines.append(f"- `{feature}`")

    output_path.write_text("\n".join(lines), encoding="utf-8")
