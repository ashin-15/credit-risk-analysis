"""Exploratory data analysis on joined master tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from risk_analyzer.config import TARGET_COLUMN

sns.set_theme(style="whitegrid", palette="muted")

# Columns excluded from automated numeric EDA.
NON_FEATURE_COLUMNS = {TARGET_COLUMN, "id"}


def get_numeric_features(df: pd.DataFrame) -> list[str]:
    return [
        col
        for col in df.select_dtypes(include="number").columns
        if col not in NON_FEATURE_COLUMNS
    ]


def get_categorical_features(df: pd.DataFrame) -> list[str]:
    return list(df.select_dtypes(include=["object", "str", "string"]).columns)


def summarize_target(train: pd.DataFrame) -> dict[str, Any]:
    """Quantify class imbalance on the training target."""
    counts = train[TARGET_COLUMN].value_counts().sort_index()
    default_count = int(counts.get(1, 0))
    non_default_count = int(counts.get(0, 0))
    total = int(len(train))
    default_rate = default_count / total if total else 0.0

    return {
        "total": total,
        "default_count": default_count,
        "non_default_count": non_default_count,
        "default_rate": round(default_rate, 4),
        "imbalance_ratio": round(non_default_count / max(default_count, 1), 2),
    }


def plot_target_distribution(train: pd.DataFrame, output_path: Path) -> None:
    summary = summarize_target(train)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    counts = [summary["non_default_count"], summary["default_count"]]
    axes[0].bar(["Non-default (0)", "Default (1)"], counts, color=["#4c78a8", "#e45756"])
    axes[0].set_title("Target Class Counts")
    axes[0].set_ylabel("Applicants")

    axes[1].pie(
        counts,
        labels=["Non-default", "Default"],
        autopct="%1.1f%%",
        colors=["#4c78a8", "#e45756"],
        startangle=90,
    )
    axes[1].set_title(f"Default Rate: {summary['default_rate']:.2%}")

    fig.suptitle(
        f"Class Imbalance — ratio {summary['imbalance_ratio']}:1 (non-default:default)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_numeric_univariate(
    train: pd.DataFrame,
    output_dir: Path,
    features: list[str] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    features = features or get_numeric_features(train)

    for col in features:
        series = train[col].dropna()
        if series.empty:
            continue

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].hist(series, bins=30, color="#4c78a8", edgecolor="white")
        axes[0].set_title(f"{col} — Histogram")
        axes[0].set_xlabel(col)

        sns.kdeplot(series, ax=axes[1], fill=True, color="#72b7b2")
        axes[1].set_title(f"{col} — KDE")

        fig.tight_layout()
        fig.savefig(output_dir / f"univariate_{col}.png", dpi=100, bbox_inches="tight")
        plt.close(fig)


def default_rate_by_category(
    train: pd.DataFrame,
    column: str,
    min_count: int = 20,
) -> pd.DataFrame:
    grouped = (
        train.groupby(column, dropna=False)[TARGET_COLUMN]
        .agg(count="count", default_rate="mean")
        .reset_index()
    )
    grouped = grouped[grouped["count"] >= min_count].sort_values(
        "default_rate", ascending=False
    )
    grouped["default_rate"] = grouped["default_rate"].round(4)
    return grouped


def plot_categorical_bivariate(
    train: pd.DataFrame,
    output_dir: Path,
    features: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    features = features or get_categorical_features(train)
    tables: dict[str, pd.DataFrame] = {}

    for col in features:
        table = default_rate_by_category(train, col)
        if table.empty:
            continue
        tables[col] = table

        fig, ax = plt.subplots(figsize=(8, max(4, 0.4 * len(table))))
        sns.barplot(
            data=table,
            y=col,
            x="default_rate",
            hue=col,
            dodge=False,
            legend=False,
            ax=ax,
            palette="Reds_r",
        )
        ax.set_xlabel("Default Rate")
        ax.set_title(f"Default Rate by {col}")
        ax.set_xlim(0, min(1.0, table["default_rate"].max() * 1.3))
        fig.tight_layout()
        fig.savefig(output_dir / f"bivariate_{col}.png", dpi=100, bbox_inches="tight")
        plt.close(fig)

    return tables


def _binned_default_rate(train: pd.DataFrame, column: str, bins: int = 5) -> pd.DataFrame:
    binned = train[[column, TARGET_COLUMN]].dropna().copy()
    binned["band"] = pd.qcut(binned[column], q=bins, duplicates="drop")
    return (
        binned.groupby("band", observed=True)[TARGET_COLUMN]
        .agg(count="count", default_rate="mean")
        .reset_index()
        .sort_values("default_rate", ascending=False)
    )


def plot_numeric_bivariate(
    train: pd.DataFrame,
    output_dir: Path,
    key_features: list[str],
) -> dict[str, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    tables: dict[str, pd.DataFrame] = {}

    for col in key_features:
        if col not in train.columns:
            continue
        table = _binned_default_rate(train, col)
        tables[col] = table

        fig, ax = plt.subplots(figsize=(9, 4))
        labels = [str(band) for band in table["band"]]
        ax.bar(range(len(table)), table["default_rate"], color="#e45756")
        ax.set_xticks(range(len(table)))
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_ylabel("Default Rate")
        ax.set_title(f"Default Rate by {col} Quintile")
        fig.tight_layout()
        fig.savefig(output_dir / f"bivariate_band_{col}.png", dpi=100, bbox_inches="tight")
        plt.close(fig)

    return tables


def plot_correlation_heatmap(train: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    numeric = train[get_numeric_features(train)]
    corr = numeric.corr(numeric_only=True)

    high_corr_pairs = []
    cols = corr.columns.tolist()
    for i, col_a in enumerate(cols):
        for col_b in cols[i + 1 :]:
            value = corr.loc[col_a, col_b]
            if abs(value) > 0.90:
                high_corr_pairs.append(
                    {"feature_a": col_a, "feature_b": col_b, "correlation": round(value, 4)}
                )

    fig, ax = plt.subplots(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.7},
        ax=ax,
    )
    ax.set_title("Numeric Feature Correlation Matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

    return pd.DataFrame(high_corr_pairs)


def identify_risk_factors(
    train: pd.DataFrame,
    categorical_tables: dict[str, pd.DataFrame],
    binned_tables: dict[str, pd.DataFrame],
) -> list[dict[str, Any]]:
    """
    Rank apparent pre-modeling risk drivers by target association.

    Uses absolute Pearson correlation for numeric features and default-rate
    spread for categorical / binned features.
    """
    overall_rate = train[TARGET_COLUMN].mean()
    factors: list[dict[str, Any]] = []

    for col in get_numeric_features(train):
        valid = train[[col, TARGET_COLUMN]].dropna()
        if len(valid) < 30:
            continue
        corr = valid[col].corr(valid[TARGET_COLUMN])
        if pd.isna(corr):
            continue
        factors.append(
            {
                "feature": col,
                "type": "numeric",
                "signal": round(abs(corr), 4),
                "direction": "higher_risk_with_higher_value" if corr > 0 else "higher_risk_with_lower_value",
                "metric": "abs_pearson_corr",
            }
        )

    for col, table in categorical_tables.items():
        spread = float(table["default_rate"].max() - table["default_rate"].min())
        top = table.iloc[0]
        factors.append(
            {
                "feature": col,
                "type": "categorical",
                "signal": round(spread, 4),
                "top_risk_category": str(top[col]),
                "top_category_default_rate": float(top["default_rate"]),
                "overall_default_rate": round(overall_rate, 4),
                "metric": "default_rate_spread",
            }
        )

    for col, table in binned_tables.items():
        spread = float(table["default_rate"].max() - table["default_rate"].min())
        factors.append(
            {
                "feature": col,
                "type": "binned_numeric",
                "signal": round(spread, 4),
                "metric": "quintile_default_rate_spread",
            }
        )

    factors.sort(key=lambda item: item["signal"], reverse=True)
    return factors[:15]
