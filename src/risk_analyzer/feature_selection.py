"""Feature selection: variance, correlation, and redundancy removal."""

from __future__ import annotations

import numpy as np
import pandas as pd


def remove_redundant_columns(
    df: pd.DataFrame,
    columns_to_drop: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    existing = [col for col in columns_to_drop if col in df.columns]
    return df.drop(columns=existing), existing


def remove_constant_features(
    df: pd.DataFrame,
    threshold: float = 0.0,
) -> tuple[pd.DataFrame, list[str]]:
    dropped = []
    for col in df.select_dtypes(include="number").columns:
        if df[col].nunique(dropna=False) <= 1:
            dropped.append(col)
        elif df[col].std(skipna=True) <= threshold:
            dropped.append(col)
    return df.drop(columns=dropped), dropped


def remove_correlated_features(
    df: pd.DataFrame,
    threshold: float = 0.90,
) -> tuple[pd.DataFrame, list[str]]:
    numeric = df.select_dtypes(include="number")
    if numeric.shape[1] < 2:
        return df, []

    corr = numeric.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop: list[str] = []

    for col in upper.columns:
        correlated = upper[col][upper[col] > threshold].index.tolist()
        for partner in correlated:
            if partner not in to_drop and col not in to_drop:
                to_drop.append(partner)

    return df.drop(columns=to_drop), to_drop
