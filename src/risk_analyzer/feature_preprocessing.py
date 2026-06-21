"""Train-fitted preprocessing: imputation, winsorization, encoding, log transforms."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from risk_analyzer.config import (
    FREQUENCY_ENCODE_COLUMNS,
    LOG_TRANSFORM_COLUMNS,
    LOW_CARDINALITY_CATEGORICALS,
    ORDINAL_CATEGORICALS,
    WINSORIZE_COLUMNS,
)


@dataclass
class PreprocessorState:
    numeric_medians: dict[str, float] = field(default_factory=dict)
    winsor_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    frequency_maps: dict[str, dict[str, float]] = field(default_factory=dict)
    ordinal_maps: dict[str, dict[str, int]] = field(default_factory=dict)
    one_hot_columns: list[str] = field(default_factory=list)
    categorical_fill: str = "Unknown"


class FeaturePreprocessor:
    """Fit on training data only; transform train and score identically."""

    def __init__(self) -> None:
        self.state = PreprocessorState()

    def fit(self, train: pd.DataFrame, feature_columns: list[str]) -> "FeaturePreprocessor":
        numeric_cols = [
            col
            for col in feature_columns
            if col in train.columns and pd.api.types.is_numeric_dtype(train[col])
        ]

        for col in numeric_cols:
            self.state.numeric_medians[col] = float(train[col].median())

        for col in WINSORIZE_COLUMNS:
            if col in train.columns:
                low = float(train[col].quantile(0.01))
                high = float(train[col].quantile(0.99))
                self.state.winsor_bounds[col] = (low, high)

        for col in FREQUENCY_ENCODE_COLUMNS:
            if col in train.columns:
                freq = train[col].fillna(self.state.categorical_fill).value_counts(normalize=True)
                self.state.frequency_maps[col] = freq.to_dict()

        for col, order in ORDINAL_CATEGORICALS.items():
            if col in train.columns:
                self.state.ordinal_maps[col] = {cat: idx for idx, cat in enumerate(order)}

        self.state.one_hot_columns = [
            col for col in LOW_CARDINALITY_CATEGORICALS if col in train.columns
        ]
        return self

    def transform(self, df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
        data = df[feature_columns].copy()

        for col in self.state.one_hot_columns + list(ORDINAL_CATEGORICALS) + FREQUENCY_ENCODE_COLUMNS:
            if col in data.columns:
                data[col] = data[col].fillna(self.state.categorical_fill).astype(str)

        for col, median in self.state.numeric_medians.items():
            if col in data.columns:
                data[col] = data[col].fillna(median)

        for col, (low, high) in self.state.winsor_bounds.items():
            if col in data.columns:
                data[col] = data[col].clip(lower=low, upper=high)

        for col in LOG_TRANSFORM_COLUMNS:
            if col in data.columns:
                data[f"log_{col}"] = np.log1p(data[col].clip(lower=0))

        for col, mapping in self.state.ordinal_maps.items():
            if col in data.columns:
                unknown = len(mapping)
                data[f"ord_{col}"] = data[col].map(mapping).fillna(unknown).astype(int)

        for col, mapping in self.state.frequency_maps.items():
            if col in data.columns:
                fallback = float(np.mean(list(mapping.values()))) if mapping else 0.0
                data[f"freq_{col}"] = data[col].map(mapping).fillna(fallback)

        for col in self.state.one_hot_columns:
            if col not in data.columns:
                continue
            dummies = pd.get_dummies(data[col], prefix=col, dtype=int)
            data = pd.concat([data.drop(columns=[col]), dummies], axis=1)

        for col in list(ORDINAL_CATEGORICALS) + FREQUENCY_ENCODE_COLUMNS:
            if col in data.columns:
                data = data.drop(columns=[col])

        return data

    def to_dict(self) -> dict[str, Any]:
        return {
            "numeric_medians": self.state.numeric_medians,
            "winsor_bounds": {k: list(v) for k, v in self.state.winsor_bounds.items()},
            "frequency_maps": self.state.frequency_maps,
            "ordinal_maps": self.state.ordinal_maps,
            "one_hot_columns": self.state.one_hot_columns,
            "categorical_fill": self.state.categorical_fill,
        }
