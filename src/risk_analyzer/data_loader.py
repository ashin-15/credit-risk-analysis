"""Load raw CSV data sources."""

from __future__ import annotations

import pandas as pd

from risk_analyzer.config import DATA_DIR, DATA_FILES


def load_raw_tables(data_dir=DATA_DIR) -> dict[str, pd.DataFrame]:
    """Load all seven source tables into a name-keyed dictionary."""
    tables: dict[str, pd.DataFrame] = {}
    for name, filename in DATA_FILES.items():
        tables[name] = pd.read_csv(data_dir / filename)
    return tables


def profile_table(df: pd.DataFrame, name: str) -> dict:
    """Return a lightweight profile summary for one table."""
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    object_cols = df.select_dtypes(include="object").columns.tolist()

    missing = df.isna().sum()
    missing_pct = (missing / len(df) * 100).round(2)

    profile = {
        "name": name,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicate_ids": int(df["id"].duplicated().sum())
        if name != "payments" and "id" in df.columns
        else None,
        "missing_values": {
            col: {"count": int(missing[col]), "pct": float(missing_pct[col])}
            for col in df.columns
            if missing[col] > 0
        },
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "numeric_summary": df[numeric_cols].describe().round(4).to_dict()
        if numeric_cols
        else {},
        "categorical_cardinality": {
            col: int(df[col].nunique()) for col in object_cols
        },
    }
    return profile
