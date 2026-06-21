"""Aggregate transactional payments data to one row per applicant."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _max_consecutive_delinquencies(dpd_series: pd.Series) -> int:
    """Count the longest run of months with dpd > 0."""
    if dpd_series.empty:
        return 0

    is_delinquent = (dpd_series > 0).astype(int).to_numpy()
    max_run = current = 0
    for value in is_delinquent:
        if value:
            current += 1
            max_run = max(max_run, current)
        else:
            current = 0
    return max_run


def _dpd_trend_slope(group: pd.DataFrame) -> float:
    """Linear slope of DPD over months_on_book (positive = worsening)."""
    if len(group) < 2:
        return 0.0
    x = group["months_on_book"].to_numpy(dtype=float)
    y = group["dpd"].to_numpy(dtype=float)
    if np.allclose(x, x[0]):
        return 0.0
    slope, _ = np.polyfit(x, y, 1)
    return float(slope)


def _months_since_last_late(group: pd.DataFrame) -> float:
    """Months between the latest observation and the last late/delinquent payment."""
    if group.empty:
        return np.nan

    late_mask = group["status"].isin(["Late", "Delinquent"]) | (group["dpd"] > 0)
    if not late_mask.any():
        return float(group["months_on_book"].max())

    last_late_month = group.loc[late_mask, "months_on_book"].max()
    max_month = group["months_on_book"].max()
    return float(max_month - last_late_month)


def aggregate_payments(payments: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse payments.csv to applicant-level behavioral features.

    Each output row corresponds to one id and is safe to left-join without
    row multiplication.
    """
    payments = payments.sort_values(["id", "months_on_book"]).copy()
    late_mask = payments["status"].isin(["Late", "Delinquent"])

    grouped = payments.groupby("id", sort=False)

    aggregated = pd.DataFrame(
        {
            "pay_num_records": grouped.size(),
            "pay_max_months_on_book": grouped["months_on_book"].max(),
            "pay_avg_dpd": grouped["dpd"].mean(),
            "pay_max_dpd": grouped["dpd"].max(),
            "pay_std_dpd": grouped["dpd"].std().fillna(0.0),
            "pay_late_count": grouped.apply(lambda g: int(late_mask.loc[g.index].sum())),
            "pay_delinquent_count": grouped.apply(
                lambda g: int((g["status"] == "Delinquent").sum())
            ),
            "pay_on_time_pct": grouped.apply(
                lambda g: float((g["status"] == "On Time").mean())
            ),
            "pay_avg_payment_amount": grouped["payment_amount"].mean(),
            "pay_std_payment_amount": grouped["payment_amount"].std().fillna(0.0),
            "pay_max_consecutive_delinquencies": grouped["dpd"].apply(
                _max_consecutive_delinquencies
            ),
            "pay_dpd_trend_slope": grouped.apply(_dpd_trend_slope),
            "pay_months_since_last_late": grouped.apply(_months_since_last_late),
        }
    ).reset_index()

    aggregated["pay_late_frequency"] = (
        aggregated["pay_late_count"] / aggregated["pay_num_records"]
    )
    return aggregated
