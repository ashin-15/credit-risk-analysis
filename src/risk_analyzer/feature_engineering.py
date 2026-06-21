"""Derived feature construction from joined master tables."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    result = numerator / denominator.replace(0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan)


def create_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build PRD feature families: ratios, bureau, loan, card, and behavioral composites.

    Operates row-wise on already-joined applicant data. Does not use the target.
    """
    out = df.copy()

    # --- Ratio features ---
    out["debt_to_income"] = _safe_divide(out["total_debt"], out["annual_income"])
    out["loan_to_income"] = _safe_divide(out["loan_amount"], out["annual_income"])
    out["repayment_ratio"] = _safe_divide(
        out["total_repaid_amount"], out["total_loan_amount"]
    )

    # --- Bureau features ---
    out["open_account_ratio"] = _safe_divide(
        out["num_of_open_accounts"], out["num_of_accounts"]
    )
    out["delinquency_rate"] = _safe_divide(
        out["delinquent_accounts"], out["num_of_accounts"]
    )
    out["debt_per_account"] = _safe_divide(out["total_debt"], out["num_of_accounts"])

    # --- Loan features ---
    # Estimated EMI: simple principal / term proxy (no rate in dataset).
    out["estimated_emi"] = _safe_divide(out["loan_amount"], out["loan_term"])
    out["loan_burden_ratio"] = out["loan_to_income"]
    out["historical_default_frequency"] = _safe_divide(
        out["num_defaults"], out["num_loans"]
    )

    # --- Credit card features ---
    out["available_credit"] = out["credit_limit"] * (1 - out["utilization_ratio"])
    out["late_payment_rate"] = _safe_divide(out["late_payments"], out["num_cards"])
    out["utilization_volatility"] = out["max_utilization_ratio"] - out["utilization_ratio"]

    # --- Behavioral composites (from payment aggregates) ---
    out["payment_consistency"] = 1 / (1 + out["pay_std_dpd"].fillna(0))
    out["delinquency_trend"] = out["pay_dpd_trend_slope"]
    out["months_since_last_delinquency"] = out["pay_months_since_last_late"]

    # --- Aggregation-style totals ---
    out["total_accounts"] = out["num_of_accounts"] + out["num_cards"]
    out["total_prior_defaults"] = out["num_defaults"]

    return out
