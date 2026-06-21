"""Evaluation and business metrics module for Phase 6."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ks(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    good = y_prob[y_true == 0]
    bad = y_prob[y_true == 1]
    if len(good) == 0 or len(bad) == 0:
        return 0.0

    thresholds = np.sort(np.unique(y_prob))
    good_cdf = np.searchsorted(np.sort(good), thresholds, side="right") / len(good)
    bad_cdf = np.searchsorted(np.sort(bad), thresholds, side="right") / len(bad)
    return float(np.max(np.abs(good_cdf - bad_cdf)))


def optimize_thresholds(
    y_true: np.ndarray, y_prob: np.ndarray, fn_cost: float = 10.0, fp_cost: float = 1.0
) -> dict[str, dict[str, float]]:
    thresholds = np.linspace(0.01, 0.99, 99)
    best_ks = {"threshold": 0.5, "score": -1.0}
    best_f1 = {"threshold": 0.5, "score": -1.0}
    best_cost = {"threshold": 0.5, "score": float("inf")}

    for th in thresholds:
        y_pred = (y_prob >= th).astype(int)
        
        # F1
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1["score"]:
            best_f1["score"] = float(f1)
            best_f1["threshold"] = float(th)

        # Cost
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        cost = fn * fn_cost + fp * fp_cost
        if cost < best_cost["score"]:
            best_cost["score"] = float(cost)
            best_cost["threshold"] = float(th)

    # KS Threshold
    good = y_prob[y_true == 0]
    bad = y_prob[y_true == 1]
    sorted_probs = np.sort(np.unique(y_prob))
    if len(good) > 0 and len(bad) > 0:
        good_cdf = np.searchsorted(np.sort(good), sorted_probs, side="right") / len(good)
        bad_cdf = np.searchsorted(np.sort(bad), sorted_probs, side="right") / len(bad)
        ks_diffs = np.abs(good_cdf - bad_cdf)
        max_ks_idx = np.argmax(ks_diffs)
        best_ks["score"] = float(ks_diffs[max_ks_idx])
        best_ks["threshold"] = float(sorted_probs[max_ks_idx])

    return {
        "max_ks": best_ks,
        "f1_optimal": best_f1,
        "cost_optimal": best_cost,
    }


def analyze_segments(
    df_raw: pd.DataFrame, y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> pd.DataFrame:
    df = df_raw.copy()
    df["y_true"] = y_true
    df["y_prob"] = y_prob
    df["y_pred"] = (y_prob >= threshold).astype(int)

    # Create segments
    df["income_band"] = pd.qcut(df["annual_income"], q=4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates='drop')
    df["bureau_score_band"] = pd.qcut(df["bureau_score"], q=4, labels=["Poor", "Fair", "Good", "Excellent"], duplicates='drop')

    segments_to_analyze = [
        ("Income Band", "income_band"),
        ("Employment Type", "employment_type"),
        ("Loan Purpose", "purpose"),
        ("Bureau Score Band", "bureau_score_band"),
    ]

    results = []
    for seg_name, col_name in segments_to_analyze:
        for val in df[col_name].dropna().unique():
            mask = df[col_name] == val
            sub_y_true = df.loc[mask, "y_true"]
            sub_y_prob = df.loc[mask, "y_prob"]
            sub_y_pred = df.loc[mask, "y_pred"]
            
            if len(sub_y_true.unique()) > 1:
                auc = float(roc_auc_score(sub_y_true, sub_y_prob))
            else:
                auc = np.nan
            
            rec = float(recall_score(sub_y_true, sub_y_pred, zero_division=0))
            prec = float(precision_score(sub_y_true, sub_y_pred, zero_division=0))

            results.append({
                "Segment Type": seg_name,
                "Segment Value": val,
                "Count": int(mask.sum()),
                "Default Rate": float(sub_y_true.mean()),
                "AUC-ROC": auc,
                "Recall": rec,
                "Precision": prec,
            })
            
    return pd.DataFrame(results).sort_values(["Segment Type", "Segment Value"])


def assign_risk_bands(df_raw: pd.DataFrame, y_prob: np.ndarray) -> pd.DataFrame:
    df = df_raw.copy()
    df["y_prob"] = y_prob
    
    conditions = [
        df["y_prob"] <= 0.10,
        df["y_prob"] <= 0.30,
        df["y_prob"] <= 0.50,
        df["y_prob"] <= 0.70,
        df["y_prob"] > 0.70,
    ]
    choices = ["Very Low", "Low", "Medium", "High", "Very High"]
    df["risk_band"] = np.select(conditions, choices, default="Unknown")
    
    df["risk_band"] = pd.Categorical(df["risk_band"], categories=choices, ordered=True)

    summary = df.groupby("risk_band", observed=False).agg(
        Count=("id", "count"),
        Default_Rate=("default_12m", "mean"),
        Avg_Bureau_Score=("bureau_score", "mean"),
        Avg_Total_Debt=("total_debt", "mean"),
    ).reset_index()
    
    return summary
