"""Orchestration pipeline for Phase 7 (Interpretation)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from risk_analyzer.config import ARTIFACTS_DIR
from risk_analyzer.interpretation import (
    compute_averaged_shap_values,
    cross_check_features,
    generate_global_shap_plots,
    generate_local_shap_plots,
)

SHAP_DIR = ARTIFACTS_DIR / "shap_plots"


def run_phase7() -> None:
    print("Starting Phase 7: Interpretation")
    
    # Load Model
    print("Loading model and features...")
    model = joblib.load(ARTIFACTS_DIR / "models" / "advanced" / "final_model.joblib")
    with open(ARTIFACTS_DIR / "models" / "advanced" / "final_model_config.json") as f:
        config = json.load(f)
    feature_cols = config["feature_columns"]
    
    train_features = pd.read_parquet(ARTIFACTS_DIR / "features" / "train_features.parquet")
    X = train_features[feature_cols]
    
    # Load EDA Risk Factors
    with open(ARTIFACTS_DIR / "eda" / "risk_factors.json") as f:
        eda_risk_factors = json.load(f)
    
    # Compute Averaged SHAP
    print("Computing averaged SHAP values across calibrated ensemble...")
    explanation = compute_averaged_shap_values(model, X)
    
    # Global Plots
    print("Generating global SHAP plots...")
    generate_global_shap_plots(explanation, SHAP_DIR)
    
    # Cross Check
    print("Performing feature cross-check...")
    cross_check_features(explanation, eda_risk_factors, SHAP_DIR / "cross_check_report.md")
    
    # Identify Very High Risk Applicants for Local Plots
    print("Generating local SHAP plots for top high-risk applicants...")
    y_prob = model.predict_proba(X)[:, 1]
    
    # Add probability back to features DataFrame for sorting
    train_features_with_prob = train_features.copy()
    train_features_with_prob["prob"] = y_prob
    
    high_risk = train_features_with_prob[train_features_with_prob["prob"] > 0.70].sort_values("prob", ascending=False).head(5)
    
    if len(high_risk) == 0:
        print("No applicants found with prob > 0.70. Taking top 5 highest probability applicants.")
        high_risk = train_features_with_prob.sort_values("prob", ascending=False).head(5)
        
    applicant_ids = high_risk["id"].tolist()
    # The index in the DataFrame corresponds to the row index in X and explanation
    indices = high_risk.index.tolist()
    
    explanation_subset = explanation[indices]
    generate_local_shap_plots(explanation_subset, applicant_ids, SHAP_DIR)
    
    print("Phase 7 complete. Artifacts saved to artifacts/shap_plots/")


if __name__ == "__main__":
    run_phase7()
