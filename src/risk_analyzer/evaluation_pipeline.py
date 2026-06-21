"""Orchestration pipeline for Phase 6 (Evaluation & Thresholding)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from risk_analyzer.config import ARTIFACTS_DIR, RANDOM_STATE
from risk_analyzer.evaluation import analyze_segments, assign_risk_bands, optimize_thresholds

EVAL_DIR = ARTIFACTS_DIR / "evaluation"


def combine_model_comparisons() -> pd.DataFrame:
    """Combine Phase 4 and Phase 5 comparison tables."""
    baseline_path = ARTIFACTS_DIR / "models" / "baseline_comparison.csv"
    advanced_path = ARTIFACTS_DIR / "models" / "advanced" / "advanced_comparison.csv"
    
    dfs = []
    if baseline_path.exists():
        dfs.append(pd.read_csv(baseline_path))
    if advanced_path.exists():
        dfs.append(pd.read_csv(advanced_path))
        
    if not dfs:
        raise FileNotFoundError("Model comparison CSVs not found.")
        
    combined = pd.concat(dfs, ignore_index=True)
    combined.to_csv(EVAL_DIR / "model_comparison.csv", index=False)
    
    with open(EVAL_DIR / "model_comparison.md", "w") as f:
        f.write("# Model Comparison Table\n\n")
        f.write(combined.to_markdown(index=False))
        
    return combined


def select_best_model(df: pd.DataFrame) -> str:
    """Select best model using AUC-ROC + PR-AUC constraint."""
    auc_col = "auc_roc_mean"
    pr_col = "pr_auc_mean"
    
    best_pr = df[pr_col].max()
    threshold_pr = best_pr - 0.02
    
    eligible = df[df[pr_col] >= threshold_pr]
    best_model = eligible.loc[eligible[auc_col].idxmax()]["model"]
    return str(best_model)


def run_phase6() -> None:
    print("Starting Phase 6: Evaluation & Thresholding")
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Model Comparison Table
    print("Combining model comparison tables...")
    comparison_df = combine_model_comparisons()
    best_model_name = select_best_model(comparison_df)
    print(f"Model Selection Rule applied. Best Model: {best_model_name}")
    
    # 2. Load Data and Model
    print("Loading data and model...")
    train_master = pd.read_parquet(ARTIFACTS_DIR / "processed" / "train_master.parquet")
    train_features = pd.read_parquet(ARTIFACTS_DIR / "features" / "train_features.parquet")
    
    with open(ARTIFACTS_DIR / "models" / "advanced" / "final_model_config.json") as f:
        config = json.load(f)
    feature_cols = config["feature_columns"]
    
    X = train_features[feature_cols]
    y_true = train_features["default_12m"].to_numpy()
    
    model = joblib.load(ARTIFACTS_DIR / "models" / "advanced" / "final_model.joblib")
    y_prob = model.predict_proba(X)[:, 1]
    
    # 3. Threshold Optimization
    print("Optimizing thresholds (Cost assumes FN=10*FP)...")
    thresholds = optimize_thresholds(y_true, y_prob, fn_cost=10.0, fp_cost=1.0)
    with open(EVAL_DIR / "threshold_analysis.json", "w") as f:
        json.dump(thresholds, f, indent=2)
    
    # Using KS threshold for segmentation
    chosen_threshold = thresholds["max_ks"]["threshold"]
    print(f"Using Max KS threshold ({chosen_threshold:.4f}) for segment analysis")
    
    # 4. Segment Analysis
    print("Performing segment analysis...")
    segment_df = analyze_segments(train_master, y_true, y_prob, chosen_threshold)
    segment_df.to_csv(EVAL_DIR / "segment_analysis.csv", index=False)
    with open(EVAL_DIR / "segment_analysis.md", "w") as f:
        f.write("# Segment Analysis\n\n")
        f.write(segment_df.to_markdown(index=False))
        
    # 5. Risk Bands
    print("Assigning risk bands...")
    risk_bands_df = assign_risk_bands(train_master, y_prob)
    risk_bands_df.to_csv(EVAL_DIR / "risk_band_report.csv", index=False)
    with open(EVAL_DIR / "risk_band_report.md", "w") as f:
        f.write("# Risk Band Report\n\n")
        f.write(risk_bands_df.to_markdown(index=False))
        
    print("Phase 6 complete. Artifacts saved to artifacts/evaluation/")


if __name__ == "__main__":
    run_phase6()
