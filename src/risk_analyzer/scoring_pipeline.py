"""Orchestration pipeline for Phase 8 (Scoring)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from risk_analyzer.config import ARTIFACTS_DIR

OUTPUTS_DIR = Path("outputs")


def run_phase8() -> None:
    print("Starting Phase 8: Scoring")
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    
    print("Loading model and features...")
    model = joblib.load(ARTIFACTS_DIR / "models" / "advanced" / "final_model.joblib")
    with open(ARTIFACTS_DIR / "models" / "advanced" / "final_model_config.json") as f:
        config = json.load(f)
    feature_cols = config["feature_columns"]
    
    score_features = pd.read_parquet(ARTIFACTS_DIR / "features" / "score_features.parquet")
    X_score = score_features[feature_cols]
    
    print("Generating predictions...")
    y_prob = model.predict_proba(X_score)[:, 1]
    
    submission = pd.DataFrame({
        "id": score_features["id"],
        "default_probability": y_prob
    })
    
    out_path = OUTPUTS_DIR / "submission.csv"
    submission.to_csv(out_path, index=False)
    
    print(f"Scoring complete. Output saved to {out_path}")
    print(f"Total scored: {len(submission)}")


if __name__ == "__main__":
    run_phase8()
