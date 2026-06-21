"""Model interpretation module using SHAP for Phase 7."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


def compute_averaged_shap_values(calibrated_model: Any, X: pd.DataFrame) -> shap.Explanation:
    """Compute and average SHAP values across all base estimators in the calibrated ensemble."""
    explanations = []
    
    for clf in calibrated_model.calibrated_classifiers_:
        estimator = clf.estimator
        explainer = shap.TreeExplainer(estimator)
        # Using check_additivity=False for CatBoost as probability transformations can sometimes cause small precision issues
        explanation = explainer(X, check_additivity=False)
        explanations.append(explanation)
        
    avg_values = np.mean([e.values for e in explanations], axis=0)
    avg_base_values = np.mean([e.base_values for e in explanations], axis=0)
    
    if len(avg_values.shape) == 3:
        avg_values = avg_values[:, :, 1]
        
    if len(avg_base_values.shape) == 2:
        avg_base_values = avg_base_values[:, 1]
    elif len(avg_base_values.shape) == 1 and len(avg_values.shape) == 2:
        # standard 1D base values
        pass
        
    return shap.Explanation(
        values=avg_values,
        base_values=avg_base_values,
        data=X.to_numpy(),
        feature_names=list(X.columns)
    )


def generate_global_shap_plots(explanation: shap.Explanation, output_dir: Path) -> None:
    """Generate and save global summary and bar SHAP plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Summary Plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(explanation, show=False)
    plt.tight_layout()
    plt.savefig(output_dir / "global_summary.png", bbox_inches='tight', dpi=300)
    plt.close()

    # Bar Plot
    plt.figure(figsize=(10, 8))
    shap.plots.bar(explanation, show=False)
    plt.tight_layout()
    plt.savefig(output_dir / "global_bar.png", bbox_inches='tight', dpi=300)
    plt.close()


def generate_local_shap_plots(explanation_subset: shap.Explanation, applicant_ids: list, output_dir: Path) -> None:
    """Generate and save local waterfall plots for specific applicants."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for i, app_id in enumerate(applicant_ids):
        plt.figure(figsize=(10, 8))
        shap.plots.waterfall(explanation_subset[i], show=False)
        plt.tight_layout()
        plt.savefig(output_dir / f"local_applicant_{app_id}.png", bbox_inches='tight', dpi=300)
        plt.close()


def cross_check_features(explanation: shap.Explanation, eda_risk_factors: list[dict], output_path: Path) -> None:
    """Compare top SHAP features against EDA bivariate findings."""
    shap_vals = explanation.values
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    feature_names = explanation.feature_names
    
    shap_importance = sorted(zip(feature_names, mean_abs_shap), key=lambda x: x[1], reverse=True)
    top_10_shap = [f[0] for f in shap_importance[:10]]
    top_10_eda = [f["feature"] for f in eda_risk_factors[:10]]
    
    intersection = set(top_10_shap).intersection(set(top_10_eda))
    shap_only = set(top_10_shap) - set(top_10_eda)
    eda_only = set(top_10_eda) - set(top_10_shap)
    
    report = [
        "# Feature Importance Cross-Check (SHAP vs EDA)",
        "",
        "## Top 10 Features by SHAP (Non-Linear, Interactive)",
        *[f"- {f}" for f in top_10_shap],
        "",
        "## Top 10 Features by EDA (Linear Correlation)",
        *[f"- {f}" for f in top_10_eda],
        "",
        "## Analysis",
        f"- **Overlapping Features ({len(intersection)}):** {', '.join(intersection) if intersection else 'None'}",
        f"- **SHAP-Only Features ({len(shap_only)}):** {', '.join(shap_only) if shap_only else 'None'}",
        f"- **EDA-Only Features ({len(eda_only)}):** {', '.join(eda_only) if eda_only else 'None'}",
        "",
        "**Discrepancy Investigation:**",
        "Features present only in SHAP likely capture important non-linear relationships or interactions with other features that a simple Pearson correlation misses. Features present only in EDA might be highly correlated with the target linearly but are redundant with other stronger predictors in the tree model (e.g., highly correlated features might split the SHAP importance, dropping both out of the top 10)."
    ]
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(report))
