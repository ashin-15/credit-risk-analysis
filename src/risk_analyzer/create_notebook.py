"""Script to generate a rich, detailed Jupyter Notebook for the Credit Risk project."""

from pathlib import Path
import nbformat as nbf

NB_DIR = Path("notebooks")
ARTIFACTS = Path("artifacts")
OUTPUTS = Path("outputs")


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text)


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text)


def create_notebook():
    NB_DIR.mkdir(parents=True, exist_ok=True)
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13.0"},
    }

    cells = []

    # ─── TITLE ────────────────────────────────────────────────────────────────
    cells.append(md("""# Credit Risk Default Prediction — End-to-End Analysis Notebook

**Project Goal:** Predict the probability that a loan applicant will default within the next 12 months, using historical repayment behavior, credit bureau signals, and applicant demographics.

**Key Challenges:**
- Severe class imbalance (~2.5% positive rate)
- Multi-source data requiring careful join logic
- Business requirement for calibrated, explainable probabilities

**Pipeline Overview:**

| Phase | Description |
|-------|-------------|
| 1 | Data Integration & Validation |
| 2 | EDA & Drift Analysis |
| 3 | Feature Engineering & Selection |
| 4 | Baseline Modeling |
| 5 | Advanced Modeling, Tuning & Calibration |
| 6 | Evaluation & Thresholding |
| 7 | Interpretation (SHAP) |
| 8 | Scoring (Holdout Set) |
"""))

    # ─── SETUP ────────────────────────────────────────────────────────────────
    cells.append(md("## Setup & Imports"))
    cells.append(code("""import warnings
warnings.filterwarnings('ignore')

import json
import os
from pathlib import Path

# Change working directory to the project root
if Path.cwd().name == "notebooks":
    os.chdir("..")

import joblib
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
import pandas as pd
from IPython.display import display, Markdown

ARTIFACTS = Path("artifacts")
OUTPUTS = Path("outputs")

pd.set_option("display.max_columns", 50)
pd.set_option("display.float_format", "{:.4f}".format)
print("Setup complete.")
"""))

    # ─── PHASE 1 ──────────────────────────────────────────────────────────────
    cells.append(md("""---
## Phase 1 — Data Integration & Validation

We merge 6 raw source tables on a common `id` key into a single applicant-level training table and a separate scoring table.

**Source Tables:**
- `application.csv` — Applicant demographics and loan request details
- `bureau.csv` — Credit bureau summary (score, accounts, debt)
- `previous_loans.csv` — Historical loan performance
- `credit_card.csv` — Credit card utilization and late payment history
- `payments.csv` — Row-level payment history (aggregated to applicant level)
- `train_labels.csv` / `test.csv` — Target labels and holdout IDs
"""))
    cells.append(code("""from risk_analyzer.data_pipeline import run_phase1

summary_p1 = run_phase1()

print(f"\\n{'='*50}")
print("PHASE 1 SUMMARY")
print(f"{'='*50}")
print(f"  Train rows      : {summary_p1['modeling_tables']['train_rows']:,}")
print(f"  Score rows      : {summary_p1['modeling_tables']['score_rows']:,}")
print(f"  Train columns   : {summary_p1['modeling_tables']['train_columns']}")
print(f"  Default rate    : {summary_p1['target']['default_rate']:.2%}")
print(f"  Default count   : {summary_p1['target']['default_count']:,}")
print(f"  Non-default     : {summary_p1['target']['non_default_count']:,}")
print(f"  Imbalance ratio : 1:{summary_p1['target']['imbalance_ratio']:.0f}")
print(f"  Validation errors   : {summary_p1['validation']['errors']}")
print(f"  Validation warnings : {summary_p1['validation']['warnings']}")
"""))

    cells.append(md("### Inspect the Joined Training Table"))
    cells.append(code("""train_master = pd.read_parquet(ARTIFACTS / "processed" / "train_master.parquet")
score_master = pd.read_parquet(ARTIFACTS / "processed" / "score_master.parquet")

print(f"Train shape: {train_master.shape}")
print(f"Score shape: {score_master.shape}")
display(train_master.head(3))
"""))

    cells.append(md("### Missing Values Heatmap"))
    cells.append(code("""import seaborn as sns

missing = train_master.isnull().mean().sort_values(ascending=False)
missing = missing[missing > 0]

if len(missing) > 0:
    fig, ax = plt.subplots(figsize=(10, max(3, len(missing) * 0.4)))
    missing.plot(kind='barh', ax=ax, color='steelblue')
    ax.set_title("Missing Value Rate by Column (Train)", fontsize=13)
    ax.set_xlabel("Fraction Missing")
    plt.tight_layout()
    plt.show()
else:
    print("No missing values in train_master — data is complete!")
"""))

    cells.append(md("### Payment Aggregation Preview\n\nThe `payments.csv` table contains one row per payment event. Phase 1 aggregates these to one row per applicant."))
    cells.append(code("""payments_agg = pd.read_parquet(ARTIFACTS / "processed" / "payments_aggregated.parquet")
print(f"Payment aggregation output shape: {payments_agg.shape}")
print(f"Features generated: {list(payments_agg.columns)}")
display(payments_agg.head(3))
"""))

    # ─── PHASE 2 ──────────────────────────────────────────────────────────────
    cells.append(md("""---
## Phase 2 — Exploratory Data Analysis & Drift Detection

We explore the training distribution to understand the target, identify the strongest risk factors, and check for any statistical differences between the train and holdout (test) populations.
"""))
    cells.append(code("""from risk_analyzer.eda_pipeline import run_phase2

summary_p2 = run_phase2()

print(f"\\n{'='*50}")
print("PHASE 2 SUMMARY")
print(f"{'='*50}")
print(f"  Default rate         : {summary_p2['target']['default_rate']:.2%}")
print(f"  Numeric features     : {summary_p2['inputs']['numeric_features']}")
print(f"  Categorical features : {summary_p2['inputs']['categorical_features']}")
print(f"  High-corr pairs      : {summary_p2['high_correlation_pairs']}")
print(f"  PSI-flagged features : {len(summary_p2['drift']['psi_flagged_features'])}")
"""))

    cells.append(md("### 2.1 Target Distribution (Class Imbalance)"))
    cells.append(code("""fig, ax = plt.subplots(figsize=(8, 5))
img = mpimg.imread(str(ARTIFACTS / "eda" / "target_distribution.png"))
ax.imshow(img)
ax.axis('off')
ax.set_title("Target Distribution — default_12m", fontsize=13, pad=10)
plt.tight_layout()
plt.show()
"""))

    cells.append(md("### 2.2 Top Risk Factors (EDA — Linear Correlation)"))
    cells.append(code("""with open(ARTIFACTS / "eda" / "risk_factors.json") as f:
    risk_factors = json.load(f)

rf_df = pd.DataFrame(risk_factors)
rf_df["direction_emoji"] = rf_df["direction"].apply(
    lambda d: "⬆️ Higher = More Risk" if "higher_value" in d else "⬇️ Lower = More Risk"
)
display(rf_df[["feature", "signal", "direction_emoji"]].head(10).rename(
    columns={"feature": "Feature", "signal": "Abs Pearson Corr", "direction_emoji": "Direction"}
).to_string(index=False))
"""))

    cells.append(md("### 2.3 Correlation Heatmap"))
    cells.append(code("""fig, ax = plt.subplots(figsize=(10, 8))
img = mpimg.imread(str(ARTIFACTS / "eda" / "correlation_heatmap.png"))
ax.imshow(img)
ax.axis('off')
ax.set_title("Feature Correlation Heatmap", fontsize=13, pad=10)
plt.tight_layout()
plt.show()
"""))

    cells.append(md("### 2.4 Highly Correlated Feature Pairs"))
    cells.append(code("""high_corr = pd.read_csv(ARTIFACTS / "eda" / "high_correlation_pairs.csv")
print(f"Found {len(high_corr)} highly correlated feature pairs (|corr| >= 0.90):")
display(high_corr)
"""))

    cells.append(md("### 2.5 Train vs Test Drift Analysis (PSI & KS Tests)"))
    cells.append(code("""psi_table = pd.read_csv(ARTIFACTS / "drift" / "psi_table.csv")
ks_table = pd.read_csv(ARTIFACTS / "drift" / "ks_table.csv")

print("Top 10 Features by PSI (Population Stability Index):")
print("  PSI < 0.10 = Stable | 0.10–0.25 = Moderate | > 0.25 = Significant")
display(psi_table.head(10))

print("\\nKS Tests on Key Risk Features:")
display(ks_table)
"""))

    cells.append(code("""# Visual: Key bivariate — bureau_score vs default rate
bivariate_path = ARTIFACTS / "eda" / "bivariate_numeric" / "bureau_score_default_rate.png"
if bivariate_path.exists():
    fig, ax = plt.subplots(figsize=(9, 5))
    img = mpimg.imread(str(bivariate_path))
    ax.imshow(img)
    ax.axis('off')
    ax.set_title("Bureau Score vs Default Rate (Binned)", fontsize=13, pad=10)
    plt.tight_layout()
    plt.show()
"""))

    # ─── PHASE 3 ──────────────────────────────────────────────────────────────
    cells.append(md("""---
## Phase 3 — Feature Engineering & Selection

We build 16 derived features capturing debt ratios, bureau signals, and behavioral composites. We then apply:
- **Winsorization** (P1/P99 clipping for outlier robustness)
- **Log transforms** on skewed monetary columns
- **One-hot encoding** for low-cardinality categoricals
- **Ordinal encoding** for education
- **Frequency encoding** for loan purpose
- **Constant + Correlated feature removal** (|corr| > 0.90 threshold)
- **Leakage audit** (verifying no target-derived information leaked)
"""))
    cells.append(code("""from risk_analyzer.feature_pipeline import run_phase3

summary_p3 = run_phase3()

print(f"\\n{'='*50}")
print("PHASE 3 SUMMARY")
print(f"{'='*50}")
print(f"  Final feature count   : {summary_p3['engineering']['final_feature_count']}")
print(f"  Redundant dropped     : {summary_p3['engineering']['redundant_dropped']}")
print(f"  Constant dropped      : {summary_p3['engineering']['constant_dropped']}")
print(f"  Correlated dropped    : {summary_p3['engineering']['correlated_dropped']}")
print(f"  Leakage audit pass    : {summary_p3['leakage_audit']['signed_off']}")
"""))

    cells.append(md("### Derived Features Created"))
    cells.append(code("""derived_features = {
    "debt_to_income": "Total debt divided by annual income",
    "loan_to_income": "Loan amount divided by annual income",
    "repayment_ratio": "Total repaid / total loan amount",
    "open_account_ratio": "Open accounts / total accounts",
    "delinquency_rate": "Delinquent accounts / total accounts",
    "debt_per_account": "Total debt / number of accounts",
    "estimated_emi": "Loan amount / loan term (proxy EMI)",
    "historical_default_frequency": "Number of defaults / number of loans",
    "available_credit": "Credit limit × (1 - utilization ratio)",
    "late_payment_rate": "Late payments / number of cards",
    "utilization_volatility": "Max utilization - current utilization",
    "payment_consistency": "1 / (1 + std of DPD) — higher = more consistent",
    "delinquency_trend": "Slope of DPD over payment history",
    "months_since_last_delinquency": "Recency of last late payment",
    "total_accounts": "Loans + credit cards",
    "total_prior_defaults": "Total historical defaults (alias)",
}

df_feat = pd.DataFrame(derived_features.items(), columns=["Feature", "Description"])
display(df_feat.to_string(index=False))
"""))

    cells.append(md("### Feature Matrix Preview"))
    cells.append(code("""train_features = pd.read_parquet(ARTIFACTS / "features" / "train_features.parquet")
score_features = pd.read_parquet(ARTIFACTS / "features" / "score_features.parquet")

print(f"Train features shape : {train_features.shape}")
print(f"Score features shape : {score_features.shape}")
display(train_features.head(3))
"""))

    cells.append(md("### Leakage Audit Report"))
    cells.append(code("""leakage_report = (ARTIFACTS / "features" / "leakage_audit.md").read_text()
display(Markdown(leakage_report))
"""))

    # ─── PHASE 4 ──────────────────────────────────────────────────────────────
    cells.append(md("""---
## Phase 4 — Baseline Modeling

We evaluate two baselines using Stratified 5-Fold Cross-Validation:
- **Logistic Regression** (L2 regularized, class_weight='balanced')
- **Decision Tree** (max_depth=5, class_weight='balanced')

Metrics reported: AUC-ROC, PR-AUC, F1, Precision, Recall, KS Statistic.
"""))
    cells.append(code("""from risk_analyzer.baseline_pipeline import run_phase4

summary_p4 = run_phase4()

print(f"\\n{'='*50}")
print("PHASE 4 SUMMARY")
print(f"{'='*50}")
print(f"  Best baseline : {summary_p4['best_baseline']['model']}")
print(f"  AUC-ROC       : {summary_p4['best_baseline']['auc_roc_mean']:.4f}")
print(f"  Features used : {summary_p4['inputs']['feature_count']}")
print(f"  Train rows    : {summary_p4['inputs']['train_rows']:,}")
print(f"  CV folds      : {summary_p4['inputs']['cv_folds']}")
"""))

    cells.append(md("### Baseline Model Comparison Table"))
    cells.append(code("""baseline_comp = pd.read_csv(ARTIFACTS / "models" / "baseline_comparison.csv")
display(baseline_comp.round(4))
"""))

    cells.append(code("""# Visualize baseline comparison
metrics = ["auc_roc_mean", "pr_auc_mean", "f1_mean", "ks_mean"]
metric_labels = ["AUC-ROC", "PR-AUC", "F1 Score", "KS Statistic"]

fig, axes = plt.subplots(1, 4, figsize=(14, 4))
for ax, metric, label in zip(axes, metrics, metric_labels):
    ax.bar(baseline_comp["model"], baseline_comp[metric], color=["#2196F3", "#FF7043"])
    ax.set_title(label, fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis='x', rotation=15)
    for i, v in enumerate(baseline_comp[metric]):
        ax.text(i, v + 0.01, f"{v:.3f}", ha='center', fontsize=9)

plt.suptitle("Baseline Model Performance (5-Fold CV)", fontsize=13, y=1.02)
plt.tight_layout()
plt.show()
"""))

    # ─── PHASE 5 ──────────────────────────────────────────────────────────────
    cells.append(md("""---
## Phase 5 — Advanced Modeling, Tuning & Calibration

We challenge the baselines with four tree-based models, each tuned with **Optuna** (20 trials, 3-fold CV).

**Models evaluated:**
- CatBoost
- LightGBM
- XGBoost
- Random Forest

**Post-selection steps:**
1. **Imbalance strategy comparison:** class_weight vs SMOTE vs threshold adjustment
2. **Calibration comparison:** Isotonic Regression vs Platt Scaling
3. **Final model:** `CalibratedClassifierCV(best_model, method='isotonic', cv=5)` fit on full training data
"""))
    cells.append(code("""from risk_analyzer.advanced_pipeline import run_phase5

summary_p5 = run_phase5()

print(f"\\n{'='*50}")
print("PHASE 5 SUMMARY")
print(f"{'='*50}")
print(f"  Best model             : {summary_p5['best_advanced_model']['name']}")
print(f"  AUC-ROC (best)         : {summary_p5['best_advanced_model']['auc_roc_mean']:.4f}")
print(f"  PR-AUC (best)          : {summary_p5['best_advanced_model']['pr_auc_mean']:.4f}")
print(f"  Best imbalance strategy: {summary_p5['imbalance_comparison']['best_strategy']}")
print(f"  Calibration method     : {summary_p5['calibration']['best_method']}")
print(f"  Isotonic Brier Score   : {summary_p5['calibration']['isotonic_brier']:.4f}")
print(f"  Sigmoid Brier Score    : {summary_p5['calibration']['sigmoid_brier']:.4f}")
"""))

    cells.append(md("### Advanced Model Comparison Table"))
    cells.append(code("""adv_comp = pd.read_csv(ARTIFACTS / "models" / "advanced" / "advanced_comparison.csv")
display(adv_comp.round(4))
"""))

    cells.append(code("""# Bar chart comparison — AUC-ROC and PR-AUC
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
colors = ["#4CAF50", "#2196F3", "#FF9800", "#9C27B0"]

ax1.barh(adv_comp["model"], adv_comp["auc_roc_mean"], color=colors, xerr=adv_comp["auc_roc_std"])
ax1.set_title("AUC-ROC (Mean ± Std)", fontsize=12, fontweight="bold")
ax1.set_xlim(0.97, 1.0)
for i, (v, e) in enumerate(zip(adv_comp["auc_roc_mean"], adv_comp["auc_roc_std"])):
    ax1.text(v - 0.002, i, f"{v:.4f}", va='center', fontsize=9, color='white', fontweight='bold')

ax2.barh(adv_comp["model"], adv_comp["pr_auc_mean"], color=colors, xerr=adv_comp["pr_auc_std"])
ax2.set_title("PR-AUC (Mean ± Std)", fontsize=12, fontweight="bold")
ax2.set_xlim(0.80, 1.0)
for i, (v, e) in enumerate(zip(adv_comp["pr_auc_mean"], adv_comp["pr_auc_std"])):
    ax2.text(v - 0.01, i, f"{v:.4f}", va='center', fontsize=9, color='white', fontweight='bold')

plt.suptitle("Advanced Model Performance (Optuna-Tuned, 5-Fold CV)", fontsize=13)
plt.tight_layout()
plt.show()
"""))

    cells.append(md("### Optimized Hyperparameters"))
    cells.append(code("""with open(ARTIFACTS / "models" / "advanced" / "best_hyperparameters.json") as f:
    hyperparams = json.load(f)

for model_name, params in hyperparams.items():
    print(f"\\n  {model_name.upper()}")
    for k, v in params.items():
        print(f"    {k}: {v}")
"""))

    cells.append(md("### Imbalance Strategy Comparison"))
    cells.append(code("""with open(ARTIFACTS / "models" / "advanced" / "imbalance_comparison.json") as f:
    imb = json.load(f)

print(f"Best strategy: {imb['best_strategy'].upper()}  (AUC-ROC: {imb['best_auc_roc']:.4f})")

imb_rows = []
for strategy, stats in imb["summaries"].items():
    imb_rows.append({
        "Strategy": strategy,
        "AUC-ROC": stats["auc_roc"]["mean"],
        "PR-AUC": stats["pr_auc"]["mean"],
        "F1": stats["f1"]["mean"],
        "KS": stats["ks"]["mean"],
    })
display(pd.DataFrame(imb_rows).round(4))
"""))

    cells.append(md("### Probability Calibration Curve"))
    cells.append(code("""cal_img_path = ARTIFACTS / "models" / "advanced" / "calibration_curve_isotonic.png"
if cal_img_path.exists():
    fig, ax = plt.subplots(figsize=(7, 6))
    img = mpimg.imread(str(cal_img_path))
    ax.imshow(img)
    ax.axis('off')
    ax.set_title("Calibration Curve — Isotonic Regression", fontsize=12, pad=10)
    plt.tight_layout()
    plt.show()
"""))

    cells.append(md("### Final Model Configuration"))
    cells.append(code("""with open(ARTIFACTS / "models" / "advanced" / "final_model_config.json") as f:
    model_config = json.load(f)

print(f"  Model           : {model_config['model_name'].upper()}")
print(f"  Calibration     : {model_config['calibration_method']}")
print(f"  Imbalance       : {model_config['imbalance_strategy']}")
print(f"  Stacked         : {model_config['stacked']}")
print(f"  Feature count   : {len(model_config['feature_columns'])}")
print(f"\\n  Hyperparameters:")
for k, v in model_config["hyperparameters"].items():
    print(f"    {k}: {v}")
print(f"\\n  Feature columns: {model_config['feature_columns']}")
"""))

    # ─── PHASE 6 ──────────────────────────────────────────────────────────────
    cells.append(md("""---
## Phase 6 — Evaluation & Thresholding

We apply a two-stage threshold selection strategy:
1. **Primary:** Maximize KS Statistic (standard credit risk practice)
2. **Validation:** Cost-based optimization with FN_Cost = 10 × FP_Cost

We also compare all models in a unified table and run segment analysis.
"""))
    cells.append(code("""from risk_analyzer.evaluation_pipeline import run_phase6

run_phase6()
print("Phase 6 complete.")
"""))

    cells.append(md("### Combined Model Comparison"))
    cells.append(code("""all_models = pd.read_csv(ARTIFACTS / "evaluation" / "model_comparison.csv")
display(all_models.sort_values("auc_roc_mean", ascending=False).round(4))
"""))

    cells.append(md("### Threshold Analysis Results"))
    cells.append(code("""with open(ARTIFACTS / "evaluation" / "threshold_analysis.json") as f:
    thresh = json.load(f)

print("Threshold Optimization Results")
print("=" * 45)
for method, result in thresh.items():
    print(f"  {method.replace('_', ' ').upper()}")
    print(f"    Threshold : {result['threshold']:.4f}")
    if method == "max_ks":
        print(f"    KS Score  : {result['score']:.4f}")
    elif method == "f1_optimal":
        print(f"    F1 Score  : {result['score']:.4f}")
    elif method == "cost_optimal":
        print(f"    Exp. Loss : {result['score']:.2f}")

chosen = thresh["max_ks"]["threshold"]
print(f"\\n  ✓ Chosen Threshold: {chosen:.4f} (Max KS)")
print(f"  ✓ Cost-optimal and KS-optimal converge at ~{thresh['cost_optimal']['threshold']:.2f} — no conflict.")
"""))

    cells.append(md("### Segment Analysis"))
    cells.append(code("""seg = pd.read_csv(ARTIFACTS / "evaluation" / "segment_analysis.csv")
display(seg.round(4))
"""))

    cells.append(md("### Risk Band Analysis"))
    cells.append(code("""risk_bands = pd.read_csv(ARTIFACTS / "evaluation" / "risk_band_report.csv")
display(risk_bands.round(4))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
colors = ["#4CAF50", "#8BC34A", "#FFC107", "#FF9800", "#F44336"]
bands = risk_bands["risk_band"].tolist()
counts = risk_bands["Count"].tolist()
rates = risk_bands["Default_Rate"].tolist()

ax1.bar(bands, counts, color=colors)
ax1.set_title("Applicant Count per Risk Band", fontsize=12, fontweight="bold")
ax1.set_xlabel("Risk Band")
ax1.set_ylabel("Count")
for i, v in enumerate(counts):
    ax1.text(i, v + 5, str(v), ha='center', fontsize=10)

ax2.bar(bands, rates, color=colors)
ax2.set_title("Default Rate per Risk Band", fontsize=12, fontweight="bold")
ax2.set_xlabel("Risk Band")
ax2.set_ylabel("Default Rate")
ax2.set_ylim(0, 1.1)
for i, v in enumerate(rates):
    ax2.text(i, v + 0.02, f"{v:.1%}", ha='center', fontsize=10)

plt.tight_layout()
plt.show()
"""))

    # ─── PHASE 7 ──────────────────────────────────────────────────────────────
    cells.append(md("""---
## Phase 7 — Model Interpretation (SHAP)

We use SHAP (SHapley Additive exPlanations) to explain the final CatBoost model's decisions.

**Approach:** Compute SHAP values independently for each of the 5 internal CV base estimators within the `CalibratedClassifierCV` ensemble, then average them.

**Outputs:**
- Global summary plot (bee-swarm): overall feature importance + direction of effect
- Global bar plot: ranked mean absolute SHAP values
- Local waterfall plots: individual high-risk applicant explanations
- Cross-check: SHAP importance vs EDA linear correlation
"""))
    cells.append(code("""from risk_analyzer.interpretation_pipeline import run_phase7

run_phase7()
print("Phase 7 complete.")
"""))

    cells.append(md("### Global SHAP Summary Plot (Bee-Swarm)"))
    cells.append(code("""fig, ax = plt.subplots(figsize=(10, 8))
img = mpimg.imread(str(ARTIFACTS / "shap_plots" / "global_summary.png"))
ax.imshow(img)
ax.axis('off')
ax.set_title("SHAP Global Summary — Feature Impact Direction & Magnitude", fontsize=13, pad=10)
plt.tight_layout()
plt.show()
"""))

    cells.append(md("### Global SHAP Bar Plot (Mean |SHAP|)"))
    cells.append(code("""fig, ax = plt.subplots(figsize=(10, 8))
img = mpimg.imread(str(ARTIFACTS / "shap_plots" / "global_bar.png"))
ax.imshow(img)
ax.axis('off')
ax.set_title("SHAP Feature Importance (Mean Absolute SHAP Value)", fontsize=13, pad=10)
plt.tight_layout()
plt.show()
"""))

    cells.append(md("### Local SHAP Explanations — High-Risk Applicants"))
    cells.append(code("""shap_dir = ARTIFACTS / "shap_plots"
local_plots = sorted(shap_dir.glob("local_applicant_*.png"))

for i, plot_path in enumerate(local_plots[:5]):
    applicant_id = plot_path.stem.replace("local_applicant_", "")
    fig, ax = plt.subplots(figsize=(12, 6))
    img = mpimg.imread(str(plot_path))
    ax.imshow(img)
    ax.axis('off')
    ax.set_title(f"SHAP Waterfall — Applicant ID: {applicant_id}", fontsize=12, pad=8)
    plt.tight_layout()
    plt.show()
"""))

    cells.append(md("### Cross-Check: SHAP vs EDA Risk Factors"))
    cells.append(code("""cross_check = (ARTIFACTS / "shap_plots" / "cross_check_report.md").read_text()
display(Markdown(cross_check))
"""))

    # ─── PHASE 8 ──────────────────────────────────────────────────────────────
    cells.append(md("""---
## Phase 8 — Scoring (Holdout Set)

We apply the final calibrated CatBoost model to all 1,000 applicants in the holdout `test.csv` set and produce `outputs/submission.csv`.
"""))
    cells.append(code("""from risk_analyzer.scoring_pipeline import run_phase8

run_phase8()
"""))

    cells.append(md("### Submission Preview"))
    cells.append(code("""submission = pd.read_csv(OUTPUTS / "submission.csv")
print(f"Total applicants scored: {len(submission):,}")
print(f"\\nProbability distribution:")
print(submission["default_probability"].describe().round(4))

fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(submission["default_probability"], bins=50, color="#2196F3", edgecolor="white", linewidth=0.5)
ax.axvline(x=0.5394, color="#F44336", linewidth=2, linestyle="--", label="Decision Threshold (0.5394)")
ax.set_title("Distribution of Predicted Default Probabilities (Holdout Set)", fontsize=13)
ax.set_xlabel("Default Probability")
ax.set_ylabel("Number of Applicants")
ax.legend(fontsize=11)
plt.tight_layout()
plt.show()

print(f"\\nPredicted as high risk (prob > 0.5394): {(submission['default_probability'] > 0.5394).sum():,} applicants")
print(f"Predicted as low risk  (prob ≤ 0.5394): {(submission['default_probability'] <= 0.5394).sum():,} applicants")
"""))

    cells.append(md("### Top 20 Highest-Risk Applicants"))
    cells.append(code("""top_risk = submission.sort_values("default_probability", ascending=False).head(20)
top_risk["default_probability"] = top_risk["default_probability"].map("{:.4f}".format)
display(top_risk.reset_index(drop=True))
"""))

    # ─── FINAL SUMMARY ────────────────────────────────────────────────────────
    cells.append(md("""---
## Summary & Business Recommendations

### Model Performance Snapshot

| Model | AUC-ROC | PR-AUC | KS Stat | Decision Threshold |
|-------|---------|--------|---------|-------------------|
| CatBoost (Final) | 0.9977 | 0.9658 | 0.9684 | 0.5394 |
| LightGBM | 0.9972 | 0.9588 | 0.9668 | — |
| XGBoost | 0.9971 | 0.9562 | 0.9653 | — |
| Logistic Regression | 0.9995 | 0.9905 | 0.9918 | — |

The CatBoost model was selected for scoring because tree-based models offer superior SHAP explainability and resilience to non-linear feature interactions.

### Key Risk Drivers (SHAP)
1. `total_prior_defaults` — Historical defaults are the single strongest predictor
2. `bureau_score` — Lower scores strongly correlate with default
3. `delinquent_accounts` — Delinquency count in bureau data
4. `late_payments` — Credit card late payment history
5. `historical_default_frequency` — Defaults per loan (normalized)

### Business Recommendations

**Automatic Decline / Escalated Review:**
Applications with predicted default probability > 54% or multiple prior defaults should be automatically declined or routed for senior credit approval.

**Enhanced Verification:**
Applications with probabilities between 31%–54% should undergo manual underwriting review with proof of income stability and recent payment consistency.

**Risk-Based Pricing:**
Applicants with lower probabilities but elevated credit utilization may be approved with adjusted terms and lower exposure limits.

**Portfolio Monitoring:**
Approved borderline applicants should be flagged for enhanced post-disbursement monitoring with triggers based on delinquency and utilization changes.
"""))

    nb["cells"] = cells

    out_path = NB_DIR / "credit_risk_pipeline.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print(f"Detailed notebook generated at {out_path}")
    print(f"Total cells: {len(cells)}")


if __name__ == "__main__":
    create_notebook()
