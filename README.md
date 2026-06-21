# Credit Risk Analyzer

An end-to-end Machine Learning pipeline for Credit Risk Default Prediction. This project aims to predict the probability that a loan applicant will default within the next 12 months, using historical repayment behavior, credit bureau signals, and applicant demographics.

## Overview

The pipeline processes multiple data sources (demographics, credit bureau, previous loans, credit cards, payment histories), handles severe class imbalance (~2.5% default rate), engineers features, and evaluates several baseline and advanced tree-based models (CatBoost, LightGBM, XGBoost) to output calibrated, explainable probabilities.

### Pipeline Phases
1. **Data Integration & Validation**: Merging raw source tables and data validation.
2. **EDA & Drift Analysis**: Target distribution, feature correlations, and train-test population stability index (PSI) checks.
3. **Feature Engineering**: Creating composite risk behavioral indicators, ratio features, and leakage audits.
4. **Baseline Modeling**: Logistic Regression and Decision Trees with cross-validation.
5. **Advanced Modeling & Calibration**: Optuna-tuned ensemble models (CatBoost, LightGBM, XGBoost, Random Forest), class imbalance strategies, and probability calibration.
6. **Evaluation & Thresholding**: Threshold selection (KS-Statistic, F1, Cost-sensitive), and segment analysis.
7. **Model Interpretation (SHAP)**: Global and local explainability for high-risk applicants.
8. **Scoring**: Generating predictions on the holdout/test set.

## Project Structure

```
risk_analyzer/
├── docs/                # Project documentation (PRD, Technical Decisions)
├── src/                 # Main pipeline source code (risk_analyzer package)
├── scripts/             # Execution and utility scripts
├── notebooks/           # Generated Jupyter notebooks
├── artifacts/           # Intermediate processed data, models, and evaluation plots
├── outputs/             # Final predictions (submission.csv)
├── pyproject.toml       # Python project configuration
└── main.py              # Centralized Command Line Interface (CLI)
```

## Installation

This project uses `uv` and `hatchling` for dependency management. To set it up:

```bash
# Clone the repository
git clone https://github.com/ashin-15/credit-risk-analysis
cd risk_analyzer

# Install the project and dependencies (assuming a virtual environment is activated)
pip install -e .
```

Alternatively, standard `pip install -r requirements.txt` can be used if a requirements file is present. 

## Usage

### Using the CLI (`main.py`)

You can run individual phases or the entire pipeline using the central CLI.

```bash
# Run a specific phase (e.g., Phase 1)
python main.py --phase 1

# Run the complete pipeline (Phases 1 through 8 sequentially)
python main.py --all

# Generate the comprehensive Jupyter Notebook
python main.py --notebook
```

### Generated Notebook

Generating the notebook (via `python main.py --notebook`) creates a highly detailed, rich execution log at `notebooks/credit_risk_pipeline.ipynb` that contains code execution cells, markdown summaries, plots, SHAP explanations, and data tables. 
It is the recommended way to view and interact with the finalized results.

## Documentation

For deep-dive documentation on requirements and technical architecture:
- [Product Requirements Document (PRD)](docs/PRD.md)
- [Technical Decisions & Checklist](docs/technical_decisions.md)
