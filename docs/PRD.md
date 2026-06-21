# Product Requirements Document

## Credit Risk Default Prediction — End-to-End ML System

|||
|-|-|
|**Document type**|Product Requirements Document (PRD)|
|**Project**|Credit Risk Default Prediction — Innovexa Catalyst Case Study|
|**Owner**|ML Engineer (you)|
|**Status**|Draft v1.0|
|**Difficulty**|Hard — end-to-end, multi-source, imbalanced classification|

\---

## 1\. Executive Summary

Innovexa Catalyst needs a model that predicts whether a loan applicant will default within the next 12 months (`default\_12m`). The deliverable is not just a model but a full underwriting decision-support system: clean and well-engineered features from six raw data sources, a tuned and validated classifier robust to class imbalance, transparent explanations of *why* the model flags risk, and business-facing recommendations a credit/risk team could act on. This PRD translates the case-study brief into a build plan: scope, data contracts, the modeling pipeline, evaluation criteria, risks, and deliverables, so that the project can be executed in clearly sequenced phases rather than as one undifferentiated "build a model" task.

## 2\. Problem Statement

A lender wants to underwrite loans more accurately. Today's loss exposure comes from applicants who default that the current process doesn't catch (false negatives — costly), and from rejecting good applicants on weak signal (false positives — lost revenue, but cheaper than a default). The target variable `default\_12m` is binary and, per the brief, **highly imbalanced** — most applicants do not default. The job is therefore not "fit a classifier" but "build a calibrated, explainable risk-ranking system under severe class imbalance, validated so its claimed performance will hold up out-of-sample and in production."

## 3\. Goals \& Non-Goals

**Goals**

1. Predict probability of default (not just a hard label) — the output is a risk score, not a yes/no.
2. Generalize: performance must hold on unseen `test.csv`, not just on the training split.
3. Be explainable at both the global level (what drives default risk across the portfolio) and the local level (why this specific applicant is flagged).
4. Translate model findings into concrete underwriting and risk-management recommendations.

**Non-goals (out of scope unless time permits — see §10 Bonus)**

* Deploying a live scoring API or production monitoring system.
* Real-time/streaming inference.
* A full dashboard product (bonus stretch only).

## 4\. Success Metrics

|Metric|Role|Why it matters here|
|-|-|-|
|**AUC-ROC**|Primary|Threshold-independent ranking quality; standard for credit risk.|
|**F1-Score**|Secondary|Balances precision/recall at a chosen threshold; useful given imbalance.|
|**Precision**|Diagnostic|Of applicants flagged as risky, how many actually default — controls false-positive cost (rejecting good customers).|
|**Recall (Sensitivity)**|Diagnostic|Of actual defaulters, how many were caught — controls false-negative cost (losses from missed defaults).|
|**PR-AUC**|Diagnostic|More informative than ROC-AUC under heavy class imbalance; should be reported alongside AUC-ROC, not instead of it.|
|**KS Statistic**|Diagnostic|Industry-standard for credit scoring; measures max separation between cumulative good/bad distributions.|

Target: no fixed numeric bar is specified in the brief, so the working definition of "success" is **(a)** the chosen model is the best of a documented model comparison, **(b)** performance is stable across cross-validation folds and customer segments, and **(c)** the top features driving predictions are sensible and explainable to a non-technical risk officer.

## 5\. Data Architecture

### 5.1 Sources (provided)

|File|Grain|Description|Key columns|
|-|-|-|-|
|`application.csv`|1 row / applicant|Loan application data|`id, age, gender, education, employment\_type, annual\_income, loan\_amount, loan\_term, purpose, home\_ownership, dependents`|
|`bureau.csv`|1 row / applicant|Credit bureau record|`id, bureau\_score, num\_of\_accounts, num\_of\_open\_accounts, total\_debt, delinquent\_accounts`|
|`previous\_loans.csv`|1 row / applicant|Aggregated prior loan history|`id, num\_loans, num\_defaults, total\_loan\_amount, total\_repaid\_amount, avg\_dpd`|
|`payments.csv`|many rows / applicant|Repayment behavior on previous loans (transactional)|`id, months\_on\_book, status, dpd (days past due), payment\_amount`|
|`credit\_card.csv`|1 row / applicant|Credit card usage|`id, num\_cards, credit\_limit, utilization\_ratio, max\_utilization\_ratio, late\_payments`|
|`train\_labels.csv`|1 row / applicant|Target|`id, default\_12m`|
|`test.csv`|1 row / applicant|Scoring set, no target|`id`|

### 5.2 Join strategy

All tables key on `id`. `payments.csv` is the only transactional (many-rows-per-id) table and **must be aggregated to one row per `id`** before joining (e.g., count of late payments, max DPD, payment volatility, trend of DPD over time) — joining it raw would silently multiply rows in the other tables and corrupt every downstream aggregate. Build the final modeling table as: `application` ⟕ `bureau` ⟕ `previous\_loans` ⟕ `credit\_card` ⟕ `agg(payments)` ⟕ `train\_labels` (left join from `application`, since that's the universe of applicants).

### 5.3 Data contracts / assumptions to verify in EDA

* Every `id` in `train\_labels.csv` should exist in `application.csv`; flag and investigate any that don't.
* `test.csv` ids must have zero overlap with `train\_labels.csv` ids.
* All dates are in the same timezone (per brief); the **prediction date = the last date present in the dataset** — any feature using "time since X" must be computed relative to this, not to today's real-world date.
* Monetary values: only positive amounts are meaningful (per brief) — negative or zero values in `total\_debt`, `loan\_amount`, `payment\_amount` etc. should be treated as data quality issues, not real values.

### 5.4 Data Validation Layer

#### Schema Validation

* Validate expected columns and datatypes.
* Detect missing columns.
* Detect duplicate IDs.
* Validate categorical values.

#### Business Rule Validation

* age >= 18
* annual\_income > 0
* loan\_amount > 0
* credit\_limit > 0
* utilization\_ratio between 0 and 1

#### Data Quality Report

Generate a validation report before EDA.

\---

### 5.5 Train-Test Drift Analysis

Before modeling:

* Compare train vs test distributions.
* Calculate PSI (Population Stability Index).
* Perform KS distribution checks.
* Flag features with significant drift.

\---

## 6\. Functional Requirements (Task Breakdown)

### 6.1 Data Understanding \& EDA

* Load and profile all seven files independently before joining (row counts, dtypes, missingness, duplicates).
* Univariate analysis on the target (`default\_12m` class balance — quantify the imbalance ratio explicitly).
* Bivariate analysis: each engineered/raw feature vs. target (e.g., default rate by bureau score band, by utilization band, by employment type).
* Multivariate: correlation structure among numeric features to flag redundancy before feature selection.
* Explicitly identify and document the top apparent risk factors before any modeling, to sanity-check model output later.

### 6.1.1 Train-Test Distribution Analysis

Evaluate:

* Income distribution
* Loan amount distribution
* Credit score distribution
* Debt distribution

Visualizations:

* KDE plots
* Histograms
* PSI tables

\---

### 6.2 Feature Engineering

Build on the brief's four families:

* **Aggregations**: total debt, average DPD across the payments history, total number of accounts, total prior defaults.
* **Ratios**: debt-to-income (`total\_debt / annual\_income`), credit utilization (`current balance / credit\_limit`), loan-to-income, repayment ratio (`total\_repaid\_amount / total\_loan\_amount`).
* **Behavioral**: payment consistency (e.g., std. dev. of DPD, % of payments made on time), delinquency trend (is DPD worsening or improving over `months\_on\_book`).
* **Time-based**: months since last delinquency, months since last loan, tenure of oldest account.
* **Categorical encoding**: target/frequency encoding for high-cardinality fields (e.g., `purpose`), one-hot or ordinal for low-cardinality fields (`education`, `home\_ownership`).
* **Leakage check (critical)**: any feature must only use information that would have been known *before* the 12-month default window began — do not let `payments.csv` rows that occur after the observation point leak into features.

### Additional Bureau Features

* Open Account Ratio
* Delinquency Rate
* Debt Per Account

### Additional Loan Features

* Estimated EMI
* Loan Burden Ratio
* Historical Default Frequency

### Additional Credit Card Features

* Available Credit
* Late Payment Rate
* Utilization Volatility

### Additional Payment Features

* Max Consecutive Delinquencies
* Late Payment Frequency
* DPD Trend Slope
* Payment Volatility
* Months Since Last Late Payment

### Outlier Handling

* Winsorization (1st–99th percentile)
* Log transforms for skewed features
* Outlier reporting

### Feature Selection

* Remove constant features
* Remove near-zero variance features
* Correlation filtering (>0.90)
* SHAP-based feature selection
* LightGBM importance ranking

\---



### 6.3 Modeling

**A. Baselines** — Logistic Regression (with proper scaling + regularization) and a single Decision Tree, evaluated with the metrics in §4. These exist to set a floor and to sanity-check that complex models are actually adding value.

**B. Advanced models** — Random Forest, XGBoost, LightGBM, CatBoost.

* Hyperparameter tuning via Optuna (or equivalent Bayesian search) on each advanced model, optimizing primarily for AUC-ROC with PR-AUC tracked.
* Class imbalance handling — compare at least two approaches empirically rather than picking one by assumption: SMOTE/ADASYN-style oversampling, `class\_weight`/`scale\_pos\_weight`, and/or threshold-moving on the probability output. Report which works best for *this* dataset rather than defaulting to SMOTE.
* Optionally, a stacked/blended ensemble of the best 2–3 models if it measurably improves the primary metric.

**C. Model interpretation**

* SHAP (TreeExplainer for tree-based models) for global feature importance and at least a handful of local explanations on representative high-risk applicants.
* Explicitly rank and report the top features driving default risk, cross-referenced against the EDA findings from §6.1 — discrepancies are worth investigating, not ignoring.

### Probability Calibration

Required for final model.

Methods:

* Platt Scaling
* Isotonic Regression

Metrics:

* Brier Score
* Calibration Curve

### Model Stability Analysis

Evaluate:

* Fold-to-fold variance
* Feature importance consistency
* Probability stability

\---

### 6.4 Model Evaluation

* Stratified k-fold cross-validation (k=5 is a reasonable default given imbalance) to report metric stability, not just a single train/test number.
* Compare all models (baseline + advanced) side by side in one table across all six metrics.
* Segment-level analysis: break down recall/precision/AUC by meaningful customer segments (e.g., income band, loan purpose, employment type) to check the model isn't systematically failing on a subgroup — this also feeds the business recommendations in §6.5.
* Final model selection should state the decision criterion explicitly (e.g., "highest AUC-ROC among models with PR-AUC within X of the best, and explainability via SHAP available").

### Threshold Optimization

Do not use a fixed 0.5 threshold.

Evaluate:

* Maximum KS threshold
* F1-optimal threshold
* Cost-sensitive threshold

### Business Cost Framework

Example:

* False Negative Cost = Loan Loss
* False Positive Cost = Lost Revenue

Optimize expected business value.

\---



### 6.5 Insights \& Recommendations

* Synthesize EDA + modeling findings into a short narrative of what drives default in this portfolio.
* Define and characterize 2–4 high-risk customer segments in business terms (not just feature names).
* Translate findings into concrete underwriting actions (e.g., tighter terms above a utilization threshold, additional verification for a given employment type, score-band-based pricing).

## 7\. Technical Requirements (Non-Functional)

* Python end-to-end; allowed libraries: pandas, numpy, scikit-learn, xgboost, lightgbm, catboost, imbalanced-learn, shap, matplotlib, seaborn, plotly, optuna.
* Reproducibility: fixed random seeds everywhere (train/val splits, model init, SMOTE), and the notebook must run top-to-bottom without manual intervention.
* No data leakage: this applies to (a) target leakage from `payments.csv` timing, (b) preprocessing leakage (fit scalers/encoders/SMOTE only on training folds, never on the full dataset before splitting), and (c) any feature accidentally derived from the target.
* Code must be commented and organized into clear stages (matching §6.1–§6.4) so a reviewer can follow the pipeline without re-deriving intent from code alone.
* All claims about feature importance or risk drivers must be supported by a visualization (per the brief's "use visualizations to support your findings").

## 8\. Suggested Pipeline / Architecture

```
application.csv ──┐
bureau.csv ────────┤
previous\_loans.csv ┼─► \[JOIN on id] ──► \[Feature Engineering] ──► \[Train/Val Split (stratified)]
credit\_card.csv ───┤                                                        │
payments.csv ──► \[Aggregate to 1 row/id]                                    ▼
                                                              \[Imbalance Handling: SMOTE / class-weight / threshold]
                                                                              │
                                                                              ▼
                                                 \[Baseline Models] ──► \[Advanced Models + Optuna Tuning]
                                                                              │
                                                                              ▼
                                                          \[Cross-Validation + Segment Evaluation]
                                                                              │
                                                                              ▼
                                                       \[SHAP Interpretation] ──► \[Insights \& Recommendations]
                                                                              │
                                                                              ▼
                                              \[Score test.csv] ──► \[Final Report (PDF) + Notebook]
```

## 9\. Risks \& Mitigations

|Risk|Impact|Mitigation|
|-|-|-|
|Severe class imbalance inflates accuracy/precision misleadingly|Misleading model selection|Lead with AUC-ROC/PR-AUC/KS, not accuracy; always report the imbalance ratio alongside any metric.|
|Leakage from `payments.csv` (future payment behavior bleeding into features)|Inflated offline performance that collapses on `test.csv` / in production|Time-aware aggregation cutoff at the prediction date; explicit leakage audit before modeling.|
|Overfitting from heavy hyperparameter search on a small/imbalanced positive class|Optimistic CV scores|Nested CV or a held-out validation set untouched during tuning; track variance across folds, not just the mean.|
|Encoding mismatch / inconsistent categorical handling between train and test|Silent failures or biased scores at inference|Fit all encoders/scalers on train only, persist them, apply identically to test.|
|SHAP/interpretation results contradicting domain intuition|Loss of stakeholder trust|Cross-check top SHAP features against EDA bivariate findings (§6.1) before finalizing the narrative.|

## New Leakage Audit Framework

### Direct Leakage

Prevent future information usage.

### Indirect Leakage

Prevent:

* Target encoding before split
* Global scaling before split
* Global imputation before split

### Aggregation Leakage

Ensure payment aggregates use only observation-window data.

### Leakage Checklist

Mandatory sign-off before modeling.

\---



## 10\. Deliverables

1. **Jupyter Notebook** — full pipeline, all code and analysis, reproducible end-to-end.
2. **PDF Report** — approach, EDA findings, modeling comparison table, final model justification, SHAP-based insights, business recommendations.
3. *(Optional)* **Presentation (PPT)** — stakeholder-facing summary of key insights and recommendations.

### Bonus (stretch, optional)

* Credit score band analysis: bucket applicants by bureau score and analyze default rate per band.
* A lightweight dashboard (Streamlit or Tableau) surfacing key insights and live model performance.

## 11\. Suggested Milestones

|Phase|Scope|Maps to|
|-|-|-|
|1. Data foundation|Load, profile, join, fix data quality issues|§6.1, §5|
|2. EDA|Univariate/bivariate/multivariate analysis, target imbalance quantified|§6.1|
|3. Feature engineering|All four feature families built + leakage audit|§6.2|
|4. Baseline modeling|Logistic Regression + Decision Tree|§6.3A|
|5. Advanced modeling|RF/XGBoost/LightGBM/CatBoost + Optuna + imbalance handling|§6.3B|
|6. Interpretation|SHAP global + local explanations|§6.3C|
|7. Evaluation|CV stability + segment breakdown + model comparison table|§6.4|
|8. Insights \& scoring|Business recommendations + score `test.csv`|§6.5|
|9. Reporting|Notebook cleanup, PDF report, optional PPT|§10|

## 12\. Acceptance Criteria

* \[ ] All six provided files loaded, profiled, and correctly joined on `id` with no row-count blow-up from `payments.csv`.
* \[ ] Target imbalance ratio explicitly quantified and addressed with at least one documented technique.
* \[ ] At least two baseline and three advanced models trained, tuned, and compared on all six metrics in §4.
* \[ ] Cross-validation results reported with variance, not just point estimates.
* \[ ] SHAP-based global and local explanations produced for the final model.
* \[ ] Segment-level performance breakdown completed for at least two business-relevant segments.
* \[ ] No leakage findings remain unresolved (explicit leakage audit documented).
* \[ ] `test.csv` scored and predictions saved.
* \[ ] PDF report and notebook delivered; PPT delivered if attempted.



### Risk Segmentation

|Probability|Risk Band|
|-|-|
|0.00–0.10|Very Low|
|0.10–0.30|Low|
|0.30–0.50|Medium|
|0.50–0.70|High|
|>0.70|Very High|

For each band report:

* Customer count
* Default rate
* Average credit score
* Average debt burden

\---

## Production Readiness Considerations

### Monitoring Strategy

Monitor:

#### Data Drift

* PSI
* Feature distributions

#### Prediction Drift

* Average score changes
* Risk-band migration

#### Performance Drift

* AUC
* KS
* Recall

\---

## Updated Deliverables

### Required Files

1. Jupyter Notebook
2. PDF Report
3. submission.csv

Format:

id,default\_probability

### Recommended Artifacts

4. SHAP summary plots
5. Calibration curves
6. Threshold analysis report
7. Risk band analysis report

\---

## Updated Acceptance Criteria

* Data validation completed.
* Drift analysis completed.
* Leakage audit completed.
* Probability calibration performed.
* Threshold optimized using business criteria.
* Risk bands generated.
* Stability analysis completed.
* submission.csv generated.



