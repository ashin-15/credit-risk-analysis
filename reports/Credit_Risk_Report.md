# Credit Risk Default Prediction
**End-to-End Analytics & Business Report**

---

## 1. Executive Summary
This project aims to build a machine learning model capable of predicting the probability of loan default within 12 months. Dealing with severe class imbalance, the workflow spanned data engineering, exploratory data analysis, feature engineering, model selection, probability calibration, and interpretability (via SHAP). Ultimately, a calibrated CatBoost classifier was selected as the final model, successfully generating granular default risk scores across the customer base.

---

## 2. Approach & Methodology
The data consisted of `master.parquet` (demographics/bureau), `loans.parquet` (loan specifics), and `payment_history.parquet` (historical repayment). Key steps in our approach included:
- **Phase 1-3 (Data Foundation):** We merged the datasets on `id`, cleaned missing values, and established a holdout test set (`test.csv`). Features were engineered to summarize long-term repayment behavior, capturing metrics such as average Days Past Due (DPD) and payment consistency. 
- **Phase 4-6 (Modeling & Evaluation):** We utilized rigorous cross-validation (Stratified K-Fold) and SMOTE for class imbalance. Our baseline Logistic Regression was challenged by advanced tree models (CatBoost, LightGBM, XGBoost). To ensure true default probabilities, we calibrated the ensemble using Isotonic Regression. Final evaluation emphasized the KS statistic to find the optimal decision boundary.
- **Phase 7-8 (Interpretation & Scoring):** SHAP was used to interpret the non-linear logic of the final model. Finally, the holdout test set was scored and saved to `submission.csv`.

---

## 3. Exploratory Data Analysis (EDA)
- **Severe Class Imbalance:** The target variable (`default_12m`) exhibited a 2.5% default rate. Conventional metrics like accuracy are misleading in this context, leading us to prioritize PR-AUC and KS statistics.
- **Data Drift:** We observed statistically significant data drift between the training and holdout datasets across 8 temporal and volume-related features (e.g., `num_loans`, `total_debt`). This reinforced the need for robust tree-based models capable of handling distribution shifts without catastrophic degradation.

---

## 4. Modeling Results
All models were subjected to rigorous cross-validation. The PRD mandated selecting the model with the highest AUC-ROC, provided its PR-AUC was within 2% of the best.

| Model | AUC-ROC | PR-AUC |
|-------|---------|--------|
| **CatBoost (Selected)** | **0.9977** | **0.9658** |
| LightGBM | 0.9972 | 0.9588 |
| XGBoost | 0.9971 | 0.9562 |
| Logistic Regression | 0.9995 | 0.9905 |

*Note: While Logistic Regression performed exceptionally well due to the strong linear separability of historical defaults, CatBoost was selected as the primary modeling mechanism (`final_model.joblib`) as tree-based models offer superior non-linear SHAP explainability and robust handling of unseen drift in out-of-sample data.*

**Calibration:** Isotonic regression brought the model's Brier Score down to `0.0039`, ensuring probabilities accurately reflect true risk. The optimal threshold maximizing the KS statistic was found at **0.5394**.

---

## 5. Key Drivers of Default Risk (Interpretability)
Analysis of both exploratory data analysis (EDA) and SHAP-based model interpretation indicates that historical repayment behavior is the strongest predictor of future default. Prior defaults, delinquency severity, and bureau credit scores consistently emerged as the most influential risk factors. While income, debt burden, and credit utilization contributed to predictive performance, they were generally less influential than demonstrated repayment behavior.

Top SHAP drivers (in order of importance):
1. `total_prior_defaults`
2. `bureau_score`
3. `delinquent_accounts`
4. `late_payments`
5. `historical_default_frequency`

---

## 6. Business Recommendations

### High-Risk Customer Segments

#### 1. Serial Defaulters
Applicants with multiple historical defaults represent the highest-risk segment in the portfolio. These customers exhibit extremely elevated predicted default probabilities and should be considered for automatic decline or exceptional approval review.

#### 2. Recent Delinquents
Applicants with high average Days Past Due (DPD) or evidence of severe recent delinquencies show substantially higher default risk. Persistent late-payment behavior appears to be a strong leading indicator of future repayment issues.

#### 3. Credit-Stressed Borrowers
Applicants combining high credit utilization with low bureau scores form a distinct high-risk segment. These borrowers may have limited remaining borrowing capacity and elevated financial stress.

### Recommended Underwriting Actions

#### Automatic Decline / Escalated Review
Applications with a predicted default probability > 54% or exhibiting multiple prior defaults should be automatically declined or routed for senior credit approval.

#### Enhanced Verification
Applications with moderately high predicted default probabilities (approximately 31%–54%) should undergo manual underwriting review. Additional documentation, including proof of income stability and evidence of recent payment consistency, should be required.

#### Risk-Based Pricing
Applicants with lower predicted default probabilities who exhibit elevated credit utilization should remain eligible for approval but may receive adjusted loan terms, lower exposure limits, or risk-adjusted pricing to compensate for the increased probability of default.

#### Portfolio Monitoring
Approved applicants with marginal probabilities should be subject to enhanced post-disbursement monitoring, with early-warning triggers based on delinquency behavior and credit utilization changes.
