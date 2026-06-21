Technical Decisions (Decide Early)
Decision	Recommendation	Rationale
Single notebook vs modules
Notebook + src/ helpers
PRD wants one notebook; modules keep it maintainable
CV strategy
Stratified 5-fold + held-out fold for final calibration
Balances PRD requirement with tuning leakage risk
Primary metric
AUC-ROC
PRD primary; report PR-AUC alongside
Final model family
Likely LightGBM or CatBoost
Strong on tabular + SHAP support
Random seed
RANDOM_STATE = 42 everywhere
PRD reproducibility requirement
Imbalance default
Start with scale_pos_weight; compare SMOTE
Avoid assuming SMOTE wins
requirements.txt (pinned loosely):

pandas numpy scikit-learn xgboost lightgbm catboost
imbalanced-learn shap matplotlib seaborn plotly optuna
jupyter
Acceptance Criteria Checklist (from PRD §12)

 All 7 files loaded, joined correctly, no payments row blow-up

 Data validation report generated

 Train-test drift (PSI/KS) completed

 Target imbalance quantified and addressed

 Leakage audit documented and signed off

 ≥ 2 baselines + ≥ 3 advanced models compared on all 6 metrics

 CV reported with variance (mean ± std)

 Probability calibration (Brier + curve)

 Threshold optimized (KS / F1 / cost-sensitive)

 SHAP global + local explanations

 Segment performance (≥ 2 segments)

 Risk bands with per-band stats

 submission.csv generated

 Notebook + PDF delivered
Risks & Mitigations (Priority Order)
Risk	Mitigation
Payments leakage
Time-cutoff aggregation; explicit audit before Phase 4
Imbalance misleading metrics
Lead with AUC-ROC, PR-AUC, KS; never report accuracy alone
Optuna overfitting
Nested CV or untouched validation fold; report fold variance
Train/test drift
PSI flags; avoid overfitting to train-only feature distributions
SHAP vs EDA mismatch
Investigate before final narrative
Suggested Timeline
Phase	Duration	Cumulative
1. Data foundation
1–2 days
2 days
2. EDA + drift
1 day
3 days
3. Feature engineering
2 days
5 days
4. Baselines
0.5 day
5.5 days
5. Advanced + calibration
2–3 days
8 days
6. Evaluation + thresholds
1 day
9 days
7. SHAP
1 day
10 days
8. Scoring
0.5 day
10.5 days
9. Report
1–2 days
~12 days
Roughly 2–2.5 weeks for one ML engineer working full-time.

Suggested Build Order (First Sprint)
If you want to start implementation immediately, this sequence minimizes rework:

requirements.txt + folder scaffold
Data validation + payments aggregation (Phase 1 — highest risk)
Join + quick EDA (confirm imbalance ratio and join integrity)
Core ratio/behavioral features + leakage checklist
Baseline LR with stratified CV (sanity check pipeline end-to-end)
Then expand to advanced models, SHAP, and deliverables