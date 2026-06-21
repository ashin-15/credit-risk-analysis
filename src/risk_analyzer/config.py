from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PROCESSED_DIR = ARTIFACTS_DIR / "processed"
EDA_DIR = ARTIFACTS_DIR / "eda"
DRIFT_DIR = ARTIFACTS_DIR / "drift"
FEATURES_DIR = ARTIFACTS_DIR / "features"
MODELS_DIR = ARTIFACTS_DIR / "models"

CV_FOLDS = 5
OPTUNA_TRIALS = 20
OPTUNA_CV_FOLDS = 3

TARGET_COLUMN = "default_12m"
ID_COLUMN = "id"

# Columns dropped before modeling (redundant or identifiers).
DROP_BEFORE_MODELING = [
    ID_COLUMN,
    TARGET_COLUMN,
]

# Known redundant pairs from Phase 2 EDA — second column in each pair is dropped.
REDUNDANT_COLUMNS = [
    "pay_max_months_on_book",
    "pay_on_time_pct",
    "max_utilization_ratio",
    "pay_std_payment_amount",
    "pay_std_dpd",
]

LOG_TRANSFORM_COLUMNS = [
    "annual_income",
    "loan_amount",
    "total_debt",
    "total_loan_amount",
    "credit_limit",
    "total_repaid_amount",
]

WINSORIZE_COLUMNS = LOG_TRANSFORM_COLUMNS + [
    "pay_avg_payment_amount",
    "pay_max_dpd",
]

LOW_CARDINALITY_CATEGORICALS = ["gender", "home_ownership", "employment_type"]
ORDINAL_CATEGORICALS = {"education": ["High School", "Bachelors", "Masters", "PhD"]}
FREQUENCY_ENCODE_COLUMNS = ["purpose"]

RANDOM_STATE = 42

DATA_FILES = {
    "application": "application.csv",
    "bureau": "bureau.csv",
    "previous_loans": "previous_loans.csv",
    "payments": "payments.csv",
    "credit_card": "credit_card.csv",
    "train_labels": "train_labels.csv",
    "test": "test.csv",
}
