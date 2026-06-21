"""Advanced model definitions and Optuna hyperparameter tuning."""

from __future__ import annotations

from typing import Any

import optuna
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier

from risk_analyzer.config import OPTUNA_CV_FOLDS, OPTUNA_TRIALS, RANDOM_STATE
from risk_analyzer.model_evaluation import cross_validate_model, cv_mean_auc

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _pos_weight(y: pd.Series) -> float:
    negatives = (y == 0).sum()
    positives = (y == 1).sum()
    return negatives / max(positives, 1)


def build_random_forest(params: dict[str, Any]) -> RandomForestClassifier:
    return RandomForestClassifier(
        **params,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def build_xgboost(params: dict[str, Any], scale_pos_weight: float) -> XGBClassifier:
    return XGBClassifier(
        **params,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0,
    )


def build_lightgbm(params: dict[str, Any], scale_pos_weight: float) -> LGBMClassifier:
    return LGBMClassifier(
        **params,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )


def build_catboost(params: dict[str, Any]) -> CatBoostClassifier:
    return CatBoostClassifier(
        **params,
        auto_class_weights="Balanced",
        random_state=RANDOM_STATE,
        verbose=0,
    )


def _tune_random_forest(X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "max_depth": trial.suggest_int("max_depth", 4, 12),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 30),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        }
        model = build_random_forest(params)
        return cv_mean_auc(model, X, y, n_splits=OPTUNA_CV_FOLDS)

    study = optuna.create_study(direction="maximize", study_name="rf")
    study.optimize(objective, n_trials=OPTUNA_TRIALS, show_progress_bar=False)
    return study.best_params


def _tune_xgboost(X: pd.DataFrame, y: pd.Series, scale_pos_weight: float) -> dict[str, Any]:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        }
        model = build_xgboost(params, scale_pos_weight)
        return cv_mean_auc(model, X, y, n_splits=OPTUNA_CV_FOLDS)

    study = optuna.create_study(direction="maximize", study_name="xgb")
    study.optimize(objective, n_trials=OPTUNA_TRIALS, show_progress_bar=False)
    return study.best_params


def _tune_lightgbm(X: pd.DataFrame, y: pd.Series, scale_pos_weight: float) -> dict[str, Any]:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "num_leaves": trial.suggest_int("num_leaves", 16, 64),
        }
        model = build_lightgbm(params, scale_pos_weight)
        return cv_mean_auc(model, X, y, n_splits=OPTUNA_CV_FOLDS)

    study = optuna.create_study(direction="maximize", study_name="lgbm")
    study.optimize(objective, n_trials=OPTUNA_TRIALS, show_progress_bar=False)
    return study.best_params


def _tune_catboost(X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "iterations": trial.suggest_int("iterations", 100, 400),
            "depth": trial.suggest_int("depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
        }
        model = build_catboost(params)
        return cv_mean_auc(model, X, y, n_splits=OPTUNA_CV_FOLDS)

    study = optuna.create_study(direction="maximize", study_name="catboost")
    study.optimize(objective, n_trials=OPTUNA_TRIALS, show_progress_bar=False)
    return study.best_params


def tune_all_models(X: pd.DataFrame, y: pd.Series) -> dict[str, dict[str, Any]]:
    """Run Optuna tuning for all four advanced model families."""
    spw = _pos_weight(y)
    return {
        "random_forest": _tune_random_forest(X, y),
        "xgboost": _tune_xgboost(X, y, spw),
        "lightgbm": _tune_lightgbm(X, y, spw),
        "catboost": _tune_catboost(X, y),
    }


def build_tuned_model(name: str, params: dict[str, Any], y: pd.Series) -> Any:
    """Instantiate a tuned model from stored best hyperparameters."""
    spw = _pos_weight(y)
    builders = {
        "random_forest": lambda: build_random_forest(params),
        "xgboost": lambda: build_xgboost(params, spw),
        "lightgbm": lambda: build_lightgbm(params, spw),
        "catboost": lambda: build_catboost(params),
    }
    return builders[name]()


def evaluate_tuned_models(
    X: pd.DataFrame,
    y: pd.Series,
    best_params: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """5-fold CV evaluation with tuned hyperparameters."""
    results: dict[str, Any] = {}
    for name, params in best_params.items():
        model = build_tuned_model(name, params, y)
        results[name] = cross_validate_model(model, X, y, imbalance="class_weight")
        results[name]["best_params"] = params
    return results


def try_stacking(
    X: pd.DataFrame,
    y: pd.Series,
    best_params: dict[str, dict[str, Any]],
    cv_results: dict[str, Any],
    top_n: int = 3,
) -> dict[str, Any] | None:
    """Soft-vote ensemble of top models if it improves mean AUC."""
    ranked = sorted(
        cv_results.items(),
        key=lambda item: item[1]["summary"]["auc_roc"]["mean"],
        reverse=True,
    )[:top_n]

    estimators = [
        (name, build_tuned_model(name, best_params[name], y)) for name, _ in ranked
    ]
    stack = VotingClassifier(estimators=estimators, voting="soft", n_jobs=-1)
    stack_result = cross_validate_model(stack, X, y, imbalance="class_weight")

    best_single_auc = ranked[0][1]["summary"]["auc_roc"]["mean"]
    stack_auc = stack_result["summary"]["auc_roc"]["mean"]

    if stack_auc > best_single_auc:
        return {
            "models": [name for name, _ in ranked],
            "cv_result": stack_result,
        }
    return None
