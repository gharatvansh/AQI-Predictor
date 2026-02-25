"""
models/train.py
---------------
Trains and compares three regression models on the processed AQI dataset:
  - LinearRegression      (interpretable baseline)
  - RandomForestRegressor (bagging ensemble)
  - XGBRegressor          (gradient boosting — typically best)

Workflow
--------
1. Load processed X/y from data/processed/
2. 5-Fold KFold CV on each model → CV R² scores
3. RandomizedSearchCV hyperparameter tuning (RF + XGB)
4. Final held-out test evaluation → R², RMSE, MAE
5. Select best model by test R²
6. Save best model → models/artifacts/best_model.joblib
7. Print comparison table

Run directly:
    python models/train.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score
from xgboost import XGBRegressor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import get_logger

log = get_logger(__name__)

ROOT          = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
ARTIFACTS_DIR = os.path.join(ROOT, "models", "artifacts")

N_FOLDS   = 5
N_ITER    = 20   # RandomizedSearchCV iterations
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Helper – evaluation metrics
# ---------------------------------------------------------------------------
def evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    r2   = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    log.info(f"[{name}]  R²={r2:.4f}  RMSE={rmse:.3f}  MAE={mae:.3f}")
    return {"model": name, "r2": r2, "rmse": rmse, "mae": mae}


# ---------------------------------------------------------------------------
# Hyperparameter search spaces
# ---------------------------------------------------------------------------
RF_PARAM_DIST = {
    "n_estimators":      [100, 200, 300, 500],
    "max_depth":         [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf":  [1, 2, 4],
    "max_features":      ["sqrt", "log2", 0.5],
}

XGB_PARAM_DIST = {
    "n_estimators":   [100, 200, 300, 500],
    "learning_rate":  [0.01, 0.05, 0.1, 0.2],
    "max_depth":      [3, 5, 7, 9],
    "subsample":      [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_alpha":      [0, 0.1, 1.0],
    "reg_lambda":     [1.0, 5.0, 10.0],
}


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------
def train() -> None:
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    # ---- Load data --------------------------------------------------------
    log.info("Loading processed data…")
    X_train = np.load(os.path.join(PROCESSED_DIR, "X_train.npy"))
    X_test  = np.load(os.path.join(PROCESSED_DIR, "X_test.npy"))
    y_train = np.load(os.path.join(PROCESSED_DIR, "y_train.npy"))
    y_test  = np.load(os.path.join(PROCESSED_DIR, "y_test.npy"))

    with open(os.path.join(ARTIFACTS_DIR, "feature_columns.json")) as f:
        feature_cols = json.load(f)

    log.info(f"X_train: {X_train.shape}  X_test: {X_test.shape}")

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results: list[dict] = []
    trained_models: dict[str, object] = {}

    # ---- 1. Linear Regression (no tuning needed) --------------------------
    log.info("─" * 50)
    log.info("Training LinearRegression…")
    lr = LinearRegression()
    cv_scores = cross_val_score(lr, X_train, y_train, cv=kf, scoring="r2")
    log.info(f"  CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    lr.fit(X_train, y_train)
    trained_models["LinearRegression"] = lr
    results.append(evaluate("LinearRegression", y_test, lr.predict(X_test)))

    # ---- 2. Random Forest -------------------------------------------------
    log.info("─" * 50)
    log.info("Tuning RandomForestRegressor…")
    rf_base = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    rf_search = RandomizedSearchCV(
        rf_base,
        RF_PARAM_DIST,
        n_iter=N_ITER,
        cv=kf,
        scoring="r2",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=0,
    )
    rf_search.fit(X_train, y_train)
    best_rf = rf_search.best_estimator_
    log.info(f"  Best params: {rf_search.best_params_}")
    log.info(f"  Best CV R²: {rf_search.best_score_:.4f}")
    trained_models["RandomForest"] = best_rf
    results.append(evaluate("RandomForest", y_test, best_rf.predict(X_test)))

    # ---- 3. XGBoost -------------------------------------------------------
    log.info("─" * 50)
    log.info("Tuning XGBRegressor…")
    xgb_base = XGBRegressor(
        tree_method="hist",
        random_state=RANDOM_STATE,
        verbosity=0,
        n_jobs=-1,
    )
    xgb_search = RandomizedSearchCV(
        xgb_base,
        XGB_PARAM_DIST,
        n_iter=N_ITER,
        cv=kf,
        scoring="r2",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=0,
    )
    xgb_search.fit(X_train, y_train)
    best_xgb = xgb_search.best_estimator_
    log.info(f"  Best params: {xgb_search.best_params_}")
    log.info(f"  Best CV R²: {xgb_search.best_score_:.4f}")
    trained_models["XGBoost"] = best_xgb
    results.append(evaluate("XGBoost", y_test, best_xgb.predict(X_test)))

    # ---- Summary table ----------------------------------------------------
    log.info("─" * 50)
    log.info("MODEL COMPARISON")
    log.info(f"{'Model':<22} {'R²':>8} {'RMSE':>8} {'MAE':>8}")
    log.info("─" * 50)
    for r in results:
        log.info(f"{r['model']:<22} {r['r2']:>8.4f} {r['rmse']:>8.3f} {r['mae']:>8.3f}")

    # ---- Select + save best model ----------------------------------------
    best_result = max(results, key=lambda x: x["r2"])
    best_name   = best_result["model"]
    best_model  = trained_models[best_name]
    log.info(f"\n✓ Best model: {best_name} (R²={best_result['r2']:.4f})")

    model_path = os.path.join(ARTIFACTS_DIR, "best_model.joblib")
    joblib.dump(best_model, model_path)
    log.info(f"  Saved → {model_path}")

    # Save best model name for downstream use
    meta = {"best_model_name": best_name, **best_result}
    with open(os.path.join(ARTIFACTS_DIR, "training_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    log.info("Training complete ✓")


if __name__ == "__main__":
    train()
