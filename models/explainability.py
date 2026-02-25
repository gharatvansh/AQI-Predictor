"""
models/explainability.py
------------------------
SHAP-based model explainability for the AQI Predictor.

Provides
--------
- Global feature importance: beeswarm summary plot saved to artifacts/
- `get_shap_values(model, X_sample, feature_cols)` — per-request SHAP
  importance dict used by the FastAPI backend.

Architecture note
-----------------
TreeExplainer is used for RandomForest and XGBoost (exact, fast).
LinearExplainer is used for LinearRegression (exact for linear models).
Both return SHAP values of the same shape — callers need not know which.

Run directly (generates global plot):
    python models/explainability.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe for server environments
import matplotlib.pyplot as plt
import joblib
import shap

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import get_logger

log = get_logger(__name__)

ROOT          = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
ARTIFACTS_DIR = os.path.join(ROOT, "models", "artifacts")


def _build_explainer(model, X_background: np.ndarray):
    """
    Instantiate the correct SHAP explainer for the given model type.
    X_background is a small representative sample used as the SHAP
    background distribution — 200 rows is sufficient.
    """
    model_type = type(model).__name__
    if model_type in ("RandomForestRegressor", "XGBRegressor", "GradientBoostingRegressor"):
        log.info(f"Using TreeExplainer for {model_type}")
        return shap.TreeExplainer(model)
    else:
        log.info(f"Using LinearExplainer for {model_type}")
        return shap.LinearExplainer(model, X_background)


def get_shap_values(
    model,
    X_sample: np.ndarray,
    feature_cols: list[str],
) -> dict[str, float]:
    """
    Compute SHAP values for a single sample and return as a dict.

    Parameters
    ----------
    model        : Trained scikit-learn / XGB model.
    X_sample     : 2-D array of shape (1, n_features) — already scaled.
    feature_cols : List of feature names aligned with X_sample columns.

    Returns
    -------
    {feature_name: shap_value, ...} — sorted descending by |value|.
    """
    explainer = _build_explainer(model, X_sample)
    shap_vals = explainer.shap_values(X_sample)

    # shap_vals may be (1, n_features) — take first row
    if shap_vals.ndim == 2:
        shap_vals = shap_vals[0]

    importance = {
        feat: float(round(val, 4))
        for feat, val in zip(feature_cols, shap_vals)
    }
    # Sort by absolute contribution descending
    importance = dict(
        sorted(importance.items(), key=lambda kv: abs(kv[1]), reverse=True)
    )
    return importance


def generate_global_summary(
    model,
    X_test: np.ndarray,
    feature_cols: list[str],
    out_path: str,
    max_display: int = 15,
) -> None:
    """
    Generate and save a SHAP beeswarm summary plot.

    Parameters
    ----------
    model        : Trained model.
    X_test       : Scaled test features.
    feature_cols : Feature names.
    out_path     : File path for the saved PNG.
    max_display  : Number of top features to show.
    """
    # Use a random background sample (max 500) for speed
    idx = np.random.choice(len(X_test), size=min(500, len(X_test)), replace=False)
    X_bg = X_test[idx]

    explainer = _build_explainer(model, X_bg)
    shap_vals = explainer.shap_values(X_bg)

    log.info(f"Generating SHAP summary plot → {out_path}")
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_vals,
        X_bg,
        feature_names=feature_cols,
        max_display=max_display,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("SHAP summary plot saved ✓")


if __name__ == "__main__":
    log.info("Loading artifacts for explainability…")
    model  = joblib.load(os.path.join(ARTIFACTS_DIR, "best_model.joblib"))
    X_test = np.load(os.path.join(PROCESSED_DIR, "X_test.npy"))

    with open(os.path.join(ARTIFACTS_DIR, "feature_columns.json")) as f:
        feature_cols = json.load(f)

    out_path = os.path.join(ARTIFACTS_DIR, "shap_summary.png")
    generate_global_summary(model, X_test, feature_cols, out_path)
    log.info("Explainability complete ✓")
