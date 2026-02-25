"""
backend/predictor.py
--------------------
PredictorService — loaded once at API startup, reused for every request.

Responsibilities
----------------
1. Reconstruct the same feature vector the training pipeline produced
   from a raw PollutantInput (user-provided pollutants + city).
2. Apply the saved StandardScaler.
3. Run model.predict().
4. Call SHAP explainer for per-prediction feature attribution.

Design note
-----------
We load artifacts once via a class instance held in app state — this
avoids re-loading ~hundreds of MB of model weights on every request.
The SHAP explainer is built lazily on first use and then cached on the
instance so subsequent calls are fast.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import joblib
import shap

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import get_logger
from utils.aqi_calculator import aqi_to_category, aqi_to_color

log = get_logger(__name__)

ROOT          = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS_DIR = os.path.join(ROOT, "models", "artifacts")

# Known cities in training set (determines one-hot columns)
KNOWN_CITIES = [
    "Ahmedabad", "Bengaluru", "Chennai", "Delhi",
    "Hyderabad", "Jaipur", "Kolkata", "Lucknow", "Mumbai", "Pune",
]
# `city_Delhi` is the reference category (dropped during encoding),
# so we create dummies for all others and set them from the input.
CITY_DUMMIES = [f"city_{c}" for c in KNOWN_CITIES if c != "Delhi"]


class PredictorService:
    """
    Singleton-style service object that holds all ML artefacts.
    Instantiate once, call `.predict(input_dict)` per request.
    """

    def __init__(self) -> None:
        self.model       = None
        self.scaler      = None
        self.feature_cols: list[str] = []
        self.model_name  = ""
        self._explainer  = None  # lazily built

    def load(self) -> None:
        """Load all artefacts from disk. Called during API startup."""
        log.info("Loading model artefacts…")
        self.model  = joblib.load(os.path.join(ARTIFACTS_DIR, "best_model.joblib"))
        self.scaler = joblib.load(os.path.join(ARTIFACTS_DIR, "scaler.joblib"))

        with open(os.path.join(ARTIFACTS_DIR, "feature_columns.json")) as f:
            self.feature_cols = json.load(f)

        with open(os.path.join(ARTIFACTS_DIR, "training_meta.json")) as f:
            meta = json.load(f)
        self.model_name = meta.get("best_model_name", type(self.model).__name__)
        log.info(f"Loaded model: {self.model_name}  |  features: {len(self.feature_cols)}")

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    # ------------------------------------------------------------------
    # Feature engineering (mirrors data/pipeline.py for a single row)
    # ------------------------------------------------------------------
    def _build_feature_row(self, inp: dict[str, Any]) -> np.ndarray:
        """
        Reconstruct the exact feature vector the model was trained on.

        Single-row prediction lacks historical context (no true lag/rolling),
        so we use the supplied PM2.5 value as a proxy for lag features.
        This is a deliberate approximation — in production you would pass
        the last 7 days of readings through a sliding-window cache.
        """
        POLLUTANTS = ["pm25", "pm10", "no2", "so2", "co", "o3"]

        # Hard-code reasonable defaults for temporal features
        # (month / season can optionally be passed via the API later)
        month       = int(inp.get("month", 6))
        day_of_week = int(inp.get("day_of_week", 3))
        day_of_year = int(inp.get("day_of_year", 180))

        # Season one-hot (spring=default)
        season_monsoon = 0; season_spring = 0
        season_summer  = 0; season_winter = 0
        if month in (12, 1, 2):   season_winter  = 1
        elif month in (3, 4, 5):  season_spring  = 1
        elif month in (6, 7, 8):  season_summer  = 1
        else:                     season_monsoon = 1

        pm25 = inp["pm25"]

        # City dummies
        city = str(inp.get("city", "Delhi")).strip()
        city_dummy = {cd: 0 for cd in CITY_DUMMIES}
        col_name = f"city_{city}"
        if col_name in city_dummy:
            city_dummy[col_name] = 1
        # If city == Delhi, all dummies stay 0 (reference category)

        # Build row aligned with feature_cols
        row_map: dict[str, float] = {
            "pm25":            inp["pm25"],
            "pm10":            inp["pm10"],
            "no2":             inp["no2"],
            "so2":             inp["so2"],
            "co":              inp["co"],
            "o3":              inp["o3"],
            "month":           month,
            "day_of_week":     day_of_week,
            "day_of_year":     day_of_year,
            "season_monsoon":  season_monsoon,
            "season_spring":   season_spring,
            "season_summer":   season_summer,
            "season_winter":   season_winter,
            "pm25_lag1":       pm25,     # proxy
            "pm25_lag7":       pm25,     # proxy
            "pm25_roll7":      pm25,     # proxy
            **city_dummy,
        }

        # Build vector in exact feature order
        row = np.array([row_map.get(c, 0.0) for c in self.feature_cols], dtype=np.float32)
        return row.reshape(1, -1)

    # ------------------------------------------------------------------
    # SHAP explainer (lazily initialised)
    # ------------------------------------------------------------------
    def _get_explainer(self, X_row: np.ndarray):
        if self._explainer is None:
            model_type = type(self.model).__name__
            if model_type in ("RandomForestRegressor", "XGBRegressor"):
                self._explainer = shap.TreeExplainer(self.model)
            else:
                self._explainer = shap.LinearExplainer(self.model, X_row)
        return self._explainer

    def _compute_shap(self, X_scaled: np.ndarray) -> dict[str, float]:
        explainer = self._get_explainer(X_scaled)
        sv = explainer.shap_values(X_scaled)
        if sv.ndim == 2:
            sv = sv[0]
        result = {
            feat: float(round(val, 4))
            for feat, val in zip(self.feature_cols, sv)
        }
        return dict(sorted(result.items(), key=lambda kv: abs(kv[1]), reverse=True))

    # ------------------------------------------------------------------
    # Public predict
    # ------------------------------------------------------------------
    def predict(self, inp: dict[str, Any]) -> dict[str, Any]:
        """
        Parameters
        ----------
        inp : dict with keys: pm25, pm10, no2, so2, co, o3, city

        Returns
        -------
        dict with aqi, aqi_category, aqi_color, shap_values, model_name
        """
        X_raw    = self._build_feature_row(inp)
        X_scaled = self.scaler.transform(X_raw)

        aqi_pred  = float(self.model.predict(X_scaled)[0])
        aqi_pred  = max(0.0, round(aqi_pred, 2))

        shap_vals = self._compute_shap(X_scaled)

        return {
            "aqi":          aqi_pred,
            "aqi_category": aqi_to_category(aqi_pred),
            "aqi_color":    aqi_to_color(aqi_pred),
            "shap_values":  shap_vals,
            "model_name":   self.model_name,
        }
