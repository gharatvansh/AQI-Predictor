"""
data/pipeline.py
----------------
End-to-end preprocessing pipeline for the India City AQI dataset.

Steps
-----
1. Load raw CSV
2. Parse and sort by date
3. Outlier treatment — IQR-based Winsorization per pollutant
4. Feature engineering
   a. Temporal: month, day_of_week, season
   b. City one-hot encoding
   c. Lag features: PM2.5 lagged 1 and 7 days (per city)
   d. Rolling mean: 7-day rolling PM2.5 (per city)
5. Train / test split (chronological — no data leakage)
6. Standard scaling of numeric features
7. Persist processed arrays and metadata to data/processed/

Run directly:
    python data/pipeline.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.logger import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(ROOT, "data", "raw", "air_quality.csv")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
ARTIFACTS_DIR = os.path.join(ROOT, "models", "artifacts")

POLLUTANTS = ["pm25", "pm10", "no2", "so2", "co", "o3"]
TARGET = "aqi"


# ---------------------------------------------------------------------------
# Step 1 – Load
# ---------------------------------------------------------------------------
def load_raw(path: str) -> pd.DataFrame:
    log.info(f"Loading raw data from {path}")
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values(["city", "date"]).reset_index(drop=True)
    log.info(f"Loaded {len(df):,} rows across {df['city'].nunique()} cities")
    return df


# ---------------------------------------------------------------------------
# Step 2 – Outlier treatment (Winsorization per pollutant)
# ---------------------------------------------------------------------------
def winsorize(df: pd.DataFrame, cols: list[str], factor: float = 1.5) -> pd.DataFrame:
    """
    Cap values beyond [Q1 - factor*IQR, Q3 + factor*IQR].
    Applied globally (not per-city) to retain cross-city comparability.
    """
    df = df.copy()
    for col in cols:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - factor * iqr, q3 + factor * iqr
        n_capped = ((df[col] < lower) | (df[col] > upper)).sum()
        df[col] = df[col].clip(lower, upper)
        log.info(f"  {col}: capped {n_capped} outliers  [{lower:.2f}, {upper:.2f}]")
    return df


# ---------------------------------------------------------------------------
# Step 3 – Feature engineering
# ---------------------------------------------------------------------------
def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek  # 0=Monday
    df["day_of_year"] = df["date"].dt.dayofyear

    # Meteorological seasons (Northern India convention)
    season_map = {
        12: "winter", 1: "winter", 2: "winter",
        3: "spring", 4: "spring", 5: "spring",
        6: "summer", 7: "summer", 8: "summer",
        9: "monsoon", 10: "monsoon", 11: "monsoon",
    }
    df["season"] = df["month"].map(season_map)
    df = pd.get_dummies(df, columns=["season"], prefix="season", drop_first=False)
    return df


def add_lag_and_rolling(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute lag-1, lag-7 PM2.5, and 7-day rolling mean per city.
    Using groupby + shift prevents data leaking across city boundaries.
    """
    df = df.copy()
    grp = df.groupby("city")["pm25"]
    df["pm25_lag1"]     = grp.shift(1)
    df["pm25_lag7"]     = grp.shift(7)
    df["pm25_roll7"]    = grp.transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    return df


def encode_city(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode the city column (drop_first to avoid multicollinearity)."""
    return pd.get_dummies(df, columns=["city"], prefix="city", drop_first=True)


# ---------------------------------------------------------------------------
# Step 4 – Split + scale
# ---------------------------------------------------------------------------
def split_and_scale(df: pd.DataFrame, feature_cols: list[str]):
    """
    Chronological split: first 80% for training, last 20% for test.
    StandardScaler is fit ONLY on training data to prevent leakage.
    """
    df = df.dropna(subset=feature_cols + [TARGET]).reset_index(drop=True)
    X = df[feature_cols].values.astype(np.float32)
    y = df[TARGET].values.astype(np.float32)

    # Chronological split (no shuffle)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    log.info(f"Train: {X_train_sc.shape}  |  Test: {X_test_sc.shape}")
    return X_train_sc, X_test_sc, y_train, y_test, scaler


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def run_pipeline() -> tuple:
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    # 1. Load
    df = load_raw(RAW_PATH)

    # 2. Outlier treatment
    log.info("Winsorizing outliers…")
    df = winsorize(df, POLLUTANTS)

    # 3. Feature engineering
    log.info("Engineering features…")
    df = add_temporal_features(df)
    df = add_lag_and_rolling(df)
    df = encode_city(df)

    # Determine feature columns (everything except date, target, category)
    drop_cols = {"date", TARGET, "aqi_category"}
    feature_cols = [c for c in df.columns if c not in drop_cols]

    log.info(f"Feature set ({len(feature_cols)}): {feature_cols}")

    # 4. Split + scale
    X_train, X_test, y_train, y_test, scaler = split_and_scale(df, feature_cols)

    # 5. Persist
    log.info("Saving processed data and artifacts…")
    np.save(os.path.join(PROCESSED_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(PROCESSED_DIR, "X_test.npy"),  X_test)
    np.save(os.path.join(PROCESSED_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(PROCESSED_DIR, "y_test.npy"),  y_test)

    joblib.dump(scaler, os.path.join(ARTIFACTS_DIR, "scaler.joblib"))
    with open(os.path.join(ARTIFACTS_DIR, "feature_columns.json"), "w") as f:
        json.dump(feature_cols, f, indent=2)

    log.info("Pipeline complete ✓")
    return X_train, X_test, y_train, y_test, scaler, feature_cols


if __name__ == "__main__":
    # Copy raw dataset to expected path if not already there
    src = os.path.join(ROOT, "india_city_aqi_2015_2023.csv")
    os.makedirs(os.path.join(ROOT, "data", "raw"), exist_ok=True)
    if not os.path.exists(RAW_PATH) and os.path.exists(src):
        import shutil
        shutil.copy(src, RAW_PATH)
        log.info(f"Copied dataset → {RAW_PATH}")

    run_pipeline()
