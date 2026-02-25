"""
backend/main.py
---------------
FastAPI application entry point for the AQI Predictor.

Endpoints
---------
GET  /health   — Liveness probe; confirms model is loaded.
POST /predict  — Accepts PollutantInput, returns PredictionResponse.

Architecture decisions
----------------------
- `lifespan` context manager (FastAPI 0.93+) replaces deprecated
  @app.on_event("startup") — artefacts are loaded once and stored on
  app.state so handlers can access them without global variables.
- CORS middleware is added so the Streamlit frontend (different port)
  can call this API without browser security errors.
- Detailed HTTPException messages help callers debug bad inputs.

Run:
    uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from backend.schemas import HealthResponse, PollutantInput, PredictionResponse
from backend.predictor import PredictorService
from utils.logger import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Lifespan — load artefacts once at startup
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artefacts before accepting requests; clean up after shutdown."""
    service = PredictorService()
    try:
        service.load()
    except FileNotFoundError as exc:
        log.error(
            f"Artefact missing: {exc}\n"
            "Run  python data/pipeline.py  then  python models/train.py  first."
        )
    app.state.predictor = service
    yield
    # Nothing to release for a joblib model, but hook is here for future cleanup
    log.info("Shutting down AQI Predictor API.")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="AQI Predictor",
    description=(
        "Predict Air Quality Index from pollutant sensor readings. "
        "Powered by a tuned ML model with SHAP-based explanations."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Allow Streamlit (localhost:8501) and any other origin in development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Global exception handler — returns JSON instead of HTML on unhandled errors
# ---------------------------------------------------------------------------
@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    log.exception(f"Unhandled error on {request.url}: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Check server logs."},
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["Ops"])
async def health(request: Request) -> HealthResponse:
    """Liveness probe — confirms the API is up and the model is ready."""
    predictor: PredictorService = request.app.state.predictor
    return HealthResponse(status="ok", model_loaded=predictor.is_loaded)


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(payload: PollutantInput, request: Request) -> PredictionResponse:
    """
    Predict AQI from pollutant readings.

    - **pm25**: PM2.5 (µg/m³)
    - **pm10**: PM10 (µg/m³)
    - **no2**:  NO₂  (µg/m³)
    - **so2**:  SO₂  (µg/m³)
    - **co**:   CO   (mg/m³)
    - **o3**:   O₃   (µg/m³)
    - **city**: One of the 10 training cities (default: Delhi)
    """
    predictor: PredictorService = request.app.state.predictor

    if not predictor.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train the model first: python models/train.py",
        )

    try:
        result = predictor.predict(payload.model_dump())
    except Exception as exc:
        log.exception(f"Prediction failed: {exc}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(exc)}")

    log.info(
        f"Prediction: city={payload.city}  pm25={payload.pm25}  "
        f"→ AQI={result['aqi']}  ({result['aqi_category']})"
    )
    return PredictionResponse(**result)
