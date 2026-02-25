"""
backend/schemas.py
------------------
Pydantic v2 request / response models for the AQI Predictor API.

Design decisions
----------------
- All pollutant fields have realistic physical upper bounds
  (e.g. PM2.5 rarely exceeds 1000 µg/m³ even in extreme events).
- `Field(ge=0)` enforces non-negative values — negative concentrations
  are physically impossible and likely indicate sensor errors.
- The response carries both the raw AQI scalar and the human-readable
  category so the frontend doesn't need to recompute it.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class PollutantInput(BaseModel):
    """
    Validated pollutant readings submitted by the user.
    All values are in µg/m³ except CO (mg/m³).
    """

    pm25: float = Field(..., ge=0, le=1000, description="PM2.5 concentration (µg/m³)")
    pm10: float = Field(..., ge=0, le=2000, description="PM10 concentration (µg/m³)")
    no2:  float = Field(..., ge=0, le=500,  description="NO₂ concentration (µg/m³)")
    so2:  float = Field(..., ge=0, le=500,  description="SO₂ concentration (µg/m³)")
    co:   float = Field(..., ge=0, le=50,   description="CO concentration (mg/m³)")
    o3:   float = Field(..., ge=0, le=500,  description="O₃ concentration (µg/m³)")
    city: str   = Field("Delhi", description="City name (used for encoding)")
    
    # Optional temporal fields with defaults representing a typical summer day 
    # (used by predictor.py if not provided)
    month:       int = Field(default=6, description="Month of the year (1-12)")
    day_of_week: int = Field(default=3, description="Day of the week (0=Mon, 6=Sun)")
    day_of_year: int = Field(default=180, description="Day of the year (1-365)")

    model_config = {"json_schema_extra": {
        "example": {
            "pm25": 85.0,
            "pm10": 120.0,
            "no2":  55.0,
            "so2":  18.0,
            "co":   1.2,
            "o3":   60.0,
            "city": "Delhi",
        }
    }}


class PredictionResponse(BaseModel):
    """Structured prediction result returned by /predict."""

    aqi:          float = Field(..., description="Predicted AQI value")
    aqi_category: str   = Field(..., description="CPCB AQI category (e.g. Moderate)")
    aqi_color:    str   = Field(..., description="Hex colour for the category")
    shap_values:  dict[str, float] = Field(
        ..., description="Per-feature SHAP values (sorted by |importance|)"
    )
    model_name:   str   = Field(..., description="Name of the model used for prediction")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
