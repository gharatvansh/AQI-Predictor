"""
utils/aqi_calculator.py
-----------------------
Converts a predicted AQI scalar into a human-readable category using
the India CPCB (Central Pollution Control Board) AQI breakpoint table.

The dataset already contains computed AQI and category values, so this
utility is used only by the backend / frontend to label real-time
predictions returned by the model.
"""

from __future__ import annotations


# CPCB India AQI category breakpoints
# (upper bound exclusive on the right)
_BREAKPOINTS: list[tuple[int, int, str]] = [
    (0,   50,  "Good"),
    (51,  100, "Satisfactory"),
    (101, 200, "Moderate"),
    (201, 300, "Poor"),
    (301, 400, "Very Poor"),
    (401, 500, "Severe"),
]

# Colour codes for the frontend — keyed by category name
CATEGORY_COLORS: dict[str, str] = {
    "Good":         "#00e400",
    "Satisfactory": "#92d050",
    "Moderate":     "#ffff00",
    "Poor":         "#ff7e00",
    "Very Poor":    "#ff0000",
    "Severe":       "#7e0023",
}


def aqi_to_category(aqi: float) -> str:
    """
    Return the CPCB AQI category string for a given AQI value.

    Parameters
    ----------
    aqi : Predicted AQI (will be rounded to int for lookup).

    Returns
    -------
    Category string, e.g. "Moderate".
    """
    aqi_int = int(round(aqi))
    for low, high, category in _BREAKPOINTS:
        if low <= aqi_int <= high:
            return category
    # Beyond 500 is still Severe
    return "Severe"


def aqi_to_color(aqi: float) -> str:
    """Return the hex colour associated with the AQI category."""
    return CATEGORY_COLORS.get(aqi_to_category(aqi), "#7e0023")
