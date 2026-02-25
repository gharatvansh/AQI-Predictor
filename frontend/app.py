"""
frontend/app.py
---------------
Streamlit dashboard for the AQI Predictor.

Features
--------
- Sidebar sliders for 6 pollutants + city selector
- Calls the FastAPI /predict endpoint
- Displays AQI value with colour-coded category badge
- SHAP bar chart showing per-pollutant contribution
- Dark-themed, minimal, professional design

Run:
    streamlit run frontend/app.py
(FastAPI backend must be running on http://localhost:8000)
"""

from __future__ import annotations

import os
import sys

import requests
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.aqi_calculator import aqi_to_category, aqi_to_color, CATEGORY_COLORS

# ---------------------------------------------------------------------------
# Page config — must be FIRST Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AQI Predictor",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = os.environ.get("API_URL", "http://localhost:8000")

# ---------------------------------------------------------------------------
# Custom CSS — dark premium theme
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Dark gradient background */
    .stApp {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
        color: #e2e8f0;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(255,255,255,0.04);
        border-right: 1px solid rgba(255,255,255,0.08);
    }
    [data-testid="stSidebar"] label {
        color: #94a3b8 !important;
        font-size: 0.82rem;
    }

    /* Main headings */
    h1 { color: #7dd3fc !important; letter-spacing: -0.5px; }
    h2, h3 { color: #e2e8f0 !important; }

    /* AQI badge */
    .aqi-badge {
        display: inline-block;
        padding: 6px 18px;
        border-radius: 24px;
        font-size: 0.85rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-top: 4px;
    }

    /* AQI number */
    .aqi-number {
        font-size: 5rem;
        font-weight: 700;
        line-height: 1;
        margin: 0;
    }

    /* Card panels */
    .metric-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 16px;
    }

    /* Buttons */
    .stButton > button {
        width: 100%;
        background: linear-gradient(90deg, #0ea5e9, #6366f1);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 14px 0;
        font-size: 1rem;
        font-weight: 600;
        cursor: pointer;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.88; }

    /* Slider labels */
    .stSlider [data-testid="stThumbValue"] { color: #7dd3fc; }

    /* Footer */
    .footer {
        text-align: center;
        color: #475569;
        font-size: 0.75rem;
        margin-top: 40px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
CITIES = [
    "Delhi", "Mumbai", "Bengaluru", "Kolkata", "Chennai",
    "Hyderabad", "Lucknow", "Jaipur", "Pune", "Ahmedabad",
]

POLLUTANT_INFO = {
    "pm25": ("PM2.5 (µg/m³)",   0.0,  500.0, 60.0,  0.1),
    "pm10": ("PM10 (µg/m³)",    0.0,  600.0, 100.0, 0.5),
    "no2":  ("NO₂ (µg/m³)",     0.0,  200.0,  40.0, 0.1),
    "so2":  ("SO₂ (µg/m³)",     0.0,  200.0,  20.0, 0.1),
    "co":   ("CO (mg/m³)",      0.0,   20.0,   1.0,  0.01),
    "o3":   ("O₃ (µg/m³)",      0.0,  300.0,  50.0, 0.5),
}

FRIENDLY_NAMES = {
    "pm25": "PM2.5", "pm10": "PM10", "no2": "NO₂",
    "so2": "SO₂", "co": "CO", "o3": "O₃",
}


def call_predict(payload: dict) -> dict | None:
    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error("⚠️ Cannot reach the backend. Start: `uvicorn backend.main:app --reload`")
    except requests.exceptions.HTTPError as e:
        st.error(f"Backend error {e.response.status_code}: {e.response.text}")
    return None


def render_shap_chart(shap_values: dict[str, float]) -> None:
    """Render a horizontal SHAP contribution bar chart."""
    # Keep only pollutant-level features for clarity
    pollutant_keys = list(FRIENDLY_NAMES.keys())
    labels, values = [], []
    for key, name in FRIENDLY_NAMES.items():
        if key in shap_values:
            labels.append(name)
            values.append(shap_values[key])

    if not labels:
        st.info("No pollutant SHAP values returned.")
        return

    # Sort by abs value
    pairs = sorted(zip(labels, values), key=lambda x: abs(x[1]), reverse=True)
    labels, values = zip(*pairs)
    values = list(values)
    labels = list(labels)

    colors = ["#f87171" if v > 0 else "#34d399" for v in values]

    fig, ax = plt.subplots(figsize=(7, max(3, len(labels) * 0.55)))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#1a1a2e")

    bars = ax.barh(labels[::-1], values[::-1], color=colors[::-1],
                   height=0.55, edgecolor="none")

    ax.axvline(0, color="#475569", linewidth=0.8)
    ax.tick_params(colors="#94a3b8", labelsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")

    for bar, val in zip(bars, values[::-1]):
        x_pos = val + (max(abs(v) for v in values) * 0.02) if val >= 0 else val - (max(abs(v) for v in values) * 0.02)
        ha = "left" if val >= 0 else "right"
        ax.text(x_pos, bar.get_y() + bar.get_height() / 2,
                f"{val:+.2f}", va="center", ha=ha,
                color="#cbd5e1", fontsize=9)

    ax.set_xlabel("SHAP Value (impact on AQI)", color="#64748b", fontsize=10)
    ax.set_title("Pollutant Contributions", color="#e2e8f0", fontsize=12, pad=10)

    pos_patch = mpatches.Patch(color="#f87171", label="↑ Increases AQI")
    neg_patch = mpatches.Patch(color="#34d399", label="↓ Decreases AQI")
    ax.legend(handles=[pos_patch, neg_patch], facecolor="#1a1a2e",
              labelcolor="#94a3b8", fontsize=9, framealpha=0.5)

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
st.markdown("# 🌿 AQI Predictor")
st.markdown(
    "<p style='color:#64748b;margin-top:-12px;font-size:0.92rem;'>"
    "Enter pollutant readings to predict the Air Quality Index and understand"
    " which pollutants drive it.</p>",
    unsafe_allow_html=True,
)
st.divider()

# ---- Sidebar ---------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚗️ Pollutant Inputs")
    st.caption("Adjust the sliders to match your sensor readings.")
    st.markdown("---")

    city = st.selectbox("🏙️ City", CITIES, index=0)
    st.markdown("---")

    user_inputs: dict[str, float] = {}
    for key, (label, mn, mx, default, step) in POLLUTANT_INFO.items():
        user_inputs[key] = st.slider(label, min_value=mn, max_value=mx,
                                     value=default, step=step)

    st.markdown("---")
    predict_btn = st.button("🔍 Predict AQI", use_container_width=True)

# ---- Main columns ----------------------------------------------------------
col_left, col_right = st.columns([1, 1.6], gap="large")

with col_left:
    st.markdown("### 📊 Prediction Result")

    if predict_btn:
        now = datetime.now()
        payload = {
            **user_inputs,
            "city": city,
            "month": now.month,
            "day_of_week": now.weekday(),
            "day_of_year": now.timetuple().tm_yday,
        }
        with st.spinner("Running model…"):
            result = call_predict(payload)

        if result:
            aqi_val  = result["aqi"]
            category = result["aqi_category"]
            color    = result["aqi_color"]
            model_nm = result["model_name"]

            st.session_state["result"] = result

            st.markdown(
                f"<div class='metric-card'>"
                f"<p style='color:#64748b;font-size:0.8rem;margin-bottom:4px;'>Predicted AQI</p>"
                f"<p class='aqi-number' style='color:{color};'>{aqi_val:.0f}</p>"
                f"<span class='aqi-badge' style='background:{color}22;color:{color};'>"
                f"{category}</span>"
                f"<p style='color:#475569;font-size:0.75rem;margin-top:12px;'>"
                f"Model: {model_nm}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )

            # AQI scale reference
            st.markdown("#### AQI Scale Reference")
            for cat, clr in CATEGORY_COLORS.items():
                st.markdown(
                    f"<div style='display:flex;align-items:center;gap:10px;"
                    f"margin:3px 0;'>"
                    f"<div style='width:14px;height:14px;border-radius:50%;"
                    f"background:{clr};flex-shrink:0;'></div>"
                    f"<span style='color:#94a3b8;font-size:0.82rem;'>{cat}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
    else:
        st.markdown(
            "<div class='metric-card' style='text-align:center;color:#475569;'>"
            "<p style='font-size:2.5rem;margin:0'>🌫️</p>"
            "<p style='margin-top:8px;'>Adjust sliders and click<br><b>Predict AQI</b></p>"
            "</div>",
            unsafe_allow_html=True,
        )

with col_right:
    st.markdown("### 🔬 Feature Importance (SHAP)")

    if "result" in st.session_state and st.session_state["result"]:
        shap_vals = st.session_state["result"].get("shap_values", {})
        if shap_vals:
            render_shap_chart(shap_vals)
            st.caption(
                "SHAP values show each pollutant's contribution to the predicted AQI. "
                "Red bars push AQI up, green bars pull it down."
            )
        else:
            st.info("No SHAP values in response.")
    else:
        st.markdown(
            "<div class='metric-card' style='text-align:center;color:#475569;height:280px;"
            "display:flex;align-items:center;justify-content:center;'>"
            "<p>SHAP chart will appear here<br>after prediction.</p>"
            "</div>",
            unsafe_allow_html=True,
        )

# ---- Footer ----------------------------------------------------------------
st.markdown(
    "<div class='footer'>AQI Predictor · Built with Streamlit + FastAPI + SHAP</div>",
    unsafe_allow_html=True,
)
