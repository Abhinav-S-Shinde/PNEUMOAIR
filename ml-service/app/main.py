import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.src.explain import explain_forecast_row
from ml.src.rhri import compute_rhri

DEFAULT_STACK_PATH = ROOT_DIR / "ml" / "artifacts" / "stack_pm25_v1.joblib"
DEFAULT_BASELINE_PATH = ROOT_DIR / "ml" / "artifacts" / "baseline_pm25_lgbm.joblib"
DEFAULT_FEATURES_PATH = ROOT_DIR / "ml" / "data" / "processed" / "pune_hourly_features.parquet"

PERSONAS = ["Asthma", "COPD", "Pediatric", "Geriatric", "Healthy Adult"]

MODEL_BUNDLE: Optional[Dict[str, Any]] = None
ACTIVE_MODEL: Any = None
ACTIVE_MODEL_NAME: str = "placeholder"
ACTIVE_ARTIFACT_PATH: Path = DEFAULT_STACK_PATH
LATEST_ROW_DF: Optional[pd.DataFrame] = None
ACTIVE_MODEL_VERSION: str = os.getenv("MODEL_VERSION", "stack-pm25-v1-lgbm")


def _load_ml_assets() -> None:
    """Load stacking bundle (with baseline fallback) and latest processed feature row."""
    global MODEL_BUNDLE, ACTIVE_MODEL, ACTIVE_MODEL_NAME, ACTIVE_ARTIFACT_PATH
    global LATEST_ROW_DF, ACTIVE_MODEL_VERSION

    stack_path = Path(os.getenv("STACK_MODEL_PATH", str(DEFAULT_STACK_PATH)))
    baseline_path = Path(os.getenv("BASELINE_MODEL_PATH", str(DEFAULT_BASELINE_PATH)))
    features_path = Path(os.getenv("PROCESSED_FEATURES_PATH", str(DEFAULT_FEATURES_PATH)))

    if stack_path.exists():
        MODEL_BUNDLE = joblib.load(stack_path)
        ACTIVE_ARTIFACT_PATH = stack_path
        selected = MODEL_BUNDLE.get("selected_model", "lgbm")
        base_models = MODEL_BUNDLE.get("base_models", {})
        if selected in base_models:
            ACTIVE_MODEL = base_models[selected]
            ACTIVE_MODEL_NAME = selected
        elif base_models:
            first_name = next(iter(base_models))
            ACTIVE_MODEL = base_models[first_name]
            ACTIVE_MODEL_NAME = first_name
        else:
            ACTIVE_MODEL = MODEL_BUNDLE.get("model")
            ACTIVE_MODEL_NAME = selected
        ACTIVE_MODEL_VERSION = os.getenv("MODEL_VERSION", f"stack-pm25-v1-{ACTIVE_MODEL_NAME}")
        print(f"[ML-Service] Loaded stack bundle from {stack_path} (selected={ACTIVE_MODEL_NAME})")
    elif baseline_path.exists():
        MODEL_BUNDLE = joblib.load(baseline_path)
        ACTIVE_ARTIFACT_PATH = baseline_path
        ACTIVE_MODEL = MODEL_BUNDLE.get("model")
        ACTIVE_MODEL_NAME = "lgbm_baseline"
        ACTIVE_MODEL_VERSION = os.getenv("MODEL_VERSION", "baseline-pm25-lgbm-v0.1")
        print(f"[ML-Service] Loaded fallback baseline artifact from {baseline_path}")
    else:
        MODEL_BUNDLE = None
        ACTIVE_MODEL = None
        ACTIVE_MODEL_NAME = "placeholder"
        ACTIVE_MODEL_VERSION = "placeholder-no-artifact"
        print(f"[ML-Service] Warning: no model artifact found at {stack_path} or {baseline_path}; using fallback.")

    if features_path.exists():
        df = pd.read_parquet(features_path)
        if "datetime_utc" in df.columns:
            df = df.sort_values("datetime_utc").reset_index(drop=True)
        LATEST_ROW_DF = df.tail(1).copy()
        print(f"[ML-Service] Loaded latest feature row from {features_path}")
    else:
        LATEST_ROW_DF = None
        print(f"[ML-Service] Warning: processed features not found at {features_path}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_ml_assets()
    yield


app = FastAPI(
    title="PneumoAir AI - Internal ML Service",
    version="0.2.0",
    description="Internal microservice for pollutant forecasts, TreeSHAP explanations, RHRI, and What-If runs.",
    lifespan=lifespan,
)


class ForecastRequest(BaseModel):
    station: str = Field(default="Revenue Colony-Shivajinagar, Pune")
    horizon_hours: int = Field(default=72, ge=1, le=72)


class HourlyForecastPoint(BaseModel):
    hour_offset: int
    timestamp: str
    pollutants: Dict[str, float]


class ForecastResponse(BaseModel):
    city: str
    station: str
    model_version: str
    generated_at: str
    data_source: str
    stale_data: bool
    horizon_hours: int
    forecasts: List[HourlyForecastPoint]


class ExplainRequest(BaseModel):
    station: str = Field(default="Revenue Colony-Shivajinagar, Pune")
    persona: str = Field(default="Asthma")


class WhatIfRequest(BaseModel):
    station: str = Field(default="Revenue Colony-Shivajinagar, Pune")
    persona: str = Field(default="Asthma")
    reductions_pct: Dict[str, float] = Field(default_factory=dict)


def _roll_pm25_features(state: Dict[str, float], next_pm25: float) -> None:
    """Shift causal pm2_5 lag features forward by 1 hour for autoregressive rollout."""
    lag_order = [168, 72, 48, 24, 12, 6, 3, 1]
    for idx, lag in enumerate(lag_order):
        key = f"pm2_5_lag_{lag}h"
        if key in state:
            if lag == 1:
                state[key] = float(next_pm25)
            else:
                older_key = f"pm2_5_lag_{lag_order[idx - 1]}h"
                if older_key in state:
                    state[key] = float(state[older_key])
    if "pm2_5_roll_mean_6h" in state:
        state["pm2_5_roll_mean_6h"] = round(
            (state["pm2_5_roll_mean_6h"] * 5.0 + next_pm25) / 6.0, 4
        )
    if "pm2_5_roll_mean_24h" in state:
        state["pm2_5_roll_mean_24h"] = round(
            (state["pm2_5_roll_mean_24h"] * 23.0 + next_pm25) / 24.0, 4
        )


def _predict_pm25_trajectory(horizon_hours: int, base_dt: datetime) -> List[float]:
    """Generate pm2_5 predictions using the active estimator or fallback."""
    if MODEL_BUNDLE is None or ACTIVE_MODEL is None or LATEST_ROW_DF is None or LATEST_ROW_DF.empty:
        return [58.0 for _ in range(horizon_hours)]

    feature_cols: List[str] = MODEL_BUNDLE["features"]
    row_dict = LATEST_ROW_DF.iloc[0].to_dict()

    state: Dict[str, float] = {}
    for col in feature_cols:
        val = row_dict.get(col, 0.0)
        state[col] = float(val) if pd.notna(val) else 0.0

    preds: List[float] = []
    for step in range(1, horizon_hours + 1):
        fut_dt = base_dt + timedelta(hours=step)
        hour = fut_dt.hour
        dow = fut_dt.weekday()

        if "hour" in state:
            state["hour"] = float(hour)
        if "day_of_week" in state:
            state["day_of_week"] = float(dow)
        if "hour_sin" in state:
            state["hour_sin"] = float(np.sin(2 * np.pi * hour / 24.0))
        if "hour_cos" in state:
            state["hour_cos"] = float(np.cos(2 * np.pi * hour / 24.0))
        if "dow_sin" in state:
            state["dow_sin"] = float(np.sin(2 * np.pi * dow / 7.0))
        if "dow_cos" in state:
            state["dow_cos"] = float(np.cos(2 * np.pi * dow / 7.0))

        x_input = pd.DataFrame([[state[c] for c in feature_cols]], columns=feature_cols)
        pred_val = max(0.0, float(ACTIVE_MODEL.predict(x_input)[0]))
        preds.append(round(pred_val, 2))
        _roll_pm25_features(state, pred_val)

    return preds


def _get_latest_pollutants(base_dt: datetime) -> Dict[str, float]:
    """Return latest pollutant levels (with predicted next-hour pm25) for RHRI/What-If."""
    base_pm25 = _predict_pm25_trajectory(1, base_dt)[0]
    latest_row = LATEST_ROW_DF.iloc[0] if (LATEST_ROW_DF is not None and not LATEST_ROW_DF.empty) else None

    def _val(col: str, default: float) -> float:
        if latest_row is not None and col in latest_row and pd.notna(latest_row[col]):
            return round(max(0.0, float(latest_row[col])), 2)
        return default

    return {
        "pm25": round(base_pm25, 2),
        "pm10": _val("pm10", 112.0),
        "no2": _val("nitrogen_dioxide", 29.0),
        "so2": _val("sulphur_dioxide", 10.5),
        "co": _val("carbon_monoxide", 450.0),
        "o3": _val("ozone", 26.0),
    }


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "pneumoair-ml-service",
        "model_loaded": ACTIVE_MODEL is not None,
        "selected_model": ACTIVE_MODEL_NAME,
        "features_loaded": LATEST_ROW_DF is not None and not LATEST_ROW_DF.empty,
        "model_version": ACTIVE_MODEL_VERSION,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/forecast", response_model=ForecastResponse)
def generate_forecast(req: ForecastRequest) -> ForecastResponse:
    now = datetime.now(timezone.utc)
    pm25_series = _predict_pm25_trajectory(req.horizon_hours, now)
    latest_pollutants = _get_latest_pollutants(now)

    points: List[HourlyForecastPoint] = []
    for h in range(1, req.horizon_hours + 1):
        ts = (now + timedelta(hours=h)).isoformat()
        points.append(
            HourlyForecastPoint(
                hour_offset=h,
                timestamp=ts,
                pollutants={
                    "pm25": pm25_series[h - 1],
                    "pm10": latest_pollutants["pm10"],
                    "no2": latest_pollutants["no2"],
                    "so2": latest_pollutants["so2"],
                    "co": latest_pollutants["co"],
                    "o3": latest_pollutants["o3"],
                },
            )
        )

    return ForecastResponse(
        city="Pune",
        station=req.station,
        model_version=ACTIVE_MODEL_VERSION,
        generated_at=now.isoformat(),
        data_source="Open-Meteo/Processed-Features",
        stale_data=False,
        horizon_hours=req.horizon_hours,
        forecasts=points,
    )


@app.post("/explain")
def explain_risk(req: ExplainRequest) -> dict:
    persona = req.persona if req.persona in PERSONAS else "Asthma"
    now = datetime.now(timezone.utc)
    latest_pollutants = _get_latest_pollutants(now)
    rhri_info = compute_rhri(latest_pollutants, persona)

    if LATEST_ROW_DF is not None and not LATEST_ROW_DF.empty:
        explain_info = explain_forecast_row(
            LATEST_ROW_DF,
            persona=persona,
            station=req.station,
            artifact_path=ACTIVE_ARTIFACT_PATH,
        )
    else:
        explain_info = {
            "method": "fallback_no_features",
            "top_drivers": [
                {"group": "pollutant_lags", "share_pct": 55.0, "direction": "increase"},
                {"group": "weather", "share_pct": 30.0, "direction": "increase"},
                {"group": "calendar", "share_pct": 15.0, "direction": "neutral"},
            ],
            "top_features": [],
            "explanation_text": (
                f"Fallback explanation for {persona} at {req.station}: "
                "processed feature row not loaded."
            ),
        }

    return {
        "station": req.station,
        "persona": rhri_info["persona"],
        "model_version": ACTIVE_MODEL_VERSION,
        "method": explain_info.get("method", "treeshap"),
        "pollutants": latest_pollutants,
        "rhri_score": rhri_info["rhri_score"],
        "risk_band": rhri_info["risk_band"],
        "dominant_pollutant": rhri_info["dominant_pollutant"],
        "contributions": rhri_info["contributions"],
        "disclaimer": rhri_info["disclaimer"],
        "top_drivers": explain_info["top_drivers"],
        "top_features": explain_info["top_features"],
        "explanation_text": explain_info["explanation_text"],
    }


@app.post("/whatif")
def run_whatif(req: WhatIfRequest) -> dict:
    persona = req.persona if req.persona in PERSONAS else "Asthma"
    now = datetime.now(timezone.utc)
    base_pollutants = _get_latest_pollutants(now)
    baseline_rhri = compute_rhri(base_pollutants, persona)

    simulated_pollutants: Dict[str, float] = {}
    for key, val in base_pollutants.items():
        cut_pct = max(0.0, min(100.0, float(req.reductions_pct.get(key, 0.0))))
        simulated_pollutants[key] = round(val * (1.0 - cut_pct / 100.0), 2)

    simulated_rhri = compute_rhri(simulated_pollutants, persona)

    return {
        "station": req.station,
        "persona": persona,
        "model_version": ACTIVE_MODEL_VERSION,
        "scenario_type": "statistical_input_scaling",
        "disclaimer": (
            "Statistical counterfactual on model inputs (not an atmospheric dispersion model); "
            f"{baseline_rhri['disclaimer']}"
        ),
        "baseline_pm25": base_pollutants["pm25"],
        "simulated_pm25": simulated_pollutants["pm25"],
        "baseline_rhri": baseline_rhri["rhri_score"],
        "simulated_rhri": simulated_rhri["rhri_score"],
        "baseline_risk_band": baseline_rhri["risk_band"],
        "simulated_risk_band": simulated_rhri["risk_band"],
        "baseline_pollutants": base_pollutants,
        "simulated_pollutants": simulated_pollutants,
    }
