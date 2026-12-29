import os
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
DEFAULT_ARTIFACT_PATH = ROOT_DIR / "ml" / "artifacts" / "baseline_pm25_lgbm.joblib"
DEFAULT_FEATURES_PATH = ROOT_DIR / "ml" / "data" / "processed" / "pune_hourly_features.parquet"

PERSONAS = ["Asthma", "COPD", "Pediatric", "Geriatric", "Healthy Adult"]

MODEL_BUNDLE: Optional[Dict[str, Any]] = None
LATEST_ROW_DF: Optional[pd.DataFrame] = None
ACTIVE_MODEL_VERSION: str = os.getenv("MODEL_VERSION", "baseline-pm25-lgbm-v0.1")


def _load_ml_assets() -> None:
    """Load trained baseline artifact and latest processed feature row into memory."""
    global MODEL_BUNDLE, LATEST_ROW_DF, ACTIVE_MODEL_VERSION

    artifact_path = Path(os.getenv("BASELINE_MODEL_PATH", str(DEFAULT_ARTIFACT_PATH)))
    features_path = Path(os.getenv("PROCESSED_FEATURES_PATH", str(DEFAULT_FEATURES_PATH)))

    if artifact_path.exists():
        MODEL_BUNDLE = joblib.load(artifact_path)
        ACTIVE_MODEL_VERSION = os.getenv("MODEL_VERSION", "baseline-pm25-lgbm-v0.1")
        print(f"[ML-Service] Loaded baseline artifact from {artifact_path}")
    else:
        MODEL_BUNDLE = None
        ACTIVE_MODEL_VERSION = "placeholder-no-artifact"
        print(f"[ML-Service] Warning: artifact not found at {artifact_path}; using fallback.")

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
    version="0.1.0",
    description="Internal microservice for pollutant forecasts, explanations, and What-If runs.",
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
    prev_val = state.get("pm2_5_lag_1h", next_pm25)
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
    _ = prev_val


def _predict_pm25_trajectory(horizon_hours: int, base_dt: datetime) -> List[float]:
    """Generate pm2_5 predictions using the loaded LightGBM baseline or fallback."""
    if MODEL_BUNDLE is None or LATEST_ROW_DF is None or LATEST_ROW_DF.empty:
        return [58.0 for _ in range(horizon_hours)]

    model = MODEL_BUNDLE["model"]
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
        pred_val = max(0.0, float(model.predict(x_input)[0]))
        preds.append(round(pred_val, 2))
        _roll_pm25_features(state, pred_val)

    return preds


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "pneumoair-ml-service",
        "model_loaded": MODEL_BUNDLE is not None,
        "features_loaded": LATEST_ROW_DF is not None and not LATEST_ROW_DF.empty,
        "model_version": ACTIVE_MODEL_VERSION,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/forecast", response_model=ForecastResponse)
def generate_forecast(req: ForecastRequest) -> ForecastResponse:
    now = datetime.now(timezone.utc)
    pm25_series = _predict_pm25_trajectory(req.horizon_hours, now)

    latest_row = LATEST_ROW_DF.iloc[0] if (LATEST_ROW_DF is not None and not LATEST_ROW_DF.empty) else None
    base_pm10 = float(latest_row["pm10"]) if latest_row is not None and "pm10" in latest_row else 112.0
    base_no2 = float(latest_row["nitrogen_dioxide"]) if latest_row is not None and "nitrogen_dioxide" in latest_row else 29.0
    base_so2 = float(latest_row["sulphur_dioxide"]) if latest_row is not None and "sulphur_dioxide" in latest_row else 10.5
    base_co = float(latest_row["carbon_monoxide"]) if latest_row is not None and "carbon_monoxide" in latest_row else 0.8
    base_o3 = float(latest_row["ozone"]) if latest_row is not None and "ozone" in latest_row else 26.0

    points: List[HourlyForecastPoint] = []
    for h in range(1, req.horizon_hours + 1):
        ts = (now + timedelta(hours=h)).isoformat()
        points.append(
            HourlyForecastPoint(
                hour_offset=h,
                timestamp=ts,
                pollutants={
                    "pm25": pm25_series[h - 1],
                    "pm10": round(base_pm10, 2),
                    "no2": round(base_no2, 2),
                    "so2": round(base_so2, 2),
                    "co": round(base_co, 2),
                    "o3": round(base_o3, 2),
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
    return {
        "station": req.station,
        "persona": persona,
        "model_version": ACTIVE_MODEL_VERSION,
        "rhri_score": 62.0,
        "risk_band": "High",
        "disclaimer": "Informational health advisory only; not a medical diagnosis.",
        "top_drivers": [
            {"group": "pollutant_lags", "share_pct": 52.0, "direction": "increase"},
            {"group": "weather", "share_pct": 30.0, "direction": "increase"},
            {"group": "calendar", "share_pct": 18.0, "direction": "neutral"},
        ],
        "explanation_text": (
            f"Baseline explanation for {persona} at {req.station}: "
            "recent pollutant lags and local weather conditions are the primary drivers."
        ),
    }


@app.post("/whatif")
def run_whatif(req: WhatIfRequest) -> dict:
    persona = req.persona if req.persona in PERSONAS else "Asthma"
    now = datetime.now(timezone.utc)
    base_pm25 = _predict_pm25_trajectory(1, now)[0]
    pm25_cut = max(0.0, min(100.0, float(req.reductions_pct.get("pm25", 0.0))))
    adjusted_pm25 = round(base_pm25 * (1.0 - pm25_cut / 100.0), 2)

    return {
        "station": req.station,
        "persona": persona,
        "model_version": ACTIVE_MODEL_VERSION,
        "scenario_type": "statistical_input_scaling",
        "disclaimer": "Statistical counterfactual on model inputs (not an atmospheric dispersion model); informational advisory only.",
        "baseline_pm25": base_pm25,
        "simulated_pm25": adjusted_pm25,
        "baseline_rhri": 62.0,
        "simulated_rhri": round(max(0.0, 62.0 * (1.0 - (pm25_cut * 0.5) / 100.0)), 1),
    }