from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT_PATH = ROOT_DIR / "ml" / "artifacts" / "stack_pm25_v1.joblib"

GROUP_LABELS = ("pollutant_lags", "weather", "calendar")
WEATHER_PREFIXES = (
    "temperature_",
    "relative_humidity_",
    "wind_speed_",
    "wind_direction_",
    "surface_pressure",
    "precipitation",
)
CALENDAR_NAMES = {
    "hour",
    "day_of_week",
    "month",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
}


def classify_feature_group(col_name: str) -> str:
    if col_name in CALENDAR_NAMES:
        return "calendar"
    if col_name.startswith(WEATHER_PREFIXES):
        return "weather"
    return "pollutant_lags"


def _compute_shap_values(model: Any, X_row: pd.DataFrame) -> Optional[np.ndarray]:
    try:
        import shap  # type: ignore

        explainer = shap.TreeExplainer(model)
        vals = explainer.shap_values(X_row)
        if isinstance(vals, list):
            vals = vals[0]
        arr = np.asarray(vals, dtype=float)
        return arr[0] if arr.ndim > 1 else arr
    except Exception:
        return None


def _fallback_feature_scores(model: Any, X_row: pd.DataFrame) -> np.ndarray:
    importances = getattr(model, "feature_importances_", None)
    if importances is None or len(importances) != X_row.shape[1]:
        return np.abs(X_row.iloc[0].to_numpy(dtype=float))
    imp = np.asarray(importances, dtype=float)
    centered = X_row.iloc[0].to_numpy(dtype=float)
    return imp * np.sign(centered)


def explain_forecast_row(
    row_df: pd.DataFrame,
    persona: str = "Asthma",
    station: str = "Revenue Colony-Shivajinagar, Pune",
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
    top_k: int = 5,
) -> Dict[str, Any]:
    if not artifact_path.exists():
        return {
            "station": station,
            "persona": persona,
            "method": "fallback_no_artifact",
            "top_drivers": [
                {"group": "pollutant_lags", "share_pct": 55.0, "direction": "increase"},
                {"group": "weather", "share_pct": 30.0, "direction": "increase"},
                {"group": "calendar", "share_pct": 15.0, "direction": "neutral"},
            ],
            "top_features": [],
            "explanation_text": (
                f"Fallback explanation for {persona} at {station}: model artifact not found."
            ),
        }

    bundle = joblib.load(artifact_path)
    features: List[str] = bundle["features"]
    base_models: Dict[str, Any] = bundle.get("base_models", {})
    selected_model: str = bundle.get("selected_model", "lgbm")
    meta_model = bundle.get("meta_model")

    X_row = pd.DataFrame(
        [[float(row_df.iloc[0].get(c, 0.0)) if pd.notna(row_df.iloc[0].get(c, 0.0)) else 0.0 for c in features]],
        columns=features,
    )

    method = "treeshap"
    weights: Dict[str, float] = {}
    if meta_model is not None and hasattr(meta_model, "coef_") and len(base_models) > 1:
        names = bundle.get("model_names", list(base_models.keys()))
        raw_w = np.maximum(0.0, np.asarray(meta_model.coef_, dtype=float))
        if raw_w.sum() > 0:
            norm_w = raw_w / raw_w.sum()
            weights = {n: float(w) for n, w in zip(names, norm_w)}

    if weights and sum(weights.values()) > 0 and any(w > 0 for w in weights.values()):
        blended = np.zeros(len(features), dtype=float)
        used_shap = False
        for name, w in weights.items():
            if w <= 0 or name not in base_models:
                continue
            sv = _compute_shap_values(base_models[name], X_row)
            if sv is None:
                method = "importance_fallback"
                sv = _fallback_feature_scores(base_models[name], X_row)
            else:
                used_shap = True
            blended += w * sv
        if not used_shap:
            method = "importance_fallback"
        contrib = blended
    else:
        model = base_models.get(selected_model) or next(iter(base_models.values()))
        sv = _compute_shap_values(model, X_row)
        if sv is None:
            method = "importance_fallback"
            contrib = _fallback_feature_scores(model, X_row)
        else:
            contrib = sv

    group_abs = {g: 0.0 for g in GROUP_LABELS}
    group_signed = {g: 0.0 for g in GROUP_LABELS}
    feature_items = []

    for col, val in zip(features, contrib):
        grp = classify_feature_group(col)
        group_abs[grp] += abs(float(val))
        group_signed[grp] += float(val)
        feature_items.append((col, grp, float(val)))

    total_abs = sum(group_abs.values()) or 1.0
    top_drivers = []
    for grp in GROUP_LABELS:
        share = round((group_abs[grp] / total_abs) * 100.0, 1)
        signed = group_signed[grp]
        direction = "increase" if signed > 1e-6 else ("decrease" if signed < -1e-6 else "neutral")
        top_drivers.append({"group": grp, "share_pct": share, "direction": direction})

    top_drivers.sort(key=lambda item: item["share_pct"], reverse=True)
    feature_items.sort(key=lambda item: abs(item[2]), reverse=True)
    top_features = [
        {
            "feature": col,
            "group": grp,
            "contribution": round(val, 4),
            "direction": "increase" if val >= 0 else "decrease",
        }
        for col, grp, val in feature_items[:top_k]
    ]

    lead = top_drivers[0]
    explanation_text = (
        f"For {persona} at {station}, {lead['group'].replace('_', ' ')} accounts for "
        f"{lead['share_pct']}% of current model attribution ({lead['direction']} pressure), "
        f"led by {top_features[0]['feature'] if top_features else 'recent PM2.5 lags'}."
    )

    return {
        "station": station,
        "persona": persona,
        "model_selected": selected_model,
        "method": method,
        "top_drivers": top_drivers,
        "top_features": top_features,
        "explanation_text": explanation_text,
    }