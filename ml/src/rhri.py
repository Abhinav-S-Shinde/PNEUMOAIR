from typing import Dict

PERSONA_WEIGHTS: Dict[str, Dict[str, float]] = {
    "Asthma": {"pm25": 0.36, "pm10": 0.16, "no2": 0.22, "o3": 0.16, "so2": 0.06, "co": 0.04},
    "COPD": {"pm25": 0.34, "pm10": 0.18, "no2": 0.20, "so2": 0.14, "co": 0.08, "o3": 0.06},
    "Pediatric": {"pm25": 0.35, "pm10": 0.18, "no2": 0.18, "o3": 0.15, "so2": 0.08, "co": 0.06},
    "Geriatric": {"pm25": 0.34, "pm10": 0.16, "no2": 0.18, "so2": 0.12, "co": 0.12, "o3": 0.08},
    "Healthy Adult": {"pm25": 0.30, "pm10": 0.20, "no2": 0.18, "o3": 0.16, "so2": 0.08, "co": 0.08},
}

# Reference normalization caps (approximate upper-bound scaling for 0-100 index)
CAPS: Dict[str, float] = {
    "pm25": 250.0,
    "pm10": 430.0,
    "no2": 400.0,
    "so2": 800.0,
    "co": 30000.0,  # ug/m3 scale matching Open-Meteo style values
    "o3": 240.0,
}

DISCLAIMER = "Informational health risk advisory only; not a medical diagnosis or treatment plan."


def risk_band(score: float) -> str:
    if score < 25.0:
        return "Low"
    if score < 50.0:
        return "Moderate"
    if score < 75.0:
        return "High"
    return "Severe"


def compute_rhri(pollutants: Dict[str, float], persona: str = "Asthma") -> dict:
    profile = persona if persona in PERSONA_WEIGHTS else "Healthy Adult"
    weights = PERSONA_WEIGHTS[profile]

    weighted_sum = 0.0
    contributions: Dict[str, float] = {}
    for key, w in weights.items():
        val = max(0.0, float(pollutants.get(key, 0.0)))
        norm = min(1.0, val / CAPS[key])
        contrib = w * norm * 100.0
        contributions[key] = round(contrib, 2)
        weighted_sum += contrib

    score = round(min(100.0, max(0.0, weighted_sum)), 1)
    top_pollutant = max(contributions, key=contributions.get)

    return {
        "persona": profile,
        "rhri_score": score,
        "risk_band": risk_band(score),
        "dominant_pollutant": top_pollutant,
        "contributions": contributions,
        "disclaimer": DISCLAIMER,
    }