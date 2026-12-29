import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import pandas as pd
import requests
from dotenv import load_dotenv
from openaq import OpenAQ

# Load environment variables from .env (if present at repo root)
ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")

RAW_DIR = ROOT_DIR / "ml" / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

PILOT_LAT = float(os.getenv("PILOT_LAT", "18.5204"))
PILOT_LON = float(os.getenv("PILOT_LON", "73.8567"))
OPENAQ_API_KEY = os.getenv("OPENAQ_API_KEY", "").strip()

# Pune station location IDs seen earlier in your OpenAQ exports
PUNE_STATIONS: Dict[str, int] = {
    "Mhada_Colony": 11609,
    "Hadapsar": 60658,
    "SPPU": 3409439,
    "Shivajinagar": 11613,
}

TARGET_PARAMETERS = {
    "pm25",
    "pm10",
    "no2",
    "so2",
    "co",
    "o3",
    "temperature",
    "relativehumidity",
    "wind_speed",
    "wind_direction",
}


def inspect_and_fetch_openaq(
    date_from: str = "2024-01-01T00:00:00Z",
    date_to: str | None = None,
    max_pages_per_sensor: int = 50,
) -> pd.DataFrame:
    """Top-down OpenAQ v3 flow: Location -> Sensors -> Measurements."""
    if not OPENAQ_API_KEY or OPENAQ_API_KEY == "replace-with-your-openaq-api-key":
        print("[OpenAQ] No valid OPENAQ_API_KEY found in .env; skipping OpenAQ pull.")
        return pd.DataFrame()

    if date_to is None:
        date_to = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    client = OpenAQ(api_key=OPENAQ_API_KEY)
    rows: List[dict] = []

    try:
        for station_label, loc_id in PUNE_STATIONS.items():
            print(f"\n[OpenAQ] Inspecting {station_label} (location_id={loc_id})...")
            try:
                loc_resp = client.locations.get(loc_id)
                if not getattr(loc_resp, "results", None):
                    print(f"  No location metadata returned for {loc_id}.")
                    continue

                loc_obj = loc_resp.results[0]
                dt_first = getattr(getattr(loc_obj, "datetime_first", None), "utc", None)
                dt_last = getattr(getattr(loc_obj, "datetime_last", None), "utc", None)
                print(f"  Available range on OpenAQ: {dt_first} -> {dt_last}")

                sensors = getattr(loc_obj, "sensors", []) or []
                for sensor in sensors:
                    param_name = getattr(getattr(sensor, "parameter", None), "name", "")
                    sensor_id = getattr(sensor, "id", None)
                    if param_name not in TARGET_PARAMETERS or sensor_id is None:
                        continue

                    print(f"  Fetching parameter='{param_name}' (sensor_id={sensor_id})...")
                    page = 1
                    while page <= max_pages_per_sensor:
                        meas = client.measurements.list(
                            sensors_id=sensor_id,
                            data="hours",
                            datetime_from=date_from,
                            datetime_to=date_to,
                            limit=1000,
                            page=page,
                        )
                        results = getattr(meas, "results", None) or []
                        if not results:
                            break

                        for r in results:
                            period = getattr(r, "period", None)
                            dt_from = getattr(getattr(period, "datetime_from", None), "utc", None)
                            rows.append(
                                {
                                    "source": "openaq",
                                    "station": station_label,
                                    "location_id": loc_id,
                                    "sensor_id": sensor_id,
                                    "parameter": param_name,
                                    "value": getattr(r, "value", None),
                                    "datetime_utc": dt_from,
                                }
                            )

                        if len(results) < 1000:
                            break
                        page += 1
                        time.sleep(0.35)
            except Exception as exc:
                print(f"  [OpenAQ] Error on {station_label} ({loc_id}): {exc}")
    finally:
        client.close()

    return pd.DataFrame(rows)


def fetch_open_meteo_fallback(
    start_date: str = "2024-01-01",
    end_date: str | None = None,
) -> pd.DataFrame:
    """Fetch continuous hourly air quality + weather series for Pune from Open-Meteo."""
    if end_date is None:
        end_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    aq_url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    aq_params = {
        "latitude": PILOT_LAT,
        "longitude": PILOT_LON,
        "hourly": "pm2_5,pm10,nitrogen_dioxide,sulphur_dioxide,carbon_monoxide,ozone",
        "start_date": start_date,
        "end_date": end_date,
        "timezone": "UTC",
    }

    weather_url = "https://archive-api.open-meteo.com/v1/archive"
    weather_params = {
        "latitude": PILOT_LAT,
        "longitude": PILOT_LON,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,surface_pressure,precipitation",
        "start_date": start_date,
        "end_date": end_date,
        "timezone": "UTC",
    }

    print(f"\n[Open-Meteo] Fetching hourly AQ & weather for Pune ({PILOT_LAT}, {PILOT_LON})...")
    aq_resp = requests.get(aq_url, params=aq_params, timeout=30)
    aq_resp.raise_for_status()
    df_aq = pd.DataFrame(aq_resp.json().get("hourly", {}))

    w_resp = requests.get(weather_url, params=weather_params, timeout=30)
    w_resp.raise_for_status()
    df_w = pd.DataFrame(w_resp.json().get("hourly", {}))

    if df_aq.empty or df_w.empty:
        return pd.DataFrame()

    df_merged = pd.merge(df_aq, df_w, on="time", how="outer")
    df_merged = df_merged.rename(columns={"time": "datetime_utc"})
    df_merged["source"] = "open-meteo"
    df_merged["station"] = "Pune_Grid_Fallback"
    return df_merged


def main() -> None:
    df_openaq = inspect_and_fetch_openaq(date_from="2024-01-01T00:00:00Z")
    if not df_openaq.empty:
        openaq_path = RAW_DIR / "pune_openaq_raw.parquet"
        df_openaq.to_parquet(openaq_path, index=False)
        print(f"\nSaved {len(df_openaq)} OpenAQ rows to {openaq_path}")
        if "parameter" in df_openaq.columns and "datetime_utc" in df_openaq.columns:
            print("OpenAQ parameters found:", sorted(df_openaq["parameter"].dropna().unique().tolist()))
            print("OpenAQ date span:", df_openaq["datetime_utc"].min(), "->", df_openaq["datetime_utc"].max())

    try:
        df_meteo = fetch_open_meteo_fallback(start_date="2024-01-01")
        if not df_meteo.empty:
            meteo_path = RAW_DIR / "pune_openmeteo_hourly.parquet"
            df_meteo.to_parquet(meteo_path, index=False)
            print(f"\nSaved {len(df_meteo)} hourly Open-Meteo rows to {meteo_path}")
            print("Columns:", list(df_meteo.columns))
            print("Missing values per column:\n", df_meteo.isna().sum())
    except Exception as exc:
        print(f"\n[Open-Meteo] Fallback fetch failed: {exc}")


if __name__ == "__main__":
    main()