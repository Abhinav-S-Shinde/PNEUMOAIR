from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "ml" / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "ml" / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

POLLUTANT_COLS = [
    "pm2_5",
    "pm10",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "carbon_monoxide",
    "ozone",
]
WEATHER_COLS = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "precipitation",
]
LAGS = [1, 3, 6, 12, 24, 48, 72, 168]
ROLL_WINDOWS = [6, 24, 168]


def time_ordered_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological split: train (70%), validation (15%), held-out test (15%)."""
    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    return (
        df.iloc[:train_end].copy(),
        df.iloc[train_end:val_end].copy(),
        df.iloc[val_end:].copy(),
    )


def add_missingness_and_spike_flags(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Record missingness and flag IQR/3-sigma spikes without deleting real events."""
    for col in cols:
        for part in (train_df, val_df, test_df):
            part[f"{col}_was_missing"] = part[col].isna().astype(int)

        s_train = train_df[col].dropna()
        q1, q3 = np.percentile(s_train, [25, 75])
        iqr = q3 - q1
        iqr_upper = q3 + 1.5 * iqr
        sigma_upper = s_train.mean() + 3.0 * s_train.std()
        thresh = max(iqr_upper, sigma_upper)

        for part in (train_df, val_df, test_df):
            part[f"{col}_spike_flag"] = (part[col] > thresh).fillna(False).astype(int)

    return train_df, val_df, test_df


def impute_with_knn(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    num_cols: list[str],
    n_neighbors: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, KNNImputer]:
    """Fit KNNImputer strictly on training data to avoid data leakage."""
    imputer = KNNImputer(n_neighbors=n_neighbors)
    train_df[num_cols] = imputer.fit_transform(train_df[num_cols])
    val_df[num_cols] = imputer.transform(val_df[num_cols])
    test_df[num_cols] = imputer.transform(test_df[num_cols])
    return train_df, val_df, test_df, imputer


def build_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create strictly past-known lag, rolling, and cyclical calendar features."""
    out = df.copy().sort_values("datetime_utc").reset_index(drop=True)
    dt = pd.to_datetime(out["datetime_utc"], utc=True)

    out["hour"] = dt.dt.hour
    out["day_of_week"] = dt.dt.day_of_week
    out["month"] = dt.dt.month
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)
    out["dow_sin"] = np.sin(2 * np.pi * out["day_of_week"] / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out["day_of_week"] / 7.0)

    base_series = POLLUTANT_COLS + ["temperature_2m", "relative_humidity_2m", "wind_speed_10m"]
    lag_roll_cols: dict[str, pd.Series] = {}
    for col in out.columns:
        if col.endswith("_was_missing") or col.endswith("_spike_flag"):
            out[col] = out[col].shift(1)

    for col in base_series:
        if col not in out.columns:
            continue
        for lag in LAGS:
            lag_roll_cols[f"{col}_lag_{lag}h"] = out[col].shift(lag)
        past_only = out[col].shift(1)
        for win in ROLL_WINDOWS:
            lag_roll_cols[f"{col}_roll_mean_{win}h"] = past_only.rolling(win, min_periods=1).mean()
            lag_roll_cols[f"{col}_roll_std_{win}h"] = past_only.rolling(win, min_periods=1).std().fillna(0.0)

    if lag_roll_cols:
        out = pd.concat([out, pd.DataFrame(lag_roll_cols, index=out.index)], axis=1)

    return out


def main() -> None:
    src_path = RAW_DIR / "pune_openmeteo_hourly.parquet"
    df = pd.read_parquet(src_path)
    df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True)
    df = df.sort_values("datetime_utc").drop_duplicates(subset=["datetime_utc"]).reset_index(drop=True)

    available_num = [c for c in (POLLUTANT_COLS + WEATHER_COLS) if c in df.columns]
    train_df, val_df, test_df = time_ordered_split(df)
    train_df, val_df, test_df = add_missingness_and_spike_flags(train_df, val_df, test_df, available_num)
    train_df, val_df, test_df, _ = impute_with_knn(train_df, val_df, test_df, available_num)

    combined = pd.concat([train_df, val_df, test_df], ignore_index=True)
    featured = build_causal_features(combined).dropna().reset_index(drop=True)

    out_file = PROCESSED_DIR / "pune_hourly_features.parquet"
    featured.to_parquet(out_file, index=False)
    print(f"Saved {len(featured)} rows and {featured.shape[1]} columns to {out_file}")


if __name__ == "__main__":
    main()