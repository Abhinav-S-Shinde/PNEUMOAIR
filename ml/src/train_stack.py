import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

ROOT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_FILE = ROOT_DIR / "ml" / "data" / "processed" / "pune_hourly_features.parquet"
ARTIFACTS_DIR = ROOT_DIR / "ml" / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "pm2_5"
# Exclude datetime/metadata/target columns so features only use past/causal inputs
EXCLUDE_COLS = {
    "datetime_utc",
    "source",
    "station",
    "pm2_5",
    "pm10",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "carbon_monoxide",
    "ozone",
    f"{TARGET_COL}_was_missing",
    f"{TARGET_COL}_spike_flag",
}


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    cols = [
        c for c in df.columns
        if c not in EXCLUDE_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]
    return cols


def chronological_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    return df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]


def main() -> None:
    df = pd.read_parquet(PROCESSED_FILE).sort_values("datetime_utc").reset_index(drop=True)
    train_df, val_df, test_df = chronological_split(df)
    feature_cols = get_feature_cols(df)

    X_train, y_train = train_df[feature_cols], train_df[TARGET_COL]
    X_val, y_val = val_df[feature_cols], val_df[TARGET_COL]
    X_test, y_test = test_df[feature_cols], test_df[TARGET_COL]

    # Simple time-series baselines on the held-out test set
    naive_1h_pred = test_df["pm2_5_lag_1h"] if "pm2_5_lag_1h" in test_df.columns else y_test.shift(1).bfill()
    naive_24h_pred = test_df["pm2_5_lag_24h"] if "pm2_5_lag_24h" in test_df.columns else y_test.shift(24).bfill()

    baseline_model = LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50000,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    baseline_model.fit(
        X_train,
        y_train,
        eval_X=X_val,
        eval_y=y_val,
    )

    test_pred = baseline_model.predict(X_test)

    metrics = {
        "target": TARGET_COL,
        "rows_total": int(len(df)),
        "num_features": int(len(feature_cols)),
        "naive_1h_test": {
            "mae": float(mean_absolute_error(y_test, naive_1h_pred)),
            "rmse": float(root_mean_squared_error(y_test, naive_1h_pred)),
            "r2": float(r2_score(y_test, naive_1h_pred)),
        },
        "naive_24h_test": {
            "mae": float(mean_absolute_error(y_test, naive_24h_pred)),
            "rmse": float(root_mean_squared_error(y_test, naive_24h_pred)),
            "r2": float(r2_score(y_test, naive_24h_pred)),
        },
        "lgbm_baseline_test": {
            "mae": float(mean_absolute_error(y_test, test_pred)),
            "rmse": float(root_mean_squared_error(y_test, test_pred)),
            "r2": float(r2_score(y_test, test_pred)),
        },
    }

    joblib.dump(
        {"model": baseline_model, "features": feature_cols, "target": TARGET_COL},
        ARTIFACTS_DIR / "baseline_pm25_lgbm.joblib",
    )
    with open(ARTIFACTS_DIR / "baseline_pm25_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Saved baseline model to ml/artifacts/baseline_pm25_lgbm.joblib")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()