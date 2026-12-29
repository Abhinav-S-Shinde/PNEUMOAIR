import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

ROOT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_FILE = ROOT_DIR / "ml" / "data" / "processed" / "pune_hourly_features.parquet"
ARTIFACTS_DIR = ROOT_DIR / "ml" / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "pm2_5"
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
ALPHA_GRID = [1.0, 10.0, 100.0, 1000.0]


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    return [
        c for c in df.columns
        if c not in EXCLUDE_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]


def chronological_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    return df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]


def make_base_models() -> dict[str, object]:
    return {
        "lgbm": LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50000,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        ),
        "xgb": XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
        ),
        "rf": RandomForestRegressor(
            n_estimators=150,
            max_depth=16,
            min_samples_leaf=3,
            max_features=0.3,
            random_state=42,
            n_jobs=-1,
        ),
    }


def eval_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def fit_best_meta_model(
    meta_X_oof: np.ndarray,
    meta_y_oof: np.ndarray,
    meta_X_val: np.ndarray,
    y_val: pd.Series,
    alpha_grid: list[float],
) -> tuple[Ridge, float, list[dict]]:
    """Fit non-negative regularized Ridge meta-models and select alpha on val RMSE."""
    best_model: Ridge | None = None
    best_alpha = alpha_grid[0]
    best_rmse = float("inf")
    sweep: list[dict] = []

    for alpha in alpha_grid:
        candidate = Ridge(alpha=alpha, positive=True, fit_intercept=False)
        candidate.fit(meta_X_oof, meta_y_oof)
        val_pred = np.clip(candidate.predict(meta_X_val), 0.0, None)
        rmse = float(root_mean_squared_error(y_val, val_pred))
        sweep.append(
            {
                "alpha": float(alpha),
                "val_rmse": rmse,
                "weights": [float(w) for w in candidate.coef_],
            }
        )
        if rmse < best_rmse:
            best_rmse = rmse
            best_alpha = float(alpha)
            best_model = candidate

    assert best_model is not None
    return best_model, best_alpha, sweep


def main() -> None:
    df = pd.read_parquet(PROCESSED_FILE).sort_values("datetime_utc").reset_index(drop=True)
    train_df, val_df, test_df = chronological_split(df)
    feature_cols = get_feature_cols(df)

    # Strictly keep val_df for meta alpha tuning / model selection and test_df untouched
    X_train, y_train = train_df[feature_cols], train_df[TARGET_COL]
    X_val, y_val = val_df[feature_cols], val_df[TARGET_COL]
    X_test, y_test = test_df[feature_cols], test_df[TARGET_COL]

    model_names = ["lgbm", "xgb", "rf"]
    tscv = TimeSeriesSplit(n_splits=5)

    oof_preds = {name: np.full(len(train_df), np.nan) for name in model_names}
    oof_mask = np.zeros(len(train_df), dtype=bool)

    for fold, (tr_idx, va_idx) in enumerate(tscv.split(X_train), start=1):
        models = make_base_models()
        for name in model_names:
            m = models[name]
            m.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            oof_preds[name][va_idx] = m.predict(X_train.iloc[va_idx])
        oof_mask[va_idx] = True
        print(f"[OOF] Completed fold {fold}/5", flush=True)

    meta_X_oof = np.column_stack([oof_preds[name][oof_mask] for name in model_names])
    meta_y_oof = y_train.to_numpy()[oof_mask]

    # Fit final Level-0 models on train_df with identical hyperparameters as OOF folds
    final_base_models = make_base_models()
    val_base_preds: dict[str, np.ndarray] = {}
    test_base_preds: dict[str, np.ndarray] = {}

    for name in model_names:
        m = final_base_models[name]
        m.fit(X_train, y_train)
        val_base_preds[name] = np.clip(m.predict(X_val), 0.0, None)
        test_base_preds[name] = np.clip(m.predict(X_test), 0.0, None)

    meta_X_val = np.column_stack([val_base_preds[name] for name in model_names])
    meta_X_test = np.column_stack([test_base_preds[name] for name in model_names])

    meta_model, best_alpha, alpha_sweep = fit_best_meta_model(
        meta_X_oof, meta_y_oof, meta_X_val, y_val, ALPHA_GRID
    )

    equal_val_pred = np.mean(meta_X_val, axis=1)
    equal_test_pred = np.mean(meta_X_test, axis=1)
    stack_val_pred = np.clip(meta_model.predict(meta_X_val), 0.0, None)
    stack_test_pred = np.clip(meta_model.predict(meta_X_test), 0.0, None)

    naive_1h_test = test_df["pm2_5_lag_1h"] if "pm2_5_lag_1h" in test_df.columns else y_test.shift(1).bfill()
    naive_24h_test = test_df["pm2_5_lag_24h"] if "pm2_5_lag_24h" in test_df.columns else y_test.shift(24).bfill()

    val_candidates = {
        "lgbm": eval_metrics(y_val, val_base_preds["lgbm"]),
        "xgb": eval_metrics(y_val, val_base_preds["xgb"]),
        "rf": eval_metrics(y_val, val_base_preds["rf"]),
        "equal_blend": eval_metrics(y_val, equal_val_pred),
        "stack_constrained": eval_metrics(y_val, stack_val_pred),
    }
    best_single_name = min(model_names, key=lambda n: val_candidates[n]["rmse"])
    selected_model = min(val_candidates, key=lambda n: val_candidates[n]["rmse"])

    metrics = {
        "target": TARGET_COL,
        "rows_total": int(len(df)),
        "rows_train": int(len(train_df)),
        "rows_val": int(len(val_df)),
        "rows_test": int(len(test_df)),
        "num_features": int(len(feature_cols)),
        "best_alpha": best_alpha,
        "alpha_sweep": alpha_sweep,
        "meta_weights": {name: float(w) for name, w in zip(model_names, meta_model.coef_)},
        "meta_intercept": float(meta_model.intercept_),
        "best_single_val": best_single_name,
        "selected_model_val": selected_model,
        "val_metrics": val_candidates,
        "test_metrics": {
            "naive_1h": eval_metrics(y_test, naive_1h_test),
            "naive_24h": eval_metrics(y_test, naive_24h_test),
            "lgbm": eval_metrics(y_test, test_base_preds["lgbm"]),
            "xgb": eval_metrics(y_test, test_base_preds["xgb"]),
            "rf": eval_metrics(y_test, test_base_preds["rf"]),
            "equal_blend": eval_metrics(y_test, equal_test_pred),
            "stack_constrained": eval_metrics(y_test, stack_test_pred),
        },
    }

    bundle = {
        "target": TARGET_COL,
        "features": feature_cols,
        "model_names": model_names,
        "base_models": final_base_models,
        "meta_model": meta_model,
        "best_alpha": best_alpha,
        "selected_model": selected_model,
    }
    joblib.dump(bundle, ARTIFACTS_DIR / "stack_pm25_v1.joblib")
    with open(ARTIFACTS_DIR / "stack_pm25_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Saved stacking bundle to ml/artifacts/stack_pm25_v1.joblib", flush=True)
    print(f"Selected serving model (by val RMSE): {selected_model} (best single: {best_single_name})", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
