import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

ROOT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_FILE = ROOT_DIR / "ml" / "data" / "processed" / "pune_hourly_features.parquet"
ARTIFACTS_DIR = ROOT_DIR / "ml" / "artifacts"
BUNDLE_FILE = ARTIFACTS_DIR / "stack_pm25_v1.joblib"
OUT_SUMMARY = ARTIFACTS_DIR / "eval_pm25_summary.json"


def chronological_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    return df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]


def eval_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def predict_all(bundle: dict, df_part: pd.DataFrame) -> dict[str, np.ndarray]:
    features = bundle["features"]
    model_names = bundle["model_names"]
    base_models = bundle["base_models"]
    meta_model = bundle["meta_model"]
    target = bundle["target"]

    X = df_part[features]
    y = df_part[target]

    preds: dict[str, np.ndarray] = {
        "naive_1h": (df_part[f"{target}_lag_1h"] if f"{target}_lag_1h" in df_part.columns else y.shift(1).bfill()).to_numpy(),
        "naive_24h": (df_part[f"{target}_lag_24h"] if f"{target}_lag_24h" in df_part.columns else y.shift(24).bfill()).to_numpy(),
    }

    base_matrix_cols = []
    for name in model_names:
        p = np.clip(base_models[name].predict(X), 0.0, None)
        preds[name] = p
        base_matrix_cols.append(p)

    meta_X = np.column_stack(base_matrix_cols)
    preds["equal_blend"] = np.mean(meta_X, axis=1)
    preds["stack_constrained"] = np.clip(meta_model.predict(meta_X), 0.0, None)
    return preds


def print_table(title: str, metrics_map: dict[str, dict[str, float]]) -> None:
    print(f"\n=== {title} ===")
    print(f"{'Model':<20} {'MAE':>10} {'RMSE':>10} {'R2':>10}")
    print("-" * 54)
    for name, m in metrics_map.items():
        print(f"{name:<20} {m['mae']:>10.4f} {m['rmse']:>10.4f} {m['r2']:>10.4f}")


def main() -> None:
    df = pd.read_parquet(PROCESSED_FILE).sort_values("datetime_utc").reset_index(drop=True)
    _, val_df, test_df = chronological_split(df)
    bundle = joblib.load(BUNDLE_FILE)

    target = bundle["target"]
    model_names = bundle["model_names"]
    meta_model = bundle["meta_model"]

    val_preds = predict_all(bundle, val_df)
    test_preds = predict_all(bundle, test_df)

    val_metrics = {name: eval_metrics(val_df[target], p) for name, p in val_preds.items()}
    test_metrics = {name: eval_metrics(test_df[target], p) for name, p in test_preds.items()}

    # Honest selection rule: decide strictly on validation RMSE, then report untouched test
    candidate_names = [*model_names, "equal_blend", "stack_constrained"]
    best_single_val = min(model_names, key=lambda n: val_metrics[n]["rmse"])
    promoted_model = min(candidate_names, key=lambda n: val_metrics[n]["rmse"])
    promote_stack = val_metrics["stack_constrained"]["rmse"] < val_metrics[best_single_val]["rmse"]

    summary = {
        "target": target,
        "bundle": str(BUNDLE_FILE.relative_to(ROOT_DIR)).replace("\\", "/"),
        "best_alpha": float(bundle.get("best_alpha", getattr(meta_model, "alpha", 0.0))),
        "meta_weights": {name: float(w) for name, w in zip(model_names, meta_model.coef_)},
        "meta_intercept": float(meta_model.intercept_),
        "best_single_val": best_single_val,
        "promoted_model_val": promoted_model,
        "stack_beats_best_single_val": bool(promote_stack),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }

    with open(OUT_SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print_table("Validation Set (Used for Alpha & Model Selection)", val_metrics)
    print_table("Held-Out Test Set (Untouched Final Evaluation)", test_metrics)
    print("\nMeta-weights:", summary["meta_weights"])
    print(f"Best single model (val RMSE): {best_single_val} ({val_metrics[best_single_val]['rmse']:.4f})")
    print(f"Stack beats best single on val? {promote_stack}")
    print(f"Promoted serving default: {promoted_model} (test RMSE: {test_metrics[promoted_model]['rmse']:.4f})")
    print(f"Saved evaluation summary to {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
