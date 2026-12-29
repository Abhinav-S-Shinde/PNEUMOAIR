# Experiment Record — `pm2_5` Stacking Ablation (Frozen Baseline v2)

**Date:** 2026-12-29  
**Target:** `pm2_5` (1-step hourly forecast, leak-free causal features)  
**Dataset:** `ml/data/processed/pune_hourly_features.parquet`  
**Bundle:** `ml/artifacts/stack_pm25_v1.joblib`  
**Sources of truth:** `ml/artifacts/stack_pm25_metrics.json`, `ml/artifacts/eval_pm25_summary.json`

---

## 1. Split & Feature Configuration

| Setting | Value |
| --- | --- |
| Total rows | `25,728` |
| Train split (70%, OOF 5-fold `TimeSeriesSplit`) | `18,009` |
| Validation split (15%, alpha tuning & selection) | `3,859` |
| Held-out test split (15%, untouched final eval) | `3,860` |
| Numeric causal features | `161` |
| Target-derived flags excluded | `pm2_5_was_missing`, `pm2_5_spike_flag` |
| Meta-learner | `Ridge(alpha=1000.0, positive=True, fit_intercept=False)` |

### Base Model Hyperparameters (Consistent Across OOF & Final Fits)
- **LightGBM (`lgbm`)**: `n_estimators=300`, `learning_rate=0.05`, `num_leaves=31`, `subsample_for_bin=50000`, `random_state=42`
- **XGBoost (`xgb`)**: `n_estimators=300`, `learning_rate=0.05`, `max_depth=6`, `subsample=0.8`, `colsample_bytree=0.8`, `tree_method="hist"`, `random_state=42`
- **Random Forest (`rf`)**: `n_estimators=150`, `max_depth=16`, `min_samples_leaf=3`, `max_features=0.3`, `random_state=42`

---

## 2. Meta-Learner Alpha Sweep (Selected on Validation RMSE)

| `alpha` | Val RMSE | Weights `[lgbm, xgb, rf]` |
| ---: | ---: | --- |
| `1.0` | `3.080122` | `[1.022772, 0.0, 0.0]` |
| `10.0` | `3.080116` | `[1.022771, 0.0, 0.0]` |
| `100.0` | `3.080058` | `[1.022765, 0.0, 0.0]` |
| **`1000.0` (selected)** | **`3.079481`** | **`[1.022708, 0.0, 0.0]`** |

- **Selected meta-weights:** `{'lgbm': 1.022707636755736, 'xgb': 0.0, 'rf': 0.0}`
- **Meta-intercept:** `0.0`

---

## 3. Validation Set Metrics (`val_metrics`, `n = 3,859`)

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| `naive_1h` | `2.348406` | `4.394784` | `0.958984` |
| `naive_24h` | `7.441254` | `11.707099` | `0.708943` |
| **`lgbm` (promoted)** | **`1.671629`** | **`2.959030`** | **`0.981406`** |
| `xgb` | `1.725247` | `3.058964` | `0.980129` |
| `rf` | `1.886191` | `3.361294` | `0.976007` |
| `equal_blend` | `1.704594` | `3.042564` | `0.980341` |
| `stack_constrained` | `1.766447` | `3.079481` | `0.979861` |

---

## 4. Held-Out Test Set Metrics (`test_metrics`, `n = 3,860`, Untouched)

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| `naive_1h` | `2.058472` | `4.006476` | `0.964491` |
| `naive_24h` | `6.603316` | `10.967452` | `0.733911` |
| **`lgbm` (promoted)** | **`1.502653`** | **`2.926444`** | **`0.981055`** |
| `xgb` | `1.533960` | `2.990026` | `0.980223` |
| `rf` | `1.625714` | `3.179954` | `0.977630` |
| `equal_blend` | `1.504768` | `2.969842` | `0.980489` |
| `stack_constrained` | `1.573945` | `3.003547` | `0.980044` |

---

## 5. Model Selection Decision & Takeaways

- **Best single model (val RMSE):** `lgbm` (`2.959030`)
- **`stack_beats_best_single_val`:** `false`
- **Promoted serving default:** **`lgbm`** (`test MAE: 1.502653`, `test RMSE: 2.926444`, `test R²: 0.981055`)
- **Comparison vs. persistence baseline (`naive_1h`):** `lgbm` reduces test MAE by **27.0%** (`2.0585` → `1.5027`) and test RMSE by **27.0%** (`4.0065` → `2.9264`).
- **Key ablation findings:**
  1. Unconstrained `Ridge(alpha=1.0)` (prior v1 run) produced collinear negative weights (`lgbm: +1.9397`, `xgb: -0.8832`, `rf: -0.0146`), degrading test RMSE to `3.2595`. Non-negative regularized `Ridge` eliminated negative weights and improved `stack_constrained` test RMSE to `3.0035`.
  2. Tuning `rf` from `max_features="sqrt"` → `max_features=0.3` reduced RF test MAE from `2.3714` → `1.6257` and RMSE from `4.0742` → `3.1800`.
  3. **Why constrained `Ridge` zeroed out `xgb` and `rf` on 1-hour `pm2_5`:** All three tree models rely heavily on the same dominant short-term lag features (led by `pm2_5_lag_1h`, correlation `0.9817`), making their OOF predictions tightly collinear. Because `lgbm` consistently had the lowest OOF/validation error (`val RMSE: 2.9590` vs. `xgb: 3.0590` and `rf: 3.3613`), assigning any positive weight to `xgb` or `rf` only increased squared error once negative weights were disallowed (`positive=True`). The resulting `1.0227` weight on `lgbm` reflects a slight upward scale adjustment because OOF folds trained on fewer rows than the final fit, so the honest validation-based promotion rule retains standalone `lgbm`.

---

## 6. Reproduction Commands

```powershell
.\.venv\Scripts\python.exe -u ml/src/train_stack.py
.\.venv\Scripts\python.exe -u ml/src/evaluate.py
```
