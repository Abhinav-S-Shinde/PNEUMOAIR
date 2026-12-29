# PneumoAir AI — Project Documentation & Change Log

> Living record of repository setup, environment configuration, code changes, fixes, datasets, experiment metrics, and pending work. Update this file whenever meaningful changes are made.

**Last updated:** 2026-12-29

---

## 1. Project Overview & Status

PneumoAir AI is a multi-component air-quality forecasting and respiratory health risk platform (pilot city: **Pune**, `18.5204, 73.8567`).

| Component | Path | Status | Notes |
| --- | --- | --- | --- |
| Contracts / Samples | `contracts/` | Populated | `forecast-response.sample.json`, `risk-explain.sample.json`, `whatif-request.sample.json` |
| ML Data & Training | `ml/src/` | Implemented | `ingest.py`, `preprocess.py`, `train_stack.py`, `evaluate.py`, `rhri.py`, `explain.py` implemented |
| ML Datasets & Artifacts | `ml/data/`, `ml/artifacts/` | Baseline ready | Raw + processed Parquet files, stacking bundle & eval summary saved |
| ML Inference Service | `ml-service/` | Live (PM2.5) | `app/main.py` wired to `stack_pm25_v1.joblib` (`selected_model=lgbm`), `rhri.py`, and TreeSHAP `explain.py` |
| Backend Gateway | `server/` | Placeholder | `package.json`, `Dockerfile`, and `src/{routes,models,jobs,middleware}` empty |
| Frontend Client | `client/` | Placeholder | `package.json`, `Dockerfile`, and `src/{pages,components,services}` empty |
| Orchestration | `docker-compose.yml` | Placeholder | Empty (`0` bytes) |
| Documentation | `docs/` | Active | This log (`docs/PROJECT_LOG.md`); `diagrams/` and `experiments/` reserved |

---

## 2. Repository Structure

```text
PNEUMOAIR_AI/
├── contracts/                  # Sample JSON payloads & API contracts
├── ml/
│   ├── data/
│   │   ├── raw/                # Raw downloads (gitignored except .gitkeep)
│   │   ├── processed/          # Clean hourly feature Parquet tables
│   │   └── external/           # Weather / reference thresholds
│   ├── notebooks/              # EDA & experiments
│   ├── src/                    # ingest.py, preprocess.py, train_stack.py, evaluate.py, rhri.py, explain.py
│   ├── artifacts/              # Joblib models & metrics JSON
│   └── tests/                  # ML unit tests
├── ml-service/                 # FastAPI inference microservice
│   ├── app/                    # main.py, schemas.py
│   ├── Dockerfile
│   └── requirements.txt
├── server/                     # Node.js + Express + MongoDB gateway (planned)
├── client/                     # React + Tailwind CSS web app (planned)
├── docs/
│   ├── PROJECT_LOG.md          # This living documentation & change log
│   ├── diagrams/
│   └── experiments/
├── .env.example
├── .gitignore
└── docker-compose.yml
```

---

## 3. Environment & Security Audit

### Tooling Versions
- **Python (`.venv`)**: `3.13.13` (system launcher: `py -3.13`; `python` not on global PATH)
- **Package manager**: `uv` (`C:\Users\919096454996\.local\bin\uv.exe`) + `pip` inside `.venv`
- **Node.js / npm**: `v22.17.0` / `10.9.2` (not yet used; `server/` & `client/` `package.json` are empty)
- **Git**: `2.49.0.windows.1`
- **Docker**: Not installed on this machine

### Installed Python Packages (`.venv`)
Pinned in [`ml-service/requirements.txt`](../ml-service/requirements.txt) (plus CLI/data/test utilities):

| Package | Version | Purpose |
| --- | --- | --- |
| `fastapi` | `0.168.0` | Internal ML microservice API |
| `uvicorn[standard]` | `0.56.0` | ASGI server |
| `pydantic` | `2.14.4` | Request/response validation |
| `python-dotenv` | `1.2.4` | Loading `.env` configuration |
| `numpy` | `2.5.5` | Numerical computing |
| `pandas` | `3.1.2` | Time-series data frames |
| `pyarrow` | `26.0.1` | Parquet read/write |
| `scikit-learn` | `1.10.0` | KNN imputation, metrics, baseline/meta models |
| `xgboost` | `3.4.1` | Planned Level-0 stacking model |
| `lightgbm` | `4.7.0` | Level-0 / baseline regressor |
| `shap` | `0.54.1` | TreeSHAP explanations |
| `joblib` | `1.6.0` | Model artifact serialization |
| `openaq` | `1.2.0` | OpenAQ v3 API client |
| `requests` | `2.34.2` | Open-Meteo / HTTP ingestion |
| `pytest` | `9.2.0` | Unit testing |
| `pip-audit` | `2.10.1` | Vulnerability scanning |

### Security Audit Log
- **2026-12-14 (Initial scan)**: `pip-audit` flagged 8 advisories strictly in bundled `pip==26.0.1` (`PYSEC-2026-196`, `PYSEC-2026-2875`, `PYSEC-2026-2876`, `PYSEC-2026-3721`). Zero advisories in project packages.
- **2026-12-14 (Remediation)**: Upgraded `pip` inside `.venv` (`>=26.2.0`). Re-ran `.\.venv\Scripts\pip-audit.exe` → **`No known vulnerabilities found`**.
- **2026-12-14 (Post-`openaq` scan)**: Installed `openaq==1.2.0` and re-ran `pip-audit` → **`No known vulnerabilities found`**.

---

## 4. Chronological Change Log

### 2026-12-14
1. **Scaffolded repository structure**
   - Initially created under `PNEUMOAIR_AI/pneumoair/`, then flattened directly into `PNEUMOAIR_AI/` and removed the redundant `pneumoair/` wrapper folder.
   - Created `.gitignore` ignoring `.env`, `__pycache__/`, `*.pyc`, `.venv/`, `venv/`, `node_modules/`, `dist/`, `build/`, and `ml/data/raw/*` (keeping `!ml/data/raw/.gitkeep`).
2. **Created `.venv` and installed audited Python dependencies**
   - Set up `.venv` with Python `3.13.13`.
   - Installed `ml-service` and `ml` packages (listed in Section 3) + upgraded `pip` to eliminate advisories.
   - Populated `ml-service/requirements.txt` with pinned versions.
   - Verified `ml-service/app/main.py` imports cleanly (`PneumoAir AI - Internal ML Service`).
3. **Installed `openaq==1.2.0` and fixed `ml/src/ingest.py`**
   - **Issue**: `Measurements.list() missing 1 required positional argument: 'data'`.
   - **Cause**: `openaq==1.2.0`'s `Measurements.list()` requires `data` (`"measurements"`, `"hours"`, `"days"`, or `"years"`).
   - **Fix**: Added `data="hours"` to `client.measurements.list(...)` in `ml/src/ingest.py` (lines 85–92) to match `datetime_from`/`datetime_to` and hourly pipeline expectations.
   - **Outcome**: Initial run fetched 160,338 OpenAQ rows before hitting a transient DNS drop; subsequent run populated both `pune_openaq_raw.parquet` and `pune_openmeteo_hourly.parquet`.
4. **Cleaned up pandas warnings in `ml/src/preprocess.py`**
   - Replaced deprecated `dt.dt.dayofweek` with `dt.dt.day_of_week` (line 88) to silence `Pandas4Warning`.
   - Collected lag and rolling features in a dictionary and joined once via `pd.concat(..., axis=1)` to silence `PerformanceWarning: DataFrame is highly fragmented`.
   - Verified exit code `0`, zero warnings, `25728 rows × 172 columns`.
5. **Fixed LightGBM deprecation warning in `ml/src/train_stack.py`**
   - Replaced `eval_set=[(X_val, y_val)]` with `eval_X=X_val, eval_y=y_val` to silence `LGBMDeprecationWarning`.
   - Verified bit-for-bit identical metrics and zero warnings.
6. **Performed target leakage audit & hardened causality**
   - Confirmed `pm2_5` (`TARGET_COL`) and all `EXCLUDE_COLS` are excluded from `X_train`, `X_val`, `X_test`, and no feature equals current-`t` `pm2_5`.
   - Identified that `pm2_5_was_missing` and `pm2_5_spike_flag` were computed at time `t` and included in `feature_cols`.
   - **Fixes**:
     - Added `f"{TARGET_COL}_was_missing"` and `f"{TARGET_COL}_spike_flag"` to `EXCLUDE_COLS` in `ml/src/train_stack.py`.
     - Shifted all `*_was_missing` and `*_spike_flag` columns by `1` hour (`shift(1)`) in `build_causal_features()` inside `ml/src/preprocess.py` so flags are strictly causal ($t-1$).
   - Re-ran both `preprocess.py` and `train_stack.py` cleanly with zero warnings (updated metrics in Section 6).

### 2026-12-29
7. **Diagnosed GitHub push error**
   - Verified local commit `0a88251` on `main` (25 files, clean working tree, `.env` and `ml/data/raw/*` properly excluded).
   - Remote `origin`: `https://github.com/Abhinav-S-Shinde/PNEUMOAIR.git` (currently empty; no `origin/main` yet).
   - Error observed: `Failed to connect to github.com port 443 after 21375 ms: Could not connect to server` (intermittent Windows TCP connect timeout; DNS resolved to `135.235.149.144`, no proxy configured). `git -c http.ipresolve=4 ls-remote origin` succeeded cleanly.
8. **Created this living documentation file (`docs/PROJECT_LOG.md`)**
   - Consolidated setup, security audit, changes, datasets, metrics, runbook, and next steps into one structured document.
9. **Fixed `KeyboardInterrupt` slowdown & LightGBM warnings in `ml/src/train_stack.py`**
   - **Cause**: Script was interrupted inside `RandomForestRegressor.fit()` (`joblib.Parallel(prefer="threads")`) because default `max_features=1.0` evaluated all `161` features at every split across 6 fits (5 `TimeSeriesSplit` folds + 1 final fit), taking minutes per fold. Additionally, `eval_set=[...]` had returned in both `LGBMRegressor.fit()` calls.
   - **Updates**: Set `max_features="sqrt"` on `RandomForestRegressor`, replaced `eval_set=[...]` with `eval_X=...` / `eval_y=...` in both fit calls, and added `flush=True` to the fold progress `print`.
   - **Outcome**: Completed cleanly in `2m43s` (exit code `0`, zero warnings), saving `ml/artifacts/stack_pm25_v1.joblib` and `ml/artifacts/stack_pm25_metrics.json`. Note: `Ridge(alpha=1.0)` learned collinear weights (`lgbm: +1.9397`, `xgb: -0.8832`, `rf: -0.0146`), making `stack_ridge` worse than standalone `lgbm`/`xgb` — consider `Ridge(positive=True)` or stronger regularization next.
10. **Upgraded `ml/src/train_stack.py` to non-negative stacking & implemented `ml/src/evaluate.py`**
   - **Changes to `ml/src/train_stack.py`**:
     - Replaced unconstrained `Ridge(alpha=1.0)` with `Ridge(alpha=..., positive=True, fit_intercept=False)` sweeping `alpha` in `[1.0, 10.0, 100.0, 1000.0]` on validation RMSE.
     - Moved `TimeSeriesSplit(n_splits=5)` OOF training strictly inside `train_df` (`18,009` rows) so `val_df` (`3,859` rows) is clean for alpha tuning & model selection and `test_df` (`3,860` rows) stays untouched.
     - Removed redundant `eval_X`/`eval_y` from `LGBMRegressor.fit()` (no early stopping callback was attached, keeping OOF and final fits 100% consistent at 300 trees).
     - Tuned `RandomForestRegressor` to `max_features=0.3` (dramatically improving RF test MAE from `2.3714` → `1.6257`).
   - **Implemented `ml/src/evaluate.py`**:
     - Evaluates `naive_1h`, `naive_24h`, `lgbm`, `xgb`, `rf`, `equal_blend`, and `stack_constrained` side-by-side on validation and untouched test sets.
     - Enforces honest promotion rule: select strictly on validation RMSE (promoting `stack_constrained` only if it beats the best single model).
     - Saves `ml/artifacts/eval_pm25_summary.json`.
   - **Outcome**: Exited `0`, zero warnings (`6m46s` total). Non-negative weights eliminated collinear blow-up (`{'lgbm': 1.0227, 'xgb': 0.0, 'rf': 0.0}`). Selection rule honestly promoted **`lgbm`** (`val RMSE: 2.9590`, `test RMSE: 2.9264`).
11. **Wired `ml-service/app/main.py` to live stacking bundle, `rhri.py`, and `explain.py`**
   - Added repo root to `sys.path` so `from ml.src.explain import explain_forecast_row` and `from ml.src.rhri import compute_rhri` work when run via `uvicorn app.main:app --app-dir ml-service`.
   - Loads `ml/artifacts/stack_pm25_v1.joblib` at startup (fallback to `baseline_pm25_lgbm.joblib`), selecting the active estimator via `bundle["selected_model"]` (`lgbm`).
   - `/explain` now computes live RHRI (`rhri_score`, `risk_band`, `dominant_pollutant`, `contributions`, `disclaimer`) and TreeSHAP attributions (`top_drivers`, `top_features`, `method`, `explanation_text`).
   - `/whatif` now scales all passed pollutant reductions (`0–100%`) and computes live `baseline_rhri` and `simulated_rhri` via `compute_rhri(...)`.
   - Verified all 4 endpoints (`/health`, `/forecast`, `/explain`, `/whatif`) with zero warnings and exit code `0`.

---

## 5. Datasets & Artifacts

| Path | Size | Role |
| --- | --- | --- |
| `ml/data/raw/pune_openaq_raw.parquet` | 1,275,184 B | Raw OpenAQ station pull (gitignored) |
| `ml/data/raw/pune_openmeteo_hourly.parquet` | 520,178 B | Continuous hourly Open-Meteo AQ + weather fallback (gitignored) |
| `ml/data/processed/pune_hourly_features.parquet` | 12,204,271 B | Processed hourly feature table (`25,728` rows × `172` cols) |
| `ml/artifacts/baseline_pm25_lgbm.joblib` | 874,787 B | Saved baseline `LGBMRegressor` + feature list + target name |
| `ml/artifacts/baseline_pm25_metrics.json` | 444 B | Held-out test metrics JSON (baseline run) |
| `ml/artifacts/stack_pm25_v1.joblib` | Generated | Full stacking bundle (`lgbm`, `xgb`, `rf` + constrained `Ridge` meta-model, `selected_model`) |
| `ml/artifacts/stack_pm25_metrics.json` | Generated | Stacking ensemble alpha sweep, val/test metrics & meta-weights |
| `ml/artifacts/eval_pm25_summary.json` | Generated | Side-by-side evaluation summary & promotion decision from `ml/src/evaluate.py` |

---

## 6. Model Metrics (`pm2_5`, Held-Out Chronological Test Set)

Chronological split: **70% train / 15% val / 15% test** (`25,728` total rows).

| Model | Features | MAE | RMSE | R² | Notes |
| --- | --- | --- | --- | --- | --- |
| `naive_1h_test` | `pm2_5_lag_1h` | `2.0585` | `4.0065` | `0.9645` | Persistence baseline |
| `naive_24h_test` | `pm2_5_lag_24h` | `6.6033` | `10.9675` | `0.7339` | 24h seasonal baseline |
| `lgbm_baseline_test` (before flag fix) | `163` | `1.4516` | `2.7571` | `0.9832` | Included contemporaneous `pm2_5` flags |
| **`lgbm_baseline_test` (current, leak-free)** | **`161`** | **`1.5027`** | **`2.9264`** | **`0.9811`** | Excludes `pm2_5_was_missing` & `pm2_5_spike_flag`; all flags shifted $t-1$ |
| `xgb` (stack v1, leak-free) | `161` | `1.5340` | `2.9900` | `0.9802` | Level-0 `XGBRegressor(tree_method="hist")` |
| `rf` (stack v1, `sqrt`) | `161` | `2.3714` | `4.0742` | `0.9633` | Level-0 `RandomForestRegressor(max_features="sqrt")` |
| `stack_ridge` (stack v1, unconstrained) | `161` | `1.8716` | `3.2595` | `0.9765` | Level-1 `Ridge(alpha=1.0)`; meta-weights `{lgbm: 1.9397, xgb: -0.8832, rf: -0.0146}` |
| `rf` (v2, `max_features=0.3`) | `161` | `1.6257` | `3.1800` | `0.9776` | Level-0 `RandomForestRegressor(max_features=0.3)` |
| `equal_blend` (v2) | `161` | `1.5048` | `2.9698` | `0.9805` | Equal mean of `lgbm`, `xgb`, `rf` |
| `stack_constrained` (v2, `alpha=1000.0`) | `161` | `1.5739` | `3.0035` | `0.9800` | `Ridge(alpha=1000.0, positive=True, fit_intercept=False)`; weights `{lgbm: 1.0227, xgb: 0.0, rf: 0.0}` |

**Promoted serving default (selected strictly on validation RMSE):** `lgbm` (`val RMSE: 2.9590`, `test RMSE: 2.9264`, `MAE: 1.5027`, `R²: 0.9811`).

Sources of truth: [`ml/artifacts/baseline_pm25_metrics.json`](../ml/artifacts/baseline_pm25_metrics.json), [`ml/artifacts/stack_pm25_metrics.json`](../ml/artifacts/stack_pm25_metrics.json), [`ml/artifacts/eval_pm25_summary.json`](../ml/artifacts/eval_pm25_summary.json).  
Frozen ablation record: [`docs/experiments/pm25_stack_ablation.md`](experiments/pm25_stack_ablation.md).

---

## 7. Quick-Start Runbook (PowerShell, from `PNEUMOAIR_AI`)

```powershell
# Optional: activate virtual environment for the session
.\.venv\Scripts\Activate.ps1

# 1. Run data ingestion (OpenAQ + Open-Meteo fallback)
.\.venv\Scripts\python.exe -u ml/src/ingest.py

# 2. Preprocess & build strictly causal hourly features
.\.venv\Scripts\python.exe ml/src/preprocess.py

# 3. Train baseline LightGBM model & save metrics/artifact
.\.venv\Scripts\python.exe ml/src/train_stack.py

# 4. Run internal FastAPI ML service (use --app-dir due to hyphen in ml-service)
.\.venv\Scripts\uvicorn.exe app.main:app --app-dir ml-service --reload --port 8000

# 5. Security audit of Python environment
.\.venv\Scripts\pip-audit.exe
```

---

## 8. Git & Pending Next Steps

### Git Status
- **Remote**: `origin` → `https://github.com/Abhinav-S-Shinde/PNEUMOAIR.git`
- **Branch / Latest Commit**: `main` @ `0a88251` (25 files committed; `docs/PROJECT_LOG.md` added as uncommitted change)
- **Pending push**: Push `main` once the port 443 network timeout clears (`git -c http.ipresolve=4 push -u origin main`).

### Planned Next Steps
- [ ] Commit and push `main` (including `docs/PROJECT_LOG.md`) to GitHub.
- [ ] Expand `ml/src/train_stack.py` to full stacking ensemble (Level-0: XGBoost, LightGBM, RF; Level-1: Ridge) and multi-pollutant / multi-horizon (1–72h) forecasting.
- [ ] Implement `ml/src/rhri.py`, `ml/src/explain.py`, and unit tests in `ml/tests/`.
- [ ] Wire trained `ml/artifacts/` into `ml-service/app/main.py` and define Pydantic models in `ml-service/app/schemas.py`.
- [ ] Scaffold `server/` (Express + MongoDB) and `client/` (React + Tailwind), then install and `npm audit` dependencies.
- [ ] Populate `Dockerfile`s and `docker-compose.yml`.

---

## 9. How to Keep This File Updated

For every future session/change, append a dated entry under **Section 4 (Chronological Change Log)** and update the affected sections:
- **Packages/versions changed** → update Section 3 + `ml-service/requirements.txt` (or `package.json`) + re-run audit.
- **Data/artifacts regenerated** → update Section 5.
- **New model runs** → add row to Section 6 (and save detailed run logs under `docs/experiments/`).
- **Completed items** → check off in Section 8 and update the component table in Section 1.
