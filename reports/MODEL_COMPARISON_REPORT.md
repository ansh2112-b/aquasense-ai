# Phase 2 — Model Comparison & Evaluation Report (Module 2: HAB)

**Dataset:** NOAA GLERL / CIGLR Western Lake Erie Surface Samples (2012–2022, DOI `10.25921/11da-3x54`)
**Chronological Splits (Zero Date Overlap):**
- **Train:** `2012–2018` | **Validation (model selection):** `2019–2020` | **Final Test (untouched until final eval):** `2021–2022`
- **Random Seed:** `42` (recorded in every artifact and metrics JSON)
- **Preprocessing:** Fitted strictly on Train data inside `sklearn.pipeline.Pipeline` objects saved with each estimator.

---

## 1. HAB Biomass-Proxy Risk Classification (`train_hab_classifier.py`)

**Objective:** Predict **current** project-defined chlorophyll-a biomass proxy category (`Low < 12`, `Moderate 12–<50`, `High ≥ 50 µg/L`) using leakage-free abiotic Surface water-quality features.
**Excluded (anti-leakage asserted programmatically):** `extracted_chla`, `extracted_phycocyanin`, `particulate_microcystin`, `dissolved_microcystin`, and `chla_proxy_risk`.
**Sample Counts:** 1,447 Surface total → **1 excluded** (`2013-09-03`, `WE8`, blank `extracted_chla`) → **Train: 883 | Val: 253 | Test: 310**.

### 1.1 Validation Comparison (All 9 Runs, Baseline `DL/2` BDL Strategy)

| Feature Set | Model | Val Accuracy | Val Macro-F1 | Val High-Risk Recall | Val High-Risk Precision |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `A_core` (4 features) | LogisticRegression | 0.5455 | 0.4836 | 0.2195 | 0.2250 |
| `A_core` (4 features) | RandomForest | 0.5534 | 0.4609 | 0.1220 | 0.1852 |
| `A_core` (4 features) | XGBoost | 0.5455 | 0.4695 | 0.1707 | 0.2059 |
| `B_core_seasonal` (6 features) | LogisticRegression | 0.4822 | 0.4294 | 0.2439 | 0.1887 |
| `B_core_seasonal` (6 features) | RandomForest | 0.5573 | 0.4956 | 0.2439 | 0.2703 |
| `B_core_seasonal` (6 features) | XGBoost | 0.5375 | 0.4690 | 0.1951 | 0.2222 |
| `C_enriched` (10 features) | LogisticRegression | 0.6957 | 0.6657 | **0.5122** | 0.5833 |
| **`C_enriched` (10 features)** | **RandomForest (Selected)** | **0.7391** | **0.7012** | **0.4634** | **0.7308** |
| `C_enriched` (10 features) | XGBoost | 0.6680 | 0.6461 | 0.4634 | 0.7308 |

- **Why `RandomForest` (`C_enriched`) was selected:** Highest Validation Macro-F1 (`0.7012`), highest Validation accuracy (`0.7391`), and strong High-Risk precision (`0.7308`).
- **Why `A_core` underperforms:** Instantaneous standing-stock dissolved nutrients (`nitrate_nitrite`, `soluble_reactive_p`) are drawn down *by* active blooms, making single-timepoint dissolved chemistry alone ambiguous without optical/total-nutrient context (`turbidity`, `total_p`, `secchi_depth`) or seasonal timing.

### 1.2 BDL Sensitivity Comparison (Winning Model on Validation, Train → Val Only)

| Documented `<DL` Substitution | Val Accuracy | Val Macro-F1 | Val High-Risk Recall |
| :--- | :---: | :---: | :---: |
| `zero` (`0.0`) | 0.7391 | 0.7012 | 0.4634 |
| `half_dl` (`DL / 2`, baseline) | 0.7391 | 0.7012 | 0.4634 |
| `full_dl` (`1.0 × DL`) | 0.7352 | 0.6992 | 0.4390 |

*(Generic `'bdl'` entries without documented detection limits were always kept as `NaN`.)*
Conclusion: The selected model is **stable** across BDL substitution strategies (Macro-F1 varies by only `0.0020`).

### 1.3 Final Untouched Test Evaluation (`2021–2022`, n = 310)

| Model | Test Accuracy | Test Macro-F1 | High-Risk Recall | High-Risk Precision |
| :--- | :---: | :---: | :---: | :---: |
| **Selected: `RandomForest` (`C_enriched`)** | **0.7065** | **0.6924** | **0.5082** | **0.8611** |
| Reference: `LogisticRegression` (`A_core`) | 0.4129 | 0.4076 | 0.4754 | 0.3021 |

**Selected Model Per-Class Test Metrics (`2021–2022`):**
| Class | Precision | Recall | F1 | Support |
| :--- | :---: | :---: | :---: | :---: |
| Low (`< 12 µg/L`) | 0.7113 | 0.8487 | 0.7739 | 119 |
| Moderate (`12–<50 µg/L`) | 0.6591 | 0.6692 | 0.6641 | 130 |
| High (`≥ 50 µg/L`) | 0.8611 | 0.5082 | 0.6392 | 61 |

**Confusion Matrix (Rows = Actual, Cols = Predicted `[Low, Moderate, High]`):**
- Validation (`n=253`): `[[75, 17, 3], [20, 93, 4], [0, 22, 19]]` (0/41 High-risk blooms predicted Low)
- Final Test (`n=310`): `[[101, 16, 2], [40, 87, 3], [1, 29, 31]]` (only 1/61 High-risk blooms predicted Low)

**Independent Test Validation vs. Particulate Microcystin (`> 1 µg/L`):**
- Predicted `Low`: **2 / 142 (1.4%)** exceeded `1 µg/L`
- Predicted `Moderate`: **44 / 131 (33.6%)** exceeded `1 µg/L`
- Predicted `High`: **23 / 36 (63.9%)** exceeded `1 µg/L`

**Top Features (`RandomForest`, `C_enriched`):** `turbidity` (0.1861), `total_p` (0.1766), `ammonia` (0.1679), `soluble_reactive_p` (0.1069), `secchi_depth` (0.0827), `ctd_temp` (0.0760), `nitrate_nitrite` (0.0596), `molar_din_srp_ratio` (0.0557), `ctd_dissolved_oxygen` (0.0502), `ctd_specific_conductivity` (0.0382).

---

## 2. Rolling One-Step-Ahead Chlorophyll-a Forecasting (`train_hab_forecaster.py`)

**Framing:** Given observations at station $s$ up through date $t$ (origin), predict `extracted_chla` (µg/L) at the **same station's next sampling date $t+1$** within the same season (`horizon_days ≤ 35`). Lag chains reset across gaps `> 35 days`. Zero target-date ($t+1$) or future features are ever used.

**Sample Counts & Exclusions:**
- Valid pairs: **1,338 total** → **Train (`2012–2018`): 809 | Val (`2019–2020`): 237 | Test (`2021–2022`): 292**
- Excluded: `70` seasonal gaps `> 35 days`, `35` last visits per station, `2` Excel-corrupted station rows (`1-Aug`, `2-Aug`), `1` missing origin Chl-a, `1` missing target Chl-a, `0` cross-split pairs.
- **Actual Forecast Horizon (`horizon_days`):** Median **7.0 days** across all splits (Train IQR `7–8`, mean `8.22`, range `1–33`; Val IQR `7–8`, mean `8.26`, range `6–21`; Test IQR `7–13`, mean `9.56`, range `3–35`).

### 2.1 Validation (`2019–2020`, n = 237)

| Model | µg/L MAE | µg/L RMSE | µg/L R² | `log1p` MAE | `log1p` RMSE | `log1p` R² | Next-Risk Macro-F1 | Next-Risk High Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistence (`Chl-a t`) | 18.536 | 51.760 | -0.2559 | 0.6305 | 0.8600 | 0.2235 | 0.6393 | 0.6829 |
| **RandomForest (Selected)** | **14.520** | **39.172** | **0.2807** | **0.5373** | **0.7019** | **0.4828** | 0.6371 | 0.5122 |
| XGBoost | 16.206 | 41.091 | 0.2085 | 0.5651 | 0.7142 | 0.4644 | 0.6364 | 0.5122 |

### 2.2 Final Untouched Test (`2021–2022`, n = 292)

| Model | µg/L MAE | µg/L RMSE | µg/L R² | `log1p` MAE | `log1p` RMSE | `log1p` R² | Next-Risk Macro-F1 | Next-Risk High Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistence (`Chl-a t`) | 20.127 | 33.222 | 0.2204 | 0.6621 | 0.8844 | 0.2015 | 0.5863 | **0.6000** |
| **RandomForest (Selected)** | **17.052** | **29.413** | **0.3889** | **0.5886** | **0.7476** | **0.4294** | 0.5609 | 0.3833 |
| XGBoost | 17.001 | 30.068 | 0.3614 | 0.6006 | 0.7743 | 0.3879 | **0.5917** | 0.4833 |

- **Key trade-off discovered:** `RandomForest` outperforms Persistence substantially on overall forecast error (**-15.3% µg/L MAE**, **-11.5% µg/L RMSE**, **+0.2279 `log1p` R²**). However, because tree ensembles trained on `log1p(Chl-a)` smooth predictions toward the mean, they **under-predict sudden 1-week extreme spikes** (lowering derived High-Risk Recall to `0.3833` vs. `0.6000` for Persistence). Adding meteorological drivers (wind, discharge, solar radiation) or quantile/upper-bound alerts is recommended for future work.

---

## 3. Saved Artifacts & Backend Readiness

- `backend/artifacts/hab_classifier_best.joblib` — Full `Pipeline` (`SimpleImputer` → `RandomForest`) + metadata (`C_enriched`).
- `backend/artifacts/hab_classifier_core.joblib` — Full `Pipeline` (`SimpleImputer` → `StandardScaler` → `LogisticRegression`) + metadata (`A_core` fallback).
- `backend/artifacts/hab_classifier_metrics.json` — Complete classification metrics & BDL sensitivity JSON.
- `backend/artifacts/hab_forecaster_best.joblib` — Full `Pipeline` (`SimpleImputer` → `RandomForestRegressor` in `log1p` space) + metadata.
- `backend/artifacts/hab_forecaster_metrics.json` — Complete forecasting metrics, horizon stats, and exclusions JSON.
- `backend/app/services/hab_inference.py` — Standalone validated inference utilities (`predict_hab_risk`, `forecast_next_chla`), tested in `backend/tests/test_hab_inference.py`.
- **Charts (`reports/figures/`):**
  - `08_classifier_model_comparison.png`, `09_classifier_confusion_matrices.png`, `10_classifier_feature_importance.png`
  - `11_forecast_comparison_timeseries.png` *(note: plotting lines visually bridge the winter break between Oct 2021 and May 2022 for readability; zero forecast pairs cross winter)*, `12_forecast_predicted_vs_actual.png`

## 4. Known Limitations
1. `pH` is absent in the official NOAA GLERL/CIGLR discrete CSVs (2012–2022) and was not fabricated.
2. Risk classes are **project-defined chlorophyll-a biomass proxy categories**, not exact WHO alert levels or confirmed toxin measurements.
3. `Set C` includes `total_p`, `turbidity`, and `secchi_depth`, which are optical/total metrics physically influenced by suspended algal cells (not chlorophyll-a extraction leakage, but easier to observe than dissolved nutrients alone).
4. Forecasting covers within-season weekly station visits (max 35-day gap); it cannot forecast across winter breaks or sudden wind-driven scum transport without meteorological forecasts.
5. Models are validated on Western Lake Erie Surface waters only (`Scum` mats excluded).
