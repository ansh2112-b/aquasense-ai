# Phase 2 — Steps 2 & 3: Data Cleaning, Quality Verification & EDA Report

**Dataset:** NOAA GLERL / CIGLR Western Lake Erie HAB Field Sampling (2012–2022, DOI `10.25921/11da-3x54`)
**Raw Archive:** `backend/data/raw/` (unmodified — see [SOURCE_MANIFEST.json](../backend/data/raw/SOURCE_MANIFEST.json))
**Reproducible Scripts:**
- Cleaning: [clean_data.py](../backend/ml/clean_data.py) → logs saved to [cleaning_log.json](cleaning_log.json)
- EDA: [run_eda.py](../backend/ml/run_eda.py) → stats saved to [eda_summary.json](eda_summary.json)

---

## 1. Separated Cleaned Datasets (`backend/data/processed/`)

| File | Depth Category | Rows | Valid Chl-a | Median Chl-a (µg/L) | p95 Chl-a (µg/L) | Max Chl-a (µg/L) | Usage |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `noaa_lake_erie_all_cleaned.csv` | All combined | 2,109 | 2,100 | — | — | — | Master harmonized archive |
| **`noaa_lake_erie_surface_clean.csv`** | **Surface** | **1,447** | **1,446** | **16.69** | **101.44** | **6,784.00** | **Primary modeling dataset** |
| `noaa_lake_erie_scum_clean.csv` | Scum | 55 | 53 | 631.67 | 9,076.21 | 161,971.20 | Kept strictly separate (38× higher median!) |
| `noaa_lake_erie_bottom_clean.csv` | Bottom | 588 | 582 | 13.64 | — | 969.60 | Kept strictly separate |
| `noaa_lake_erie_midcolumn_clean.csv` | Mid-Column | 19 | 19 | 24.20 | — | 56.96 | Kept strictly separate |

---

## 2. Anomalies Investigated & Transformations Applied

1. **Why 1,447 Surface rows have 1,446 valid risk labels:**
   - Exactly **1** row is blank for `extracted_chla`: **`2013-09-03`, station `WE8`** (`lake_erie_habs_field_sampling_results_2012_2018_v2.csv`). It has valid `ctd_temp = 22.2 °C`, `nitrate_nitrite = 0.449 mg N/L`, `soluble_reactive_p = 0.125 µg P/L` (BDL `<0.25`), `extracted_phycocyanin = 46.34 µg/L`, and `particulate_microcystin = 5.51 µg/L`. Preserved as missing (never imputed for target labeling) and excluded from labeled training/evaluation.
2. **Schema & encoding harmonization:**
   - `2012–2019` (`cp1252`, display headers incl. typo `CTD Tramission (%)`) mapped cleanly to canonical `snake_case` matching `2020–2022` (`utf-8-sig`).
3. **Preserved uncertainty measurement:**
   - `particulate_microcystin` on **`2015-08-10`, station `WE8`, `Scum`** had raw string **`"2778.75 ± 294"`**. Preserved verbatim in `particulate_microcystin_raw`, parsed central value `2778.75`, and stored `particulate_microcystin_uncertainty = 294.0` (`parse_status = "value_plus_minus"`).
4. **Coordinate anomaly:**
   - `lon = -81.1358` on **`2022-08-23`, station `WE13`, `Surface`** (~2° east of Western Lake Erie). Raw value preserved in `lon_raw`, `coord_anomaly_flag = True`, cleaned `lon` set to `NaN` (not guessed).
5. **Excel auto-date corruptions flagged:**
   - `station_name` has **2** rows (`1-Aug`, `2-Aug` on `2014-08-04`) flagged via `station_excel_date_flag = True` with raw preserved in `station_name_raw`.
   - `wind_speed` contains Excel auto-date strings (`15-Oct`, `10-May`), parsed to `NaN` (note: `wind_speed` is not used in any modeling feature set).
6. **Censored / Below-Detection-Limit (BDL) handling:**
   - Documented `<DL` strings → `*_raw` preserved, `*_is_bdl = True`, `*_dl = DL`, baseline numeric = **`DL / 2`**.
   - Generic `'bdl'` strings (no documented DL) → `*_raw = 'bdl'`, `*_is_bdl = True`, `*_dl = NaN`, numeric **preserved as `NaN`** (no invented DL!).
   - Censored counts across **all 2,109 rows** (`Surface` % in brackets from `cleaning_log.json`):
     - `nitrate_nitrite`: 80 `<0.002` (**5.53%** of Surface rows)
     - `soluble_reactive_p`: 57 `<0.25` (**3.94%** of Surface rows)
     - `ammonia`: 46 `<0.04`/`<0.4` + **1 generic `'bdl'` left as `NaN`** (**3.25%** of Surface rows)
     - `extracted_phycocyanin`: 42 `<DL` + **9 generic `'bdl'` left as `NaN`** (independent validation only)
     - `particulate_microcystin`: 779 `<0.1` (**32.7–43.6%** across Surface splits; independent validation only)
     - `dissolved_microcystin`: 723 `<0.1` (independent validation only)
     - `secchi_depth`: 1 `<0.1` (**0.07%** of Surface rows)
7. **Molar N:P ratio formula (verified units):**
   - `nitrate_nitrite` (`mg N/L` × 1000 → `µg N/L`) + `ammonia` (`µg N/L`) = DIN (`µg N/L`)
   - `molar_din_srp_ratio = (DIN / 14.0067) / (soluble_reactive_p / 30.97376)` (computed strictly when all 3 inputs are valid and `SRP > 0`; 1,412 / 1,447 valid Surface rows).
   - Also computed `molar_nox_srp_ratio` (nitrate+nitrite only) and `molar_din_srp_uses_bdl` flag for transparency.
8. **Cyclical seasonality:**
   - `month_sin = sin(2π × (month − 1) / 12)`, `month_cos = cos(2π × (month − 1) / 12)`.
9. **Chronological split check:**
   - `train` (`2012–2018`): **884** Surface rows (**883** labeled: Low 358, Moderate 368, High 157)
   - `val` (`2019–2020`): **253** Surface rows (**253** labeled: Low 95, Moderate 117, High 41)
   - `test` (`2021–2022`): **310** Surface rows (**310** labeled: Low 119, Moderate 130, High 61)
   - Programmatically verified: **zero sampling dates overlap across splits**.

> **Risk label note:** `chla_proxy_risk` uses **project-defined chlorophyll-a biomass proxy categories** (`Low < 12`, `Moderate 12–<50`, `High ≥ 50 µg/L`) — NOT exact WHO recreational-water alert levels or proof of toxic blooms.

---

## 3. Feature Availability & Missingness by Split (`Surface`, n = 1,447)

| Feature | Role / Set | Train Miss % (n=884) | Val Miss % (n=253) | Test Miss % (n=310) | All Miss % | Surface BDL % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `ctd_temp` | Core (A, B, C) | 10.18% | 0.00% | 3.23% | 6.91% | 0.00% |
| `ctd_dissolved_oxygen` | Core (A, B, C) | 9.84% | 0.00% | 3.23% | 6.70% | 0.00% |
| `nitrate_nitrite` | Core (A, B, C) | 0.90% | 7.91% | 1.61% | 2.28% | 5.53% |
| `soluble_reactive_p` | Core (A, B, C) | 0.79% | 7.91% | 1.61% | 2.21% | 3.94% |
| `month_sin` / `month_cos` | Seasonal (B) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| `total_p` | Enriched (C) | 1.24% | 3.95% | 0.00% | 1.45% | 0.00% |
| `ammonia` | Enriched (C) | 0.68% | 7.91% | 1.94% | 2.21% | 3.25% |
| `ctd_specific_conductivity` | Enriched (C) | 9.84% | 0.00% | 3.23% | 6.70% | 0.00% |
| `turbidity` | Enriched (C) | 7.24% | 0.00% | 0.00% | 4.42% | 0.00% |
| `secchi_depth` | Enriched (C) | 5.43% | 0.40% | 1.61% | 3.73% | 0.07% |
| `molar_din_srp_ratio` | Enriched (C) | 1.02% | 7.91% | 1.94% | 2.42% | (component flag) |
| `extracted_chla` | **Target ONLY** | 0.11% | 0.00% | 0.00% | 0.07% | 0.00% |
| `extracted_phycocyanin` | *Excluded (independent)* | 0.00% | 3.16% | 4.19% | — | ~2.1% |
| `particulate_microcystin` | *Excluded (independent)* | 2.04% | 1.58% | 0.32% | — | 32.7–43.6% |

> **Important domain nuance for Set C (Enriched):** `total_p`, `turbidity`, and `secchi_depth` are *abiotic/optical* measurements (not derived from chlorophyll-a extraction), yet physically they are **partially influenced by suspended algal cells themselves** (Spearman ρ with Chl-a: `+0.51`, `+0.47`, `-0.44`). Comparing **A (Core)**, **B (Core + Seasonal)**, and **C (Enriched)** lets us show both *pure water-chemistry drivers* and *optical + total-nutrient predictive power* transparently!

---

## 4. Key EDA Findings (Spearman ρ with Surface `extracted_chla`)

- **Independent bloom pigments/toxins (never used as classifier inputs):**
  - `extracted_phycocyanin`: **ρ = +0.8138**
  - `particulate_microcystin`: **ρ = +0.6603**
- **Abiotic drivers (leakage-free):**
  - `turbidity`: **ρ = +0.5104** | `total_p`: **ρ = +0.4735** | `ammonia`: **ρ = -0.4537** | `secchi_depth`: **ρ = -0.4433**
  - `ctd_temp`: **ρ = +0.3042** | `nitrate_nitrite`: **ρ = -0.2158** | `ctd_specific_conductivity`: **ρ = +0.1888**
  - `molar_din_srp_ratio`: **ρ = -0.1584** | `soluble_reactive_p`: **ρ = -0.1048** | `ctd_dissolved_oxygen`: **ρ = +0.0335**
- **Ecological interpretation (classic Lake Erie bloom dynamics):**
  - Chlorophyll-a peaks sharply in **August–September** alongside peak water temperatures (~25 °C).
  - Dissolved nutrients (`nitrate_nitrite`, `ammonia`, `soluble_reactive_p`) show **strong summer drawdown** (negative correlation with concurrent Chl-a!) because active blooms rapidly consume dissolved N and P. That is why **lagged nutrients + seasonal context** are valuable for forecasting!
- **Independent toxin cross-check (`particulate_microcystin > 1 µg/L`):**
  - `Low` Chl-a tier: **22 / 552 (4.0%)** exceeded `1 µg/L`
  - `Moderate` Chl-a tier: **192 / 612 (31.4%)** exceeded `1 µg/L`
  - `High` Chl-a tier: **180 / 259 (69.5%)** exceeded `1 µg/L`
- **Sampling interval findings (for Step 6 Forecasting):**
  - Out of 1,340 within-season gaps (≤ 35 days): **81.04%** are **5–9 days** (true weekly), **14.55%** are **10–21 days**.
  - **70 gaps > 35 days** are winter/off-season breaks → forecasting MUST reset lag chains across seasonal gaps so we never predict spring from the prior autumn.

## 5. Generated Figures (`reports/figures/`)

- [01_missingness_by_split.png](figures/01_missingness_by_split.png)
- [02_feature_distributions.png](figures/02_feature_distributions.png)
- [03_correlation_heatmap.png](figures/03_correlation_heatmap.png)
- [04_seasonal_and_yearly_trends.png](figures/04_seasonal_and_yearly_trends.png)
- [05_chla_vs_key_drivers.png](figures/05_chla_vs_key_drivers.png)
- [06_proxy_risk_vs_microcystin.png](figures/06_proxy_risk_vs_microcystin.png)
- [07_sampling_gaps_and_stations.png](figures/07_sampling_gaps_and_stations.png)
