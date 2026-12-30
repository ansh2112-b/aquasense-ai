# Step 1: NOAA GLERL / CIGLR Western Lake Erie Dataset Verification & Audit Report

- **Source:** NOAA Great Lakes Environmental Research Laboratory (GLERL) & Cooperative Institute for Great Lakes Research (CIGLR)
- **Archive Repository:** NOAA National Centers for Environmental Information (NCEI)
- **Parent DOI:** `10.25921/11da-3x54`
- **Access & License:** U.S. Federal public environmental monitoring dataset (public domain / open access; attribution to NOAA GLERL & CIGLR requested).
- **Manifest (URLs, sizes, SHA-256 checksums):** [SOURCE_MANIFEST.json](../backend/data/raw/SOURCE_MANIFEST.json)
- **Machine-readable audit JSON:** [data_audit.json](data_audit.json)

## 1. Downloaded Raw Files (Unmodified)

| Coverage | Accession / Version | File | Rows | Cols | Encoding | Exact / Key Dups |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| 2012-05-15 to 2018-10-09 | `0187718` v2.2 | `lake_erie_habs_field_sampling_results_2012_2018_v2.csv` | 1,244 | 36 | `cp1252` | 0 / 0 |
| 2019-04-30 to 2019-10-07 | `0209116` v1.1 | `lake_erie_habs_field_sampling_results_2019.csv` | 219 | 33 | `cp1252` | 0 / 0 |
| 2020-06-16 to 2021-10-27 | `0254720` v1.1 | `noaa-glerl-erie-habs-field-sampling-results-2020-2021.csv` | 413 | 33 | `utf-8-sig` | 0 / 0 |
| 2022-04-25 to 2022-10-24 | `0292222` v1.1 | `noaa-glerl-erie-habs-field-sampling-results-2022.csv` | 233 | 34 | `utf-8-sig` | 0 / 0 |
| **Total** | **2012–2022 (11 seasons)** | **4 field-sampling CSVs** (+ dictionaries & coords) | **2,109** | — | — | **0 / 0** |

## 2. Parameter Availability vs. Blueprint Proposal

| Proposed Parameter | Present in Official NOAA CSVs? | Verified Column & Unit | Missing % (All Rows) | Missing % (`Surface` Only, n=1,447) |
| :--- | :---: | :--- | :---: | :---: |
| **Temperature** | Yes | `ctd_temp` (°C) | 2.6%–10.9% | **6.9%** |
| **pH** | **NO — Absent in all 4 files** | — | 100% | **100%** |
| **Dissolved Oxygen** | Yes | `ctd_dissolved_oxygen` (mg/L) | 2.6%–10.7% | **6.6%** |
| **Nitrate (+ Nitrite)** | Yes | `nitrate_nitrite` (mg N/L) | 29.5%–39.7% | **2.3%** |
| **Phosphate / Phosphorus** | Yes | `soluble_reactive_p` (µg P/L), plus `total_p` & `total_dissolved_p` (µg P/L) | 29.5%–39.7% | **1.4%–2.2%** |
| **Chlorophyll-a** | Yes | `extracted_chla` (µg/L) | 0.0%–1.8% | **0.1%** (1 missing) |
| **Bonus: Conductivity** | Yes | `ctd_specific_conductivity` (µS/cm) | 2.6%–10.7% | **6.7%** |
| **Bonus: Turbidity / Secchi** | Yes | `turbidity` (NTU), `secchi_depth` (m) | 32.6%–36.5% | **3.7%–4.4%** |
| **Bonus: Ammonia** | Yes | `ammonia` (µg N/L) | 29.4%–39.7% | **2.1%** |
| **Bonus: Phycocyanin** | Yes | `extracted_phycocyanin` (µg/L) | 0.0%–6.9% | **1.0%** |
| **Bonus: Microcystin** | Yes | `particulate_microcystin` (µg/L), `dissolved_microcystin` (µg/L) | 0.0%–20.2% | **1.6%** |

> **Structural finding:** Overall nutrient missingness (~30–37%) happens because NOAA collects full chemistry almost exclusively on **Surface** samples (`n=1,447`), while **Bottom** (`n=588`), **Mid-Column** (`n=19`), and **Scum** (`n=55`) rows are 99.8–100% missing nutrient columns.

## 3. Data Quality Issues Identified

1. **Schema & encoding drift:** `2012–2019` use `cp1252` and long display names (including typo `CTD Tramission (%)`), whereas `2020–2022` use `utf-8-sig` and snake_case headers. `2022` drops `wave_height` and adds `total_cyano_genes` / `mcye_genes`.
2. **Censored / below-detection-limit (BDL) strings:**
   - `nitrate_nitrite`: `<0.002` (multiple years)
   - `soluble_reactive_p`: `<0.25` (55 rows in 2012–2018, 2 in 2022)
   - `particulate_microcystin` / `dissolved_microcystin`: `<0.1` (hundreds of rows) and `'2778.75 ± 294'` (1 row in 2012–2018)
   - `extracted_phycocyanin`: `<0.36`, `<0.03`, `bdl`, etc.
   - `secchi_depth`: `'.'` (1 row), `'<0.1'` (1 row)
3. **Excel auto-date corruptions:**
   - `Site` has `1-Aug` and `2-Aug` on `2014-08-04`
   - `Wind speed (knots)` has `15-Oct` (4 rows) and `10-May` (1 row)
4. **Coordinate typo:**
   - `WE13` on `2022-08-23` lists `lon = -81.1358` (2° east of Western Lake Erie; likely `-83.1358`).
5. **Extreme Chlorophyll-a readings:**
   - 9 of the top 10 values (`1,839` to `161,971 µg/L`) are `Scum` surface-mat samples (real bloom events, not random sensor noise).
   - 1 extreme `Surface` reading (`6,784 µg/L` at `WE8`, `2015-08-10`) matches the severe 2015 bloom.

## 4. Station Coverage, Sampling Frequency & Target Balance (`Surface` Only)

- **Core repeating stations (≥ 50 Surface rows across 2012–2022):** `WE2` (209), `WE8` (207), `WE6` (206), `WE4` (200), `WE12` (172), `WE13` (156), `WE9` (132), `WE16` (76).
- **Sampling frequency (within-season gap):** Median **7 days** (8 days in 2022) across April–October (occasional March/November visits in early years).
- **WHO-informed proxy Chl-a risk tiers (`<12`, `12–<50`, `≥50 µg/L`, n=1,446 valid Surface rows):**
  - **Low:** 572 (39.6%)
  - **Moderate:** 615 (42.5%)
  - **High:** 259 (17.9%)
- **Recommended Chronological Split:**
  - Train: **2012–2018** (`n = 883`: Low 358, Moderate 368, High 157)
  - Validation: **2019–2020** (`n = 253`: Low 95, Moderate 117, High 41)
  - Test: **2021–2022** (`n = 310`: Low 119, Moderate 130, High 61)

## 5. Proxy Risk Validation Against Actual Microcystin (`> 1 µg/L`)

| Chl-a Proxy Tier | Microcystin ≤ 1 µg/L | Microcystin > 1 µg/L | Share Exceeding 1 µg/L |
| :--- | :---: | :---: | :---: |
| **Low (< 12 µg/L)** | 530 | 22 | **4.0%** |
| **Moderate (12–<50 µg/L)** | 420 | 192 | **31.4%** |
| **High (≥ 50 µg/L)** | 79 | 180 | **69.5%** |

This confirms Chlorophyll-a is a scientifically useful biomass *proxy*, yet cannot alone prove toxicity (~30.5% of High-Chl-a surface rows did not exceed 1 µg/L particulate microcystin, and 4.0% of Low-Chl-a rows did).
