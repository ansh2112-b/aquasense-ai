# API Documentation — AquaSense AI

**Base URL (local):** `http://127.0.0.1:8000`  
**Interactive Swagger Docs:** `http://127.0.0.1:8000/docs`  
**OpenAPI JSON:** `http://127.0.0.1:8000/openapi.json`

---

## 1. System & Overview Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Service summary redirecting to `/api/health` and `/docs` |
| `GET` | `/api/health` | Live API, SQLite connectivity, table list, and 4 model artifact readiness checks |
| `GET` | `/api/stats` | Real SQLite row counts (`classifications`, `water_quality_readings`, `hab_predictions`, `models_ready`) |
| `GET` | `/api/overview` | Unified real analytics payload for both modules (ecological groups, chlorophyll-a proxy tiers, recent records) |
| `GET` | `/api/models/metrics` | Verbatim Phase 2 & Phase 4 evaluation JSON payloads (`hab_classifier`, `hab_forecaster`, `phytoplankton_classifier`) |

---

## 2. Module 1 — Phytoplankton Classification (`/api/classify`)

### `GET /api/classify/classes`
Returns the 20 supported mixed genus/species Bloombio taxa, `taxonomic_level`, `group`, `hab_note`, `is_low_support` flags, excluded taxa notes (*Microcystis* absent), and exact OOD rejection threshold (`neg_norm_entropy`, `0.9124`).

### `POST /api/classify`
- **Content-Type:** `multipart/form-data`
- **Field:** `file` — microscopic image (`PNG`, `JPEG`, `TIFF`, `WEBP`; max `10 MB`; `16–8000 px`).
- **Response (`200 OK`):**
  - `classification_id`: SQLite record ID
  - `display_label`: Predicted taxon OR `"Uncertain / Review Manually"` when rejected
  - `predicted_label`, `confidence`, `taxonomic_level`, `ecological_group`, `hab_note`, `is_low_support`
  - `top3`: Top-3 probability entries with taxonomic metadata
  - `ood`: `{ method: "neg_norm_entropy", score, threshold: 0.9124, direction: "higher_is_known", is_uncertain, status_label, limitation }`
  - `image_url`, `gradcam_url`, `gradcam_layer` (`"out_relu"`), `gradcam_dimensions` (`[224, 224]`)
  - `preprocessing`: format, original size, strategy, `gradcam_prob_max_diff`
- **Errors:**
  - `400`: empty file, unsupported extension/format, corrupted bytes, dimensions `<16` or `>8000`
  - `413`: file size `> 10 MB`
  - `503`: model or metadata artifact missing

### `GET /api/classify/history?limit=50&uncertain_only=false`
Returns newest-first saved records from `classifications` with image/Grad-CAM URLs.

### `GET /api/classify/files/{kind}/{filename}`
Serves saved files from `backend/uploads/images/` or `backend/uploads/gradcam/`. Strictly rejects invalid categories, unsafe filenames, and path traversal (`..`, resolved outside base directory).

---

## 3. Module 2 — HAB Forecasting & Water Quality (`/api/hab`)

### `POST /api/hab/predict`
- **Content-Type:** `application/json` (`extra="forbid"` rejects leakage fields like `extracted_chla`, `extracted_phycocyanin`, or microcystin fields with `422`).
- **Key fields:**
  - `model_mode`: `"auto" | "best" | "core"`
  - Core (Set A): `ctd_temp` (°C), `ctd_dissolved_oxygen` (mg/L), `nitrate_nitrite` (mg N/L), `soluble_reactive_p` (µg P/L)
  - Enriched (Set C): `total_p` (µg P/L), `ammonia` (µg N/L), `ctd_specific_conductivity` (µS/cm), `turbidity` (NTU), `secchi_depth` (m)
  - Optional: `station_id`, `recorded_date`
- **Response (`200 OK`):** `prediction_id`, `risk_level` (`Low | Moderate | High`), `probabilities`, `confidence`, `model_name`, `feature_set`, `used_fallback`, `computed_molar_din_srp_ratio`, `disclaimer`, `limitations`.

### `POST /api/hab/forecast`
- **Body:** `{ "station_id": "WE2", "origin_date": "2022-10-24", "horizon_days": 7 }` (`horizon_days` `1..35`).
- **Rules:** Uses station observations strictly `<= origin_date`, resets lag chains across gaps `> 35 days`, returns `400` if insufficient historical visits exist.
- **Response (`200 OK`):** `predicted_chlorophyll_a_ug_L`, `derived_risk_level`, `persistence_baseline_ug_L`, `history_points_used`, optional `actual_next_observation` (clearly flagged post-hoc evaluation only), `limitations`.

### `POST /api/hab/upload-csv`
- **Content-Type:** `multipart/form-data` (`file`: `.csv`).
- Validates headers, dates, units, and station identifiers; preserves raw upload in `backend/uploads/csv/`; prevents duplicates via unique constraint `(station_id, recorded_date, depth_category)`.
- Returns `total_rows`, `imported_rows`, `duplicate_rows`, `rejected_rows`, `warnings`, `errors_sample`.

### `GET /api/hab/stations`
Lists all monitoring stations with reading counts, valid Chl-a counts, min/max dates, and forecast-eligible origin counts.

### `GET /api/hab/trends?station_id=WE2&start_date=...&end_date=...&depth_category=Surface&limit=1000`
Returns chronological station observations preserving `null` values (no fabricated interpolation) and summary statistics.

### `GET /api/hab/history?limit=100&mode=`
Returns persisted `hab_predictions` joined with `water_quality_readings`. Filterable by `risk_assessment` or `forecast`.

---

## 4. Report Exports (`/api/reports`)

| Method | Endpoint | Format | Content |
|---|---|---|---|
| `GET` | `/api/reports/classifications.csv` | CSV (`utf-8-sig`) | Module 1 scan history with top-3 JSON, OOD flag, model version & limitations |
| `GET` | `/api/reports/hab-predictions.csv?mode=` | CSV (`utf-8-sig`) | Module 2 risk assessment and/or forecast report with units & limitations |
| `GET` | `/api/reports/water-quality.csv?station_id=&start_date=&end_date=` | CSV (`utf-8-sig`) | Filtered Surface water-quality archive summary with proxy tiers |
| `GET` | `/api/reports/model-comparison.csv` | CSV (`utf-8-sig`) | Cross-module benchmark table (Module 1 + Module 2 Val & Test) |
| `GET` | `/api/reports/model-comparison.json` | JSON | Full verbatim metrics bundle with generation timestamp & limitations |
