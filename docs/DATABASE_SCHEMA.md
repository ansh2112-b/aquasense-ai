# Database Schema — AquaSense AI

**Engine:** SQLite 3 (managed via SQLAlchemy 2.0 ORM)  
**Default File:** `backend/data/aqua_monitor.db` (auto-initialized on FastAPI startup via `init_db()`)

---

## 1. Entity-Relationship Diagram

```mermaid
erDiagram
    CLASSIFICATIONS {
        int id PK
        datetime created_at
        string filename
        string image_path
        string gradcam_path "nullable"
        string predicted_species "indexed"
        string ecological_group "nullable"
        float confidence
        bool is_uncertain
        text top3_json
        string model_version
    }

    WATER_QUALITY_READINGS {
        int id PK
        string station_id "indexed, unique combo"
        date recorded_date "indexed, unique combo"
        string depth_category "default Surface, unique combo"
        string source "noaa_surface_archive | csv_upload | manual_predict"
        string import_batch "nullable"
        datetime created_at
        float temperature_c "deg C"
        float ph "nullable (absent in NOAA archive)"
        float dissolved_oxygen "mg/L"
        float nitrate "mg N/L (nitrate_nitrite)"
        float phosphate "ug P/L (soluble_reactive_p)"
        float chlorophyll_a "ug/L (extracted_chla)"
        float np_ratio "molar DIN:SRP"
        float total_p "ug P/L"
        float ammonia "ug N/L"
        float specific_conductivity "uS/cm"
        float turbidity "NTU"
        float secchi_depth "m"
    }

    HAB_PREDICTIONS {
        int id PK
        int reading_id FK "REFERENCES water_quality_readings(id) ON DELETE CASCADE"
        datetime created_at
        string mode "risk_assessment | forecast"
        string risk_level "Low | Moderate | High"
        text risk_probabilities_json
        float predicted_chlorophyll_a "nullable, ug/L"
        string horizon_note "nullable"
        text top_factors_json
        string model_version
    }

    WATER_QUALITY_READINGS ||--o{ HAB_PREDICTIONS : "has"
```

---

## 2. Table Details & Constraints

1. **`classifications`** (Module 1):
   - Stores every real image upload classification, top-1 taxon (`predicted_species`), `is_uncertain` (entropy OOD rejection flag), JSON Top-3 probabilities, relative image & Grad-CAM paths, and model version.
   - Uploaded binaries live on disk under `backend/uploads/images/` and `backend/uploads/gradcam/` so the SQLite DB remains lightweight.

2. **`water_quality_readings`** (Module 2):
   - Enforces `UNIQUE (station_id, recorded_date, depth_category)` (`uq_station_date_depth`) to prevent duplicate imports of the same station visit.
   - Preserves missing measurements as SQL `NULL` (never zero-filled or fabricated).
   - Current verified local snapshot: `1,447` official NOAA GLERL/CIGLR Surface records (`2012-05-15` to `2022-10-24`, `37` stations) + `1` manual prediction record.

3. **`hab_predictions`** (Module 2):
   - Foreign key `reading_id` links every risk assessment or forecast to its reference/origin observation with `ON DELETE CASCADE`.
   - `mode` distinguishes `risk_assessment` (classification) from `forecast` (rolling one-step-ahead Chl-a regression).
   - No orphan records allowed (`0` orphans verified during Phase 6 audit).
