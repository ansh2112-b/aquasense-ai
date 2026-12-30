# Project Blueprint: AI-Based Phytoplankton Classification & Harmful Algal Bloom Forecasting

> **Status:** Planning & Research Phase (No code written yet — awaiting your approval to proceed to implementation.)
> **Target Scope:** Final-year / Capstone B.Sc. AI & ML Full-Stack Web Application

---

## 1. Executive Summary

This project integrates **Computer Vision (Deep Learning)** and **Environmental Predictive Analytics (Tabular ML & Time-Series Forecasting)** into a single web platform for aquatic ecosystem monitoring:

1. **Module 1 — Phytoplankton Classification:** Users upload microscopic images → automated preprocessing → CNN / Transfer Learning inference → predicted species, top-3 probabilities, confidence score, and visual explanation (Grad-CAM heatmap).
2. **Module 2 — Harmful Algal Bloom (HAB) Forecasting:** Users enter or upload water-quality readings (Temperature, pH, Dissolved Oxygen, Nitrate, Phosphate, Chlorophyll-a) → ML prediction of **Low / Moderate / High** HAB risk → historical trend analytics + short-horizon Chlorophyll-a / risk forecasting when chronological time-series data is available.

---

## 2. Dataset Research

### 2.1 Module 1: Phytoplankton & Microalgae Microscopic Image Datasets

| Dataset | Source / Access | Ecosystem & Modality | Classes & Scale | Pros | Cons / Caveats |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Cyanobacteria Image Classification (Cyanotoxins)** | Kaggle (search: *Cyanobacteria Image Classification Cyanotoxins*) | Freshwater / light microscopy | **13 cyanobacteria species** (blue-green algae) | Directly tied to **HAB / toxin-producing genera**; manageable size for a B.Sc. project | Check exact image count & license on Kaggle before downloading; smaller taxa variety than marine sets |
| **WHOI-Plankton** | GitHub: `hsosik/WHOI-Plankton` (Woods Hole Oceanographic Institution; Orenstein et al., 2015, [arXiv:1510.00745](https://arxiv.org/abs/1510.00745)) | Marine / Imaging FlowCytobot (IFCB), grayscale | **3.4–3.5M images**, **70 core benchmark classes** (up to ~103 in full snapshots) | Gold-standard benchmark; **MIT License**; expert-labeled | Far too large for local laptop training — requires downloading a curated **10–20 class subset** (300–1,000 images/class); severe class imbalance |
| **National Data Science Bowl (PlanktonSet)** | Kaggle (*National Data Science Bowl 2015*) | Marine / *in situ* shadow imaging, grayscale | **~30,000+ train images**, **121 classes** | Well-known benchmark with clean folder structure | Grayscale, low resolution, mixes zooplankton & phytoplankton; some very rare classes |
| **High-Throughput Algae Cell Detection** | Kaggle | Microalgae microscopy | Multiple genera incl. *Chlorella*, *Dunaliella salina*, *Effrenium*, *Haematococcus*, *Platymonas*, *Porphyridium* | Clear color microscopy images; supports classification & cell counting | Mostly lab-cultured beneficial/industrial algae rather than wild toxic bloom species |
| **Freshwater Microscopy Phytoplankton Dataset (FMPD)** | Zenodo (search: *FMPD Lake of Doniños*) | Freshwater / digital light microscopy | Multi-specimen seasonal freshwater samples incl. cyanobacteria | Realistic field microscopy with natural debris | Multi-object scenes require cropping/object detection before single-species classification |
| **LifeWatch / VLIZ FlowCam Dataset** | Zenodo (search: *LifeWatch FlowCam phytoplankton*) | Marine / FlowCam imaging | Expert-annotated taxonomic training set | High scientific credibility | Requires careful subset selection to avoid class imbalance |

> **Recommended Strategy for Module 1:**
> - **Option A (Best HAB alignment — Recommended):** Use the **Kaggle Cyanobacteria (13 species)** dataset for freshwater HAB-relevant classification, **OR** build a curated **10–15 class subset** of **WHOI-Plankton** (MIT License) mixing harmful genera (e.g., *Pseudo-nitzschia*, *Dinophysis*, *Karenia*/dinoflagellates if present in snapshot) and benign diatoms.
> - **Why a curated subset beats 100+ classes:** Training on 10–15 well-populated classes gives cleaner confusion matrices, higher Macro-F1, faster training on free GPU, and a clearer viva/demo story where you can explain *every* species' ecological role (toxic vs. benign).

---

### 2.2 Module 2: Harmful Algal Bloom & Water-Quality Datasets

| Dataset | Source / Access | Parameters Covered | Scale & Format | Pros | Cons / Caveats |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **NOAA GLERL / CIGLR Western Lake Erie Water Quality** *(Strongly Recommended)* | NOAA NCEI (DOI: [`10.25921/11da-3x54`](https://doi.org/10.25921/11da-3x54), Accession: `gov.noaa.nodc:GLERL-CIGLR-HAB-LakeErie-water-qual`) | `water_temperature`, `pH`, `dissolved_oxygen`, `nitrate_nitrite`, `soluble_reactive_phosphorus` (SRP / orthophosphate), `total_phosphorus`, `extracted_chlorophyll_a`, `extracted_phycocyanin`, `particulate_microcystin`, `turbidity`, station, lat/lon, date | Continuous monitoring **since 2012** (weekly discrete boat samples + moored buoys like WE02/WE04/WE06); **CSV** / NetCDF | **Exact match** to your 6 required features **plus** ground-truth bloom pigments (`phycocyanin`) and toxin (`microcystin`); real scientific time-series enabling **true forecasting** | Contains missing values (`NaN`) & seasonal gaps (ice-free months, mostly Apr–Nov); requires careful cleaning & unit standardization |
| **Kaggle Water Quality / Ocean Quality Datasets** | Kaggle (*Water Quality and Pollution Monitoring* / *Ocean Quality*) | Subset or synthetic mixtures of pH, DO, temperature, nitrate, chlorophyll-a | Small CSVs | Quick to download | Often **synthetic** or lacks real HAB labels/timestamps; poor scientific rigor for forecasting |

> **Recommended Strategy for Module 2:**
> - **Primary Dataset:** **NOAA GLERL / CIGLR Western Lake Erie (2012–present)** CSV data.
> - **Feature Mapping:**
>   - Temperature → `water_temperature` (°C)
>   - pH → `pH`
>   - Dissolved Oxygen → `dissolved_oxygen` (mg/L)
>   - Nitrate → `nitrate_nitrite` (mg/L or µmol/L — standardized during ETL)
>   - Phosphate → `soluble_reactive_phosphorus` / SRP (standardized to µg/L or mg/L)
>   - Chlorophyll-a → `extracted_chlorophyll_a` (µg/L)
> - **Defining HAB Risk Levels (Low / Moderate / High) — Scientifically Grounded:**
>   Based on the **World Health Organization (WHO) Cyanobacteria Alert Level Framework** (recreational & drinking-water guidance):
>   - **Low Risk (Vigilance):** Chlorophyll-a `< 12 µg/L` (older 2003 guideline: `≤ 10 µg/L`)
>   - **Moderate Risk (Alert Level 1):** Chlorophyll-a `12–50 µg/L` (note: modern WHO drinking-water Alert Level 1 starts at `12 µg/L`, recreational Alert Level 1 around `12–24 µg/L`; `50 µg/L` marks upper moderate tier in 2003 recreational guidance)
>   - **High Risk (Alert Level 2):** Chlorophyll-a `> 50 µg/L` **or** elevated cyanotoxin/scum indicator (e.g., `particulate_microcystin > 1 µg/L` when evaluating drinking-water risk, if available in the NOAA file).
>   - **Important Scientific Integrity Note (Great for Viva!):** Chlorophyll-a alone measures *all* algal biomass, not just toxic cyanobacteria. In the UI and report, we will clearly note that our risk tiers are **WHO-informed proxy thresholds**, and — crucially — we must **prevent target leakage** during ML training (see Section 4.2 below!).

---

## 3. Project Feasibility Analysis

### 3.1 Environment Check (Inspected on Your Machine)
| Component | Detected Version | Status & Notes |
| :--- | :--- | :--- |
| OS | Windows | Fully supported |
| Workspace | `c:\Users\ASUS\Downloads\ai1` | Empty & ready |
| Python | **3.13.5** | Modern TensorFlow (**v2.21+**) ships Windows wheels for Python 3.13. *Fallback:* if any third-party package hits a wheel conflict, we can create a clean `venv` with Python 3.11/3.12. |
| Node.js | **v22.18.0** | Ideal for latest Vite + React + Tailwind CSS |
| npm | **10.9.3** | Ready |

### 3.2 Compute & Hardware Feasibility
- **CNN Training (Module 1):** Native Windows GPU support is deprecated in modern TensorFlow. **Recommendation:** Train the CNN on **Google Colab or Kaggle Notebooks (free T4 GPU)** in ~10–25 minutes for a 10–15 class subset, then download the exported `.keras` model file into our backend.
- **CNN Inference (FastAPI backend):** On a standard laptop CPU, MobileNetV2 / EfficientNetB0 predicts a single image in **~50–250 ms** — completely smooth for a web app.
- **Tabular ML & Forecasting (Module 2):** Scikit-learn + XGBoost train on a few thousand Lake Erie rows in **< 10 seconds** on CPU.

### 3.3 Data & Scientific Feasibility
- **Module 1 (High Feasibility):** Single-cell / cropped microscopic images work very well with ImageNet transfer learning + geometric augmentation (rotations, flips, zoom, mild brightness/contrast jitter).
- **Module 2 (High Feasibility with One Key Caveat):**
  - *Caveat — Avoiding Target Leakage:* If the ML model uses **current** `chlorophyll_a` as an input feature to predict a label derived directly from **current** `chlorophyll_a`, the model will cheat and achieve fake 99.9% accuracy!
  - **Proper Engineering Solution (Two Honest Modes):**
    1. **Environmental Risk Assessment (No Leakage):** Predict *current* HAB risk class (`Low / Moderate / High`) from **abiotic factors only** (Temperature, pH, DO, Nitrate, Phosphate, optional Month/Season & N:P ratio) — **OR** predict *microcystin/phycocyanin-based* bloom risk using all 6 parameters including Chlorophyll-a.
    2. **Future Forecasting Mode (True Prediction):** Given a chronological station time series (e.g., NOAA Lake Erie station WE02/WE04), use **lagged** features (`Chl-a` at $t-1$, $t-2$, rolling means of temp/nutrients) to forecast **next sampling period ($t+1$)** Chlorophyll-a concentration ($\mu\text{g/L}$) and resulting risk tier.
  - Doing this cleanly will immediately set your project apart as a **genuinely strong AI/ML engineering project**.

---

## 4. Recommended ML & Deep Learning Models

### 4.1 Module 1: Phytoplankton Image Classification

| Role | Architecture | Why It Fits | Input Size |
| :--- | :--- | :--- | :--- |
| **Baseline** | Custom 3-Block CNN (from scratch) | Academic benchmark proving transfer learning adds real value | `224×224×3` |
| **Primary (Recommended)** | **EfficientNetB0** (ImageNet Transfer Learning + Fine-tuning) | Best accuracy-to-size ratio (~5.3M params); compound scaling captures fine cell-wall & filament morphology | `224×224×3` |
| **Comparison Model** | **MobileNetV2** (~3.4M params) | Ultra-lightweight & fastest CPU inference; strong edge/field-deployment story | `224×224×3` |
| **Optional Accuracy Benchmark** | **ResNet50** (~25.6M params) | Classic benchmark for deeper residual feature extraction (compare in Colab notebook) | `224×224×3` |

- **Preprocessing Pipeline:**
  1. Convert to RGB (ensures grayscale IFCB/microscopy images work seamlessly with 3-channel backbones).
  2. Aspect-ratio-preserving resize / pad to `224×224` (avoids squishing elongated diatoms/filaments!).
  3. Optional mild denoising / CLAHE contrast normalization (tested as an ablation vs. raw normalized input).
  4. Model-specific normalization (`preprocess_input`).
- **Training Best Practices:**
  - Two-stage training: Stage 1 (frozen base, train classification head) → Stage 2 (unfreeze top ~20–30% layers with low learning rate `1e-5`).
  - **Class weights** or focal/balanced sampling to handle rare species.
  - **Geometric augmentation:** Random 360° rotation, horizontal/vertical flips (microscopic orientation is arbitrary).
  - **Explainability:** **Grad-CAM** heatmap overlay showing *which part of the cell* drove the prediction.
  - **Rejection / Low-Confidence Threshold:** Flag predictions with max probability `< 0.55` as *"Uncertain / Review Manually"* rather than blindly claiming a species.
- **Evaluation Metrics:** Accuracy, **Macro-F1** (critical for imbalanced species), Per-Class Precision/Recall, Confusion Matrix, Top-3 Accuracy.

---

### 4.2 Module 2: HAB Risk Prediction & Forecasting

**A. Classification Task (Risk Levels: `Low`, `Moderate`, `High`)**
| Role | Model | Why It Fits |
| :--- | :--- | :--- |
| **Baseline** | Logistic Regression (scaled) | Simple linear baseline to verify non-linear patterns exist |
| **Comparison** | Random Forest Classifier | Robust on tabular ecological data; handles non-linear thresholds naturally |
| **Primary (Recommended)** | **XGBoost Classifier** (`xgboost`) | Top performer on tabular environmental datasets; handles missing values natively & supports feature importance / SHAP |

**B. Regression / Forecasting Task (Next-Step Chlorophyll-a `µg/L`)**
- **Primary:** **XGBoost Regressor** trained on lag features (`Chl-a_lag1`, `Chl-a_lag2`, rolling 2-week Temp, Nitrate, Phosphate, `N:P` ratio, cyclical `sin/cos` month encoding) per monitoring station.
- **Comparison:** Random Forest Regressor vs. Naive Persistence baseline (predicting $Chl\text{-}a_{t+1} = Chl\text{-}a_t$).
- **Crucial Validation Strategy:** Use **chronological (time-based) train/test split** (e.g., train on earlier years, test on most recent 1–2 years) — **never** a random shuffle split for forecasting, which leaks future information!
- **Evaluation Metrics:**
  - Classification: **Macro-F1**, **Recall on High-Risk blooms** (missing a dangerous bloom is worse than a false alarm!), Confusion Matrix, ROC-AUC (one-vs-rest).
  - Regression/Forecasting: **MAE**, **RMSE**, **$R^2$**, compared against Naive Persistence baseline.
- **Explainability:** Built-in XGBoost Gain/SHAP-style feature contribution breakdown showing *why* a reading was rated High/Moderate/Low (e.g., *"High Water Temp (25.4 °C) + elevated SRP pushed risk upward"*).

---

## 5. System Architecture

```mermaid
flowchart TD
    subgraph Client["Frontend (React + Vite + Tailwind CSS)"]
        UI1["Dashboard & Overview"]
        UI2["Phytoplankton Classifier Page (Image Upload + Grad-CAM)"]
        UI3["HAB Prediction & Forecast Page (Form + CSV Upload + Charts)"]
        UI4["History & Reports Page (SQLite Records)"]
    end

    subgraph API["Backend API (Python + FastAPI)"]
        R1["/api/classify (POST)"]
        R2["/api/hab/predict (POST)"]
        R3["/api/hab/forecast (POST)"]
        R4["/api/hab/upload-csv (POST)"]
        R5["/api/history & /api/stats (GET/DELETE)"]
        PRE["Preprocessing & Validation (Pydantic + Pillow + Pandas)"]
    end

    subgraph ML["ML Inference Engine"]
        M1["TensorFlow / Keras (EfficientNetB0 + Grad-CAM)"]
        M2["Scikit-learn Pipeline (Imputer + Scaler + Metadata)"]
        M3["XGBoost Risk Classifier & Lag Regressor"]
    end

    subgraph Storage["Persistence Layer"]
        DB[("SQLite Database (sqlmodel / sqlite3)")]
        FS["Local File Store (uploads/ + artifacts/)"]
    end

    subgraph Offline["Offline Training Pipeline (Colab / Jupyter)"]
        T1["Dataset Cleaning & EDA"]
        T2["CNN Training & Evaluation (.keras + class_map.json)"]
        T3["XGBoost/RF Training & Chronological CV (.joblib)"]
    end

    UI1 & UI2 & UI3 & UI4 -->|"REST JSON / Multipart"| API
    API --> PRE
    PRE --> M1
    PRE --> M2 --> M3
    R1 & R2 & R3 & R4 & R5 --> DB
    R1 --> FS
    T2 -.->|"Exported Weights"| M1
    T3 -.->|"Exported Pipelines"| M2 & M3
```

### 5.1 Proposed SQLite Database Schema

1. **`classifications`**
   - `id`, `created_at`, `filename`, `image_path`, `gradcam_path`, `predicted_species`, `ecological_group` (e.g., *Harmful Cyanobacteria*, *Beneficial Diatom*), `confidence`, `is_uncertain` (bool), `top3_json`, `model_version`
2. **`water_quality_readings`**
   - `id`, `station_id` (nullable), `recorded_date` (nullable for single ad-hoc input), `source` (`manual` | `csv_import` | `seed_dataset`), `temperature_c`, `ph`, `dissolved_oxygen`, `nitrate`, `phosphate`, `chlorophyll_a`, `np_ratio` (derived)
3. **`hab_predictions`**
   - `id`, `reading_id` (FK → `water_quality_readings`), `created_at`, `mode` (`risk_assessment` | `forecast`), `risk_level` (`Low` | `Moderate` | `High`), `risk_probabilities_json`, `predicted_chlorophyll_a` (nullable, forecast mode), `horizon_note`, `top_factors_json`, `model_version`

### 5.2 Planned Project Directory Structure

```text
ai1/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app, CORS, lifespan model loading
│   │   ├── config.py            # Paths, thresholds, constants
│   │   ├── database.py          # SQLite connection & schema setup
│   │   ├── models.py            # ORM / DB models
│   │   ├── schemas.py           # Pydantic request/response contracts
│   │   ├── routers/
│   │   │   ├── classify.py      # Module 1 endpoints
│   │   │   ├── hab.py           # Module 2 endpoints (predict, forecast, trends, CSV)
│   │   │   └── history.py       # History & dashboard stats
│   │   └── services/
│   │       ├── image_preprocess.py
│   │       ├── classifier_service.py  # TF inference + Grad-CAM
│   │       └── hab_service.py         # Sklearn/XGBoost inference + feature impact
│   ├── artifacts/               # Saved .keras, .joblib, class_labels.json, metrics.json
│   ├── data/                    # Processed sample CSV (NOAA Lake Erie subset)
│   ├── uploads/                 # Uploaded microscopy images & Grad-CAM outputs
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── api/                 # Typed fetch/axios API client
│   │   ├── components/          # Reusable cards, uploaders, risk badges, charts
│   │   ├── pages/               # Dashboard, Classifier, HAB Forecast, History, Model Info
│   │   ├── App.tsx
│   │   └── index.css            # Tailwind CSS setup
│   └── package.json
├── notebooks/                   # Training & EDA notebooks (Colab-ready)
│   ├── 01_phytoplankton_cnn_training.ipynb
│   └── 02_hab_eda_and_ml_training.ipynb
└── README.md
```

### 5.3 Core REST API Endpoints
- `GET /api/health` — Service & loaded model status.
- `POST /api/classify` — Multipart image upload → species, confidence, top-3, uncertain flag, Grad-CAM URL, species info.
- `POST /api/hab/predict` — Single water-quality sample → risk level (`Low`/`Moderate`/`High`), class probabilities, factor explanations, advisory message.
- `POST /api/hab/forecast` — Station + recent readings (or selected NOAA historical station) → forecasted next-step Chlorophyll-a & risk level (returns explicit warning if insufficient time-series history).
- `POST /api/hab/upload-csv` — Bulk water-quality CSV import & batch scoring.
- `GET /api/hab/trends?station=WE02` — Historical time-series chart data (temp, nutrients, Chl-a, risk timeline).
- `GET /api/history` & `GET /api/stats` — Past predictions & KPI summaries for the Dashboard.
- `GET /api/models/metrics` — Displays real evaluation metrics (F1, confusion matrix, ROC/MAE/RMSE) right inside the UI!

---

## 6. Module-by-Module Development Roadmap

| Phase | Module / Focus | Deliverables | Verification Gate |
| :--- | :--- | :--- | :--- |
| **Phase 1** | **Project Scaffolding & Backend Core** | Folder structure, Python `venv`, `requirements.txt`, FastAPI health endpoint, SQLite schema, React+Vite+Tailwind shell with navigation | Backend serves `/api/health`; Frontend loads cleanly & connects via proxy |
| **Phase 2** | **Module 2 Data & ML Pipeline (HAB)** | Download/clean NOAA Lake Erie CSV, EDA notebook, feature engineering (`N:P` ratio, lags, cyclical month), train & compare Logistic/RF/XGBoost (no-leakage + forecasting), save `.joblib` artifacts & metrics | Real chronological test metrics logged; artifacts load cleanly in Python |
| **Phase 3** | **Module 2 Backend + Frontend** | `/api/hab/predict`, `/api/hab/forecast`, `/api/hab/upload-csv`, `/api/hab/trends` + interactive React form, risk badge, feature impact bars, historical trend & forecast charts (`Recharts`) | End-to-end manual entry, CSV upload, DB persistence, and trend charts verified |
| **Phase 4** | **Module 1 Data & CNN Pipeline (Phytoplankton)** | Colab-ready notebook for dataset prep, preprocessing & augmentation, baseline CNN vs. **EfficientNetB0** vs. MobileNetV2, Grad-CAM test, export `.keras` + `class_labels.json` | Macro-F1 & confusion matrix verified; single-image test script matches notebook output |
| **Phase 5** | **Module 1 Backend + Frontend** | `/api/classify` with Pillow preprocessing, TensorFlow inference, Grad-CAM generation + React drag-and-drop uploader, top-3 confidence bars, original vs. Grad-CAM viewer, uncertainty warning | Upload real microscopy image → accurate species, confidence, Grad-CAM & saved history |
| **Phase 6** | **Integration, History Dashboard, Model Transparency & Polish** | Unified Overview Dashboard, History filter/search/export CSV, "Model Performance" page showing real metrics, error handling, responsive UI, complete `README.md` (ready for viva/demo) | Full end-to-end flow tested across all pages; clean code & docs |

> **Why build Module 2 (HAB) before Module 1 (CNN) training?**
> Module 2 runs in seconds on your local CPU, lets us finish the full React + FastAPI + SQLite architecture end-to-end early, and gives you a working app while you run the heavier CNN training on Google Colab in parallel!

---

## 7. Key Decisions Needed Before Implementation

Please confirm your preferences on the following so we can lock in Phase 1:

1. **Module 1 Dataset Choice:**
   - **Kaggle Cyanobacteria (13 freshwater HAB-related species)** *(easiest & most directly tied to HABs)*, OR
   - **Curated WHOI-Plankton subset (10–15 marine classes, MIT license)**, OR
   - A different dataset you already have in mind?
2. **Module 2 Dataset Choice:**
   - Confirm **NOAA GLERL / CIGLR Western Lake Erie** real CSV data (and note: we will build a clean ETL script + clearly show whether you download the official CSV directly or use an included starter loader).
3. **Training Environment for the CNN:**
   - Do you have access to **Google Colab / Kaggle free GPU** for training the CNN, or do you want us to keep training CPU-friendly on your local Windows laptop (using a smaller subset + MobileNetV2/EfficientNetB0)?
4. **Risk Level Target Definition (Important for ML Honesty):**
   - For the `Low / Moderate / High` classifier, confirm you want **both**:
     1. **Abiotic Assessment Mode** (predict risk from Temp, pH, DO, Nitrate, Phosphate — zero leakage), and
     2. **Future Forecasting Mode** (predict next-step Chlorophyll-a & risk from lagged time-series readings including Chlorophyll-a).
5. **Approval to Start Phase 1:** Confirm when you're ready for me to scaffold the project folder, FastAPI + SQLite backend, and React + Vite + Tailwind frontend.
