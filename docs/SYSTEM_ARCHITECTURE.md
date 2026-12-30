# System Architecture — AquaSense AI

**Project:** AI-Based Phytoplankton Classification and Harmful Algal Bloom Forecasting  
**Version:** Phase 6 — Complete Integrated System

---

## 1. High-Level Architecture Diagram

```mermaid
flowchart LR
    U["User / Student Researcher\n(Desktop, Tablet, Mobile Browser)"] --> FE["React 18 + TypeScript + Vite\nTailwind CSS v4 + Recharts\n(http://127.0.0.1:5173)"]

    FE -->|"/api/* proxy (dev) / HTTP JSON & Multipart"| BE["FastAPI Backend (Python 3.13)\nUvicorn ASGI Server\n(http://127.0.0.1:8000)"]

    subgraph BE_ROUTERS["FastAPI Routers"]
        R1["health.py\nGET /api/health"]
        R2["classify.py\nPOST /api/classify\nGET /api/classify/*"]
        R3["hab.py\nPOST /api/hab/*\nGET /api/hab/*"]
        R4["history.py\nGET /api/stats\nGET /api/overview\nGET /api/models/metrics"]
        R5["reports.py\nGET /api/reports/*.csv\nGET /api/reports/*.json"]
    end

    BE --> BE_ROUTERS

    subgraph SERVICES["ML / DL Inference & Preprocessing Services"]
        S1["image_preprocess.py\nFormat/size checks + White-pad 224x224"]
        S2["classifier_service.py\nLazy singleton MobileNetV2\nneg_norm_entropy OOD + Grad-CAM"]
        S3["hab_inference.py\nScikit-learn Pipelines\nDIN:SRP + 35d lag-reset guard"]
    end

    R2 --> S1 --> S2
    R3 --> S3

    subgraph STORAGE["Local Persistence"]
        ART["backend/artifacts/\nBest_model.keras\nhab_classifier_best.joblib\nhab_classifier_core.joblib\nhab_forecaster_best.joblib\n+ 7 JSON config/metrics files"]
        DB["SQLite (SQLAlchemy 2.0)\nbackend/data/aqua_monitor.db\n3 relational tables"]
        UP["backend/uploads/\nimages/ | gradcam/ | csv/"]
    end

    S2 --> ART
    S3 --> ART
    R2 --> DB
    R2 --> UP
    R3 --> DB
    R3 --> UP
    R4 --> DB
    R5 --> DB
    R5 --> ART
```

---

## 2. Module 1 Data Flow (Phytoplankton Classification + Grad-CAM)

```mermaid
flowchart TD
    A["Micrograph Upload\n(PNG, JPEG, TIFF, WEBP ≤ 10 MB)"] --> B["Validation\nExtension, PIL verify, 16–8000 px"]
    B --> C["Preprocessing\nEXIF transpose → RGB white-bg composite\n→ White-border square pad → Bicubic 224×224\n→ float32 in [0, 255]"]
    C --> D["Outer MobileNetV2 Keras Model\n(microscopy_augmentation[training=False]\n→ TrueDivide 127.5 → Subtract 1.0\n→ mobilenetv2_1.00_224 → GAP → Dense probs)"]
    D --> E["20-Class Softmax Probabilities"]
    E --> F["Entropy OOD Gate\nneg_norm_entropy = 1 - H(p)/ln(20)\nCompare vs threshold 0.9124"]
    F -->|"score < 0.9124"| G["Flag: Uncertain / Review Manually"]
    F -->|"score ≥ 0.9124"| H["Accept Top-1 Taxon\n(mixed genus/species + low-support flag)"]
    D --> I["Grad-CAM (out_relu, 7×7×1280)\nPre-softmax logit gradient + Jet overlay\nVerified max prob diff < 1e-4"]
    G --> J["Persist to SQLite classifications\n+ Save images/ & gradcam/ PNGs"]
    H --> J
    I --> J
```

---

## 3. Module 2 Data Flow (HAB Risk Assessment & Chl-a Forecasting)

```mermaid
flowchart TD
    subgraph RISK["Path A: Current Biomass-Proxy Risk"]
        R_IN["Water-Quality Inputs\n(°C, mg/L, mg N/L, µg P/L, NTU, m)"] --> R_VAL["Pydantic v2 Guards\n(forbids Chla/toxin leakage fields)"]
        R_VAL --> R_MODE{"All 9 Enriched\n(or Core 4)?"}
        R_MODE -->|"Enriched Set C"| R_BEST["hab_classifier_best.joblib\nRandomForest Pipeline\n(+ Molar DIN:SRP)"]
        R_MODE -->|"Core Set A fallback"| R_CORE["hab_classifier_core.joblib\nLogisticRegression Pipeline"]
        R_BEST --> R_OUT["Low / Moderate / High\n(<12 / 12–<50 / ≥50 µg/L proxy)"]
        R_CORE --> R_OUT
    end

    subgraph FC["Path B: Rolling One-Step-Ahead Forecast"]
        F_IN["Station ID + Origin Date\n+ Horizon (1–35 days)"] --> F_HIST["Query SQLite Strictly ≤ Origin Date\nReset lag chain across gaps > 35 days"]
        F_HIST --> F_CHK{"Sufficient\nlag1 & lag2?"}
        F_CHK -->|"No"| F_ERR["HTTP 400 / Clear Error\n(Never fabricates history)"]
        F_CHK -->|"Yes"| F_ML["hab_forecaster_best.joblib\nRandomForestRegressor (log1p target)"]
        F_ML --> F_OUT["Predicted Chl-a (µg/L)\n+ Persistence Baseline\n+ Derived Proxy Tier"]
    end

    R_OUT --> DB2["SQLite hab_predictions\n+ water_quality_readings"]
    F_OUT --> DB2
```

---

## 4. Separation of Concerns & Design Choices

| Layer | Technology | Responsibility |
|---|---|---|
| Presentation | React 18, TypeScript, Vite, Tailwind CSS v4 | Responsive ocean-themed UI, interactive charts (lazy-loaded Recharts chunk), drag-and-drop upload, downloadable reports |
| API / Validation | FastAPI, Pydantic v2 | Strict request validation, anti-leakage (`extra="forbid"`), path-traversal guards, OpenAPI Swagger docs |
| Inference | TensorFlow/Keras 2.22.1, Scikit-learn, NumPy 2.3.5 | Singleton cached CNN model, exact preprocessing & OOD contracts, self-contained joblib pipelines |
| Storage | SQLite, SQLAlchemy 2.0 | Zero-config relational persistence for scans, water-quality observations, and prediction audit trail |
| Training (Offline) | Google Colab (`Tesla T4`) + local reproducible scripts | All model training separated cleanly from runtime serving; immutable artifacts copied into `backend/artifacts/` |
