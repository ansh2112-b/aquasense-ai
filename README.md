# AquaSense AI — Phytoplankton Classification & Harmful Algal Bloom Forecasting

A B.Sc. Artificial Intelligence & Machine Learning capstone platform integrating **Computer Vision** (MobileNetV2 microscopy classification + entropy OOD rejection + Grad-CAM) and **Environmental Predictive Analytics** (NOAA Lake Erie HAB biomass-proxy risk assessment & rolling Chlorophyll-a forecasting).

> **Project Status:** **Phase 6 Complete** — Both AI modules integrated end-to-end with FastAPI, SQLite, React/Vite, unified dashboard analytics, downloadable CSV/JSON/Markdown reports, automated tests, and full submission documentation.

---

## Key Features & Verified Results

### Module 1 — Phytoplankton Classification (`MobileNetV2` + `Grad-CAM`)
- **Dataset:** `bloombio/phytoplankton-microscopy` (CC BY 4.0, DOI `10.57967/hf/9967`, `20` mixed genus/species taxa: 15 genera, 5 species).
- **Leakage-Free Splits:** SHA-256 + `pHash` + non-transitive `Hamming ≤ 4` clustering (zero duplicate clusters cross train/val/test).
- **Held-Out Test (`n=565`):** Top-1 Accuracy **`96.28%`**, Top-3 Accuracy **`99.12%`**, Macro-F1 **`0.9567`**, Low-Support (5) Macro-F1 **`0.9410`**.
- **Unknown-Taxa Screening:** Exact `neg_norm_entropy` (`threshold = 0.9124`, Test AUROC **`0.9264`**, unknown rejection **`74.73%`**). *Dataset-based screening only; Microcystis is absent from Bloombio.*
- **Explainability:** Pixel-aligned `224×224` Grad-CAM overlay (`out_relu`, pre-softmax logits).

### Module 2 — HAB Risk Prediction & Chlorophyll-a Forecasting (`RandomForest`)
- **Dataset:** Official NOAA GLERL/CIGLR Western Lake Erie Surface archive (`2012–2022`, DOI `10.25921/11da-3x54`, `1,447` rows, `37` stations).
- **Risk Classifier (`C_enriched`, Test `2021–2022`, `n=310`):** Macro-F1 **`0.6924`**, Accuracy **`70.65%`**, High-Risk Recall **`0.5082`**, High-Risk Precision **`0.8611`** (`A_core` LogisticRegression fallback included).
- **Rolling 1-Step Chl-a Forecaster (`log1p`, `n=292`, max gap `35d`):** µg/L MAE **`17.052`**, RMSE **`29.413`**, `log1p` R² **`0.4294`** (vs. Persistence MAE `20.127`).
- **Biomass-Proxy Tiers:** Low `<12`, Moderate `12–<50`, High `≥50 µg/L` (not confirmed toxic blooms; `pH` absent in NOAA archive).

### Unified Platform & Reports
- Real-time **Overview Dashboard** summarizing both modules (`GET /api/overview`)
- **5 Downloadable Report Exports** (`/api/reports/*.csv`, `.json`, plus single-record Markdown/JSON exports with explicit limitations and post-hoc forecast separation)
- **Duplicate-Safe CSV Import**, interactive **Historical Trends**, **Records & Logs** (both modules), and **Model Registry** (`4 / 4 Ready`)

---

## Quick Start (Windows PowerShell / VS Code)

**Terminal 1 — FastAPI Backend:**
```powershell
cd c:\Users\ASUS\Downloads\ai1\backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — React + Vite Frontend:**
```powershell
cd c:\Users\ASUS\Downloads\ai1\frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

Open **`http://127.0.0.1:5173`** (API docs: `http://127.0.0.1:8000/docs`).  
See [docs/SETUP_AND_EXECUTION_GUIDE.md](docs/SETUP_AND_EXECUTION_GUIDE.md) for first-time setup and troubleshooting (`numpy>=2.1.0,<2.4.0` pin for `tensorflow 2.22.1`).

---

## Testing & Build

```powershell
# Backend tests (17 tests)
cd c:\Users\ASUS\Downloads\ai1\backend
.\.venv\Scripts\python.exe -m pytest -v

# Frontend TypeScript & optimized Vite build
cd c:\Users\ASUS\Downloads\ai1\frontend
npm run build
```

---

## Submission Documentation

- [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md) — Executive summary, methodology, results & QA
- [docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md) — Mermaid architecture, data-flow & model workflow diagrams
- [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md) — Complete REST & report export reference
- [docs/DATABASE_SCHEMA.md](docs/DATABASE_SCHEMA.md) — SQLite ER diagram & table constraints
- [docs/DATASET_AND_MODEL_METHODOLOGY.md](docs/DATASET_AND_MODEL_METHODOLOGY.md) — Datasets, leakage prevention & benchmarks
- [docs/SETUP_AND_EXECUTION_GUIDE.md](docs/SETUP_AND_EXECUTION_GUIDE.md) — Beginner-friendly Windows VS Code guide
- [docs/LIMITATIONS_AND_FUTURE_SCOPE.md](docs/LIMITATIONS_AND_FUTURE_SCOPE.md) — Scientific constraints & roadmap
- [docs/DEMO_AND_VIVA_GUIDE.md](docs/DEMO_AND_VIVA_GUIDE.md) — Demo script, real sample inputs & viva Q&A
- Audit & EDA Reports: [reports/DATA_AUDIT_REPORT.md](reports/DATA_AUDIT_REPORT.md), [reports/CLEANING_AND_EDA_REPORT.md](reports/CLEANING_AND_EDA_REPORT.md), [reports/MODEL_COMPARISON_REPORT.md](reports/MODEL_COMPARISON_REPORT.md), [reports/DATASET_RESEARCH_REPORT.md](reports/DATASET_RESEARCH_REPORT.md), [reports/DATASET_AUDIT_REPORT.md](reports/DATASET_AUDIT_REPORT.md)

---

## Top-Level Structure

```text
ai1/
├── backend/       # FastAPI app, SQLAlchemy models, ML/DL services, artifacts, uploads, tests
├── frontend/      # React + TypeScript + Vite + Tailwind CSS v4 + Recharts dashboard
├── docs/          # Architecture, API, schema, setup, project report & viva guide
├── notebooks/     # Phase 4 Google Colab CNN notebooks (01, 02, 03)
├── reports/       # Phase 2 & Phase 4 data audit, EDA & comparison reports
├── .gitignore
└── README.md
```
