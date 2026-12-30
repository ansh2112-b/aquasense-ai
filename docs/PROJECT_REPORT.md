# Project Report — AquaSense AI

**Title:** AI-Based Phytoplankton Classification and Harmful Algal Bloom Forecasting  
**Program:** B.Sc. Artificial Intelligence and Machine Learning Capstone Project  
**Status:** Phase 6 Complete — Integrated, Tested & Submission-Ready

---

## 1. Abstract

Harmful Algal Blooms (HABs) threaten freshwater ecosystems, drinking water supplies, fisheries, and public health. Traditional monitoring relies on slow manual microscopy and periodic laboratory water-quality analysis. **AquaSense AI** is a full-stack scientific web platform that integrates two complementary machine-learning workflows:

1. **Module 1 — Phytoplankton Microscopic Classification:** A **MobileNetV2** transfer-learning CNN trained on `bloombio/phytoplankton-microscopy` (20 mixed genus/species taxa, leakage-free cluster-grouped splits), paired with exact **entropy-based unknown-taxa rejection** (`neg_norm_entropy`, threshold `0.9124`) and pixel-aligned **Grad-CAM** visual explainability.
2. **Module 2 — HAB Risk Prediction & Chlorophyll-a Forecasting:** A **RandomForest** biomass-proxy risk classifier (`C_enriched` feature set, plus `A_core` LogisticRegression fallback) and a rolling one-step-ahead **RandomForestRegressor** (`log1p` target) trained on official **NOAA GLERL/CIGLR Western Lake Erie** Surface observations (`2012–2022`, chronological splits).

Both modules share a **FastAPI + SQLAlchemy 2.0 + SQLite** backend and a responsive **React + TypeScript + Vite + Tailwind CSS v4 + Recharts** dashboard supporting interactive predictions, historical trends, duplicate-safe CSV imports, live SQLite audit logs, Model Registry transparency, and downloadable CSV/JSON/Markdown reports.

---

## 2. Problem Statement & Objectives

- Reduce time required to screen microscopic phytoplankton samples while transparently flagging unfamiliar taxa and displaying spatial model attention.
- Provide reproducible, leakage-free water-quality risk classification and short-horizon chlorophyll-a forecasting grounded strictly in official licensed datasets.
- Never fabricate measurements, accuracies, or demo records; document all scientific limitations explicitly.

---

## 3. System Implementation Summary

| Phase | Milestone | Outcome |
|---|---|---|
| Phase 1 | Scaffolding & Shell | FastAPI + SQLite + React/Vite/Tailwind v4 ocean-themed shell |
| Phase 2 | HAB Data & ML Pipeline | NOAA 2012–2022 audit, cleaning, EDA, chronological classifier & forecaster training |
| Phase 3 | Module 2 Integration | `/api/hab/*` routes, NOAA SQLite import (`1,447` rows), CSV uploader, Recharts UI |
| Phase 4 | Phytoplankton Audit & Colab CNN | Bloombio SHA-256/`pHash`/Hamming audit, frozen splits, Colab `BaselineCNN`/`MobileNetV2`/`EfficientNetB0` training & artifact export |
| Phase 5 | Module 1 Integration | TF `2.22.1` + `numpy 2.3.5` runtime, singleton `Best_model.keras`, `neg_norm_entropy` gate, pre-softmax logit Grad-CAM, `ClassifierPage`, `HistoryPage` & `ModelsPage` |
| Phase 6 | Unified Analytics & Submission | `/api/overview`, 5 downloadable report endpoints + single-record Markdown/JSON exports, bundle code-splitting (`React.lazy` + `manualChunks`), full testing & documentation |

---

## 4. Key Verified Experimental Results

### Module 1 — MobileNetV2 (Held-Out Test, `n=565`)
- **Top-1 Accuracy:** `96.28%` · **Top-3 Accuracy:** `99.12%`
- **Macro-F1:** `0.9567` · **Weighted-F1:** `0.9629`
- **15 Higher-Support Macro-F1:** `0.9620` · **5 Low-Support Macro-F1:** `0.9410`
- **OOD Screening (`neg_norm_entropy`, threshold `0.9124`):** Val AUROC `0.9304`, Test AUROC `0.9264`, Test unknown rejection `74.73%`, Test known false rejection `10.09%`.

### Module 2 — HAB Models (Chronological Test, `2021–2022`)
- **Risk Classifier (`RandomForest`, `C_enriched`, `n=310`):** Macro-F1 `0.6924`, Accuracy `70.65%`, High-Risk Recall `0.5082`, High-Risk Precision `0.8611`.
- **Chl-a Forecaster (`RandomForestRegressor`, `log1p`, `n=292`):** µg/L MAE `17.052`, RMSE `29.413`, `log1p` R² `0.4294` (outperforming persistence MAE `20.127`, RMSE `33.222`).

---

## 5. Verification & Quality Assurance

- **Automated Backend Tests:** `17 / 17` pytest checks passing (health, stats, overview, report exports, validation/size/format guards, white-border padding, real *Anabaena* classification, real *Aphanocapsa* rejection, singleton model caching, Grad-CAM `224×224` & forward-pass parity, HAB inference & anti-leakage checks, CSV import duplicate handling).
- **Frontend Production Build:** Clean `tsc && vite build` with zero errors and code-split chunks (`index` `292 kB`, `HabForecastPage` `34 kB` lazy, `vendor-charts` `471 kB`).
- **Live Browser End-to-End Verification:** Confirmed both modules, uploads, Grad-CAM rendering, OOD rejection, history persistence, report downloads, responsive layouts, zero console errors, and zero HTTP `>= 400` responses.

---

## 6. Related Documentation

- [System Architecture](SYSTEM_ARCHITECTURE.md)
- [API Documentation](API_DOCUMENTATION.md)
- [Database Schema](DATABASE_SCHEMA.md)
- [Dataset & Model Methodology](DATASET_AND_MODEL_METHODOLOGY.md)
- [Setup & Execution Guide](SETUP_AND_EXECUTION_GUIDE.md)
- [Limitations & Future Scope](LIMITATIONS_AND_FUTURE_SCOPE.md)
- [College Demo & Viva Guide](DEMO_AND_VIVA_GUIDE.md)
