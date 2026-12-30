# Dataset and Model Methodology — AquaSense AI

---

## 1. Module 1 — Phytoplankton Microscopic Image Classification

### Dataset
- **Source:** `bloombio/phytoplankton-microscopy` (`classification` configuration, Hugging Face)
- **DOI:** `10.57967/hf/9967` · **Licence:** CC BY 4.0 · **Pinned SHA:** `37d4c9ae30ba698c8edca4825409daa23586bd4b`
- **Audited Images:** `10,432` RGB PNG micrographs (`512×512 px`, `0` corrupt).
- **Duplicate & Leakage Control:**
  - Exact SHA-256 + perceptual hash (`pHash`) + non-transitive `Hamming <= 4` clustering reduced `10,432` images to `4,693` independent visual clusters (`5,739` Z-stack / focus-plane duplicates removed from split mixing).
  - `7` ambiguous cross-class collision clusters excluded after pixel-MAD verification.
  - One deterministic representative image per cluster used in validation & testing; **zero clusters cross train/val/test**.
- **Final 20 Known Classes (Mixed Genus/Species: 15 Genera, 5 Species):**
  - *Standard support (`≥100` clusters):* `Anabaena`, `Asterionellopsis glacialis`, `Aulacoseira`, `Chaetoceros`, `Cosmarium`, `Guinardia flaccida`, `Melosira`, `Merismopedia`, `Micrasterias`, `Navicula`, `Pediastrum`, `Peridinium`, `Rhizosolenia`, `Scenedesmus`, `Staurastrum`.
  - *Low support (`<100` clusters, flagged in UI):* `Arthrospira platensis`, `Coscinodiscus`, `Nitzschia acicularis`, `Gyrosigma`, `Closterium gracile`.
  - *Notable gap:* `Microcystis` is absent from Bloombio; `Aphanocapsa` (collapsed to 1 cluster), `Ulnaria ulna`, `Thalassionema nitzschiodes`, and `Pseudo nitzschia` are held strictly in `unknown_pool`.

### Model Training & Selection (Google Colab `Tesla T4`, `TF 2.22.0`, Seed `42`)

| Architecture | Val Accuracy | Val Macro-F1 | Val High-Support (15) F1 | Val Low-Support (5) F1 | Val Top-3 | Selected |
|---|---:|---:|---:|---:|---:|---|
| BaselineCNN (3-block) | 71.38% | 0.7244 | 0.7503 | 0.6467 | 90.81% | — |
| **MobileNetV2** | 97.88% | **0.9792** | 0.9796 | **0.9778** | 99.65% | **Yes (`Best_model.keras`)** |
| EfficientNetB0 | 98.59% | 0.9783 | 0.9904 | 0.9418 | 99.65% | — |

- **Held-out Test (`n=565`):** Top-1 Accuracy **`96.28%`**, Top-3 Accuracy **`99.12%`**, Macro-F1 **`0.9567`**, Weighted-F1 **`0.9629`**, 15 High-Support Macro-F1 **`0.9620`**, 5 Low-Support Macro-F1 **`0.9410`**.
- **Unknown-Taxa Rejection:** `neg_norm_entropy` (`1 - H(p)/ln(20)`), threshold **`0.9124`** (`higher_is_known`).
  - Val AUROC: `0.9304` · Test AUROC: **`0.9264`**
  - Val unknown rejection: `75.28%` · Test unknown rejection: **`74.73%`** · Test known false rejection: **`10.09%`**
  - Flagged *Aphanocapsa* cluster tested separately: rejected cleanly (`< 0.9124`).
- **Explainability:** Grad-CAM on nested MobileNetV2 `out_relu` (`7×7×1280`) using pre-softmax logits (`probs` Dense layer kernel/bias) with exact graph preprocessing verification.

---

## 2. Module 2 — HAB Water-Quality Risk & Chl-a Forecasting

### Dataset
- **Source:** Official NOAA GLERL/CIGLR Western Lake Erie water-quality discrete sampling archive (`2012–2022`, DOI `10.25921/11da-3x54`, accessions `0187718`, `0209116`, `0254720`, `0292222`).
- **Filtering:** Primary modelling uses **`Surface`** samples only (`1,447` rows across `37` stations); `Scum`, `Bottom`, and `Mid-Column` preserved separately to prevent concentration mixing.
- **Chronological Split (No Random Shuffling):**
  - Training: `2012–2018`
  - Validation (selection): `2019–2020`
  - Held-out Final Test: `2021–2022` (`n=310` classifier, `n=292` forecaster)
- **Feature Integrity & Anti-Leakage:**
  - `pH` is **absent** in the official NOAA CSVs and was never invented.
  - `extracted_chla`, `extracted_phycocyanin`, `particulate_microcystin`, and `dissolved_microcystin` are strictly **forbidden** as risk-classifier inputs.
  - Molar `DIN:SRP` uses `(nitrate_nitrite + ammonia) / SRP` with verified unit conversions.

### Proxy Risk Tiers (Project-Defined Biomass Proxy)
- **Low:** `< 12 µg/L` chlorophyll-a
- **Moderate:** `12 to < 50 µg/L` chlorophyll-a
- **High:** `>= 50 µg/L` chlorophyll-a

### Verified Test Results (`2021–2022`)

| Task | Model | Key Test Metrics | Artifact |
|---|---|---|---|
| HAB Risk Classification (`C_enriched`, 9 inputs) | **RandomForest** | Macro-F1 **`0.6924`**, Acc **`70.65%`**, High-Risk Recall **`0.5082`**, High-Risk Precision **`0.8611`** | `hab_classifier_best.joblib` |
| HAB Risk Core Fallback (`A_core`, 4 inputs) | **LogisticRegression** | Val Macro-F1 `0.4836` (used only when enriched inputs unavailable) | `hab_classifier_core.joblib` |
| Rolling 1-Step Chl-a Forecast (max gap `35d`) | **RandomForestRegressor** (`log1p`) | µg/L MAE **`17.052`**, RMSE **`29.413`**, `log1p` R² **`0.4294`** (vs. Persistence MAE `20.127`, RMSE `33.222`) | `hab_forecaster_best.joblib` |
