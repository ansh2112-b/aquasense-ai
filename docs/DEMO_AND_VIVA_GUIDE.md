# College Demonstration & Viva Preparation Guide — AquaSense AI

---

## 1. Live Project Demonstration Workflow (8–10 Minutes)

1. **Start Servers** (using [SETUP_AND_EXECUTION_GUIDE.md](SETUP_AND_EXECUTION_GUIDE.md)):
   - Backend: `http://127.0.0.1:8000` (Swagger `/docs`)
   - Frontend: `http://127.0.0.1:5173`
2. **Overview Dashboard (1 min):**
   - Point out `Phase 6 • Unified Aquatic Biosurveillance Platform`, **4 / 4 Models Ready**, live SQLite counts (`1,447+` NOAA Surface readings across `37` stations), chlorophyll-a biomass-proxy tier distribution bar, and the 5 downloadable report tiles.
3. **Module 1 — Known Phytoplankton Classification (2 min):**
   - Open **Phytoplankton ID** → upload a real held-out test micrograph (e.g., `known_test_anabaena.png`).
   - Click **Classify Micrograph** *(warm tip: click once before presenting if on CPU so the 20s cold start is already cached!)*.
   - Explain predicted label (`Anabaena`, `99.94%`), Top-3 probabilities, `neg_norm_entropy = 0.9981 ≥ 0.9124`, Grad-CAM overlay highlighting spatial features, and click **Download Report (.md)**.
   - Briefly expand **View All 20** to show mixed genus/species taxonomy and the 5 `Low (<100)` support flags.
4. **Module 1 — Unknown-Taxa Rejection (1.5 min):**
   - Upload real out-of-scope `flagged_aphanocapsa.png` → notice ~1.7s response (singleton model cached!).
   - Highlight the amber **`Uncertain / Review Manually`** banner (`neg_norm_entropy = 0.2590 < 0.9124`), explaining why the system avoids blind overconfident guesses.
5. **Module 2 — HAB Risk, Forecast & Trends (2.5 min):**
   - Open **HAB Forecasting** → **Risk Assessment**: enter sample NOAA Surface parameters (below) and show biomass-proxy tier, probabilities, molar `DIN:SRP`, and downloadable report.
   - Switch to **Time-Series Forecast**: select station `WE2`, run rolling 1-step forecast, show chart comparing lag history, persistence baseline, ML forecast, and (clearly labeled) post-hoc actual evaluation.
   - Switch to **Historical Trends**: inspect real 2021–2022 station curves and export filtered CSV.
6. **Records & Logs + Model Registry (1.5 min):**
   - Show both Module 1 thumbnails and preserved Module 2 records in **Records & Logs**.
   - Open **Model Registry** to show real test metrics (`96.28%` MobileNetV2 Top-1, `0.6924` HAB Risk Macro-F1, `17.052 µg/L` Forecaster MAE) and click **Comparison CSV**.

---

## 2. Real Sample Inputs & Expected Outputs

### Module 1 (Real Licensed Bloombio PNGs)
- **Known Test Sample (`Anabaena`, `train-00000-of-00007.parquet:195`):**
  - Expected: `Anabaena`, Top-1 `99.94%`, `neg_norm_entropy ≈ 0.9981`, `Accepted as Known`, Grad-CAM `224×224`.
- **Flagged Out-of-Scope Sample (`Aphanocapsa`, `train-00000-of-00007.parquet:273`):**
  - Expected: **`Uncertain / Review Manually`**, top guess `Asterionellopsis glacialis` (`29.95%`), `neg_norm_entropy ≈ 0.2590 < 0.9124`.

### Module 2 (Example Surface Water-Quality Entry — Risk Assessment)
- Station: `WE2` · Date: `2022-08-15` · Temperature: `24.5 °C` · DO: `7.6 mg/L` · Nitrate+Nitrite: `0.18 mg N/L` · SRP: `3.5 µg P/L` · Total P: `55.0 µg P/L` · Ammonia: `8.0 µg N/L` · Spec. Conductivity: `280 µS/cm` · Turbidity: `14.2 NTU` · Secchi: `0.75 m`
- Expected: `Moderate` biomass-proxy risk tier (`RandomForest`, `C_enriched`).

### Module 2 (Station Forecast)
- Station: `WE2` · Latest eligible origin date · Horizon: `7 days`
- Expected: Predicted Chl-a (`µg/L`), derived proxy tier, persistence baseline comparison, and lag history chart.

---

## 3. Project Explanation Structure (Introduction → Implementation)

1. **Motivation:** HABs degrade freshwater quality; manual microscopy and lab assays are slow and costly.
2. **Dual-AI Approach:** Combine computer vision (what organisms are present?) with tabular/time-series ML (what is the bloom biomass risk now and next visit?).
3. **Data Integrity First:** Audited real licensed datasets (`bloombio/phytoplankton-microscopy` CC BY 4.0 + `NOAA GLERL/CIGLR` 2012–2022); zero synthetic or fabricated metrics.
4. **Leakage Prevention:** Cluster-grouped `pHash`/Hamming image splits (no Z-stack leakage); strict chronological splits (`2012–2018 / 2019–2020 / 2021–2022`) and forbidden target/toxin inputs in Module 2.
5. **Engineering & Explainability:** FastAPI + SQLite + React/TypeScript, singleton model caching, Grad-CAM visual attribution, entropy OOD screening, downloadable scientific reports.

---

## 4. Viva Questions & Concise Answers

### Basic Level
1. **What are the two main modules of your project?**  
   Module 1 classifies microscopic phytoplankton images (20 taxa) using MobileNetV2 with Grad-CAM. Module 2 predicts current chlorophyll-a biomass-proxy risk and forecasts next-visit chlorophyll-a using water-quality measurements.
2. **Why did you use transfer learning instead of training a CNN from scratch?**  
   Our custom 3-block Baseline CNN only reached `0.7244` validation Macro-F1, whereas ImageNet-pretrained MobileNetV2 reached `0.9792` because pretrained filters already detect edges, curves, and textures.
3. **What datasets did you use?**  
   `bloombio/phytoplankton-microscopy` (CC BY 4.0, DOI `10.57967/hf/9967`) for Module 1, and NOAA GLERL/CIGLR Western Lake Erie discrete surface observations (`2012–2022`, DOI `10.25921/11da-3x54`) for Module 2.
4. **Why SQLite instead of a heavy cloud database?**  
   SQLite is zero-configuration, serverless, relational, supports foreign keys and unique constraints, and makes the capstone fully reproducible offline.

### Intermediate Level
5. **Why did you choose MobileNetV2 over EfficientNetB0?**  
   Although EfficientNetB0 had slightly higher raw validation accuracy (`98.59%` vs `97.88%`), **MobileNetV2 achieved higher Validation Macro-F1 (`0.9792` vs `0.9783`) and much stronger low-support class F1 (`0.9778` vs `0.9418`)** while remaining lighter for CPU inference.
6. **How did you prevent data leakage in both modules?**  
   In Module 1, we clustered exact SHA-256 and near-duplicate `pHash` (`Hamming ≤ 4`) images so Z-stacks of the same cell never crossed splits. In Module 2, we used chronological splits (`2012–2018 / 2019–2020 / 2021–2022`), excluded chlorophyll-a/toxin columns from classifier inputs, and reset lag chains across gaps `>35 days`.
7. **Why do you say "biomass-proxy risk" instead of "confirmed toxic bloom"?**  
   Because chlorophyll-a measures total algal pigment/biomass, not cyanotoxin concentration directly. A high-chlorophyll sample can be non-toxic, and some blooms produce toxins at moderate biomass.
8. **How does `pH` missingness get handled?**  
   Official NOAA GLERL/CIGLR discrete CSVs do not report `pH`. Instead of inventing synthetic `pH` values, we transparently excluded it and documented the limitation.

### Technical / Deep-Dive Level
9. **Why did you use `neg_norm_entropy` instead of a fixed softmax confidence threshold like `0.55`?**  
   Neural networks can produce overconfident softmax peaks even on unknown classes. Normalized negative entropy (`1 - H(p)/ln(K)`) uses the entire 20-class probability distribution and outperformed raw MSP on validation AUROC (`0.9304` vs `0.9254`), giving threshold `0.9124`.
10. **What issue did you discover when implementing Grad-CAM on `Best_model.keras`?**  
    Keras 3 serialized `mobilenet_v2.preprocess_input` as inline Functional ops (`TrueDivide(127.5)` and `Subtract(1.0)`) rather than standalone `model.layers`. We reconstructed those exact ops inside the Grad-CAM pass and used pre-softmax logits (to avoid vanishing softmax gradients), asserting reconstructed probabilities match the outer model within `< 1e-4`.
11. **Why is `numpy` pinned to `<2.4.0` in `requirements.txt`?**  
    `numpy 2.6.0` changed `np.issubdtype` into a C builtin without `__dict__`, crashing `tensorflow 2.22.1`'s `tf_export` decorator during import. Pinning `numpy 2.3.5` restored full compatibility with TensorFlow, scikit-learn, and XGBoost.
12. **Why did your forecaster transform chlorophyll-a with `log1p`?**  
    Chlorophyll-a concentrations are heavily right-skewed (many low readings and occasional extreme bloom spikes). Fitting RandomForestRegressor on `log1p(chla)` stabilizes variance and reduces error dominance by extreme outliers, yielding `log1p` R² `0.4294` and lower raw MAE (`17.052` vs `20.127` persistence).
