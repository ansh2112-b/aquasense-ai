# Limitations and Future Scope — AquaSense AI

---

## 1. Current Scientific & Technical Limitations

### Module 1 — Phytoplankton Classification
1. **Mixed Taxonomic Resolution:** The 20 supported classes combine 15 genus-level and 5 species-level labels. The system must not claim pure species-level identification.
2. **Notable Taxonomic Gap (*Microcystis*):** *Microcystis* (a major freshwater cyanotoxin producer) is absent from `bloombio/phytoplankton-microscopy`. Users must be aware that the model cannot explicitly label *Microcystis* and may either reject it or guess a visually similar taxon.
3. **Low-Support Classes:** Five classes (`Arthrospira platensis`, `Coscinodiscus`, `Nitzschia acicularis`, `Gyrosigma`, `Closterium gracile`) have `<100` independent visual clusters. Although test performance remained strong (`0.9410` Macro-F1), real-world variance may be wider than high-support classes.
4. **Dataset-Based Unknown Rejection:** `neg_norm_entropy` (`threshold = 0.9124`) achieved `74.73%` rejection on held-out Bloombio unknown taxa (with `10.09%` false rejection of known taxa). This is **not** universal out-of-distribution detection — unfamiliar species can still score high entropy certainty (as demonstrated with `unknown_test_actinastrum.png`).
5. **Grad-CAM Interpretability:** Heatmaps show spatial attention of the CNN on the `224×224` input; they do not guarantee causal biological reasoning or replace expert microscopy.
6. **CPU Cold-Start Latency:** Running TensorFlow on a dual-core CPU takes ~20 seconds on the first request (model loading) and ~1.7 seconds thereafter.

### Module 2 — HAB Forecasting & Risk Assessment
1. **Biomass Proxy vs. Confirmed Toxicity:** Risk tiers (`<12`, `12–<50`, `≥50 µg/L` chlorophyll-a) estimate **algal biomass proxy**, not confirmed harmful/toxic blooms or exact WHO recreational-water alert levels.
2. **Missing `pH` Feature:** Official NOAA GLERL/CIGLR discrete CSVs (2012–2022) do not contain `pH`, so it was excluded rather than fabricated.
3. **Geographic Generalization:** Trained on Western Lake Erie discrete surface stations; predictions on geographically distant lakes/coastal waters require local retraining and calibration.
4. **Moderate High-Risk Recall:** On the 2021–2022 test split, the RandomForest risk classifier achieved `0.8611` high-risk precision but `0.5082` high-risk recall (conservative false negatives when extreme blooms occur).
5. **Irregular Sampling Horizon:** Forecaster uses rolling one-step-ahead station visits separated by `≤ 35 days` (median `7 days`). It is not a multi-week fixed-horizon weather/hydrodynamic bloom simulator.

---

## 2. Future Scope

1. **Add *Microcystis* & Verified Cyanobacteria Datasets:** Integrate properly licensed *Microcystis*, *Planktothrix*, and *Dolichospermum* micrographs with unified taxonomic auditing.
2. **Multi-Task Toxicity & Satellite Fusion:** Combine discrete water-quality readings with Sentinel-2/3 optical reflectance bands and confirmed microcystin measurements (when available).
3. **pH & Continuous Sensor Integration:** Incorporate live IoT sonde streams (including pH, phycocyanin RFU, and wind/discharge forecasts) via MQTT or scheduled ingestion.
4. **Improved OOD Calibration:** Explore energy-based OOD scoring, Mahalanobis distance on MobileNetV2 embeddings, or human-in-the-loop active learning from flagged `Uncertain` uploads.
5. **Multi-Step Sequence Forecasting:** Evaluate Temporal Fusion Transformers / LSTM models on high-frequency continuous buoy data to support fixed 3-day, 7-day, and 14-day horizons.
6. **Production Hardening:** Add JWT authentication, role-based access control, PostgreSQL migration, Docker containerization, and optional GPU/ONNX Runtime quantization for sub-second inference.
