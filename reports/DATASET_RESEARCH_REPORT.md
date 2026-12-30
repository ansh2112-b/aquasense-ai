# Phase 4 — Step 1: Phytoplankton Microscopic Image Dataset Research & Verification Report

> **Status:** Research & Verification ONLY — **No image datasets have been downloaded, no CNN models trained, and Module 2 remains untouched.**
> **Goal:** Select a legally clear, scientifically honest, Colab-friendly microscopic phytoplankton dataset for Module 1 (Phytoplankton Classification).

---

## 1. Executive Comparison Table (All 5 Candidates)

| Attribute | **1. Bloombio Phytoplankton Microscopy** *(Recommended)* | **2. TCB-DS / CTCB** | **3. WHOI-Plankton** | **4. NOAA PlanktonSet 1.0** | **5. Kaggle Cyanobacteria (`Cyanotoxins Identification`)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Official Source** | Hugging Face: [`bloombio/phytoplankton-microscopy`](https://huggingface.co/datasets/bloombio/phytoplankton-microscopy) · DOI `10.57967/hf/9967` | GitHub: [`iman2693/CTCB`](https://github.com/iman2693/CTCB) · *J. Environ. Manage.* (Elsevier, 2024) | GitHub: [`hsosik/WHOI-Plankton`](https://github.com/hsosik/WHOI-Plankton) · WHOAS DOI `10.1575/1912/7341` | NOAA NCEI Accession [`0127422`](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.nodc:0127422) / Kaggle NDSB 2015 | Kaggle community upload by Mudasir Azhar (*Cyanotoxins Identification Dataset*) |
| **Download / Access** | **Open, ungated** (`gated: false`) via Hugging Face `datasets` API | **Restricted — request from corresponding authors only** (no public download dump) | **Open** via yearly `.zip` archives on WHOAS (`hdl.handle.net/1912/7350`) | **Open** via NOAA NCEI / Kaggle mirror | Public on Kaggle (requires Kaggle account) |
| **Licence** | **CC BY 4.0** (explicit academic & reuse permission with attribution) | **Unclear / Not attached** on GitHub; author-approval required | **MIT License** (verified on GitHub repo) | **U.S. Federal Public Domain / Open Access** (NOAA NCEI) | **`Unknown`** on Kaggle — unclear copyright & reuse rights |
| **Total Images** | **10,433** reported (**7,282 train + 1,566 val + 1,584 test = 10,432** in parquet config) | **2,591** (2,073 train / 518 test) | **> 3.5 million** (2006–2014+ IFCB archive) | **~30,336 labeled train** (~60.7K across train/test mirrors) | **Unverified** exact total & per-class breakdown from authoritative archive |
| **Classes / Categories** | **43** phytoplankton taxa | **10** toxigenic cyanobacterial genera | **103** categories (70 core benchmark classes in Orenstein et al., 2015) | **121** morphological/taxonomic classes | **13** reported freshwater cyanobacteria classes |
| **Taxonomy Level** | **Mixed genus & species level** (do NOT claim pure species-level!) | **Genus-level** | **Mixed** (genus, species, morphological, plus *detritus/mix/bad*) | **Mixed** (heavily marine **zooplankton**, larvae, gelatinous taxa & artifacts) | Reported as "species" on Kaggle — **unverified taxonomic authority** |
| **Class Imbalance** | **Severe long-tail:** *Pediastrum* **920** down to *Xanthadium faciculatum* **2**, *Pseudo-nitzschia* **4**, *Westella botryoides* **6** | **Moderate–Severe** (paper reports Weighted F1 `0.949` vs Macro F1 `0.835` on MobileNet) | **Extreme long-tail** (some classes tens of thousands, others dozens) | **Severe** (many rare marine zooplankton classes) | Unknown / unverified |
| **Modality, Format & Resolution** | **Color light microscopy**, PNG; pre-cropped **512 × 512 px** white-padded square patches (`classification` config) | **Color/mixed light microscopy** from multiple DBs; variable `11×41` to `5184×3456 px` (mode `150×150`) | **Grayscale IFCB** flow-cytometry ROI images (variable sizes, mostly small) | **Grayscale ISIIS-2** shadowgraph PNG ROIs (~30–200+ px, variable) | Reported freshwater microscopy; unverified original source & uniformity |
| **Disk Size** | **`2.72 GB`** (`classification` parquet, verified via HF API) · ~42 GB full repo incl. detection | Small (~few hundred MB, unavailable publicly) | **Multi-GB per year** (e.g., 2014 = ~1.16 GB, 2010 = ~1.92 GB; tens of GB total) | Moderate (hundreds of MB) | Small (unverified exact size) |
| **Existing Splits** | **Yes:** Stratified 70% / 15% / 15% (`train`, `validation`, `test`) **+ `source_file` metadata** | **Yes:** 80% / 20% (`train`, `test`) | **No** fixed global train/val/test split | Competition train/test split | Unverified |
| **Duplicate / Leakage Risk** | **Must audit!** Stratified patch split may put crops from the **same `source_file` slide** into train & test — we will check & group-split if needed! | **Possible** (multi-source manual curation; check hashes if ever obtained) | **High if randomly split** (burst frames of same organism/water sample — must split by sample/year) | Moderate (burst frames from same transect) | **High / unknown** (risk of web-scraped duplicates) |
| **Colab GPU Suitability** | **Excellent** (2.72 GB loads directly in Colab in ~1–3 min; 512×512 color PNGs resize cleanly to 224×224) | Good if accessible, but **not openly downloadable** | Heavy (requires downloading & curating multi-GB yearly zips) | Easy, fast, but **wrong target modality/taxa** | Easy if accessible, **fails licence/provenance check** |
| **HAB & Project Relevance** | **High:** Color microscopy + diatoms, chlorophytes, dinoflagellates & **4 cyanobacteria taxa** (*Anabaena*, *Aphanocapsa*, *Merismopedia*, *Arthrospira platensis*). *Caveat: no Microcystis.* | **Highest** (all 10 are toxigenic HAB cyanobacteria genera), **but access-restricted** | **High** for marine HABs (grayscale IFCB domain gap vs color light-microscope uploads) | **Low** (dominated by zooplankton shadowgraphs, not phytoplankton/HABs) | High *topic* relevance, **unacceptable provenance/licence ambiguity** |

---

## 2. Detailed Candidate Findings & Exact Sources

### Candidate 1: **Bloombio Phytoplankton Microscopy Dataset** *(Recommended)*
- **Authors / Year:** Fiifi Baidoo & Phyllis Amamoo (2026)
- **URL & DOI:** https://huggingface.co/datasets/bloombio/phytoplankton-microscopy · `10.57967/hf/9967`
- **Access:** Verified directly via Hugging Face API: `gated: False`, `classification` config consists of **11 parquet shards totaling exactly `2.72 GB`** (7 train, 2 validation, 2 test).
- **Licence:** **Creative Commons Attribution 4.0 International (CC BY 4.0)** — explicitly permits academic research, student projects, modification, and presentation with proper citation/attribution.
- **Exact Verified Class List & Counts (43 Taxonomies):**
  - *Genus-level labels (28):* *Pediastrum* (920), *Rhizosolenia* (863), *Scenedesmus* (711), *Aulacoseira* (657), *Chaetoceros* (519), *Navicula* (489), *Cosmarium* (480), *Staurastrum* (446), *Merismopedia* (419), *Melosira* (254), *Micrasterias* (265), *Anabaena* (245), *Peridinium* (192), *Coscinodiscus* (170), *Gyrosigma* (168), *Aphanocapsa* (167), *Diploneis* (154), *Actinastrum* (119), *Sphaerocystis sp* (106), *Phacus* (82), *Eucampia* (75), *Isthmochloron* (66), *Tetraeadron* [typo for *Tetraedron*] (58), *Coelastrum* (47), *Dictyosphaerium sp* (31), *Bacteriastrum* (31), *Pinnularia* (29), *Pseudo-nitzschia* (4).
  - *Species-level labels (15):* *Arthrospira platensis* (467), *Asterionellopsis glacialis* (442), *Guinardia flaccida* (402), *Nitzschia acicularis* (314), *Ulnaria ulna* (251), *Thalassionema nitzschiodes* [typo] (221), *Closterium gracile* (206), *Nitzschia closterium* (125), *Cerataulina pelagica* (70), *Ulnaria acus* (41), *Synedra acus* (41 — **taxonomic synonym of *Ulnaria acus*!**), *Prorocentrum gracile* (40), *Sorastrum americanum* (37), *Westella botryoides* (6), *Xanthadium faciculatum* [typo] (2).
- **Important Caveats:**
  - README says "43 phytoplankton species", yet **28 of 43 labels are genus-level**. We must label the task accurately as **mixed genus/species-level phytoplankton classification**.
  - `7282 + 1566 + 1584 = 10,432` vs. `10,433` reported in README (1-image metadata discrepancy to verify once loaded).
  - Because `classification` patches come from larger detection slides (`source_file` column), **slide-level leakage** could exist in the default 70/15/15 split — Step 2 MUST audit `source_file` overlap and perceptual hashes across splits!
  - Classic Lake Erie toxin-former ***Microcystis*** is **absent**, and HAB diatom ***Pseudo-nitzschia*** only has **4** images (far too rare to train).

### Candidate 2: **TCB-DS / CTCB — Toxigenic Cyanobacteria Dataset**
- **Official Repo & Paper:** https://github.com/iman2693/CTCB · Elsevier *Journal of Environmental Management* (2024).
- **Exact 10 Genera (genus-level, NOT species):** *Anabaena*, *Aphanizomenon*, *Cylindrospermopsis*, *Dolichospermum*, *Microcystis*, *Nostoc*, *Oscillatoria*, *Phormidium*, *Planktothrix*, *Raphidiopsis*.
- **Access Restriction:** Official README states: *"The TCB dataset is available from the corresponding authors for follow up studies."* There is **no public direct download link** and **no open image licence** attached to the repository.
- **Assessment:** Scientifically the **single best HAB/cyanobacteria match**, especially for freshwater *Microcystis* / *Dolichospermum* / *Planktothrix* — **but unusable right now without author approval.** (Optional note: you may email the authors later as a future enhancement!)

### Candidate 3: **WHOI-Plankton**
- **Official Repo & Archive:** https://github.com/hsosik/WHOI-Plankton · DOI `10.1575/1912/7341` · WHOAS `hdl.handle.net/1912/7350`.
- **Licence:** Verified **`MIT License (MIT)`** on GitHub.
- **Assessment:** Gold-standard marine benchmark (> 3.5M images, 103 categories). However: (a) images are **grayscale IFCB flow-cytometry silhouettes**, which differ strongly from standard color light-microscopy images, (b) raw archives are **multi-GB per year** (~1.16–1.92 GB/yr), and (c) there is no single standard train/val/test split. **Strong backup** if you ever pivot to an IFCB-specific marine benchmark.

### Candidate 4: **NOAA PlanktonSet 1.0 (National Data Science Bowl 2015)**
- **Official Archive:** NOAA NCEI Accession `0127422` (Public Domain / Open Access).
- **Assessment:** ~30,336 labeled grayscale **ISIIS-2 shadowgraph PNGs** across **121 classes**. Heavily dominated by **marine zooplankton**, crustaceans, gelatinous organisms, and non-living detritus — **poor alignment** with our phytoplankton & HAB classification objective.

### Candidate 5: **Kaggle Cyanobacteria (`Cyanotoxins Identification Dataset — 13 Classes`)**
- **Status vs. Initial Blueprint:** Mentioned in `project_blueprint.md` as an initial option, **now downgraded after verification.**
- **Author / Licence:** Uploaded by Mudasir Azhar on Kaggle; **licence is explicitly listed as `Unknown`**.
- **Assessment:** Original institutional source, taxonomic verification, image rights, and duplicate status cannot be confirmed. **Do NOT use as primary dataset** for a reproducible, defensible B.Sc. capstone.

---

## 3. Recommended Dataset & Why

**Primary Selection: Curated Subset of `bloombio/phytoplankton-microscopy` (Hugging Face, CC BY 4.0)**

1. **Clear legal rights:** **CC BY 4.0** — clean academic reuse, zero ambiguity, citable DOI (`10.57967/hf/9967`).
2. **Instant, reproducible Colab access:** Ungated (`gated: False`), only **`2.72 GB`** for the pre-cropped `classification` config (no need to download the ~42 GB detection slides).
3. **Real color light microscopy:** Matches what typical students/labs upload (unlike grayscale IFCB/ISIIS shadowgraphs), pre-cropped to **512 × 512 px** aspect-preserving white-padded squares.
4. **HAB & ecological relevance:** Covers major freshwater & marine phytoplankton groups — including **bloom-associated cyanobacteria** (*Anabaena*, *Aphanocapsa*, *Merismopedia*, *Arthrospira platensis*), **dinoflagellates** (*Peridinium*), **diatoms** (*Aulacoseira*, *Chaetoceros*, *Navicula*, *Melosira*, *Rhizosolenia*, *Ulnaria ulna*, etc.), and **green algae** (*Pediastrum*, *Scenedesmus*, *Cosmarium*, *Staurastrum*).
5. **Leakage-audit ready:** Exposes `source_file` metadata so we can verify (and fix via Group Split if needed!) that patches from the same microscopy slide never leak across Train/Val/Test!
6. **Zero cross-dataset mixing:** We will **NOT** merge Bloombio with WHOI-Plankton or PlanktonSet because their imaging modalities (color light microscopy vs. grayscale IFCB/ISIIS) and taxonomic scopes differ fundamentally.

---

## 4. Proposed Class Labels & Honest Classification Scope

To avoid unstable rare classes (like 2, 4, or 6 images) and keep Colab training fast, balanced, and easy to explain in your B.Sc. viva, I recommend filtering strictly to the **20 most populated classes (each ≥ 200 images)** — OR a slightly tighter **16-class subset (≥ 245 images)**!

**Recommended 18-Class Curated Scope (all ≥ 221 images — wait, let's list the exact 19 classes ≥ 200 images, or 20 classes ≥ 192 images!):**

| # | Exact Dataset Label | Taxonomic Level | Count | Group / Ecological Note |
| :-: | :--- | :--- | :-: | :--- |
| 1 | `Pediastrum` | Genus | 920 | Green algae (Chlorophyta) — benign |
| 2 | `Rhizosolenia` | Genus | 863 | Marine diatom |
| 3 | `Scenedesmus` | Genus | 711 | Green algae (Chlorophyta) — benign |
| 4 | `Aulacoseira` | Genus | 657 | Freshwater diatom |
| 5 | `Chaetoceros` | Genus | 519 | Marine diatom |
| 6 | `Navicula` | Genus | 489 | Diatom (ubiquitous) |
| 7 | `Cosmarium` | Genus | 480 | Green algae (Desmid) |
| 8 | `Arthrospira platensis` | Species | 467 | Cyanobacteria (*Spirulina*, generally non-toxic) |
| 9 | `Staurastrum` | Genus | 446 | Green algae (Desmid) |
| 10 | `Asterionellopsis glacialis` | Species | 442 | Marine diatom |
| 11 | `Merismopedia` | Genus | 419 | Cyanobacteria (colonial; potential bloom indicator) |
| 12 | `Guinardia flaccida` | Species | 402 | Marine diatom |
| 13 | `Nitzschia acicularis` | Species | 314 | Diatom |
| 14 | `Micrasterias` | Genus | 265 | Green algae (Desmid) |
| 15 | `Melosira` | Genus | 254 | Diatom (filamentous) |
| 16 | `Ulnaria ulna` | Species | 251 | Diatom |
| 17 | `Anabaena` | Genus | 245 | **Cyanobacteria (bloom-forming / potentially toxigenic!)** |
| 18 | `Thalassionema nitzschiodes` | Species *(typo in source)* | 221 | Marine diatom |
| 19 | `Closterium gracile` | Species | 206 | Green algae (Desmid) |
| 20 | `Peridinium` | Genus | 192 | **Dinoflagellate (bloom-associated)** |

- **Total in 20-class subset:** **8,563 images** (`~82%` of the entire dataset!), **min class = 192**, **max class = 920** (imbalance ratio **`4.8:1`**, easily handled with `class_weight='balanced'` + augmentation!).
- **Honest taxonomic framing:** We will describe Module 1 explicitly as **"Mixed Genus/Species-Level Phytoplankton Classification (20 taxa)"** — never claiming pure species-level ID, and clearly displaying `source_label` alongside `ecological_group` and `hab_relevance` (e.g., *Potentially Toxigenic Cyanobacteria*, *Bloom-Associated Dinoflagellate*, *Diatom*, *Green Algae*).
- **Excluded taxa reason:** Taxonomic synonym pair (*Ulnaria acus* / *Synedra acus*, 41 each) and tiny rare classes (*Pseudo-nitzschia* 4, *Westella* 6, *Xanthadium* 2) are excluded to avoid duplicate-synonym confusion and statistically meaningless test metrics.

*(Note: Once we inspect the actual parquet metadata in Step 2, we can verify whether `Aphanocapsa` [167, cyanobacteria] should be included as class #21 if desired!)*

---

## 5. Proposed Image Folder Structure (Step 2 & Colab)

Keeping raw downloaded shards completely separate from curated image exports (matching our Module 2 pattern!):

```text
ai1/
├── backend/
│   ├── data/
│   │   ├── raw/                        # Existing NOAA HAB CSVs (untouched)
│   │   └── processed/                  # Existing cleaned NOAA CSVs (untouched)
│   └── artifacts/
│       ├── hab_*.joblib                # Existing Phase 2 HAB artifacts (untouched)
│       ├── phytoplankton_best.keras    # Exported from Colab in Phase 4 Step 3
│       ├── phytoplankton_labels.json   # Exact index -> taxon, level, ecological_group, hab_note
│       └── phytoplankton_metrics.json  # Verified val/test Macro-F1, Top-3, confusion matrix
├── notebooks/
│   ├── 01_phytoplankton_dataset_audit.ipynb      # Step 2: load HF classification, audit source_file & hashes
│   └── 02_phytoplankton_cnn_training_colab.ipynb # Step 3: Baseline CNN vs MobileNetV2 vs EfficientNetB0 + Grad-CAM
└── reports/
    ├── DATASET_RESEARCH_REPORT.md      # This report
    └── phytoplankton_audit.json        # Generated in Step 2 after approval
```

On Google Colab Drive (temporary working storage so we don't bloat your local Git repo with 2.7 GB of PNGs!):
```text
/content/phytoplankton_work/
├── curated_20class/
│   ├── train/<taxon_slug>/*.png
│   ├── val/<taxon_slug>/*.png
│   └── test/<taxon_slug>/*.png
└── splits_manifest.csv                 # Exact image_hash, source_file, label, split
```

---

## 6. Recommended Google Colab Training Approach

1. **Runtime:** Google Colab **Free T4 GPU** (fast, ~15–25 minutes total for all 3 models).
2. **Pre-training Integrity Audit (Mandatory before training!):**
   - Load `bloombio/phytoplankton-microscopy` (`"classification"`) directly in Colab.
   - Verify exact class counts & check **the 1-image discrepancy** (`10,432` vs `10,433`).
   - Check **`source_file` overlap** across `train`, `validation`, and `test`. If multiple patches from the same microscopy slide appear in different splits, **re-split with `StratifiedGroupKFold` / grouped split by `source_file`** so validation/test measure generalization to **unseen slides**!
   - Check **exact MD5 & near-duplicate image hashes** across splits and drop/group duplicates.
3. **Preprocessing (Matching FastAPI Phase 5 identically!):**
   - Already square white-padded `512 × 512` RGB PNGs → resize cleanly to **`224 × 224 × 3`** (keeping aspect ratio intact for future user uploads via pad-to-square!).
   - Apply backbone-specific normalization (`preprocess_input`).
   - **Data augmentation (train ONLY):** Random horizontal/vertical flips, random rotation (±180° — orientation under a microscope is arbitrary!), mild zoom (±10%), mild brightness/contrast jitter (NO harsh hue shifts that alter pigment color cues!).
4. **3-Model Comparison (with `class_weight='balanced'`, seed `42`):**
   - **Model 1 — Baseline Custom 3-Block CNN** (from scratch): proves transfer learning beats a basic CNN.
   - **Model 2 — MobileNetV2** (ImageNet pretrained, ~3.4M params): lightweight & fast CPU inference benchmark.
   - **Model 3 — EfficientNetB0** (ImageNet pretrained, ~5.3M params): primary candidate for fine-grained cell morphology.
5. **Two-Stage Transfer Learning (Beginner-Friendly & High-Impact):**
   - *Stage 1 (Frozen backbone):* Train custom classification head (`GlobalAveragePooling2D` → `Dropout(0.3)` → `Dense(20, softmax)`) for ~10–12 epochs (`lr=1e-3`).
   - *Stage 2 (Fine-tuning):* Unfreeze top ~20–30% of backbone layers, lower learning rate (`lr=1e-5`), train with `EarlyStopping` + `ReduceLROnPlateau` + `ModelCheckpoint` saving best **Validation Macro-F1 / val_loss**.
6. **Evaluation Metrics (Honest & Imbalance-Aware):**
   - **Macro-F1**, Weighted-F1, **Top-1 & Top-3 Accuracy**, Per-class Precision/Recall/F1 (especially highlighting **`Anabaena`**, **`Merismopedia`**, **`Peridinium`** recall!), Confusion Matrix, and **Grad-CAM** overlays on correct & misclassified test images.
7. **Confidence Gating:** Save a validated **uncertainty threshold** (e.g., `0.55`) so out-of-distribution uploads (like *Microcystis* or random non-plankton photos!) get flagged as *"Uncertain / Review Manually"*.

---

## 7. Summary of Limitations & Risks

1. **No *Microcystis* in Bloombio:** Classic Lake Erie HAB dominant *Microcystis* is absent from Bloombio, so Module 1 must honestly state the **20 supported taxa** and reject/flag unknown species (including *Microcystis*!) as uncertain rather than misclassifying them.
2. **Mixed taxonomy level:** 28/43 labels are genera and 15/43 are species — we must avoid calling the whole model "species-level".
3. **White-padded studio microscopy domain:** Bloombio patches sit on clean white backgrounds; real-world field photos with debris, overlapping cells, or darkfield illumination may lower confidence. (Grad-CAM + uncertainty threshold mitigate silent wrong answers!)
4. **Slide-level leakage risk:** The dataset's default 70/15/15 split is stratified by class, NOT confirmed grouped by `source_file`. We will explicitly audit and fix this before training.
5. **Restricted / unverified alternatives:** TCB-DS requires author permission; Kaggle Cyanobacteria (`Cyanotoxins Identification`) has an **`Unknown`** license and unverified provenance.
