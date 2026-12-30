# Phase 4 — Finalized Phytoplankton Dataset Audit & Split Report

- **Dataset:** `bloombio/phytoplankton-microscopy` (`classification` config ONLY)
- **Pinned Revision SHA:** `37d4c9ae30ba698c8edca4825409daa23586bd4b`
- **DOI:** `10.57967/hf/9967` | **Licence:** CC BY 4.0 | **Authors:** Fiifi Baidoo & Phyllis Amamoo (2026)
- **Status:** Finalized for Review — **Zero CNN training started; Module 2 untouched.**
- **Artifacts & Evidence:**
  - Finalized Known-20 Manifest: [bloombio_final_20_manifest.csv](../backend/data/processed/bloombio_final_20_manifest.csv)
  - Unknown-Taxa Pool Manifest: [bloombio_unknown_pool_manifest.csv](../backend/data/processed/bloombio_unknown_pool_manifest.csv)
  - Complete Duplicate & Exclusion Log (all 10,432 rows): [bloombio_duplicate_and_exclusion_log.csv](../reports/bloombio_duplicate_and_exclusion_log.csv)
  - Machine-Readable Summary: [bloombio_final_audit_summary.json](bloombio_final_audit_summary.json)
  - Visual Verification Contact Sheets:
    - [bloombio_phash_collision_check.png](figures/bloombio_phash_collision_check.png) *(exact `pHash` collisions)*
    - [bloombio_hamming_visual_verify.png](figures/bloombio_hamming_visual_verify.png) *(Hamming 2 & 4 same-class vs. cross-class)*
    - [bloombio_final_20_splits.png](figures/bloombio_final_20_splits.png) *(final 20-class train/val/test chart)*

---

## 1. Original vs. Independent Visual Clusters (All 10,432 Images)

- **Raw archive loaded:** **10,432** RGB PNG `512 × 512 px` images (**0** corrupt) across 11 shards (`2.72 GB`).
  - *Resolved 1-image README mismatch:* `Asterionellopsis glacialis` = **441** (README: 442), `Ulnaria acus` = **42** (README: 41), `Pseudo nitzschia` (no hyphen).
- **`source_file` is NOT a slide ID:** All `10,432` strings are unique 1:1 patch filenames.
- **Non-transitive leader clustering (`pHash Hamming <= 4` to cluster seed, sorted by `label, source_file, sha256`):**
  - **Independent cluster representatives:** **`4,693`** (`45.0%` of original archive!)
  - **Removed Z-stack / focus-plane & exact duplicates:** **`5,739`** (`55.0%`!)
    - `exact_sha256_dup`: **1** *(note: the 2nd SHA-256 dup inside Aphanocapsa was clustered as exact_phash_dup / Hamming 0!)*
    - `exact_phash_dup` (d = 0): **710**
    - `near_dup_hamming_2`: **2,380**
    - `near_dup_hamming_4`: **2,648**
  - *(Why leader clustering? Comparing each candidate ONLY to the cluster seed prevents transitive chaining `A ~ B ~ C` of unrelated organisms.)*
- **Cross-class `Hamming <= 4` collision verification (26 pairs):**
  - Visual inspection ([bloombio_hamming_visual_verify.png](figures/bloombio_hamming_visual_verify.png)) proved that **within-class** `Hamming = 2–4` pairs are genuine Z-stack focus shifts of the exact same organism (*Coscinodiscus* d=4 MAD=`18.33`, *Gyrosigma* d=2 MAD=`2.79`, *Pediastrum* d=4 MAD=`9.23`), whereas **cross-class** `Hamming = 2–4` pairs are mostly **false collisions on thin white-padded horizontal strips** (*Anabaena* vs. *Closterium* MAD=`6.37`, *Arthrospira* vs. *Nitzschia* MAD=`6.65`, *Aulacoseira* vs. *Scenedesmus* MAD=`39.73`).
  - Therefore, **only exact `d=0` or visually identical (`MAD < 5.0`) cross-class clusters (`7` clusters total) were excluded as ambiguous** from BOTH known and unknown modeling sets and logged in `bloombio_duplicate_and_exclusion_log.csv`.

---

## 2. Replacement Evaluation (`Ulnaria ulna` → `Coscinodiscus`, `Thalassionema nitzschiodes` → `Gyrosigma`)

| Candidate Taxon | Taxonomy | Original Images | Usable Independent Clusters (`Hamming <= 4`) | Clears ≥ 100? | Decision |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`Aphanocapsa`** | Genus | 167 | **`1`** | No | **EXCLUDED** (extreme duplication; kept flagged separately) |
| **`Ulnaria ulna`** | Species | 251 | **`7`** | No | **REPLACED** by `Coscinodiscus` (11× more diverse!) |
| **`Thalassionema nitzschiodes`** | Species | 221 | **`16`** | No | **REPLACED** by `Gyrosigma` (3.4× more diverse!) |
| **`Coscinodiscus`** | Genus | 170 | **`77`** | No | **SELECTED** (far stronger than `Ulnaria ulna`) |
| **`Gyrosigma`** | Genus | 168 | **`55`** | No | **SELECTED** (far stronger than `Thalassionema`) |
| *Diploneis* *(alt.)* | Genus | 154 | 65 | No | Held in unknown pool (also strong option) |
| *Nitzschia closterium* *(alt.)* | Species | 125 | 83 | No | Held in unknown pool (highest unused count) |
| *Actinastrum* *(alt.)* | Genus | 119 | 64 | No | Held in unknown pool |
| *Sphaerocystis sp* *(alt.)* | Genus | 106 | 62 | No | Held in unknown pool |

---

## 3. Final 20 Known Classes & Leakage-Free Split (`seed = 42`, 1 Rep/Cluster)

- **Classification Scope:** **Mixed genus- and species-level phytoplankton classification** — **`15` genus-level + `5` species-level taxa** (NOT pure species-level).
- **Original vs. Usable:** `8,628` original images → **`3,961` usable independent cluster representatives** (`100%` of train/val/test have **1 representative per confirmed `Hamming <= 4` cluster**).
- **Split Method:** `StratifiedKFold(n_splits=7, shuffle=True, random_state=42)` → **Train: `2,830` (71.45%) | Val: `566` (14.29%) | Test: `565` (14.26%)**.
- **Verified Zero Leakage:** `cluster_id = 0` | `exact_phash = 0` | `sha256 = 0` | `source_file = 0`.
- **Classes below 100 independent clusters (5 of 20 — honestly flagged):** `Arthrospira platensis` (80), `Coscinodiscus` (77), `Nitzschia acicularis` (61), `Gyrosigma` (55), and `Closterium gracile` (35).

| # | Class Name | Taxonomic Level | Original Imgs | Dups Removed | Cross-Class Amb. | Usable Clusters | Train | Val | Test |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `Anabaena` | Genus | 245 | 135 | 0 | 110 | 80 | 15 | 15 |
| 2 | `Arthrospira platensis` | Species | 467 | 387 | 0 | 80 *(<100)* | 56 | 12 | 12 |
| 3 | `Asterionellopsis glacialis` | Species | 441 | 161 | 0 | 280 | 200 | 40 | 40 |
| 4 | `Aulacoseira` | Genus | 657 | 444 | 2 | 211 | 151 | 30 | 30 |
| 5 | `Chaetoceros` | Genus | 519 | 156 | 0 | 363 | 259 | 52 | 52 |
| 6 | `Closterium gracile` | Species | 206 | 168 | 3 | 35 *(<100)* | 25 | 5 | 5 |
| 7 | `Coscinodiscus` | Genus | 170 | 93 | 0 | 77 *(<100)* | 55 | 11 | 11 |
| 8 | `Cosmarium` | Genus | 480 | 288 | 0 | 192 | 138 | 27 | 27 |
| 9 | `Guinardia flaccida` | Species | 402 | 241 | 1 | 160 | 114 | 23 | 23 |
| 10 | `Gyrosigma` | Genus | 168 | 112 | 1 | 55 *(<100)* | 39 | 8 | 8 |
| 11 | `Melosira` | Genus | 254 | 94 | 0 | 160 | 114 | 23 | 23 |
| 12 | `Merismopedia` | Genus | 419 | 173 | 0 | 246 | 176 | 35 | 35 |
| 13 | `Micrasterias` | Genus | 265 | 164 | 0 | 101 | 73 | 14 | 14 |
| 14 | `Navicula` | Genus | 489 | 349 | 0 | 140 | 100 | 20 | 20 |
| 15 | `Nitzschia acicularis` | Species | 314 | 253 | 0 | 61 *(<100)* | 43 | 9 | 9 |
| 16 | `Pediastrum` | Genus | 920 | 375 | 0 | 545 | 389 | 78 | 78 |
| 17 | `Peridinium` | Genus | 192 | 75 | 0 | 117 | 83 | 17 | 17 |
| 18 | `Rhizosolenia` | Genus | 863 | 632 | 0 | 231 | 165 | 33 | 33 |
| 19 | `Scenedesmus` | Genus | 711 | 188 | 0 | 523 | 375 | 74 | 74 |
| 20 | `Staurastrum` | Genus | 446 | 172 | 0 | 274 | 195 | 40 | 39 |
| — | **Total (20 Classes)** | **15 Genus / 5 Species** | **8,628** | **4,660** | **7** | **3,961** | **2,830** | **566** | **565** |

---

## 4. Unknown-Taxa Evaluation Split (`23` Excluded Classes, 1 Rep/Cluster)

- **`unknown_val`:** **`356`** independent images (used strictly to calibrate MSP / Entropy / Temperature-Scaled MSP thresholds in Notebook 03).
- **`unknown_test`:** **`368`** independent images (evaluated **once** after threshold selection for OOD AUROC & unknown rejection rate).
- **`unknown_aphanocapsa_flagged`:** **`1`** independent representative (`167` raw frames collapsed into `1` cluster; kept strictly separate so it does not skew metrics).
- **Important disclaimer:** This is a **dataset-based unknown-taxa evaluation** using 22 held-out Bloombio taxa — **NOT universal unknown-species detection.** It cannot guarantee rejection of absent genera (such as *Microcystis*) or arbitrary non-plankton photos.

---

## 5. Updated Colab Notebooks (Ready — Zero Training Executed Yet)

- [01_dataset_audit_and_preprocessing.ipynb](../notebooks/01_dataset_audit_and_preprocessing.ipynb) — Updated to non-transitive `pHash Hamming <= 4` leader clustering, pixel-MAD cross-class filtering, 1 rep/cluster, finalized **20 classes**, `StratifiedKFold(7, seed=42)`, and `unknown_val` / `unknown_test` / `unknown_aphanocapsa_flagged` exports.
- [02_cnn_training_and_comparison.ipynb](../notebooks/02_cnn_training_and_comparison.ipynb) — Compatible dynamically with the finalized 20 classes (`NUM_CLASSES = len(CLASS_SLUGS)`), dynamic hardware detection (no T4 assumption), two-stage transfer learning, balanced class weights.
- [03_gradcam_and_model_evaluation.ipynb](../notebooks/03_gradcam_and_model_evaluation.ipynb) — Compatible with finalized 20 classes & unknown pool, calibrates MSP / Entropy / Temp-Scaled MSP on `unknown_val`, tests once on `unknown_test`, generates Grad-CAM explanations, exports all 6 Phase 5 artifacts.

## 6. Key Limitations
1. **Reduced effective sample size after Z-stack deduplication:** Removing 5,739 near-duplicate frames produces far more honest evaluation, though 5 classes have `< 100` independent clusters (smallest: `Closterium gracile`, `val=5, test=5`).
2. **Absent Lake Erie HAB genus:** ***Microcystis*** is not present in Bloombio; *Pseudo nitzschia* has only 4 images (held in `unknown_pool`).
3. **White-padded studio patches:** Real field uploads with debris/dark backgrounds may show lower confidence than held-out Bloombio test patches.
4. **Mixed taxonomy level:** 15 genus-level + 5 species-level labels.
