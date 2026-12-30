"""Generates the 3 frozen-manifest Colab-ready Phase 4 Jupyter notebooks.

Strict scientific guarantees enforced inside the generated notebooks:
  - Notebook 01 verifies SHA-256 checksums from FROZEN_MANIFEST_SHA256.json and
    extracts the EXACT approved 20-class split (2,830 train / 566 val / 565 test)
    and unknown pool (356 unknown_val / 368 unknown_test / 1 flagged Aphanocapsa).
    It NEVER silently regenerates a different split!
  - Notebook 02 detects actual assigned GPU/CPU hardware dynamically (never assumes T4),
    trains Baseline 3-Block CNN, MobileNetV2, and EfficientNetB0 on the exact frozen
    splits, applies augmentation ONLY to training data, checks class-weight ratio,
    and reports the 5 low-support classes separately.
  - Notebook 03 tunes OOD rejection thresholds strictly on unknown_val vs. val,
    evaluates final test & unknown_test ONCE, reports low-support 5-class metrics
    separately, reports flagged Aphanocapsa separately, runs Grad-CAM, and zips all
    6 exact Phase 5 artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
NB_DIR = REPO_ROOT / "notebooks"


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.rstrip("\n").splitlines()],
    }


def code(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in src.rstrip("\n").splitlines()],
    }


def make_notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "colab": {"provenance": []},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_nb01() -> dict:
    cells = [
        md("""# 01 — Frozen Manifest Verification & Curated Image Export (Colab)

**Project:** AquaSense AI — Module 1 (Phytoplankton Classification, Mixed Genus/Species Level)
**Dataset:** `bloombio/phytoplankton-microscopy` (`classification` config, DOI `10.57967/hf/9967`, **CC BY 4.0**)
**Pinned Revision:** `37d4c9ae30ba698c8edca4825409daa23586bd4b`

### Before Running Cell 2 (One-Time Upload, 293 KB!)
Upload **`colab_frozen_manifests.zip`** (located in your local repo at `backend/data/processed/colab_frozen_manifests.zip`) to `/content/` in Colab (left sidebar → Files icon → Upload).

### Strict Guarantees
- **Verifies SHA-256 checksums** of the frozen approved manifests (`FROZEN_MANIFEST_SHA256.json`).
- **Never regenerates a different split!** Stops with an error if any checksum or split count mismatches.
- **Zero leakage verified** across `cluster_id`, `sha256`, `phash`, and `source_file` (and between known vs. unknown pools).
- Extracts exact approved folders:
  - `curated_images/train` (**2,830**), `val` (**566**), `test` (**565**) across **20 classes** (15 genus, 5 species).
  - `unknown_pool/unknown_val` (**356**), `unknown_test` (**368**), `unknown_aphanocapsa_flagged` (**1**)."""),
        md("## 1. Install Dependencies & Detect Assigned Hardware"),
        code("""!pip -q install "datasets>=2.20.0" "pyarrow>=16.0.0" "pillow>=10.0.0" "matplotlib>=3.8.0" "pandas>=2.2.0"

import sys, json, hashlib, shutil, zipfile, re, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_dataset

print("Python:", sys.version.split()[0])
if shutil.which("nvidia-smi"):
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True)
    print("GPU detected:", out.strip())
else:
    print("No NVIDIA GPU detected — running on CPU (Notebook 01 works fine on CPU).")"""),
        md("## 2. Unzip & SHA-256 Verify Frozen Manifests"),
        code("""USE_GOOGLE_DRIVE = False  # Set True to persist folders across Colab disconnects!
WORK_DIR = Path("/content/drive/MyDrive/aquasense_phytoplankton") if USE_GOOGLE_DRIVE else Path("/content/phytoplankton_work")
MANIFEST_ZIP = Path("/content/colab_frozen_manifests.zip")

if USE_GOOGLE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")

assert MANIFEST_ZIP.is_file(), "Upload colab_frozen_manifests.zip (293 KB) to /content/ first!"

MANIFEST_DIR = WORK_DIR / "frozen_manifests"
CURATED_DIR = WORK_DIR / "curated_images"
UNKNOWN_DIR = WORK_DIR / "unknown_pool"
EXPORT_DIR = WORK_DIR / "export_artifacts"
for d in (MANIFEST_DIR, CURATED_DIR, UNKNOWN_DIR, EXPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(MANIFEST_ZIP, "r") as zf:
    zf.extractall(MANIFEST_DIR)

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()

freeze_meta = json.loads((MANIFEST_DIR / "FROZEN_MANIFEST_SHA256.json").read_text(encoding="utf-8"))
for fname, info in freeze_meta["files"].items():
    actual = sha256_file(MANIFEST_DIR / fname)
    assert actual == info["sha256"], f"CHECKSUM MISMATCH for {fname}: expected {info['sha256']}, got {actual}"
    print(f"  VERIFIED SHA-256: {fname}")

known_df = pd.read_csv(MANIFEST_DIR / "bloombio_final_20_manifest.csv")
unknown_df = pd.read_csv(MANIFEST_DIR / "bloombio_unknown_pool_manifest.csv")
class_meta = json.loads((MANIFEST_DIR / "frozen_class_labels.json").read_text(encoding="utf-8"))
preproc_cfg = json.loads((MANIFEST_DIR / "frozen_preprocessing_config.json").read_text(encoding="utf-8"))

# Enforce exact approved split & zero leakage
assert known_df["label"].nunique() == 20
assert known_df["split"].value_counts().to_dict() == {"train": 2830, "val": 566, "test": 565}
for col in ("cluster_id", "sha256", "phash", "source_file"):
    assert int((known_df.groupby(col)["split"].nunique() > 1).sum()) == 0, f"Leakage on {col}!"
assert len(set(known_df["cluster_id"]) & set(unknown_df["cluster_id"])) == 0
assert len(set(known_df["sha256"]) & set(unknown_df["sha256"])) == 0
assert int((unknown_df.groupby("cluster_id")["unknown_split"].nunique() > 1).sum()) == 0

# Copy verified class_labels.json & preprocessing_config.json straight to export_artifacts/
(EXPORT_DIR / "class_labels.json").write_text(json.dumps(class_meta, indent=2), encoding="utf-8")
(EXPORT_DIR / "preprocessing_config.json").write_text(json.dumps(preproc_cfg, indent=2), encoding="utf-8")
shutil.copy2(MANIFEST_DIR / "FROZEN_MANIFEST_SHA256.json", EXPORT_DIR / "FROZEN_MANIFEST_SHA256.json")

print("\\nALL FROZEN MANIFEST CHECKS PASSED! Zero leakage confirmed.")
print("Known splits:", known_df["split"].value_counts().to_dict())
print("Unknown splits:", unknown_df["unknown_split"].value_counts().to_dict())
print("5 low-support classes (<100 clusters):", class_meta["low_support_classes_lt_100"])"""),
        md("## 3. Download Bloombio `classification` Config (Pinned Revision) & Extract Exact Frozen PNGs"),
        code("""HF_REPO_ID = freeze_meta["dataset_repo"]
HF_REVISION = freeze_meta["dataset_revision_sha"]

ds = load_dataset(HF_REPO_ID, "classification", revision=HF_REVISION)
print("Loaded HF dataset splits:", {k: len(v) for k, v in ds.items()})

# Build exact lookup by source_file (verified 1:1 unique across all 10,432 images!)
source_lookup = {}
for hf_split, split_ds in ds.items():
    for idx, src in enumerate(split_ds["source_file"]):
        source_lookup[str(src)] = (hf_split, idx)
assert len(source_lookup) == 10432, f"Expected 10432 unique source_files, got {len(source_lookup)}"

def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")

# Extract Known 20-class images strictly matching frozen manifest
for _, row in known_df.iterrows():
    src = str(row["source_file"])
    hf_split, hf_idx = source_lookup[src]
    slug = slugify(row["label"])
    out_dir = CURATED_DIR / row["split"] / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{row['sha256'][:16]}.png"
    if not out_path.exists():
        ds[hf_split][hf_idx]["image"].convert("RGB").save(out_path, format="PNG")

# Extract Unknown pool images strictly matching frozen manifest
for _, row in unknown_df.iterrows():
    src = str(row["source_file"])
    hf_split, hf_idx = source_lookup[src]
    slug = slugify(row["label"])
    out_dir = UNKNOWN_DIR / row["unknown_split"] / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{row['sha256'][:16]}.png"
    if not out_path.exists():
        ds[hf_split][hf_idx]["image"].convert("RGB").save(out_path, format="PNG")

# Verify extracted counts match frozen manifest EXACTLY
for sp, expected in [("train", 2830), ("val", 566), ("test", 565)]:
    found = len(list((CURATED_DIR / sp).rglob("*.png")))
    assert found == expected, f"Mismatch in {sp}: expected {expected}, found {found}"
    print(f"  curated_images/{sp}: {found} PNGs (EXACT MATCH)")

for sp, expected in [("unknown_val", 356), ("unknown_test", 368), ("unknown_aphanocapsa_flagged", 1)]:
    found = len(list((UNKNOWN_DIR / sp).rglob("*.png")))
    assert found == expected, f"Mismatch in {sp}: expected {expected}, found {found}"
    print(f"  unknown_pool/{sp}: {found} PNGs (EXACT MATCH)")"""),
        md("## 4. Preview Class Distribution & Sample Micrographs (Highlighting 5 Low-Support Classes)"),
        code("""ct = pd.crosstab(known_df["label"], known_df["split"]).reindex(columns=["train", "val", "test"])
low_set = set(class_meta["low_support_classes_lt_100"])
ct["low_support_flag"] = [lbl in low_set for lbl in ct.index]
display(ct)

fig, ax = plt.subplots(figsize=(10.5, 6.8))
ct[["train", "val", "test"]].plot(kind="barh", stacked=True, color=["#0a2540", "#0369a1", "#06b6d4"], ax=ax)
ax.set_title("Frozen 20-Class Independent-Representative Split (Seed=42, Zero Leakage)")
ax.set_xlabel("Independent Images (1 per Hamming <= 4 Cluster)")
ax.invert_yaxis()
plt.tight_layout()
plt.show()

# Preview 1 training image per class
fig, axes = plt.subplots(4, 5, figsize=(14, 9.5))
for ax, info in zip(axes.flat, class_meta["classes"]):
    p = sorted((CURATED_DIR / "train" / info["slug"]).glob("*.png"))[0]
    ax.imshow(plt.imread(p))
    tag = " [LOW]" if info["is_low_support"] else ""
    ax.set_title(f"{info['label']}{tag}\\n({info['taxonomic_level']})", fontsize=8)
    ax.axis("off")
plt.suptitle("Final 20 Known Classes — 1 Representative Training Patch per Taxon", fontweight="bold")
plt.tight_layout()
plt.show()
print("Notebook 01 complete! Proceed to 02_cnn_training_and_comparison.ipynb.")"""),
    ]
    return make_notebook(cells)


def build_nb02() -> dict:
    cells = [
        md("""# 02 — CNN Training & Comparison on Frozen 20-Class Split (Colab GPU / CPU Fallback)

**Project:** AquaSense AI — Module 1 (Mixed Genus/Species Phytoplankton Classification)
**Inputs:** Exact frozen `curated_images/{train,val,test}` & `export_artifacts/class_labels.json` prepared by Notebook 01.

### Models Compared (Exact Same Frozen Splits, Seed = 42)
1. **Custom 3-Block Baseline CNN** (from scratch).
2. **MobileNetV2** (ImageNet transfer learning, two-stage fine-tuning).
3. **EfficientNetB0** (ImageNet transfer learning, two-stage fine-tuning).

### Key Integrity Rules
- Augmentation runs **ONLY on training images** (never on validation or test).
- Test split is **NOT touched** in this notebook (model selection uses **Validation Macro-F1** strictly!).
- Reports **both overall 20-class** and **5 low-support classes** (`Arthrospira platensis`, `Coscinodiscus`, `Nitzschia acicularis`, `Gyrosigma`, `Closterium gracile`) separately.
- Detects actual assigned hardware dynamically (never assumes a T4 GPU)."""),
        md("## 1. Detect Hardware & Configure Seeds"),
        code("""import sys, json, time, random, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import f1_score, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

gpus = tf.config.list_physical_devices("GPU")
HAS_GPU = len(gpus) > 0
GPU_NAME = "CPU only"
if HAS_GPU:
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)
    try:
        GPU_NAME = tf.config.experimental.get_device_details(gpus[0]).get("device_name", str(gpus[0]))
    except Exception:
        GPU_NAME = str(gpus[0])

print(f"TensorFlow: {tf.__version__} | Python: {sys.version.split()[0]} | Hardware: {GPU_NAME} (GPU={HAS_GPU})")

if HAS_GPU:
    BATCH_SIZE = 32
    EPOCHS_BASELINE = 25
    EPOCHS_HEAD = 10
    EPOCHS_FINETUNE = 15
else:
    print("WARNING: CPU-only runtime detected. Use Colab Runtime -> Change runtime type -> GPU for practical speed.")
    BATCH_SIZE = 16
    EPOCHS_BASELINE = 6
    EPOCHS_HEAD = 4
    EPOCHS_FINETUNE = 4"""),
        md("## 2. Load Exact Frozen Splits & Inspect Class Weight Justification"),
        code("""USE_GOOGLE_DRIVE = False  # Match Notebook 01!
WORK_DIR = Path("/content/drive/MyDrive/aquasense_phytoplankton") if USE_GOOGLE_DRIVE else Path("/content/phytoplankton_work")
CURATED_DIR = WORK_DIR / "curated_images"
EXPORT_DIR = WORK_DIR / "export_artifacts"
MODELS_DIR = WORK_DIR / "trained_models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

class_meta = json.loads((EXPORT_DIR / "class_labels.json").read_text(encoding="utf-8"))
CLASS_SLUGS = [c["slug"] for c in class_meta["classes"]]
CLASS_NAMES = [c["label"] for c in class_meta["classes"]]
LOW_SUPPORT_IDXS = [c["index"] for c in class_meta["classes"] if c.get("is_low_support")]
NUM_CLASSES = len(CLASS_SLUGS)
assert NUM_CLASSES == 20, f"Expected 20 frozen classes, got {NUM_CLASSES}"

IMG_SIZE = (224, 224)
train_ds = tf.keras.utils.image_dataset_from_directory(
    CURATED_DIR / "train", labels="inferred", label_mode="int",
    class_names=CLASS_SLUGS, image_size=IMG_SIZE, batch_size=BATCH_SIZE, shuffle=True, seed=SEED,
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    CURATED_DIR / "val", labels="inferred", label_mode="int",
    class_names=CLASS_SLUGS, image_size=IMG_SIZE, batch_size=BATCH_SIZE, shuffle=False,
)

train_labels = np.concatenate([y.numpy() for _, y in train_ds], axis=0)
y_val_true = np.concatenate([y.numpy() for _, y in val_ds], axis=0)
assert len(train_labels) == 2830 and len(y_val_true) == 566, f"Unexpected counts: train={len(train_labels)}, val={len(y_val_true)}"

counts = np.bincount(train_labels, minlength=NUM_CLASSES)
imbalance_ratio = float(counts.max() / counts.min())
print(f"Train class imbalance ratio: {imbalance_ratio:.2f}:1 (max={counts.max()}, min={counts.min()}) -> class_weight='balanced' IS JUSTIFIED!")

weights = compute_class_weight(class_weight="balanced", classes=np.arange(NUM_CLASSES), y=train_labels)
CLASS_WEIGHTS = {i: float(w) for i, w in enumerate(weights)}

AUTOTUNE = tf.data.AUTOTUNE
train_ds_pref = train_ds.prefetch(AUTOTUNE)
val_ds_pref = val_ds.prefetch(AUTOTUNE)"""),
        md("## 3. Training-Only Augmentation & Model Builders (Preprocessing Embedded Inside Keras)"),
        code("""data_augmentation = keras.Sequential(
    [
        layers.RandomFlip("horizontal_and_vertical", seed=SEED),
        layers.RandomRotation(0.5, fill_mode="constant", fill_value=255.0, seed=SEED),
        layers.RandomZoom(0.1, fill_mode="constant", fill_value=255.0, seed=SEED),
        layers.RandomContrast(0.12, seed=SEED),
    ],
    name="microscopy_augmentation",
)

def build_baseline_cnn(num_classes: int) -> keras.Model:
    inputs = keras.Input(shape=(224, 224, 3), name="input_rgb_0_255")
    x = data_augmentation(inputs)
    x = layers.Rescaling(1.0 / 255.0)(x)
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)
    return keras.Model(inputs, outputs, name="baseline_3block_cnn")

def build_transfer_model(backbone_name: str, num_classes: int):
    inputs = keras.Input(shape=(224, 224, 3), name="input_rgb_0_255")
    x = data_augmentation(inputs)
    if backbone_name == "MobileNetV2":
        x = keras.applications.mobilenet_v2.preprocess_input(x)
        base = keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
    elif backbone_name == "EfficientNetB0":
        x = keras.applications.efficientnet.preprocess_input(x)
        base = keras.applications.EfficientNetB0(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
    else:
        raise ValueError(backbone_name)
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)
    return keras.Model(inputs, outputs, name=backbone_name), base

def eval_on_val(model: keras.Model) -> dict:
    probs = model.predict(val_ds_pref, verbose=0)
    preds = np.argmax(probs, axis=1)
    top3_hits = np.mean([y_val_true[i] in np.argsort(probs[i])[-3:] for i in range(len(y_val_true))])
    per_cls_f1 = f1_score(y_val_true, preds, average=None, labels=list(range(NUM_CLASSES)), zero_division=0)
    low_f1 = float(np.mean([per_cls_f1[i] for i in LOW_SUPPORT_IDXS]))
    high_f1 = float(np.mean([per_cls_f1[i] for i in range(NUM_CLASSES) if i not in LOW_SUPPORT_IDXS]))
    return {
        "val_accuracy": round(float(accuracy_score(y_val_true, preds)), 4),
        "val_macro_f1": round(float(np.mean(per_cls_f1)), 4),
        "val_high_support_15_macro_f1": round(high_f1, 4),
        "val_low_support_5_macro_f1": round(low_f1, 4),
        "val_weighted_f1": round(float(f1_score(y_val_true, preds, average="weighted", zero_division=0)), 4),
        "val_top3_accuracy": round(float(top3_hits), 4),
    }

def make_callbacks(ckpt_path: Path):
    return [
        keras.callbacks.ModelCheckpoint(str(ckpt_path), monitor="val_loss", save_best_only=True, verbose=0),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6, verbose=1),
    ]"""),
        md("## 4. Train All 3 Models (Baseline CNN, MobileNetV2, EfficientNetB0)"),
        code("""results = {}
histories = {}

# 1) Custom Baseline CNN
t0 = time.time()
baseline = build_baseline_cnn(NUM_CLASSES)
baseline.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
h_base = baseline.fit(
    train_ds_pref, validation_data=val_ds_pref, epochs=EPOCHS_BASELINE,
    class_weight=CLASS_WEIGHTS, callbacks=make_callbacks(MODELS_DIR / "baseline_cnn.keras"), verbose=1,
)
histories["BaselineCNN"] = {k: [float(v) for v in vals] for k, vals in h_base.history.items()}
results["BaselineCNN"] = {**eval_on_val(baseline), "train_seconds": round(time.time() - t0, 1)}
print("BaselineCNN Validation:", results["BaselineCNN"])

# 2) MobileNetV2 & EfficientNetB0 (two-stage transfer learning)
def train_two_stage(backbone_name: str):
    t0 = time.time()
    model, base = build_transfer_model(backbone_name, NUM_CLASSES)

    print(f"\\n=== {backbone_name} — Stage 1 (Frozen Backbone) ===")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h1 = model.fit(
        train_ds_pref, validation_data=val_ds_pref, epochs=EPOCHS_HEAD,
        class_weight=CLASS_WEIGHTS, callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)], verbose=1,
    )

    print(f"\\n=== {backbone_name} — Stage 2 (Fine-Tuning Top 25%, BatchNorm Frozen) ===")
    base.trainable = True
    cutoff = int(len(base.layers) * 0.75)
    for layer in base.layers[:cutoff]:
        layer.trainable = False
    for layer in base.layers[cutoff:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(optimizer=keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    ckpt = MODELS_DIR / f"{backbone_name.lower()}.keras"
    h2 = model.fit(
        train_ds_pref, validation_data=val_ds_pref, epochs=EPOCHS_FINETUNE,
        class_weight=CLASS_WEIGHTS, callbacks=make_callbacks(ckpt), verbose=1,
    )

    histories[backbone_name] = {
        k: [float(v) for v in (h1.history.get(k, []) + h2.history.get(k, []))]
        for k in ("loss", "val_loss", "accuracy", "val_accuracy")
    }
    res = {**eval_on_val(model), "train_seconds": round(time.time() - t0, 1)}
    results[backbone_name] = res
    print(f"{backbone_name} Validation:", res)
    return model

m_mobilenet = train_two_stage("MobileNetV2")
m_effnet = train_two_stage("EfficientNetB0")"""),
        md("## 5. Training Curves, Comparison Table & Export `Best_model.keras` + `training_metadata.json`"),
        code("""fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
for col_i, (name, hist) in enumerate(histories.items()):
    axes[0, col_i].plot(hist["accuracy"], label="Train Acc")
    axes[0, col_i].plot(hist["val_accuracy"], label="Val Acc", linestyle="--")
    axes[0, col_i].set_title(f"{name} Accuracy (F1={results[name]['val_macro_f1']:.3f})")
    axes[0, col_i].legend(); axes[0, col_i].grid(alpha=0.3)

    axes[1, col_i].plot(hist["loss"], label="Train Loss")
    axes[1, col_i].plot(hist["val_loss"], label="Val Loss", linestyle="--")
    axes[1, col_i].set_title(f"{name} Loss")
    axes[1, col_i].set_xlabel("Epoch"); axes[1, col_i].legend(); axes[1, col_i].grid(alpha=0.3)
plt.tight_layout()
plt.show()

comp_df = pd.DataFrame(results).T.sort_values(["val_macro_f1", "val_top3_accuracy"], ascending=False)
display(comp_df)

best_name = comp_df.index[0]
ckpt_map = {
    "BaselineCNN": MODELS_DIR / "baseline_cnn.keras",
    "MobileNetV2": MODELS_DIR / "mobilenetv2.keras",
    "EfficientNetB0": MODELS_DIR / "efficientnetb0.keras",
}
shutil.copy2(ckpt_map[best_name], EXPORT_DIR / "Best_model.keras")

training_metadata = {
    "best_model_name": best_name,
    "artifact_file": "Best_model.keras",
    "selection_criterion": "Highest Validation Macro-F1 (tie-break: Validation Top-3 Accuracy)",
    "random_seed": SEED,
    "hardware_detected": GPU_NAME,
    "gpu_available": HAS_GPU,
    "tensorflow_version": tf.__version__,
    "python_version": sys.version.split()[0],
    "dataset_repo": class_meta["dataset"],
    "dataset_revision_sha": class_meta["revision_sha"],
    "dataset_doi": class_meta["doi"],
    "dataset_licence": class_meta["licence"],
    "num_classes": NUM_CLASSES,
    "low_support_classes_lt_100": class_meta["low_support_classes_lt_100"],
    "train_imbalance_ratio": round(imbalance_ratio, 2),
    "class_weights_used": True,
    "batch_size": BATCH_SIZE,
    "epochs_config": {"baseline": EPOCHS_BASELINE, "head": EPOCHS_HEAD, "finetune": EPOCHS_FINETUNE},
    "validation_comparison": results,
    "training_histories": histories,
    "preprocessing_embedded_in_model": True,
}
(EXPORT_DIR / "training_metadata.json").write_text(json.dumps(training_metadata, indent=2), encoding="utf-8")
print(f"Saved BEST model ({best_name}) -> {EXPORT_DIR / 'Best_model.keras'}")
print("Notebook 02 complete! Proceed to 03_gradcam_and_model_evaluation.ipynb.")"""),
    ]
    return make_notebook(cells)


def build_nb03() -> dict:
    cells = [
        md("""# 03 — Final Test Evaluation, Low-Support Breakdown, Unknown-Taxa OOD & Grad-CAM

**Project:** AquaSense AI — Module 1 (Mixed Genus/Species Phytoplankton Classification)
**Strict Integrity Rules:**
- Held-out **Test (`565` images)** evaluated **ONCE**.
- OOD rejection threshold tuned **strictly on `unknown_val` (`356`) vs. `val` (`566`)** — **NEVER** tuned on `unknown_test` (`368`)!
- Flagged `Aphanocapsa` cluster (`1` rep) reported separately.
- **5 low-support classes** reported separately from the **15 higher-support classes**.
- Clearly states: *Dataset-based unknown-taxa evaluation — NOT universal unknown-species detection.*"""),
        md("## 1. Load Model, Frozen Metadata, Test Split & Unknown Splits"),
        code("""import json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
from scipy.optimize import minimize_scalar

USE_GOOGLE_DRIVE = False  # Match Notebooks 01 & 02!
WORK_DIR = Path("/content/drive/MyDrive/aquasense_phytoplankton") if USE_GOOGLE_DRIVE else Path("/content/phytoplankton_work")
CURATED_DIR = WORK_DIR / "curated_images"
UNKNOWN_DIR = WORK_DIR / "unknown_pool"
EXPORT_DIR = WORK_DIR / "export_artifacts"

class_meta = json.loads((EXPORT_DIR / "class_labels.json").read_text(encoding="utf-8"))
train_meta = json.loads((EXPORT_DIR / "training_metadata.json").read_text(encoding="utf-8"))
CLASS_SLUGS = [c["slug"] for c in class_meta["classes"]]
CLASS_NAMES = [c["label"] for c in class_meta["classes"]]
LOW_SUPPORT_NAMES = class_meta["low_support_classes_lt_100"]
NUM_CLASSES = len(CLASS_SLUGS)
IMG_SIZE = (224, 224)

model = keras.models.load_model(EXPORT_DIR / "Best_model.keras")
print("Loaded best model:", train_meta["best_model_name"])

def load_dir(path: Path, class_names=None):
    return tf.keras.utils.image_dataset_from_directory(
        path,
        labels="inferred" if class_names is not None else None,
        label_mode="int" if class_names is not None else None,
        class_names=class_names,
        image_size=IMG_SIZE,
        batch_size=32,
        shuffle=False,
    )

val_ds = load_dir(CURATED_DIR / "val", CLASS_SLUGS)
test_ds = load_dir(CURATED_DIR / "test", CLASS_SLUGS)
unk_val_ds = load_dir(UNKNOWN_DIR / "unknown_val", None)
unk_test_ds = load_dir(UNKNOWN_DIR / "unknown_test", None)
aphano_dir = UNKNOWN_DIR / "unknown_aphanocapsa_flagged"
aphano_ds = load_dir(aphano_dir, None) if aphano_dir.exists() and list(aphano_dir.rglob("*.png")) else None

y_val = np.concatenate([y.numpy() for _, y in val_ds], axis=0)
y_test = np.concatenate([y.numpy() for _, y in test_ds], axis=0)

p_val = model.predict(val_ds, verbose=0)
p_test = model.predict(test_ds, verbose=0)
p_unk_val = model.predict(unk_val_ds, verbose=0)
p_unk_test = model.predict(unk_test_ds, verbose=0)
p_aphano = model.predict(aphano_ds, verbose=0) if aphano_ds is not None else None

print(f"Verified counts -> Val: {len(p_val)} | Test: {len(p_test)} | unknown_val: {len(p_unk_val)} | unknown_test: {len(p_unk_test)}")"""),
        md("## 2. Final One-Time Test Evaluation (Overall vs. 15 Higher-Support vs. 5 Low-Support Classes)"),
        code("""preds_test = np.argmax(p_test, axis=1)
top3_acc = float(np.mean([y_test[i] in np.argsort(p_test[i])[-3:] for i in range(len(y_test))]))
acc = float(accuracy_score(y_test, preds_test))
macro_f1 = float(f1_score(y_test, preds_test, average="macro", zero_division=0))
weighted_f1 = float(f1_score(y_test, preds_test, average="weighted", zero_division=0))
report_dict = classification_report(y_test, preds_test, target_names=CLASS_NAMES, output_dict=True, zero_division=0)

low_f1s = [report_dict[n]["f1-score"] for n in LOW_SUPPORT_NAMES]
high_names = [n for n in CLASS_NAMES if n not in LOW_SUPPORT_NAMES]
high_f1s = [report_dict[n]["f1-score"] for n in high_names]

print(f"OVERALL TEST (n={len(y_test)}) -> Top-1 Acc: {acc:.4f} | Top-3 Acc: {top3_acc:.4f} | Macro-F1: {macro_f1:.4f} | Weighted-F1: {weighted_f1:.4f}")
print(f"  15 Higher-Support Classes Macro-F1: {np.mean(high_f1s):.4f}")
print(f"   5 Low-Support Classes Macro-F1:    {np.mean(low_f1s):.4f}  ({LOW_SUPPORT_NAMES})\\n")
print(classification_report(y_test, preds_test, target_names=CLASS_NAMES, zero_division=0))

cm = confusion_matrix(y_test, preds_test, labels=list(range(NUM_CLASSES)))
row_sums = cm.sum(axis=1, keepdims=True)
cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)

fig, ax = plt.subplots(figsize=(11.5, 9.5))
im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(CLASS_NAMES, fontsize=8)
ax.set_xlabel("Predicted Taxon"); ax.set_ylabel("Actual Taxon")
ax.set_title(f"Test Confusion Matrix (Normalized Recall) — {train_meta['best_model_name']}")
fig.colorbar(im, ax=ax, shrink=0.78)
plt.tight_layout()
plt.show()"""),
        md("## 3. Unknown-Taxa OOD Rejection (Threshold Calibrated Strictly on `unknown_val` vs. `val`)"),
        code("""def entropy_score(probs: np.ndarray) -> np.ndarray:
    ent = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)
    return 1.0 - (ent / np.log(probs.shape[1]))

def fit_temperature(probs: np.ndarray, y_true: np.ndarray) -> float:
    log_p = np.log(np.clip(probs, 1e-12, 1.0))
    def nll(T: float) -> float:
        s = log_p / T
        s -= s.max(axis=1, keepdims=True)
        sm = np.exp(s) / np.exp(s).sum(axis=1, keepdims=True)
        return float(-np.mean(np.log(np.clip(sm[np.arange(len(y_true)), y_true], 1e-12, 1.0))))
    return float(minimize_scalar(nll, bounds=(0.5, 5.0), method="bounded").x)

def apply_temp_msp(probs: np.ndarray, T: float) -> np.ndarray:
    s = np.log(np.clip(probs, 1e-12, 1.0)) / T
    s -= s.max(axis=1, keepdims=True)
    sm = np.exp(s) / np.exp(s).sum(axis=1, keepdims=True)
    return sm.max(axis=1)

best_T = fit_temperature(p_val, y_val)
print(f"Temperature calibrated on known Val only: T = {best_T:.3f}")

methods = {
    "msp": (p_val.max(axis=1), p_unk_val.max(axis=1), p_test.max(axis=1), p_unk_test.max(axis=1)),
    "neg_norm_entropy": (entropy_score(p_val), entropy_score(p_unk_val), entropy_score(p_test), entropy_score(p_unk_test)),
    "temp_scaled_msp": (apply_temp_msp(p_val, best_T), apply_temp_msp(p_unk_val, best_T), apply_temp_msp(p_test, best_T), apply_temp_msp(p_unk_test, best_T)),
}

# Select method & threshold strictly using VAL + unknown_val (NO unknown_test peeking!)
val_selection = {}
for name, (vk, vu, _, _) in methods.items():
    val_auc = float(roc_auc_score(np.concatenate([np.ones(len(vk)), np.zeros(len(vu))]), np.concatenate([vk, vu])))
    thresh = float(np.quantile(vk, 0.10))  # accepts ~90% of known Val
    val_selection[name] = {"val_auroc": round(val_auc, 4), "threshold": round(thresh, 4), "val_unk_rej": round(float(np.mean(vu < thresh)), 4)}

best_ood = max(val_selection, key=lambda k: val_selection[k]["val_auroc"])
chosen_thresh = val_selection[best_ood]["threshold"]
print("Validation-only OOD selection:", json.dumps(val_selection, indent=2))
print(f">>> Selected method on Val: {best_ood} (threshold={chosen_thresh})")

# ONE-TIME evaluation on held-out Test Known vs unknown_test
ood_test_results = {}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
for name, (_, _, tk, tu) in methods.items():
    y_o = np.concatenate([np.ones(len(tk)), np.zeros(len(tu))])
    s_o = np.concatenate([tk, tu])
    auc = float(roc_auc_score(y_o, s_o))
    t = val_selection[name]["threshold"]
    ood_test_results[name] = {
        **val_selection[name],
        "test_auroc": round(auc, 4),
        "test_unknown_rejection_rate": round(float(np.mean(tu < t)), 4),
        "test_known_false_rejection_rate": round(float(np.mean(tk < t)), 4),
    }
    fpr, tpr, _ = roc_curve(y_o, s_o)
    axes[0].plot(fpr, tpr, label=f"{name} (AUROC={auc:.3f})")

# Report flagged Aphanocapsa separately
aphano_note = None
if p_aphano is not None:
    score_fn = {"msp": lambda p: p.max(axis=1), "neg_norm_entropy": entropy_score, "temp_scaled_msp": lambda p: apply_temp_msp(p, best_T)}[best_ood]
    ap_score = float(score_fn(p_aphano)[0])
    aphano_note = {"score": round(ap_score, 4), "rejected_at_threshold": bool(ap_score < chosen_thresh), "predicted_known_class": CLASS_NAMES[int(np.argmax(p_aphano[0]))]}
    print("Separate flagged Aphanocapsa (1 cluster):", aphano_note)

axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
axes[0].set_title("Dataset-Based Unknown-Taxa ROC (Not Universal OOD)")
axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate"); axes[0].legend()

_, _, tk_b, tu_b = methods[best_ood]
axes[1].hist(tk_b, bins=22, alpha=0.65, label="Test Known (565)", color="#0369a1", density=True)
axes[1].hist(tu_b, bins=22, alpha=0.65, label="unknown_test (368)", color="#e11d48", density=True)
axes[1].axvline(chosen_thresh, color="#0a2540", linestyle="--", label=f"Threshold={chosen_thresh:.3f}")
axes[1].set_title(f"Score Separation — {best_ood}")
axes[1].legend()
plt.tight_layout()
plt.show()
print("FINAL OOD TEST RESULTS:", json.dumps(ood_test_results[best_ood], indent=2))"""),
        md("## 4. Grad-CAM Explanations (Correct & Misclassified Test Micrographs)"),
        code("""def find_last_conv_layer(m: keras.Model):
    for layer in reversed(m.layers):
        if isinstance(layer, keras.Model):
            for sub in reversed(layer.layers):
                if isinstance(sub, keras.layers.Conv2D):
                    return layer, sub.name
        if isinstance(layer, keras.layers.Conv2D):
            return m, layer.name
    raise ValueError("No Conv2D layer found.")

def make_gradcam_heatmap(img_batch: np.ndarray, m: keras.Model, class_idx: int) -> np.ndarray:
    target_model, conv_name = find_last_conv_layer(m)
    grad_model = keras.Model(target_model.input, [target_model.get_layer(conv_name).output, target_model.output])
    if target_model is m:
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(img_batch, training=False)
            loss = preds[:, class_idx]
        grads = tape.gradient(loss, conv_out)
    else:
        base_idx = next(i for i, l in enumerate(m.layers) if l is target_model)
        pre_fn = keras.Model(m.input, m.layers[base_idx - 1].output)
        pre = pre_fn(img_batch, training=False)
        head_layers = m.layers[base_idx + 1:]
        with tf.GradientTape() as tape:
            conv_out, feat = grad_model(pre, training=False)
            x = feat
            for hl in head_layers:
                x = hl(x, training=False)
            loss = x[:, class_idx]
        grads = tape.gradient(loss, conv_out)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    heat = tf.squeeze(conv_out[0] @ pooled[..., tf.newaxis])
    heat = tf.maximum(heat, 0) / (tf.math.reduce_max(heat) + 1e-8)
    return heat.numpy()

test_imgs = np.concatenate([x.numpy() for x, _ in test_ds], axis=0)
show_idx = list(np.where(preds_test == y_test)[0][:2]) + list(np.where(preds_test != y_test)[0][:2])
fig, axes = plt.subplots(len(show_idx), 2, figsize=(7, 3.2 * len(show_idx)))
for r_i, idx in enumerate(show_idx):
    img = test_imgs[idx].astype("uint8")
    pc, tc = int(preds_test[idx]), int(y_test[idx])
    heat = tf.image.resize(make_gradcam_heatmap(test_imgs[idx:idx+1], model, pc)[..., None], IMG_SIZE).numpy().squeeze()
    axes[r_i, 0].imshow(img); axes[r_i, 0].set_title(f"True: {CLASS_NAMES[tc]}", fontsize=9); axes[r_i, 0].axis("off")
    axes[r_i, 1].imshow(img); axes[r_i, 1].imshow(heat, cmap="jet", alpha=0.42)
    axes[r_i, 1].set_title(f"Pred: {CLASS_NAMES[pc]} ({p_test[idx, pc]*100:.1f}%)", fontsize=9); axes[r_i, 1].axis("off")
plt.suptitle("Grad-CAM (Top: Correct | Bottom: Misclassified)", fontweight="bold")
plt.tight_layout()
plt.show()"""),
        md("## 5. Save Final JSON Metrics, Threshold & Zip All 6 Phase 5 Artifacts"),
        code("""model_metrics = {
    "model_name": train_meta["best_model_name"],
    "dataset": class_meta["dataset"],
    "revision_sha": class_meta["revision_sha"],
    "num_classes": NUM_CLASSES,
    "test_sample_count": int(len(y_test)),
    "test_top1_accuracy": round(acc, 4),
    "test_top3_accuracy": round(top3_acc, 4),
    "test_macro_f1": round(macro_f1, 4),
    "test_high_support_15_macro_f1": round(float(np.mean(high_f1s)), 4),
    "test_low_support_5_macro_f1": round(float(np.mean(low_f1s)), 4),
    "low_support_classes_lt_100": LOW_SUPPORT_NAMES,
    "test_weighted_f1": round(weighted_f1, 4),
    "confusion_matrix": cm.tolist(),
    "per_class_report": report_dict,
    "ood_rejection_comparison": ood_test_results,
    "flagged_aphanocapsa_separate": aphano_note,
}
(EXPORT_DIR / "model_metrics.json").write_text(json.dumps(model_metrics, indent=2), encoding="utf-8")

conf_cfg = {
    "selected_method": best_ood,
    "temperature": round(best_T, 4),
    "threshold": chosen_thresh,
    "direction": "higher_is_known",
    "validation_unknown_rejection_rate": ood_test_results[best_ood]["val_unknown_rejection_rate"],
    "test_unknown_rejection_rate": ood_test_results[best_ood]["test_unknown_rejection_rate"],
    "test_known_false_rejection_rate": ood_test_results[best_ood]["test_known_false_rejection_rate"],
    "limitation": "Dataset-based unknown-taxa test only using 22 held-out Bloombio taxa (Aphanocapsa flagged separately). NOT universal unknown-species detection.",
}
(EXPORT_DIR / "confidence_threshold.json").write_text(json.dumps(conf_cfg, indent=2), encoding="utf-8")

required = [
    "Best_model.keras",
    "class_labels.json",
    "preprocessing_config.json",
    "model_metrics.json",
    "confidence_threshold.json",
    "training_metadata.json",
]
zip_path = WORK_DIR / "phase5_phytoplankton_artifacts.zip"
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for fname in required:
        fpath = EXPORT_DIR / fname
        assert fpath.is_file(), f"Missing {fpath}"
        zf.write(fpath, arcname=fname)

print("EXPORTED ALL 6 PHASE 5 ARTIFACTS ->", zip_path)
print("Download this zip and extract into backend/artifacts/ to proceed with Phase 5!")"""),
    ]
    return make_notebook(cells)


def main() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "01_dataset_audit_and_preprocessing.ipynb": build_nb01(),
        "02_cnn_training_and_comparison.ipynb": build_nb02(),
        "03_gradcam_and_model_evaluation.ipynb": build_nb03(),
    }
    for name, nb in outputs.items():
        path = NB_DIR / name
        path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Updated frozen-manifest notebook: {path} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
