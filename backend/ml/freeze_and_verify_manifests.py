"""Freezes the approved Phase 4 manifests with SHA-256 checksums and verifies zero leakage.

Does NOT modify original raw files or regenerate any split. Produces:
  - backend/data/processed/FROZEN_MANIFEST_SHA256.json
  - backend/data/processed/colab_frozen_manifests.zip  (tiny <1MB bundle to upload to Colab)
  - backend/data/processed/frozen_class_labels.json
  - backend/data/processed/frozen_preprocessing_config.json

Usage:
    python backend/ml/freeze_and_verify_manifests.py
"""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = REPO_ROOT / "backend" / "data" / "processed"

KNOWN_CSV = PROCESSED / "bloombio_final_20_manifest.csv"
UNKNOWN_CSV = PROCESSED / "bloombio_unknown_pool_manifest.csv"

LOW_SUPPORT_CLASSES = [
    "Arthrospira platensis",
    "Coscinodiscus",
    "Nitzschia acicularis",
    "Gyrosigma",
    "Closterium gracile",
]

HAB_RELEVANCE = {
    "Anabaena": ("Cyanobacteria", "Potentially toxigenic bloom-forming genus"),
    "Merismopedia": ("Cyanobacteria", "Colonial cyanobacteria (potential bloom indicator)"),
    "Arthrospira platensis": ("Cyanobacteria", "Non-toxic filamentous cyanobacteria (Spirulina)"),
    "Peridinium": ("Dinoflagellate", "Bloom-associated freshwater dinoflagellate"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def main() -> None:
    assert KNOWN_CSV.is_file(), f"Missing {KNOWN_CSV}"
    assert UNKNOWN_CSV.is_file(), f"Missing {UNKNOWN_CSV}"

    known = pd.read_csv(KNOWN_CSV)
    unknown = pd.read_csv(UNKNOWN_CSV)

    # Strict verification assertions
    assert known["label"].nunique() == 20, f"Expected 20 classes, got {known['label'].nunique()}"
    assert len(known) == 3961, f"Expected 3961 known reps, got {len(known)}"
    assert "Aphanocapsa" not in set(known["label"]), "Aphanocapsa must NOT be in known classes!"
    assert "Ulnaria ulna" not in set(known["label"]), "Ulnaria ulna must NOT be in known classes!"
    assert "Thalassionema nitzschiodes" not in set(known["label"]), "Thalassionema must NOT be in known classes!"

    # Zero overlap across train / val / test
    for col in ("cluster_id", "sha256", "phash", "source_file"):
        ov = int((known.groupby(col)["split"].nunique() > 1).sum())
        assert ov == 0, f"LEAKAGE in known splits on {col}: {ov}"

    # Zero overlap between known and unknown
    assert len(set(known["cluster_id"]) & set(unknown["cluster_id"])) == 0, "Cluster leaked to unknown!"
    assert len(set(known["sha256"]) & set(unknown["sha256"])) == 0, "SHA leaked to unknown!"
    assert len(set(known["source_file"]) & set(unknown["source_file"])) == 0, "source_file leaked to unknown!"

    # Zero overlap between unknown_val, unknown_test, and unknown_aphanocapsa_flagged
    assert int((unknown.groupby("cluster_id")["unknown_split"].nunique() > 1).sum()) == 0
    assert int((unknown.groupby("sha256")["unknown_split"].nunique() > 1).sum()) == 0

    split_counts = known["split"].value_counts().to_dict()
    unk_counts = unknown["unknown_split"].value_counts().to_dict()
    assert split_counts == {"train": 2830, "val": 566, "test": 565}, f"Unexpected split counts: {split_counts}"

    sorted_labels = sorted(known["label"].unique().tolist())
    tax_map = dict(zip(known["label"], known["taxonomic_level"]))

    class_labels_payload = {
        "dataset": "bloombio/phytoplankton-microscopy",
        "revision_sha": "37d4c9ae30ba698c8edca4825409daa23586bd4b",
        "doi": "10.57967/hf/9967",
        "licence": "CC BY 4.0",
        "taxonomy_scope": "Mixed genus- and species-level phytoplankton classification (20 taxa: 15 genus, 5 species — NOT pure species-level)",
        "num_classes": 20,
        "low_support_classes_lt_100": LOW_SUPPORT_CLASSES,
        "classes": [
            {
                "index": i,
                "label": lbl,
                "slug": slugify(lbl),
                "taxonomic_level": str(tax_map[lbl]),
                "is_low_support": lbl in LOW_SUPPORT_CLASSES,
                "group": HAB_RELEVANCE.get(lbl, ("Phytoplankton", "Diatom / Chlorophyte (non-HAB reference)"))[0],
                "hab_note": HAB_RELEVANCE.get(lbl, ("Phytoplankton", "Generally benign / non-cyanotoxin taxon"))[1],
            }
            for i, lbl in enumerate(sorted_labels)
        ],
        "excluded_known_gap_note": "Microcystis is absent from Bloombio; Aphanocapsa (1 cluster), Ulnaria ulna (7), Thalassionema nitzschiodes (16), and Pseudo nitzschia (4) are held strictly inside unknown_pool.",
    }
    labels_path = PROCESSED / "frozen_class_labels.json"
    labels_path.write_text(json.dumps(class_labels_payload, indent=2), encoding="utf-8")

    preproc_payload = {
        "target_size": [224, 224],
        "channels": 3,
        "color_mode": "RGB",
        "aspect_ratio_strategy": "pad_to_square_white_border_then_bicubic_resize",
        "pixel_range_before_model_preprocess": "[0, 255]",
        "preprocessing_embedded_in_keras": True,
    }
    preproc_path = PROCESSED / "frozen_preprocessing_config.json"
    preproc_path.write_text(json.dumps(preproc_payload, indent=2), encoding="utf-8")

    freeze_record = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "FROZEN_APPROVED_BY_USER",
        "dataset_repo": "bloombio/phytoplankton-microscopy",
        "dataset_revision_sha": "37d4c9ae30ba698c8edca4825409daa23586bd4b",
        "known_split_counts": split_counts,
        "unknown_split_counts": unk_counts,
        "low_support_classes_lt_100": LOW_SUPPORT_CLASSES,
        "leakage_checks_passed": True,
        "files": {
            KNOWN_CSV.name: {"sha256": sha256_file(KNOWN_CSV), "bytes": KNOWN_CSV.stat().st_size},
            UNKNOWN_CSV.name: {"sha256": sha256_file(UNKNOWN_CSV), "bytes": UNKNOWN_CSV.stat().st_size},
            labels_path.name: {"sha256": sha256_file(labels_path), "bytes": labels_path.stat().st_size},
            preproc_path.name: {"sha256": sha256_file(preproc_path), "bytes": preproc_path.stat().st_size},
        },
    }
    freeze_path = PROCESSED / "FROZEN_MANIFEST_SHA256.json"
    freeze_path.write_text(json.dumps(freeze_record, indent=2), encoding="utf-8")

    # Package tiny frozen bundle for one-click upload to Google Colab
    zip_path = PROCESSED / "colab_frozen_manifests.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in (KNOWN_CSV, UNKNOWN_CSV, labels_path, preproc_path, freeze_path):
            zf.write(p, arcname=p.name)

    print("FROZEN & VERIFIED ZERO LEAKAGE!")
    print(f"Known splits: {split_counts} | Unknown splits: {unk_counts}")
    print(f"Freeze checksum record -> {freeze_path}")
    print(f"Colab upload bundle ({zip_path.stat().st_size / 1024:.1f} KB) -> {zip_path}")


if __name__ == "__main__":
    main()
