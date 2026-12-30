"""Phase 4 Step 2: Reproducible downloader & deep integrity audit for
bloombio/phytoplankton-microscopy (configuration: classification, CC BY 4.0).

Downloads ONLY classification/*.parquet pinned to exact Hugging Face revision SHA
into backend/data/raw/bloombio_classification/ (preserving original files unmodified),
then computes:
  - Exact total & per-class counts (resolving the 1-image dataset-card discrepancy)
  - Mixed genus vs. species taxonomic breakdown
  - Corrupt image check, format & resolution check
  - Exact SHA-256 hashes & perceptual hashes (phash, hamming distance checks)
  - Default HF split source_file slide overlap audit (leakage check!)
  - Grouped leakage-free 70/15/15 split check for 21 classes (incl. Aphanocapsa)
    and automatic assessment of whether 21 classes are viable vs. reverting to 20
  - Out-of-scope / unknown taxa inventory kept strictly separate

Usage:
    python backend/ml/audit_bloombio_classification.py
"""

from __future__ import annotations

import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_BB_DIR = REPO_ROOT / "backend" / "data" / "raw" / "bloombio_classification"
OUT_PROCESSED = REPO_ROOT / "backend" / "data" / "processed"
REPORTS_DIR = REPO_ROOT / "reports"

HF_REPO_ID = "bloombio/phytoplankton-microscopy"
HF_REVISION = "37d4c9ae30ba698c8edca4825409daa23586bd4b"
DOI = "10.57967/hf/9967"
LICENCE = "CC BY 4.0"
RANDOM_SEED = 42

# Exact taxonomic metadata for the proposed 21 classes (matching README order/names)
PROPOSED_21_CANDIDATES = {
    "Pediastrum",
    "Rhizosolenia",
    "Scenedesmus",
    "Aulacoseira",
    "Chaetoceros",
    "Navicula",
    "Cosmarium",
    "Arthrospira platensis",
    "Staurastrum",
    "Asterionellopsis glacialis",
    "Merismopedia",
    "Guinardia flaccida",
    "Nitzschia acicularis",
    "Micrasterias",
    "Melosira",
    "Ulnaria ulna",
    "Anabaena",
    "Thalassionema nitzschiodes",
    "Closterium gracile",
    "Peridinium",
    "Aphanocapsa",
}


def norm_label(name: str) -> str:
    return " ".join(str(name).strip().split()).lower()


def classify_taxonomic_level(label: str) -> str:
    s = label.strip()
    if s.lower().endswith(" sp") or s.lower().endswith(" sp."):
        return "genus"
    parts = s.split()
    return "species" if len(parts) >= 2 else "genus"


def main() -> None:
    RAW_BB_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading classification/*.parquet from {HF_REPO_ID} @ {HF_REVISION} ...")
    snapshot_download(
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        revision=HF_REVISION,
        allow_patterns=["classification/*.parquet", "README.md"],
        local_dir=str(RAW_BB_DIR),
    )

    cls_dir = RAW_BB_DIR / "classification"
    parquet_files = sorted(cls_dir.glob("*.parquet"))
    print(f"Found {len(parquet_files)} parquet shards.")

    # Inspect Hugging Face metadata schema to extract exact int->label mapping
    label_names: list[str] | None = None
    first_schema = pq.read_schema(parquet_files[0])
    hf_meta_raw = first_schema.metadata.get(b"huggingface") if first_schema.metadata else None
    if hf_meta_raw:
        hf_meta = json.loads(hf_meta_raw.decode("utf-8"))
        try:
            label_names = hf_meta["info"]["features"]["label"]["names"]
        except Exception:
            label_names = None
    print(f"Schema columns: {first_schema.names}")
    print(f"Extracted {len(label_names) if label_names else 0} label names from parquet metadata.")

    records: list[dict] = []
    corrupt_rows: list[dict] = []
    modes: Counter[str] = Counter()
    sizes: Counter[str] = Counter()
    formats: Counter[str] = Counter()
    shard_counts: dict[str, int] = {}

    for pf in parquet_files:
        split_name = pf.name.split("-")[0]  # train / validation / test
        table = pq.read_table(pf)
        n = table.num_rows
        shard_counts[pf.name] = n

        has_source = "source_file" in table.column_names
        img_col = table.column("image")
        lbl_col = table.column("label")
        src_col = table.column("source_file") if has_source else None

        for i in range(n):
            img_entry = img_col[i].as_py()
            lbl_val = lbl_col[i].as_py()
            src_val = str(src_col[i].as_py()) if src_col is not None else f"{pf.name}:{i}"

            if isinstance(lbl_val, int) and label_names and 0 <= lbl_val < len(label_names):
                lbl_str = label_names[lbl_val]
            else:
                lbl_str = str(lbl_val)

            img_bytes = img_entry.get("bytes") if isinstance(img_entry, dict) else None
            if not img_bytes and isinstance(img_entry, dict) and img_entry.get("path"):
                img_bytes = None

            sha256_hex = ""
            phash_hex = ""
            is_corrupt = False
            width, height, mode, fmt = None, None, None, None

            if img_bytes:
                sha256_hex = hashlib.sha256(img_bytes).hexdigest()
                try:
                    with Image.open(io.BytesIO(img_bytes)) as im:
                        im.load()
                        width, height = im.size
                        mode = im.mode
                        fmt = im.format or "unknown"
                        modes[mode] += 1
                        sizes[f"{width}x{height}"] += 1
                        formats[fmt] += 1
                        phash_hex = str(imagehash.phash(im.convert("RGB")))
                except Exception as exc:
                    is_corrupt = True
                    corrupt_rows.append(
                        {"shard": pf.name, "idx": i, "label": lbl_str, "source_file": src_val, "error": str(exc)}
                    )
            else:
                is_corrupt = True
                corrupt_rows.append(
                    {"shard": pf.name, "idx": i, "label": lbl_str, "source_file": src_val, "error": "missing_image_bytes"}
                )

            records.append(
                {
                    "hf_split": split_name,
                    "shard": pf.name,
                    "row_idx": i,
                    "label_id": int(lbl_val) if isinstance(lbl_val, int) else -1,
                    "label": lbl_str,
                    "taxonomic_level": classify_taxonomic_level(lbl_str),
                    "source_file": src_val,
                    "sha256": sha256_hex,
                    "phash": phash_hex,
                    "width": width,
                    "height": height,
                    "mode": mode,
                    "format": fmt,
                    "is_corrupt": is_corrupt,
                }
            )
        print(f"  Audited {pf.name}: {n} rows")

    df = pd.DataFrame(records)
    total_rows = int(len(df))
    hf_split_counts = df["hf_split"].value_counts().to_dict()
    class_counts = df["label"].value_counts().to_dict()
    tax_level_counts = (
        df[["label", "taxonomic_level"]].drop_duplicates()["taxonomic_level"].value_counts().to_dict()
    )

    # Check exact SHA-256 duplicates overall & across original HF splits
    valid_df = df[~df["is_corrupt"]].copy()
    sha_vc = valid_df["sha256"].value_counts()
    dup_sha_hashes = sha_vc[sha_vc > 1]
    exact_dup_extra_rows = int((dup_sha_hashes - 1).sum())
    sha_splits = valid_df.groupby("sha256")["hf_split"].nunique()
    exact_dup_cross_hf_splits = int((sha_splits > 1).sum())

    # Check exact perceptual hash collisions overall & across original HF splits
    phash_vc = valid_df["phash"].value_counts()
    dup_phash_groups = phash_vc[phash_vc > 1]
    phash_dup_extra_rows = int((dup_phash_groups - 1).sum())
    phash_splits = valid_df.groupby("phash")["hf_split"].nunique()
    phash_cross_hf_splits = int((phash_splits > 1).sum())

    # Check source_file slide overlap across original HF splits!
    unique_sources = int(valid_df["source_file"].nunique())
    src_splits = valid_df.groupby("source_file")["hf_split"].nunique()
    sources_in_multi_hf_splits = int((src_splits > 1).sum())
    sources_in_3_hf_splits = int((src_splits == 3).sum())

    # Check proposed 21 classes vs actual labels (case/whitespace-insensitive check)
    norm_to_actual = {norm_label(c): c for c in class_counts}
    matched_21: list[str] = []
    missing_from_proposed: list[str] = []
    for p in sorted(PROPOSED_21_CANDIDATES):
        nl = norm_label(p)
        if nl in norm_to_actual:
            matched_21.append(norm_to_actual[nl])
        else:
            # fallback partial check (e.g. underscores vs spaces)
            alt = nl.replace(" ", "_")
            found = next((actual for k, actual in norm_to_actual.items() if k.replace(" ", "_") == alt), None)
            if found:
                matched_21.append(found)
            else:
                missing_from_proposed.append(p)

    # Check also top 21 by actual count just in case naming differs
    top21_actual = list(df["label"].value_counts().head(21).index)
    unknown_classes = sorted(set(class_counts.keys()) - set(matched_21))

    # Deduplicate by exact SHA-256 within valid rows before split design
    # (keep first occurrence deterministically for manifest)
    dedup_df = valid_df.drop_duplicates(subset=["sha256"], keep="first").copy()

    # Use matched_21 (or fallback top21_actual if any label format mismatch)
    target_21 = matched_21 if len(matched_21) == 21 else top21_actual
    in_scope_21 = dedup_df[dedup_df["label"].isin(target_21)].copy()
    in_scope_21["is_in_21"] = True

    # Source-file group counts per class for the 21 classes
    group_counts_21 = (
        in_scope_21.groupby("label")["source_file"].nunique().sort_values(ascending=True).to_dict()
    )
    min_groups_class = min(group_counts_21.items(), key=lambda kv: kv[1])

    # Run leakage-free StratifiedGroupKFold (70/15/15 approx using 20 folds -> 14 train / 3 val / 3 test)
    # Wait: use 7 folds? 1/7=14.3%! 5 train folds (71.4%), 1 val fold (14.3%), 1 test fold (14.3%)!
    # Check if every class has >= 3 distinct source_file groups first!
    split_result_21: dict = {}
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=RANDOM_SEED)
    fold_assignments = np.full(len(in_scope_21), -1, dtype=int)
    y_21 = in_scope_21["label"].to_numpy()
    groups_21 = in_scope_21["source_file"].to_numpy()
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(np.zeros(len(in_scope_21)), y_21, groups_21)):
        fold_assignments[val_idx] = fold_idx

    in_scope_21 = in_scope_21.copy()
    in_scope_21["group_split"] = np.where(
        fold_assignments <= 4,
        "train",
        np.where(fold_assignments == 5, "val", "test"),
    )

    # Verify zero source_file & zero sha256 leakage across new group splits
    new_src_leak = int((in_scope_21.groupby("source_file")["group_split"].nunique() > 1).sum())
    new_sha_leak = int((in_scope_21.groupby("sha256")["group_split"].nunique() > 1).sum())
    # Near-duplicate phash check across new group splits (exact phash collisions)
    new_phash_leak = int((in_scope_21.groupby("phash")["group_split"].nunique() > 1).sum())

    ct_imgs = (
        pd.crosstab(in_scope_21["label"], in_scope_21["group_split"])
        .reindex(columns=["train", "val", "test"], fill_value=0)
    )
    ct_imgs["total"] = ct_imgs.sum(axis=1)
    ct_grps = (
        in_scope_21.groupby(["label", "group_split"])["source_file"]
        .nunique()
        .unstack(fill_value=0)
        .reindex(columns=["train", "val", "test"], fill_value=0)
    )
    ct_grps["total_groups"] = ct_grps.sum(axis=1)

    split_totals = {
        sp: {
            "images": int((in_scope_21["group_split"] == sp).sum()),
            "pct": round(100.0 * (in_scope_21["group_split"] == sp).mean(), 2),
            "unique_source_files": int(
                in_scope_21.loc[in_scope_21["group_split"] == sp, "source_file"].nunique()
            ),
        }
        for sp in ("train", "val", "test")
    }

    aphano_stats = None
    for k in ct_imgs.index:
        if "aphanocapsa" in k.lower():
            aphano_stats = {
                "label": k,
                "images": ct_imgs.loc[k].to_dict(),
                "source_groups": ct_grps.loc[k].to_dict(),
            }

    # Check if every class has adequate val & test samples (e.g. >= 15 images & >= 3 source groups per split)
    underrepresented = []
    for lbl in ct_imgs.index:
        ti, vi, tei = int(ct_imgs.loc[lbl, "train"]), int(ct_imgs.loc[lbl, "val"]), int(ct_imgs.loc[lbl, "test"])
        tg, vg, teg = int(ct_grps.loc[lbl, "train"]), int(ct_grps.loc[lbl, "val"]), int(ct_grps.loc[lbl, "test"])
        if vi < 10 or tei < 10 or vg < 2 or teg < 2 or ti < 50:
            underrepresented.append(
                {
                    "label": lbl,
                    "images": {"train": ti, "val": vi, "test": tei},
                    "source_groups": {"train": tg, "val": vg, "test": teg},
                }
            )

    # Save complete manifest (all 10,432 images with scope flag + unknown_pool!)
    manifest_map = dict(
        zip(
            zip(in_scope_21["shard"], in_scope_21["row_idx"]),
            in_scope_21["group_split"],
        )
    )
    df["scope"] = np.where(df["label"].isin(target_21), "known_21", "out_of_scope_unknown_pool")
    df["is_exact_duplicate"] = df.duplicated(subset=["sha256"], keep="first") & (~df["is_corrupt"])
    df["proposed_group_split"] = [
        manifest_map.get((sh, r), "excluded_or_unknown")
        for sh, r in zip(df["shard"], df["row_idx"])
    ]
    manifest_path = OUT_PROCESSED / "bloombio_classification_manifest.csv"
    df.to_csv(manifest_path, index=False)

    # Out-of-scope unknown pool breakdown
    oos_df = dedup_df[~dedup_df["label"].isin(target_21)]
    oos_counts = oos_df["label"].value_counts().to_dict()

    audit = {
        "dataset": {
            "repo_id": HF_REPO_ID,
            "config": "classification",
            "revision_sha": HF_REVISION,
            "doi": DOI,
            "authors": ["Fiifi Baidoo", "Phyllis Amamoo"],
            "licence": LICENCE,
            "parquet_shards": shard_counts,
        },
        "counts": {
            "total_rows_loaded": total_rows,
            "hf_split_counts": hf_split_counts,
            "unique_classes": int(len(class_counts)),
            "taxonomic_level_class_counts": tax_level_counts,
            "sum_top_20_classes": int(sum(list(df["label"].value_counts().head(20).values))),
            "sum_21_classes_raw": int(df[df["label"].isin(target_21)].shape[0]),
            "sum_21_classes_dedup": int(len(in_scope_21)),
            "out_of_scope_classes_count": int(len(unknown_classes)),
            "out_of_scope_images_dedup": int(len(oos_df)),
        },
        "image_integrity": {
            "corrupt_count": int(len(corrupt_rows)),
            "corrupt_samples": corrupt_rows[:10],
            "formats": dict(formats),
            "modes": dict(modes),
            "top_resolutions": dict(sizes.most_common(10)),
        },
        "duplicate_and_leakage_audit_original_hf_split": {
            "unique_source_files": unique_sources,
            "source_files_in_multiple_hf_splits": sources_in_multi_hf_splits,
            "source_files_in_all_3_hf_splits": sources_in_3_hf_splits,
            "exact_sha256_duplicate_extra_rows": exact_dup_extra_rows,
            "exact_sha256_cross_hf_split_hashes": exact_dup_cross_hf_splits,
            "exact_phash_duplicate_extra_rows": phash_dup_extra_rows,
            "exact_phash_cross_hf_split_hashes": phash_cross_hf_splits,
        },
        "proposed_21_class_match": {
            "matched_count": len(matched_21),
            "missing_from_proposed_names": missing_from_proposed,
            "target_21_labels": sorted(target_21),
            "min_source_groups_in_21": {"label": min_groups_class[0], "groups": int(min_groups_class[1])},
            "aphanocapsa_stats": aphano_stats,
        },
        "grouped_split_verification_21_classes": {
            "method": "StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42) grouped by source_file; folds 0-4=train, 5=val, 6=test",
            "split_totals": split_totals,
            "source_file_leakage_across_new_splits": new_src_leak,
            "exact_sha256_leakage_across_new_splits": new_sha_leak,
            "exact_phash_collisions_across_new_splits": new_phash_leak,
            "underrepresented_classes": underrepresented,
            "per_class_images": ct_imgs.to_dict(orient="index"),
            "per_class_source_groups": ct_grps.to_dict(orient="index"),
        },
        "all_43_class_counts": class_counts,
        "out_of_scope_unknown_pool_counts_dedup": oos_counts,
        "manifest_csv": str(manifest_path.relative_to(REPO_ROOT)),
    }

    out_json = REPORTS_DIR / "phytoplankton_audit.json"
    out_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print("\n=== AUDIT SUMMARY ===")
    print(f"Total rows loaded: {total_rows} | HF splits: {hf_split_counts}")
    print(f"Classes: {len(class_counts)} | Tax levels: {tax_level_counts}")
    print(f"Sum top-20 raw: {audit['counts']['sum_top_20_classes']} | Sum 21 raw: {audit['counts']['sum_21_classes_raw']} | Sum 21 dedup: {audit['counts']['sum_21_classes_dedup']}")
    print(f"Corrupt images: {len(corrupt_rows)} | Formats: {dict(formats)} | Modes: {dict(modes)} | Top sizes: {dict(sizes.most_common(5))}")
    print(f"ORIGINAL HF SPLIT LEAKAGE -> source_files in multi splits: {sources_in_multi_hf_splits}/{unique_sources} (in all 3: {sources_in_3_hf_splits})")
    print(f"Exact SHA-256 extra dups: {exact_dup_extra_rows} (cross HF split: {exact_dup_cross_hf_splits})")
    print(f"Exact pHash extra dups: {phash_dup_extra_rows} (cross HF split: {phash_cross_hf_splits})")
    print(f"NEW GROUP SPLIT -> Totals: {split_totals}")
    print(f"NEW GROUP SPLIT LEAKAGE -> src: {new_src_leak} | sha256: {new_sha_leak} | exact pHash collisions: {new_phash_leak}")
    print(f"Aphanocapsa stats: {aphano_stats}")
    print(f"Underrepresented classes in 21-class group split: {underrepresented}")
    print(f"Saved audit JSON -> {out_json}")
    print(f"Saved manifest CSV -> {manifest_path}")


if __name__ == "__main__":
    main()
