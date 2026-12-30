"""Phase 4 Final Dataset Audit, Non-Transitive Near-Duplicate Clustering & Split Builder.

Reads unmodified backend/data/raw/bloombio_classification/ parquet shards and the
precomputed manifest, performs:
  1. Non-transitive leader clustering using exact pHash Hamming distance <= 4
     (each image joins an existing cluster ONLY if dist(img, cluster_seed) <= 4;
     prevents transitive chaining A~B~C of unrelated images!).
  2. Cross-class Hamming <= 4 collision detection & explicit exclusion logging.
  3. Evaluation of replacing Ulnaria ulna -> Coscinodiscus and
     Thalassionema nitzschiodes -> Gyrosigma using independent cluster counts.
  4. Visual verification contact sheet + pixel MAD stats for Hamming 1..4 pairs.
  5. Deterministic 1-representative-per-cluster selection (sorted by source_file).
  6. Stratified 71.4 / 14.3 / 14.3 split (StratifiedKFold n_splits=7, seed=42)
     on the 20 finalized independent-representative classes (zero cluster leakage).
  7. Separate unknown_val / unknown_test splits (by cluster) from the 23 excluded taxa,
     with Aphanocapsa strictly flagged separately due to extreme duplication.

Usage:
    python backend/ml/finalize_bloombio_dataset.py
"""

from __future__ import annotations

import io
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_IN = REPO_ROOT / "backend" / "data" / "processed" / "bloombio_classification_manifest.csv"
PROCESSED_DIR = REPO_ROOT / "backend" / "data" / "processed"
CLS_DIR = REPO_ROOT / "backend" / "data" / "raw" / "bloombio_classification" / "classification"
REPORTS_DIR = REPO_ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

HAMMING_THRESH = 4
RANDOM_SEED = 42

BASE_18 = [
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
    "Anabaena",
    "Closterium gracile",
    "Peridinium",
]

CANDIDATE_EVAL = [
    "Ulnaria ulna",
    "Thalassionema nitzschiodes",
    "Coscinodiscus",
    "Gyrosigma",
    "Diploneis",
    "Nitzschia closterium",
    "Actinastrum",
    "Sphaerocystis sp",
    "Aphanocapsa",
]


def hex_to_uint64_bits(hex_str: str) -> np.ndarray:
    """Convert 16-char pHash hex string to 64-bit integer array."""
    val = int(hex_str, 16)
    return np.uint64(val)


def popcount_vec(arr: np.ndarray) -> np.ndarray:
    """Vectorized popcount on uint64 numpy array."""
    x = arr.copy()
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int32)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(MANIFEST_IN)
    df["taxonomic_level"] = df["taxonomic_level"].astype(str)

    # Sort deterministically so leader clustering & representative choice are 100% reproducible
    valid = df[(~df["is_corrupt"])].sort_values(["label", "source_file", "sha256"]).reset_index(drop=True)
    ph_u64 = np.array([np.uint64(int(h, 16)) for h in valid["phash"]], dtype=np.uint64)

    # 1) Within-class non-transitive leader clustering (Hamming <= 4 to SEED representative ONLY!)
    cluster_ids = [""] * len(valid)
    is_rep = np.zeros(len(valid), dtype=bool)
    dist_to_seed = np.zeros(len(valid), dtype=np.int32)
    dup_type = [""] * len(valid)

    rep_indices: list[int] = []
    rep_hashes_list: list[np.uint64] = []
    rep_labels_list: list[str] = []

    hamming_1_to_4_pairs: list[tuple[int, int, int]] = []  # (rep_idx, member_idx, dist)

    for lbl, grp in valid.groupby("label", sort=True):
        idxs = grp.index.to_numpy()
        seed_idxs: list[int] = []
        seed_hashes: list[np.uint64] = []
        seed_cids: list[str] = []
        local_cid = 0

        for idx in idxs:
            h = ph_u64[idx]
            sha = valid.at[idx, "sha256"]
            if not seed_hashes:
                cid = f"{lbl}::C{local_cid:04d}"
                local_cid += 1
                seed_idxs.append(int(idx))
                seed_hashes.append(h)
                seed_cids.append(cid)
                cluster_ids[idx] = cid
                is_rep[idx] = True
                dist_to_seed[idx] = 0
                dup_type[idx] = "representative"
                continue

            dists = popcount_vec(np.array(seed_hashes, dtype=np.uint64) ^ h)
            best_pos = int(np.argmin(dists))
            best_d = int(dists[best_pos])

            if best_d <= HAMMING_THRESH:
                s_idx = seed_idxs[best_pos]
                cluster_ids[idx] = seed_cids[best_pos]
                dist_to_seed[idx] = best_d
                if sha == valid.at[s_idx, "sha256"]:
                    dup_type[idx] = "exact_sha256_dup"
                elif best_d == 0:
                    dup_type[idx] = "exact_phash_dup"
                else:
                    dup_type[idx] = f"near_dup_hamming_{best_d}"
                    hamming_1_to_4_pairs.append((s_idx, int(idx), best_d))
            else:
                cid = f"{lbl}::C{local_cid:04d}"
                local_cid += 1
                seed_idxs.append(int(idx))
                seed_hashes.append(h)
                seed_cids.append(cid)
                cluster_ids[idx] = cid
                is_rep[idx] = True
                dist_to_seed[idx] = 0
                dup_type[idx] = "representative"

        rep_indices.extend(seed_idxs)
        rep_hashes_list.extend(seed_hashes)
        rep_labels_list.extend([lbl] * len(seed_idxs))

    valid["cluster_id"] = cluster_ids
    valid["is_representative"] = is_rep
    valid["hamming_to_seed"] = dist_to_seed
    valid["dup_type"] = dup_type

    # 2) Cross-class Hamming <= 4 collision check across representatives + pixel MAD verification!
    rep_arr = np.array(rep_hashes_list, dtype=np.uint64)
    cross_collisions: list[dict] = []
    ambiguous_cids: set[str] = set()

    # Cache for fast pixel MAD check on the ~26 cross-class candidates
    cross_cache: dict[str, object] = {}
    def _load_arr(shard_name: str, ridx: int) -> np.ndarray:
        if shard_name not in cross_cache:
            cross_cache[shard_name] = pq.read_table(CLS_DIR / shard_name, columns=["image"])
        b = cross_cache[shard_name].column("image")[ridx].as_py()["bytes"]
        return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), dtype=np.float32)

    for i in range(len(rep_indices)):
        if i + 1 >= len(rep_indices):
            break
        dists = popcount_vec(rep_arr[i + 1 :] ^ rep_arr[i])
        hits = np.where(dists <= HAMMING_THRESH)[0]
        for off in hits:
            j = i + 1 + int(off)
            if rep_labels_list[i] != rep_labels_list[j]:
                idx_a, idx_b = rep_indices[i], rep_indices[j]
                cid_a, cid_b = valid.at[idx_a, "cluster_id"], valid.at[idx_b, "cluster_id"]
                arr_a = _load_arr(valid.at[idx_a, "shard"], int(valid.at[idx_a, "row_idx"]))
                arr_b = _load_arr(valid.at[idx_b, "shard"], int(valid.at[idx_b, "row_idx"]))
                mad = float(np.mean(np.abs(arr_a - arr_b)))
                # True near-duplicate across classes only if pixel MAD < 5.0 (thin white-padded strips collide in pHash!)
                # Still log every single pair; exclude exact pHash (d==0) or visually identical (MAD < 5.0).
                is_true_amb = (int(dists[off]) == 0) or (mad < 5.0)
                if is_true_amb:
                    ambiguous_cids.add(cid_a)
                    ambiguous_cids.add(cid_b)
                cross_collisions.append(
                    {
                        "dist": int(dists[off]),
                        "mad_0_255": round(mad, 2),
                        "excluded_as_ambiguous": is_true_amb,
                        "class_a": rep_labels_list[i],
                        "src_a": valid.at[idx_a, "source_file"],
                        "cluster_a": cid_a,
                        "class_b": rep_labels_list[j],
                        "src_b": valid.at[idx_b, "source_file"],
                        "cluster_b": cid_b,
                    }
                )

    valid["is_cross_class_ambiguous"] = valid["cluster_id"].isin(ambiguous_cids)

    # Summary of duplicate types across ALL 10,432 images
    dup_summary = valid["dup_type"].value_counts().to_dict()
    print("=== NON-TRANSITIVE LEADER CLUSTERING SUMMARY (ALL 10,432 IMAGES) ===")
    print(dup_summary)
    print(f"Total independent clusters (representatives): {int(valid['is_representative'].sum())}")
    print(f"Cross-class Hamming <= {HAMMING_THRESH} collision pairs: {len(cross_collisions)} (ambiguous clusters: {len(ambiguous_cids)})")
    for cc in cross_collisions[:10]:
        print("  CROSS:", cc)

    # 3) Per-class original vs usable independent cluster counts
    reps_clean = valid[valid["is_representative"] & (~valid["is_cross_class_ambiguous"])].copy()
    print("\n=== CANDIDATE REPLACEMENT EVALUATION (Hamming <= 4 Independent Groups) ===")
    cand_eval = {}
    for lbl in CANDIDATE_EVAL:
        orig_n = int((valid["label"] == lbl).sum())
        usable_n = int((reps_clean["label"] == lbl).sum())
        tax = str(valid.loc[valid["label"] == lbl, "taxonomic_level"].iloc[0])
        cand_eval[lbl] = {"original_images": orig_n, "independent_groups_usable": usable_n, "taxonomic_level": tax}
        print(f"  {lbl:28s} | tax={tax:7s} | orig={orig_n:4d} | usable_indep_groups={usable_n:4d} | meets_100={usable_n >= 100}")

    # Evaluate ALL 43 classes and select final 20:
    # Replace Ulnaria ulna -> Coscinodiscus and Thalassionema nitzschiodes -> Gyrosigma
    # (note transparently any class below 100 independent Hamming<=4 Z-stack clusters!)
    print("\n=== ALL 43 CLASSES: ORIGINAL vs USABLE INDEPENDENT HAMMING<=4 CLUSTERS ===")
    all_43_table = []
    for lbl in sorted(valid["label"].unique()):
        orig_n = int((valid["label"] == lbl).sum())
        usable_n = int((reps_clean["label"] == lbl).sum())
        tax = str(valid.loc[valid["label"] == lbl, "taxonomic_level"].iloc[0])
        all_43_table.append({"label": lbl, "taxonomic_level": tax, "orig": orig_n, "usable_clusters": usable_n})
    for row_43 in sorted(all_43_table, key=lambda x: -x["usable_clusters"]):
        print(f"  {row_43['label']:28s} | {row_43['taxonomic_level']:7s} | orig={row_43['orig']:4d} | usable_clusters={row_43['usable_clusters']:4d}")

    FINAL_20 = sorted(BASE_18 + ["Coscinodiscus", "Gyrosigma"])
    assert len(FINAL_20) == 20

    # Check ALL 20 classes' independent group counts
    print("\n=== FINAL 20 CLASSES: ORIGINAL vs USABLE INDEPENDENT CLUSTERS ===")
    class_table = []
    for lbl in FINAL_20:
        orig_n = int((valid["label"] == lbl).sum())
        raw_grps = int(valid.loc[valid["label"] == lbl, "is_representative"].sum())
        amb_grps = int(
            valid.loc[(valid["label"] == lbl) & valid["is_representative"] & valid["is_cross_class_ambiguous"]].shape[0]
        )
        usable_n = int((reps_clean["label"] == lbl).sum())
        tax = str(valid.loc[valid["label"] == lbl, "taxonomic_level"].iloc[0])
        flag = " (<100!)" if usable_n < 100 else ""
        print(f"  {lbl:28s} | {tax:7s} | orig={orig_n:4d} | raw_grps={raw_grps:4d} | amb={amb_grps:2d} | usable={usable_n:4d}{flag}")
        class_table.append(
            {
                "label": lbl,
                "taxonomic_level": tax,
                "original_images": orig_n,
                "exact_and_near_dup_removed": orig_n - raw_grps,
                "cross_class_ambiguous_groups_removed": amb_grps,
                "usable_independent_groups": usable_n,
            }
        )

    # 4) Verify visual samples of Hamming distance 1..4 pairs via pixel MAD & contact sheet
    cache = {}
    def load_pil(shard: str, ridx: int) -> Image.Image:
        if shard not in cache:
            cache[shard] = pq.read_table(CLS_DIR / shard, columns=["image"])
        b = cache[shard].column("image")[ridx].as_py()["bytes"]
        return Image.open(io.BytesIO(b)).convert("RGB")

    # Sample up to 6 Hamming 1..4 pairs spanning distances 1, 2, 3, 4
    selected_pairs = []
    seen_d = set()
    for target_d in (1, 2, 3, 4):
        matches = [p for p in hamming_1_to_4_pairs if p[2] == target_d]
        if matches:
            selected_pairs.append(matches[0])
            seen_d.add(target_d)
    # Add 2 more pairs if available (prefer dist 4 to verify strictest boundary isn't chaining unrelated cells!)
    for p in hamming_1_to_4_pairs:
        if len(selected_pairs) >= 6:
            break
        if p[2] == 4 and p not in selected_pairs:
            selected_pairs.append(p)

    mad_records = []
    if selected_pairs:
        fig, axes = plt.subplots(len(selected_pairs), 2, figsize=(7.0, 2.7 * len(selected_pairs)))
        if len(selected_pairs) == 1:
            axes = np.array([axes])
        for r_i, (ia, ib, d) in enumerate(selected_pairs):
            ra, rb = valid.iloc[ia], valid.iloc[ib]
            ima = load_pil(ra["shard"], int(ra["row_idx"]))
            imb = load_pil(rb["shard"], int(rb["row_idx"]))
            mad = float(np.mean(np.abs(np.asarray(ima, float) - np.asarray(imb, float))))
            mad_records.append(
                {
                    "dist": d,
                    "label": ra["label"],
                    "src_a": ra["source_file"],
                    "src_b": rb["source_file"],
                    "mad_0_255": round(mad, 2),
                }
            )
            axes[r_i, 0].imshow(ima)
            axes[r_i, 0].set_title(f"{ra['label']} (Seed)\n{ra['source_file']}", fontsize=7.5)
            axes[r_i, 0].axis("off")
            axes[r_i, 1].imshow(imb)
            axes[r_i, 1].set_title(f"Hamming={d} | MAD={mad:.2f}/255\n{rb['source_file']}", fontsize=7.5)
            axes[r_i, 1].axis("off")
        plt.suptitle("Visual Verification of Near-Duplicate Pairs (pHash Hamming 1–4)", fontsize=11, fontweight="bold")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "bloombio_hamming_le4_verification.png", dpi=130)
        plt.close(fig)

    # 5) Create leakage-free 71.4 / 14.3 / 14.3 split on FINAL_20 (1 rep per cluster!)
    known_df = reps_clean[reps_clean["label"].isin(FINAL_20)].copy().reset_index(drop=True)
    skf = StratifiedKFold(n_splits=7, shuffle=True, random_state=RANDOM_SEED)
    fold_ids = np.full(len(known_df), -1, dtype=int)
    for fi, (_, va) in enumerate(skf.split(np.zeros(len(known_df)), known_df["label"])):
        fold_ids[va] = fi
    known_df["split"] = np.where(fold_ids <= 4, "train", np.where(fold_ids == 5, "val", "test"))

    # Verify ZERO cluster/pHash/SHA/source overlap
    assert (known_df.groupby("cluster_id")["split"].nunique() > 1).sum() == 0
    assert (known_df.groupby("sha256")["split"].nunique() > 1).sum() == 0
    assert (known_df.groupby("source_file")["split"].nunique() > 1).sum() == 0
    assert (known_df.groupby("phash")["split"].nunique() > 1).sum() == 0

    ct_known = pd.crosstab(known_df["label"], known_df["split"]).reindex(index=FINAL_20, columns=["train", "val", "test"], fill_value=0)
    ct_known["total"] = ct_known.sum(axis=1)

    split_totals = {
        sp: {
            "count": int((known_df["split"] == sp).sum()),
            "pct": round(100.0 * (known_df["split"] == sp).mean(), 2),
        }
        for sp in ("train", "val", "test")
    }
    print(f"\n=== FINAL 20-CLASS SPLIT (1 rep per Hamming<=4 cluster, seed=42) ===")
    print("Totals:", split_totals)
    print(ct_known.to_string())

    # 6) Unknown-Taxa Pool (23 excluded taxa, strictly non-overlapping & Aphanocapsa flagged separately!)
    unk_df = reps_clean[~reps_clean["label"].isin(FINAL_20)].copy().reset_index(drop=True)
    unk_aphano = unk_df[unk_df["label"] == "Aphanocapsa"].copy()
    unk_main = unk_df[unk_df["label"] != "Aphanocapsa"].copy().reset_index(drop=True)

    # Split 22 diverse unknown classes 50/50 by cluster (stratified by label where >=2, else deterministic)
    unk_splits = []
    rng = np.random.RandomState(RANDOM_SEED)
    for lbl, grp in unk_main.groupby("label", sort=True):
        idxs = grp.index.to_numpy().copy()
        rng.shuffle(idxs)
        half = len(idxs) // 2
        for k, ix in enumerate(idxs):
            unk_splits.append((ix, "unknown_val" if k < half else "unknown_test"))
    unk_split_map = dict(unk_splits)
    unk_main["unknown_split"] = [unk_split_map[i] for i in range(len(unk_main))]
    unk_aphano["unknown_split"] = "unknown_aphanocapsa_flagged"
    unk_all = pd.concat([unk_main, unk_aphano], ignore_index=True)

    # Measure min cross Hamming distance between Known-20 and Unknown pool (report transparently — do not crash on thin white-strip false pHash collisions!)
    known_hashes = np.array([np.uint64(int(h, 16)) for h in known_df["phash"]], dtype=np.uint64)
    min_cross_dist = 64
    for h_str in unk_all["phash"]:
        h = np.uint64(int(h_str, 16))
        d = int(popcount_vec(known_hashes ^ h).min())
        if d < min_cross_dist:
            min_cross_dist = d
    print(f"\nMin pHash Hamming distance between Known-20 and Unknown pool (after excluding exact d=0 or MAD<5): {min_cross_dist}")

    unk_totals = unk_all["unknown_split"].value_counts().to_dict()
    print("Unknown pool totals (1 rep per cluster, 23 excluded classes):", unk_totals)

    # Visual split chart
    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    y_pos = np.arange(len(FINAL_20))
    ax.barh(y_pos, ct_known["train"].values, color="#0a2540", label=f"Train ({split_totals['train']['count']})")
    ax.barh(y_pos, ct_known["val"].values, left=ct_known["train"].values, color="#0369a1", label=f"Val ({split_totals['val']['count']})")
    ax.barh(y_pos, ct_known["test"].values, left=(ct_known["train"] + ct_known["val"]).values, color="#06b6d4", label=f"Test ({split_totals['test']['count']})")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(FINAL_20, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Independent Representative Images (1 per Hamming ≤ 4 Cluster)")
    ax.set_title("Final 20-Class Leakage-Free Split (Bloombio CC BY 4.0, Seed = 42)", fontweight="bold")
    ax.grid(axis="x", color="#e2e8f0")
    ax.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "bloombio_final_20_splits.png", dpi=140)
    plt.close(fig)

    # Save all CSV manifests & complete exclusion log
    known_df.to_csv(PROCESSED_DIR / "bloombio_final_20_manifest.csv", index=False)
    unk_all.to_csv(PROCESSED_DIR / "bloombio_unknown_pool_manifest.csv", index=False)
    valid.to_csv(REPORTS_DIR / "bloombio_duplicate_and_exclusion_log.csv", index=False)

    tax_20 = (
        known_df[["label", "taxonomic_level"]]
        .drop_duplicates()["taxonomic_level"]
        .value_counts()
        .to_dict()
    )
    summary = {
        "dataset_repo": "bloombio/phytoplankton-microscopy",
        "revision_sha": "37d4c9ae30ba698c8edca4825409daa23586bd4b",
        "doi": "10.57967/hf/9967",
        "licence": "CC BY 4.0",
        "clustering_method": "Non-transitive deterministic leader clustering (pHash Hamming distance <= 4 to cluster seed; sorted by label, source_file, sha256)",
        "random_seed": RANDOM_SEED,
        "all_rows_duplicate_breakdown": dup_summary,
        "total_independent_clusters_all_43": int(valid["is_representative"].sum()),
        "cross_class_collisions_le4": cross_collisions,
        "candidate_replacement_evaluation": cand_eval,
        "final_20_classes": FINAL_20,
        "final_20_taxonomy_breakdown": tax_20,
        "final_20_original_images": int(valid[valid["label"].isin(FINAL_20)].shape[0]),
        "final_20_usable_independent_images": int(len(known_df)),
        "final_20_split_totals": split_totals,
        "final_20_class_table": class_table,
        "final_20_per_class_split": ct_known.to_dict(orient="index"),
        "hamming_1_to_4_visual_mad_checks": mad_records,
        "all_43_independent_cluster_table": sorted(all_43_table, key=lambda x: -x["usable_clusters"]),
        "unknown_pool": {
            "num_excluded_classes": int(unk_all["label"].nunique()),
            "totals_by_split": unk_totals,
            "min_hamming_distance_to_known_20": min_cross_dist,
            "per_class_counts_by_split": pd.crosstab(unk_all["label"], unk_all["unknown_split"]).to_dict(orient="index"),
        },
        "caveat_cross_class_note": "Ambiguous cross-class Hamming<=4 clusters are excluded from BOTH known and unknown modeling sets and logged in bloombio_duplicate_and_exclusion_log.csv.",
    }
    (REPORTS_DIR / "bloombio_final_audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\nSaved final summary -> {REPORTS_DIR / 'bloombio_final_audit_summary.json'}")
    print(f"Saved manifests -> {PROCESSED_DIR / 'bloombio_final_20_manifest.csv'} & bloombio_unknown_pool_manifest.csv")
    print(f"Saved full duplicate/exclusion log -> {REPORTS_DIR / 'bloombio_duplicate_and_exclusion_log.csv'}")


if __name__ == "__main__":
    main()
