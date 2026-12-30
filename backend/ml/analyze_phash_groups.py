"""Check true independent visual groups (exact pHash) per class across all 43 Bloombio taxa,
and test whether 21 vs 20 classes survive pHash-grouped leakage-free splitting."""

from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = REPO_ROOT / "backend" / "data" / "processed" / "bloombio_classification_manifest.csv"
CLS_DIR = REPO_ROOT / "backend" / "data" / "raw" / "bloombio_classification" / "classification"
REPORTS = REPO_ROOT / "reports"
FIG_DIR = REPORTS / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(MANIFEST)
dedup = df[(~df["is_corrupt"]) & (~df["is_exact_duplicate"])].copy()

PROPOSED_21 = [
    "Pediastrum", "Rhizosolenia", "Scenedesmus", "Aulacoseira", "Chaetoceros",
    "Navicula", "Cosmarium", "Arthrospira platensis", "Staurastrum",
    "Asterionellopsis glacialis", "Merismopedia", "Guinardia flaccida",
    "Nitzschia acicularis", "Micrasterias", "Melosira", "Ulnaria ulna",
    "Anabaena", "Thalassionema nitzschiodes", "Closterium gracile", "Peridinium",
    "Aphanocapsa",
]
PROPOSED_20 = [c for c in PROPOSED_21 if c != "Aphanocapsa"]

print("=== IMAGE COUNT vs INDEPENDENT EXACT-pHash GROUP COUNT (PROPOSED 21) ===")
print(f"{'Class':28s} | {'Imgs':>5s} | {'pHash Grps':>10s} | {'Ratio':>6s} | {'MaxGrp':>6s}")
print("-" * 68)
rows_stats = []
for lbl in PROPOSED_21:
    sub = dedup[dedup["label"] == lbl]
    n_img = len(sub)
    vc = sub["phash"].value_counts()
    n_grp = len(vc)
    max_g = int(vc.max())
    ratio = n_img / n_grp if n_grp else 0
    rows_stats.append((lbl, n_img, n_grp, round(ratio, 2), max_g))
    print(f"{lbl:28s} | {n_img:5d} | {n_grp:10d} | {ratio:5.2f}x | {max_g:6d}")

# Also check Coscinodiscus & Gyrosigma & Diploneis just for complete picture!
print("\n=== OTHER CLASSES (>= 100 images) ===")
for lbl, grp in dedup.groupby("label"):
    if lbl in PROPOSED_21 or len(grp) < 100:
        continue
    vc = grp["phash"].value_counts()
    print(f"{lbl:28s} | {len(grp):5d} | {len(vc):10d} | {len(grp)/len(vc):5.2f}x | {int(vc.max()):6d}")

# Test StratifiedGroupKFold(n_splits=7) grouped by exact pHash on PROPOSED_20!
def eval_phash_split(target_classes: list[str], tag: str) -> dict:
    sub = dedup[dedup["label"].isin(target_classes)].copy().reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)
    folds = np.full(len(sub), -1, dtype=int)
    for fi, (_, va) in enumerate(sgkf.split(np.zeros(len(sub)), sub["label"], sub["phash"])):
        folds[va] = fi
    sub["phash_split"] = np.where(folds <= 4, "train", np.where(folds == 5, "val", "test"))

    ct_imgs = pd.crosstab(sub["label"], sub["phash_split"]).reindex(columns=["train", "val", "test"], fill_value=0)
    ct_grps = sub.groupby(["label", "phash_split"])["phash"].nunique().unstack(fill_value=0).reindex(columns=["train", "val", "test"], fill_value=0)
    ph_leak = int((sub.groupby("phash")["phash_split"].nunique() > 1).sum())
    sha_leak = int((sub.groupby("sha256")["phash_split"].nunique() > 1).sum())
    src_leak = int((sub.groupby("source_file")["phash_split"].nunique() > 1).sum())

    print(f"\n=== pHash-GROUPED 70/15/15 CHECK: {tag} (leak: phash={ph_leak}, sha={sha_leak}, src={src_leak}) ===")
    totals = {sp: int((sub["phash_split"] == sp).sum()) for sp in ("train", "val", "test")}
    print("Split totals:", totals)
    zero_or_tiny = []
    for lbl in ct_imgs.index:
        ti, vi, tei = int(ct_imgs.loc[lbl, "train"]), int(ct_imgs.loc[lbl, "val"]), int(ct_imgs.loc[lbl, "test"])
        tg, vg, teg = int(ct_grps.loc[lbl, "train"]), int(ct_grps.loc[lbl, "val"]), int(ct_grps.loc[lbl, "test"])
        flag = " <-- ISSUE!" if (vi < 10 or tei < 10 or vg < 2 or teg < 2 or ti < 50) else ""
        if flag:
            zero_or_tiny.append((lbl, ti, vi, tei, tg, vg, teg))
        print(f"  {lbl:28s} | imgs=({ti:4d},{vi:3d},{tei:3d}) | grps=({tg:3d},{vg:2d},{teg:2d}){flag}")

    if tag == "20_classes":
        # Save clean pHash-grouped manifest for downstream Colab use!
        split_map = dict(zip(zip(sub["shard"], sub["row_idx"]), sub["phash_split"]))
        out_df = df.copy()
        out_df["phash_grouped_20_split"] = [
            split_map.get((sh, r), "excluded_or_unknown")
            for sh, r in zip(out_df["shard"], out_df["row_idx"])
        ]
        out_df.to_csv(MANIFEST, index=False)

    return {
        "tag": tag,
        "totals": totals,
        "leakage": {"phash": ph_leak, "sha256": sha_leak, "source_file": src_leak},
        "flagged_classes": zero_or_tiny,
        "per_class_imgs": ct_imgs.to_dict(orient="index"),
        "per_class_grps": ct_grps.to_dict(orient="index"),
    }

res21 = eval_phash_split(PROPOSED_21, "21_classes")
res20 = eval_phash_split(PROPOSED_20, "20_classes")

# Save visual contact sheet proving what colliding pHash pairs look like!
cache = {}
def load_pil(shard: str, ridx: int) -> Image.Image:
    if shard not in cache:
        cache[shard] = pq.read_table(CLS_DIR / shard, columns=["image"])
    b = cache[shard].column("image")[ridx].as_py()["bytes"]
    return Image.open(io.BytesIO(b)).convert("RGB")

inspect_classes = ["Aphanocapsa", "Ulnaria ulna", "Cosmarium", "Arthrospira platensis"]
fig, axes = plt.subplots(len(inspect_classes), 2, figsize=(6.5, 11.5))
for r_i, lbl in enumerate(inspect_classes):
    sub = dedup[dedup["label"] == lbl]
    top_ph = sub["phash"].value_counts().index[0]
    grp = sub[sub["phash"] == top_ph]
    r0, r1 = grp.iloc[0], grp.iloc[1]
    im0, im1 = load_pil(r0["shard"], int(r0["row_idx"])), load_pil(r1["shard"], int(r1["row_idx"]))
    mad = float(np.mean(np.abs(np.asarray(im0, float) - np.asarray(im1, float))))
    axes[r_i, 0].imshow(im0)
    axes[r_i, 0].set_title(f"{lbl}\n{r0['source_file']} (grp n={len(grp)})", fontsize=8)
    axes[r_i, 0].axis("off")
    axes[r_i, 1].imshow(im1)
    axes[r_i, 1].set_title(f"Same pHash={top_ph[:10]}…\n{r1['source_file']} | MAD={mad:.2f}", fontsize=8)
    axes[r_i, 1].axis("off")
plt.suptitle("Visual Verification of Exact pHash Collisions (Near-Identical Burst/Copy Frames!)", fontsize=10.5, fontweight="bold")
plt.tight_layout()
plt.savefig(FIG_DIR / "bloombio_phash_collision_check.png", dpi=130)
plt.close(fig)

(REPORTS / "phytoplankton_phash_analysis.json").write_text(
    json.dumps({"proposed_21_stats": rows_stats, "res_21": res21, "res_20": res20}, indent=2),
    encoding="utf-8",
)
print(f"\nSaved visual check -> {FIG_DIR / 'bloombio_phash_collision_check.png'}")
