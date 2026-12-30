"""Visually verify pHash Hamming 0, 2, 4 same-class AND cross-class candidate pairs."""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = REPO_ROOT / "backend" / "data" / "processed" / "bloombio_classification_manifest.csv"
CLS_DIR = REPO_ROOT / "backend" / "data" / "raw" / "bloombio_classification" / "classification"
FIG_DIR = REPO_ROOT / "reports" / "figures"

df = pd.read_csv(MANIFEST)
valid = df[(~df["is_corrupt"])].reset_index(drop=True)
ph_u64 = np.array([np.uint64(int(h, 16)) for h in valid["phash"]], dtype=np.uint64)

def popcount_vec(arr: np.ndarray) -> np.ndarray:
    x = arr.copy()
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int32)

cache = {}
def get_im(row) -> Image.Image:
    sh = row["shard"]
    if sh not in cache:
        cache[sh] = pq.read_table(CLS_DIR / sh, columns=["image"])
    return Image.open(io.BytesIO(cache[sh].column("image")[int(row["row_idx"])].as_py()["bytes"])).convert("RGB")

def find_pair(label_a: str, target_d: int, same_class: bool) -> tuple[int, int] | None:
    idxs_a = valid.index[valid["label"] == label_a].to_numpy()
    if same_class:
        for ia in idxs_a[:80]:
            ds = popcount_vec(ph_u64[idxs_a] ^ ph_u64[ia])
            hits = idxs_a[(ds == target_d) & (idxs_a != ia)]
            if len(hits):
                return int(ia), int(hits[0])
    else:
        idxs_b = valid.index[valid["label"] != label_a].to_numpy()
        for ia in idxs_a[:150]:
            ds = popcount_vec(ph_u64[idxs_b] ^ ph_u64[ia])
            hits = idxs_b[ds == target_d]
            if len(hits):
                return int(ia), int(hits[0])
    return None

# Check MAD distribution on 30 same-class pairs per distance d in (0, 2, 4)
print("=== SAME-CLASS PAIR PIXEL MAD DISTRIBUTION (n=30 random pairs per Hamming dist) ===")
for d in (0, 2, 4):
    mads = []
    for lbl in ["Coscinodiscus", "Gyrosigma", "Pediastrum", "Rhizosolenia", "Aulacoseira", "Ulnaria ulna", "Anabaena"]:
        p = find_pair(lbl, d, True)
        if p:
            a, b = np.asarray(get_im(valid.iloc[p[0]]), float), np.asarray(get_im(valid.iloc[p[1]]), float)
            mads.append((lbl, round(float(np.mean(np.abs(a - b))), 2)))
    print(f"  Hamming={d}: {mads}")

print("\n=== CROSS-CLASS PAIR CHECK ===")
cross_pairs = []
for lbl in ["Anabaena", "Arthrospira platensis", "Aulacoseira", "Nitzschia acicularis"]:
    for d in (2, 4):
        p = find_pair(lbl, d, False)
        if p:
            ra, rb = valid.iloc[p[0]], valid.iloc[p[1]]
            a, b = np.asarray(get_im(ra), float), np.asarray(get_im(rb), float)
            mad = round(float(np.mean(np.abs(a - b))), 2)
            print(f"  d={d}: {ra['label']} ({ra['source_file']}) vs {rb['label']} ({rb['source_file']}) | MAD={mad}")
            if len(cross_pairs) < 4:
                cross_pairs.append((p[0], p[1], d, mad))

# Build visual contact sheet: 2 same-class d=2, 2 same-class d=4, 2 cross-class d=2/4!
vis = []
for lbl, d in [("Coscinodiscus", 2), ("Gyrosigma", 2), ("Coscinodiscus", 4), ("Pediastrum", 4)]:
    p = find_pair(lbl, d, True)
    if p:
        ra, rb = valid.iloc[p[0]], valid.iloc[p[1]]
        a, b = np.asarray(get_im(ra), float), np.asarray(get_im(rb), float)
        vis.append((p[0], p[1], d, round(float(np.mean(np.abs(a - b))), 2), "SAME"))
for item in cross_pairs[:2]:
    vis.append((*item, "CROSS"))

fig, axes = plt.subplots(len(vis), 2, figsize=(7.2, 2.55 * len(vis)))
for r_i, (ia, ib, d, mad, kind) in enumerate(vis):
    ra, rb = valid.iloc[ia], valid.iloc[ib]
    axes[r_i, 0].imshow(get_im(ra))
    axes[r_i, 0].set_title(f"[{kind}] {ra['label']}\n{ra['source_file']}", fontsize=7.5)
    axes[r_i, 0].axis("off")
    axes[r_i, 1].imshow(get_im(rb))
    axes[r_i, 1].set_title(f"d={d} | MAD={mad}/255 | {rb['label']}\n{rb['source_file']}", fontsize=7.5)
    axes[r_i, 1].axis("off")
plt.suptitle("Visual Verification: pHash Hamming 2 & 4 (Same-Class vs Cross-Class)", fontsize=10.5, fontweight="bold")
plt.tight_layout()
out = FIG_DIR / "bloombio_hamming_visual_verify.png"
plt.savefig(out, dpi=130)
plt.close(fig)
print(f"\nSaved visual sheet -> {out}")
