"""Forensic inspection of source_file naming, exact SHA-256 dups, and pHash collisions."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = REPO_ROOT / "backend" / "data" / "processed" / "bloombio_classification_manifest.csv"
CLS_DIR = REPO_ROOT / "backend" / "data" / "raw" / "bloombio_classification" / "classification"

df = pd.read_csv(MANIFEST)
print("=== SAMPLE source_file VALUES (first 25) ===")
for s in df["source_file"].head(25):
    print(" ", s)

print("\n=== CHECK IF source_file HAS PARENT SLIDE PREFIX ===")
# Common patterns: <slide>_crop_<k>, <slide>_obj_<k>, <slide>_<digits>.png, etc.
prefixes_strip_last = df["source_file"].astype(str).apply(lambda x: re.sub(r"[_-]\d+(\.[^.]+)?$", "", x))
prefixes_strip_crop = df["source_file"].astype(str).apply(lambda x: re.sub(r"(_crop|_box|_obj|_patch|_det)[_-]?\d+.*$", "", x, flags=re.I))
print(f"Total rows: {len(df)} | Unique source_file: {df['source_file'].nunique()}")
print(f"Unique after stripping trailing _digits: {prefixes_strip_last.nunique()}")
print(f"Unique after stripping _crop/_box/_obj/_patch: {prefixes_strip_crop.nunique()}")
print("Top repeated stripped prefixes:")
print(prefixes_strip_last.value_counts().head(15).to_dict())

print("\n=== EXACT SHA-256 DUPLICATES ===")
sha_vc = df["sha256"].value_counts()
for h in sha_vc[sha_vc > 1].index:
    sub = df[df["sha256"] == h][["hf_split", "label", "source_file", "phash", "shard", "row_idx"]]
    print(sub.to_string(index=False))
    print("-" * 50)

print("\n=== TOP 10 EXACT pHash COLLISION GROUPS ===")
ph_vc = df["phash"].value_counts()
for ph in ph_vc[ph_vc > 1].head(10).index:
    sub = df[df["phash"] == ph]
    lbls = sub["label"].value_counts().to_dict()
    splits = sub["hf_split"].value_counts().to_dict()
    samples = sub["source_file"].head(3).tolist()
    print(f"pHash={ph} (count={len(sub)}) | labels={lbls} | hf_splits={splits} | sample_src={samples}")

print("\n=== pHash COLLISION LABEL PURITY (same vs diff class!) ===")
dup_ph_keys = ph_vc[ph_vc > 1].index
dup_ph = df[df["phash"].isin(dup_ph_keys)]
lbl_nunique = dup_ph.groupby("phash")["label"].nunique()
print(f"Total pHash groups with >1 image: {len(dup_ph_keys)}")
print(f"  Same-class pHash groups: {int((lbl_nunique == 1).sum())}")
print(f"  Multi-class pHash groups (could be blank/white-padded OR mislabeled!): {int((lbl_nunique > 1).sum())}")
print(f"  Cross-class collision examples:")
for ph in lbl_nunique[lbl_nunique > 1].head(5).index:
    print(f"   pHash={ph}:", df[df["phash"] == ph][["label", "source_file"]].head(4).to_dict(orient="records"))

# Measure actual pixel MAD on 5 colliding pHash pairs from parquet shards!
print("\n=== PIXEL MAD CHECK ON 5 SAME-CLASS pHash COLLISION PAIRS ===")
checked = 0
cache = {}
def get_arr(shard: str, ridx: int) -> np.ndarray:
    if shard not in cache:
        cache[shard] = pq.read_table(CLS_DIR / shard, columns=["image"])
    b = cache[shard].column("image")[ridx].as_py()["bytes"]
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), dtype=np.float32)

for ph in ph_vc[ph_vc > 1].index:
    sub = df[df["phash"] == ph]
    if sub["label"].nunique() != 1 or len(sub) < 2:
        continue
    r0, r1 = sub.iloc[0], sub.iloc[1]
    a0, a1 = get_arr(r0["shard"], int(r0["row_idx"])), get_arr(r1["shard"], int(r1["row_idx"]))
    mad = float(np.mean(np.abs(a0 - a1)))
    white0 = float(np.mean(np.all(a0 > 250, axis=2)) * 100.0)
    white1 = float(np.mean(np.all(a1 > 250, axis=2)) * 100.0)
    print(f"  [{r0['label']}] pHash={ph} | MAD={mad:.2f}/255 | white_pct=({white0:.1f}%, {white1:.1f}%) | src=({r0['source_file']}, {r1['source_file']})")
    checked += 1
    if checked >= 8:
        break
print("\n=== CHECK DIFFERENCE BETWEEN README COUNTS AND ACTUAL PARQUET COUNTS ===")
audit = json.loads((REPO_ROOT / "reports" / "phytoplankton_audit.json").read_text(encoding="utf-8"))
print("Actual 43 classes:", audit["all_43_class_counts"])
