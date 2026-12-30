"""Reproducible Step 1 data audit script for official NOAA GLERL/CIGLR Lake Erie CSVs.

Inspects raw files in backend/data/raw/ without modifying them and saves a
structured report to reports/data_audit.json.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "backend" / "data" / "raw"
REPORTS_DIR = REPO_ROOT / "reports"

DATA_FILES = [
    ("2012-2018", "lake_erie_habs_field_sampling_results_2012_2018_v2.csv"),
    ("2019", "lake_erie_habs_field_sampling_results_2019.csv"),
    ("2020-2021", "noaa-glerl-erie-habs-field-sampling-results-2020-2021.csv"),
    ("2022", "noaa-glerl-erie-habs-field-sampling-results-2022.csv"),
]

DICT_FILES = [
    "noaa-glerl-erie-habs-field-sampling-data-dictionary-2020-2021.csv",
    "noaa-glerl-erie-habs-field-sampling-data-dictionary-2022.csv",
]

KEYWORD_CHECKS = {
    "temperature": r"temp",
    "pH": r"\bph\b|ph\b",
    "dissolved_oxygen": r"oxygen|\bdo\b|ctd\s*dissolved",
    "nitrate_nitrite": r"nitrat|nitrit|no3|no2",
    "phosphorus": r"phosphor|\bsrp\b|\btp\b|\btdp\b",
    "chlorophyll_a": r"chlorophyll",
    "phycocyanin": r"phycocyanin",
    "microcystin": r"microcystin",
    "turbidity": r"turbidity",
    "secchi": r"secchi",
    "ammonia": r"ammon",
    "urea": r"urea",
    "date": r"date",
    "station": r"station|site",
    "depth": r"depth",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def read_csv_with_encoding(path: Path) -> tuple[pd.DataFrame, str]:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            df = pd.read_csv(path, encoding=enc, low_memory=False)
            return df, enc
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode {path}")


def read_dictionary_rows(path: Path) -> list[dict[str, str]]:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            with path.open("r", encoding=enc, newline="") as fh:
                return list(csv.DictReader(fh))
        except UnicodeDecodeError:
            continue
    return []


def inspect_column_values(series: pd.Series) -> dict:
    total = len(series)
    raw_na = int(series.isna().sum())
    non_null = series.dropna().astype(str).str.strip()
    empty_str = int((non_null == "").sum())
    non_empty = non_null[non_null != ""]

    numeric = pd.to_numeric(non_empty, errors="coerce")
    non_numeric_mask = numeric.isna()
    non_numeric_samples = (
        non_empty[non_numeric_mask].value_counts().head(8).to_dict()
        if non_numeric_mask.any()
        else {}
    )
    valid_nums = numeric.dropna()

    info: dict = {
        "total_rows": total,
        "missing_or_empty": raw_na + empty_str,
        "missing_pct": round(100.0 * (raw_na + empty_str) / total, 2) if total else 0.0,
        "numeric_valid_count": int(len(valid_nums)),
        "non_numeric_count": int(non_numeric_mask.sum()),
        "non_numeric_samples": non_numeric_samples,
    }
    if len(valid_nums) > 0:
        info.update(
            {
                "min": round(float(valid_nums.min()), 4),
                "median": round(float(valid_nums.median()), 4),
                "mean": round(float(valid_nums.mean()), 4),
                "max": round(float(valid_nums.max()), 4),
                "negative_count": int((valid_nums < 0).sum()),
                "zero_count": int((valid_nums == 0).sum()),
            }
        )
    return info


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report: dict = {"files": {}, "dictionaries": {}, "keyword_matches": {}}

    print("=== DATA DICTIONARIES ===")
    for dname in DICT_FILES:
        dpath = RAW_DIR / dname
        if dpath.exists():
            rows = read_dictionary_rows(dpath)
            report["dictionaries"][dname] = rows
            print(f"\n[{dname}] ({len(rows)} entries)")
            for row in rows:
                print("  ", dict(row))

    print("\n=== RAW CSV FILE AUDIT ===")
    for label, fname in DATA_FILES:
        fpath = RAW_DIR / fname
        if not fpath.exists():
            print(f"MISSING FILE: {fname}")
            continue

        df, enc = read_csv_with_encoding(fpath)
        cols = [str(c).strip() for c in df.columns]
        df.columns = cols

        # Detect key columns
        kw_found: dict[str, list[str]] = {}
        for kw, pattern in KEYWORD_CHECKS.items():
            matched = [c for c in cols if re.search(pattern, c, re.IGNORECASE)]
            kw_found[kw] = matched

        # Date range
        date_col = kw_found["date"][0] if kw_found["date"] else None
        date_summary = {}
        parsed_dates = None
        if date_col:
            parsed_dates = pd.to_datetime(df[date_col], errors="coerce")
            valid_d = parsed_dates.dropna()
            if len(valid_d) > 0:
                date_summary = {
                    "column": date_col,
                    "min_date": str(valid_d.min().date()),
                    "max_date": str(valid_d.max().date()),
                    "invalid_or_missing_dates": int(parsed_dates.isna().sum()),
                    "years_present": sorted(valid_d.dt.year.unique().tolist()),
                    "months_present": sorted(valid_d.dt.month.unique().tolist()),
                }

        # Station coverage & sampling interval
        station_col = kw_found["station"][0] if kw_found["station"] else None
        station_summary = {}
        if station_col:
            st_series = df[station_col].astype(str).str.strip()
            vc = st_series.value_counts()
            station_summary = {
                "column": station_col,
                "unique_stations": int(st_series.nunique()),
                "top_stations": vc.head(15).to_dict(),
            }
            if parsed_dates is not None:
                tmp = pd.DataFrame({"station": st_series, "date": parsed_dates}).dropna()
                tmp = tmp.drop_duplicates().sort_values(["station", "date"])
                diffs = tmp.groupby("station")["date"].diff().dt.days.dropna()
                # Filter within-season gaps (<= 45 days) for sampling frequency
                in_season = diffs[diffs <= 45]
                if len(in_season) > 0:
                    station_summary["within_season_gap_days"] = {
                        "min": float(in_season.min()),
                        "median": float(in_season.median()),
                        "mean": round(float(in_season.mean()), 2),
                        "p90": float(in_season.quantile(0.9)),
                        "max_all_gaps": float(diffs.max()),
                    }

        exact_dups = int(df.duplicated().sum())
        key_cols = [c for c in [date_col, station_col] if c]
        depth_candidates = [c for c in cols if "sample depth" in c.lower() or "category" in c.lower()]
        key_cols.extend(depth_candidates[:1])
        key_dups = int(df.duplicated(subset=key_cols).sum()) if key_cols else None

        col_profiles = {c: inspect_column_values(df[c]) for c in cols}

        report["files"][label] = {
            "filename": fname,
            "size_bytes": fpath.stat().st_size,
            "sha256": sha256_file(fpath),
            "encoding": enc,
            "rows": int(len(df)),
            "num_columns": int(len(cols)),
            "columns": cols,
            "exact_duplicate_rows": exact_dups,
            "key_duplicate_check_cols": key_cols,
            "key_duplicate_rows": key_dups,
            "date_summary": date_summary,
            "station_summary": station_summary,
            "keyword_matches": kw_found,
            "column_profiles": col_profiles,
        }

        print(f"\n--- [{label}] {fname} ---")
        print(f"Rows: {len(df)} | Cols: {len(cols)} | Encoding: {enc} | Exact dups: {exact_dups} | Key dups ({key_cols}): {key_dups}")
        print(f"Date range: {date_summary}")
        print(f"Stations: {station_summary.get('unique_stations')} | Gap days: {station_summary.get('within_season_gap_days')}")
        print(f"Columns ({len(cols)}):")
        for c in cols:
            p = col_profiles[c]
            extra = f" | non_num={p['non_numeric_samples']}" if p["non_numeric_count"] else ""
            stats = f" | min={p['min']}, med={p['median']}, max={p['max']}, neg={p['negative_count']}" if "min" in p else ""
            print(f"  - {c}: missing={p['missing_or_empty']} ({p['missing_pct']}%){stats}{extra}")

        print("Target parameter keyword presence:")
        for kw in ("temperature", "pH", "dissolved_oxygen", "nitrate_nitrite", "phosphorus", "chlorophyll_a", "phycocyanin", "microcystin"):
            print(f"  {kw}: {kw_found[kw]}")

    out_path = REPORTS_DIR / "data_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full audit report to {out_path}")


if __name__ == "__main__":
    main()
