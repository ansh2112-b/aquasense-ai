"""Step 2: Reproducible data cleaning & harmonization pipeline for NOAA GLERL/CIGLR Lake Erie data.

Reads unmodified CSVs from backend/data/raw/, applies documented schema harmonization,
censored/BDL parsing (never inventing detection limits), anomaly flagging, molar N:P
ratio computation, chronological split assignment, and saves separate depth-category
datasets under backend/data/processed/.

Usage:
    python backend/ml/clean_data.py
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "backend" / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "backend" / "data" / "processed"
REPORTS_DIR = REPO_ROOT / "reports"

# Atomic weights (IUPAC standard, g/mol) for molar N:P calculation
ATOMIC_WEIGHT_N = 14.0067
ATOMIC_WEIGHT_P = 30.97376

# Project-defined chlorophyll-a biomass proxy risk thresholds (ug/L)
CHLA_MODERATE_MIN = 12.0
CHLA_HIGH_MIN = 50.0

RAW_FILES: list[tuple[str, str, str]] = [
    ("0187718", "lake_erie_habs_field_sampling_results_2012_2018_v2.csv", "cp1252"),
    ("0209116", "lake_erie_habs_field_sampling_results_2019.csv", "cp1252"),
    ("0254720", "noaa-glerl-erie-habs-field-sampling-results-2020-2021.csv", "utf-8-sig"),
    ("0292222", "noaa-glerl-erie-habs-field-sampling-results-2022.csv", "utf-8-sig"),
]

# Maps legacy display headers (2012-2019) to canonical snake_case (2020-2022)
COLUMN_RENAME_MAP: dict[str, str] = {
    "Date": "date",
    "Site": "station_name",
    "Station Depth (m)": "station_depth_m",
    "Sample Depth (m)": "sample_depth_m",
    "Sample Depth (category)": "sample_depth_category",
    "Local Time (Eastern Time Zone)": "time",
    "Latitude (decimal deg)": "lat",
    "Longitude (decimal deg)": "lon",
    "Wind speed (knots)": "wind_speed",
    "Wave Height (ft)": "wave_height",
    "Sky": "sky",
    "Secchi Depth (m)": "secchi_depth",
    "Sample Temperature (°C)": "sample_temp",
    "CTD Temperature (°C)": "ctd_temp",
    "CTD Specific Conductivity (µS/cm)": "ctd_specific_conductivity",
    "CTD Beam Attenuation (m-1)": "ctd_beam_attenuation",
    "CTD Tramission (%)": "ctd_transmission",  # Upstream typo fixed
    "CTD Dissolved Oxygen (mg/L)": "ctd_dissolved_oxygen",
    "CTD Photosynthetically Active Radiation (µE/m2/s)": "ctd_par",
    "Turbidity (NTU)": "turbidity",
    "Particulate Microcystin (µg/L)": "particulate_microcystin",
    "Dissolved Microcystin (µg/L)": "dissolved_microcystin",
    "Extracted Phycocyanin (µg/L)": "extracted_phycocyanin",
    "Extracted Chlorophyll a (µg/L)": "extracted_chla",
    "Total Phosphorus (µg P/L)": "total_p",
    "Total Dissolved Phosphorus (µg P/L)": "total_dissolved_p",
    "Soluble Reactive Phosphorus (µg P/L)": "soluble_reactive_p",
    "Ammonia (µg N/L)": "ammonia",
    "Nitrate + Nitrite (mg N/L)": "nitrate_nitrite",
    "Urea (µg N/L)": "urea",
    "Particulate Organic Carbon (mg/L)": "particulate_organic_c",
    "Particulate Organic Nitrogen (mg/L)": "particulate_organic_n",
    "Dissolved Organic Carbon (mg/L)": "doc",
    "Colored Dissolved Organic Material absorbance (m-1) at 400nm": "cdom",
    "Total Suspended Solids (mg/L)": "tss",
    "Volatile Suspended Solids (mg/L)": "vss",
}

NUMERIC_COLS = [
    "station_depth_m",
    "sample_depth_m",
    "lat",
    "lon",
    "wind_speed",
    "wave_height",
    "secchi_depth",
    "sample_temp",
    "ctd_temp",
    "ctd_specific_conductivity",
    "ctd_beam_attenuation",
    "ctd_transmission",
    "ctd_dissolved_oxygen",
    "ctd_par",
    "turbidity",
    "particulate_microcystin",
    "dissolved_microcystin",
    "extracted_phycocyanin",
    "extracted_chla",
    "total_p",
    "total_dissolved_p",
    "soluble_reactive_p",
    "ammonia",
    "nitrate_nitrite",
    "urea",
    "particulate_organic_c",
    "particulate_organic_n",
    "doc",
    "cdom",
    "tss",
    "vss",
    "total_cyano_genes",
    "mcye_genes",
]

# Columns where censored / special strings matter and deserve explicit *_raw, *_is_bdl, *_dl
CENSORED_TRACKED_COLS = [
    "wind_speed",
    "secchi_depth",
    "ctd_beam_attenuation",
    "ctd_transmission",
    "turbidity",
    "ctd_temp",
    "ctd_dissolved_oxygen",
    "ctd_specific_conductivity",
    "nitrate_nitrite",
    "soluble_reactive_p",
    "total_p",
    "total_dissolved_p",
    "ammonia",
    "urea",
    "extracted_chla",
    "extracted_phycocyanin",
    "particulate_microcystin",
    "dissolved_microcystin",
    "vss",
    "mcye_genes",
]

LT_PATTERN = re.compile(r"^<\s*(\d+(?:\.\d+)?)$")
PM_PATTERN = re.compile(r"^(\d+(?:\.\d+)?)\s*(?:±|\+/-)\s*(\d+(?:\.\d+)?)$")
NUM_PATTERN = re.compile(r"^-?\d+(?:\.\d+)?$")


def parse_lab_value(raw_val: object) -> tuple[float, bool, float, str, float]:
    """Parse a raw lab string without inventing detection limits.

    Returns:
        (numeric_baseline, is_bdl, documented_dl, parse_status, uncertainty)
        - numeric_baseline uses dl/2 ONLY when a numeric detection limit is documented.
        - generic 'bdl' sets is_bdl=True, documented_dl=NaN, numeric_baseline=NaN.
        - '2778.75 ± 294' parses central=2778.75, uncertainty=294.0, status='value_plus_minus'.
    """
    if raw_val is None or (isinstance(raw_val, float) and math.isnan(raw_val)):
        return (np.nan, False, np.nan, "missing", np.nan)

    s = str(raw_val).strip()
    if s == "" or s.lower() == "nan":
        return (np.nan, False, np.nan, "missing", np.nan)

    low = s.lower()
    if low in {"nd", "n/d", "n/a", "na", ".", "ns"}:
        return (np.nan, False, np.nan, f"flag_{low}", np.nan)

    if low == "bdl":
        # Generic BDL without documented detection limit -> preserve as missing!
        return (np.nan, True, np.nan, "bdl_undocumented_dl", np.nan)

    lt_match = LT_PATTERN.match(s)
    if lt_match:
        dl = float(lt_match.group(1))
        return (dl / 2.0, True, dl, "bdl_documented_dl", np.nan)

    pm_match = PM_PATTERN.match(s)
    if pm_match:
        val = float(pm_match.group(1))
        unc = float(pm_match.group(2))
        return (val, False, np.nan, "value_plus_minus", unc)

    if NUM_PATTERN.match(s):
        return (float(s), False, np.nan, "numeric", np.nan)

    return (np.nan, False, np.nan, "unparsed_text", np.nan)


def assign_split(year: int) -> str:
    if year <= 2018:
        return "train"
    if year in (2019, 2020):
        return "val"
    return "test"


def assign_proxy_risk(chla: float) -> str | None:
    if pd.isna(chla):
        return None
    if chla < CHLA_MODERATE_MIN:
        return "Low"
    if chla < CHLA_HIGH_MIN:
        return "Moderate"
    return "High"


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    frames = []
    for accession, fname, enc in RAW_FILES:
        fpath = RAW_DIR / fname
        df = pd.read_csv(fpath, encoding=enc, low_memory=False)
        df.columns = [str(c).strip() for c in df.columns]
        df = df.rename(columns=COLUMN_RENAME_MAP)
        df["source_accession"] = accession
        df["source_file"] = fname
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True, sort=False)

    # Preserve original strings for date, station, lat/lon, wind_speed & tracked lab cols
    combined["station_name_raw"] = combined["station_name"]
    combined["station_name"] = combined["station_name"].astype(str).str.strip()
    combined["station_excel_date_flag"] = combined["station_name"].str.match(
        r"^\d+-(Aug|Sep|Oct|Nov|Dec|Jan|Feb|Mar|Apr|May|Jun|Jul)$", case=False
    )

    combined["sample_depth_category"] = (
        combined["sample_depth_category"].astype(str).str.strip().str.title()
    )

    combined["date"] = pd.to_datetime(combined["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    date_dt = pd.to_datetime(combined["date"], errors="coerce")
    combined["year"] = date_dt.dt.year.astype("Int64")
    combined["month"] = date_dt.dt.month.astype("Int64")
    combined["day_of_year"] = date_dt.dt.dayofyear.astype("Int64")

    # Cyclical month features (period = 12)
    combined["month_sin"] = np.sin(2.0 * np.pi * (combined["month"].astype(float) - 1.0) / 12.0)
    combined["month_cos"] = np.cos(2.0 * np.pi * (combined["month"].astype(float) - 1.0) / 12.0)

    # Chronological split (same sampling date strictly stays in same split)
    combined["split"] = combined["year"].astype(int).map(assign_split)

    # Verify zero date overlap across splits
    split_dates = combined.groupby("date")["split"].nunique()
    assert int((split_dates > 1).sum()) == 0, "Date leaked across chronological splits!"

    # Parse censored / numeric columns carefully without fragmenting DataFrame
    censored_summary: dict[str, dict] = {}
    special_records: dict[str, list[dict]] = {
        "plus_minus_values": [],
        "unparsed_values": [],
        "surface_missing_chla": [],
        "station_excel_date_rows": [],
        "wind_excel_date_rows": [],
        "coord_anomaly_rows": [],
    }
    extra_cols: dict[str, pd.Series] = {}

    for col in NUMERIC_COLS:
        if col not in combined.columns:
            extra_cols[col] = pd.Series(np.nan, index=combined.index, dtype="float64")
            continue

        raw_col = combined[col].copy()
        if col in CENSORED_TRACKED_COLS:
            extra_cols[f"{col}_raw"] = raw_col

        parsed = [parse_lab_value(v) for v in raw_col]
        vals, is_bdl, dls, statuses, uncs = zip(*parsed)

        combined[col] = pd.Series(vals, dtype="float64")
        if col in CENSORED_TRACKED_COLS:
            extra_cols[f"{col}_is_bdl"] = pd.Series(is_bdl, dtype="bool")
            extra_cols[f"{col}_dl"] = pd.Series(dls, dtype="float64")
            extra_cols[f"{col}_parse_status"] = pd.Series(statuses, dtype="string")

            if any(not math.isnan(u) for u in uncs):
                extra_cols[f"{col}_uncertainty"] = pd.Series(uncs, dtype="float64")

            # Log special cases
            st_counts = pd.Series(statuses).value_counts().to_dict()
            censored_summary[col] = {
                "bdl_documented_dl": int(st_counts.get("bdl_documented_dl", 0)),
                "bdl_undocumented_dl": int(st_counts.get("bdl_undocumented_dl", 0)),
                "value_plus_minus": int(st_counts.get("value_plus_minus", 0)),
                "unparsed_text": int(st_counts.get("unparsed_text", 0)),
                "missing": int(st_counts.get("missing", 0)),
                "numeric": int(st_counts.get("numeric", 0)),
                "documented_dl_values": sorted(
                    pd.Series(dls).dropna().unique().tolist()
                ),
            }

            for idx, status in enumerate(statuses):
                if status == "value_plus_minus":
                    special_records["plus_minus_values"].append(
                        {
                            "column": col,
                            "date": combined.at[idx, "date"],
                            "station": combined.at[idx, "station_name"],
                            "depth_cat": combined.at[idx, "sample_depth_category"],
                            "raw_value": str(raw_col.iat[idx]),
                            "parsed_central": vals[idx],
                            "parsed_uncertainty": uncs[idx],
                        }
                    )
                elif status == "unparsed_text":
                    rec = {
                        "column": col,
                        "date": combined.at[idx, "date"],
                        "station": combined.at[idx, "station_name"],
                        "raw_value": str(raw_col.iat[idx]),
                    }
                    if col == "wind_speed":
                        special_records["wind_excel_date_rows"].append(rec)
                    else:
                        special_records["unparsed_values"].append(rec)

    if extra_cols:
        combined = pd.concat([combined, pd.DataFrame(extra_cols, index=combined.index)], axis=1)

    # Coordinate anomaly detection (Western Lake Erie longitude is ~ -83.8 to -82.4)
    coord_anomaly = combined["lon"].notna() & (combined["lon"] > -82.0)
    combined = pd.concat(
        [
            combined,
            pd.DataFrame(
                {
                    "lon_raw": combined["lon"].copy(),
                    "coord_anomaly_flag": coord_anomaly,
                },
                index=combined.index,
            ),
        ],
        axis=1,
    )
    for idx in combined.index[coord_anomaly]:
        special_records["coord_anomaly_rows"].append(
            {
                "date": combined.at[idx, "date"],
                "station": combined.at[idx, "station_name"],
                "depth_cat": combined.at[idx, "sample_depth_category"],
                "lat": float(combined.at[idx, "lat"]),
                "lon_raw": float(combined.at[idx, "lon_raw"]),
                "source_file": combined.at[idx, "source_file"],
                "action": "Set cleaned lon to NaN and flagged coord_anomaly_flag=True (raw preserved in lon_raw).",
            }
        )
    combined.loc[coord_anomaly, "lon"] = np.nan

    # Station Excel-date corruption log
    for idx in combined.index[combined["station_excel_date_flag"]]:
        special_records["station_excel_date_rows"].append(
            {
                "date": combined.at[idx, "date"],
                "station_raw": str(combined.at[idx, "station_name_raw"]),
                "depth_cat": combined.at[idx, "sample_depth_category"],
                "extracted_chla": None
                if pd.isna(combined.at[idx, "extracted_chla"])
                else float(combined.at[idx, "extracted_chla"]),
                "source_file": combined.at[idx, "source_file"],
                "note": "Likely Excel auto-date conversion of numeric station label (e.g., '8-1' -> '1-Aug'). Preserved raw and flagged.",
            }
        )

    # Investigate Surface rows with missing extracted_chla
    surf_miss_chla = (combined["sample_depth_category"] == "Surface") & combined["extracted_chla"].isna()
    for idx in combined.index[surf_miss_chla]:
        special_records["surface_missing_chla"].append(
            {
                "date": combined.at[idx, "date"],
                "station": combined.at[idx, "station_name"],
                "source_file": combined.at[idx, "source_file"],
                "extracted_chla_raw": None
                if pd.isna(combined.at[idx, "extracted_chla_raw"])
                else str(combined.at[idx, "extracted_chla_raw"]),
                "ctd_temp": None if pd.isna(combined.at[idx, "ctd_temp"]) else float(combined.at[idx, "ctd_temp"]),
                "nitrate_nitrite": None
                if pd.isna(combined.at[idx, "nitrate_nitrite"])
                else float(combined.at[idx, "nitrate_nitrite"]),
                "soluble_reactive_p": None
                if pd.isna(combined.at[idx, "soluble_reactive_p"])
                else float(combined.at[idx, "soluble_reactive_p"]),
                "extracted_phycocyanin": None
                if pd.isna(combined.at[idx, "extracted_phycocyanin"])
                else float(combined.at[idx, "extracted_phycocyanin"]),
                "particulate_microcystin": None
                if pd.isna(combined.at[idx, "particulate_microcystin"])
                else float(combined.at[idx, "particulate_microcystin"]),
            }
        )

    # Molar N:P ratio calculations (strictly where valid units & values exist and P > 0)
    # 1) Molar DIN:SRP where DIN (ug N/L) = nitrate_nitrite (mg N/L)*1000 + ammonia (ug N/L)
    valid_din_srp = (
        combined["nitrate_nitrite"].notna()
        & combined["ammonia"].notna()
        & combined["soluble_reactive_p"].notna()
        & (combined["soluble_reactive_p"] > 0)
    )
    din_umol = (combined["nitrate_nitrite"] * 1000.0 + combined["ammonia"]) / ATOMIC_WEIGHT_N
    srp_umol = combined["soluble_reactive_p"] / ATOMIC_WEIGHT_P
    molar_din_srp = np.where(valid_din_srp, din_umol / srp_umol, np.nan)

    # 2) Molar NOx:SRP ratio (nitrate_nitrite only, mg N/L -> ug N/L -> umol N/L)
    valid_nox_srp = (
        combined["nitrate_nitrite"].notna()
        & combined["soluble_reactive_p"].notna()
        & (combined["soluble_reactive_p"] > 0)
    )
    nox_umol = (combined["nitrate_nitrite"] * 1000.0) / ATOMIC_WEIGHT_N
    molar_nox_srp = np.where(valid_nox_srp, nox_umol / srp_umol, np.nan)

    # Append derived columns cleanly at once
    combined = pd.concat(
        [
            combined,
            pd.DataFrame(
                {
                    "molar_din_srp_ratio": molar_din_srp,
                    "molar_nox_srp_ratio": molar_nox_srp,
                    "molar_din_srp_uses_bdl": (
                        combined["nitrate_nitrite_is_bdl"]
                        | combined["ammonia_is_bdl"]
                        | combined["soluble_reactive_p_is_bdl"]
                    ),
                    "chla_proxy_risk": combined["extracted_chla"].map(assign_proxy_risk),
                },
                index=combined.index,
            ),
        ],
        axis=1,
    )

    # Programmatic hand-check verification of DIN:SRP molar conversion
    sample_ok = combined[
        combined["molar_din_srp_ratio"].notna()
        & (combined["sample_depth_category"] == "Surface")
        & (~combined["molar_din_srp_uses_bdl"])
    ].head(3)
    din_srp_verification = []
    for _, row in sample_ok.iterrows():
        nox_ug = float(row["nitrate_nitrite"]) * 1000.0
        nh4_ug = float(row["ammonia"])
        srp_ug = float(row["soluble_reactive_p"])
        manual_ratio = ((nox_ug + nh4_ug) / ATOMIC_WEIGHT_N) / (srp_ug / ATOMIC_WEIGHT_P)
        assert abs(manual_ratio - float(row["molar_din_srp_ratio"])) < 1e-9, "DIN:SRP math mismatch!"
        din_srp_verification.append(
            {
                "date": str(row["date"]),
                "station": str(row["station_name"]),
                "nitrate_nitrite_mg_N_L": float(row["nitrate_nitrite"]),
                "ammonia_ug_N_L": nh4_ug,
                "soluble_reactive_p_ug_P_L": srp_ug,
                "molar_din_srp_ratio": round(manual_ratio, 4),
            }
        )

    # Sort chronologically for deterministic downstream exports
    combined = combined.sort_values(["date", "station_name", "sample_depth_category", "sample_depth_m"]).reset_index(drop=True)

    # Save master cleaned file + strictly separated depth-category files
    combined.to_csv(PROCESSED_DIR / "noaa_lake_erie_all_cleaned.csv", index=False)

    depth_exports = {
        "Surface": "noaa_lake_erie_surface_clean.csv",
        "Scum": "noaa_lake_erie_scum_clean.csv",
        "Bottom": "noaa_lake_erie_bottom_clean.csv",
        "Mid-Column": "noaa_lake_erie_midcolumn_clean.csv",
    }
    depth_counts: dict[str, int] = {}
    for cat, out_name in depth_exports.items():
        subset = combined[combined["sample_depth_category"] == cat].copy()
        subset.to_csv(PROCESSED_DIR / out_name, index=False)
        depth_counts[cat] = int(len(subset))

    # Surface modeling dataset missingness & censored report BY split
    surface = combined[combined["sample_depth_category"] == "Surface"].copy()
    tracked_features = [
        "ctd_temp",
        "ctd_dissolved_oxygen",
        "nitrate_nitrite",
        "soluble_reactive_p",
        "total_p",
        "total_dissolved_p",
        "ammonia",
        "ctd_specific_conductivity",
        "turbidity",
        "secchi_depth",
        "molar_din_srp_ratio",
        "molar_nox_srp_ratio",
        "month_sin",
        "month_cos",
        "extracted_chla",
        "extracted_phycocyanin",
        "particulate_microcystin",
        "dissolved_microcystin",
    ]
    missing_by_split: dict[str, dict[str, dict]] = {}
    for split_name in ("train", "val", "test", "all"):
        sub = surface if split_name == "all" else surface[surface["split"] == split_name]
        missing_by_split[split_name] = {}
        for feat in tracked_features:
            n_tot = len(sub)
            n_miss = int(sub[feat].isna().sum())
            bdl_col = f"{feat}_is_bdl"
            n_bdl = int(sub[bdl_col].sum()) if bdl_col in sub.columns else 0
            missing_by_split[split_name][feat] = {
                "n_rows": n_tot,
                "n_valid": n_tot - n_miss,
                "n_missing": n_miss,
                "missing_pct": round(100.0 * n_miss / n_tot, 2) if n_tot else 0.0,
                "n_bdl": n_bdl,
                "bdl_pct": round(100.0 * n_bdl / n_tot, 2) if n_tot else 0.0,
            }

    # Verify Surface class counts per split
    surf_valid = surface.dropna(subset=["chla_proxy_risk"])
    split_class_counts = (
        pd.crosstab(surf_valid["split"], surf_valid["chla_proxy_risk"])
        .reindex(index=["train", "val", "test"], columns=["Low", "Moderate", "High"], fill_value=0)
        .to_dict(orient="index")
    )

    log = {
        "total_rows_all_depths": int(len(combined)),
        "depth_category_counts": depth_counts,
        "date_range": {
            "min": str(combined["date"].min()),
            "max": str(combined["date"].max()),
        },
        "zero_date_leakage_across_splits": True,
        "surface_rows_total": int(len(surface)),
        "surface_rows_with_valid_chla_label": int(len(surf_valid)),
        "surface_rows_missing_chla_label": int(len(surface) - len(surf_valid)),
        "split_class_counts_surface": split_class_counts,
        "censored_summary_all_depths": censored_summary,
        "surface_feature_availability_by_split": missing_by_split,
        "special_records": special_records,
        "thresholds_ug_L": {
            "Low": f"< {CHLA_MODERATE_MIN}",
            "Moderate": f"{CHLA_MODERATE_MIN} to < {CHLA_HIGH_MIN}",
            "High": f">= {CHLA_HIGH_MIN}",
            "note": "Project-defined chlorophyll-a biomass proxy categories, NOT exact WHO recreational alert levels or proof of toxicity.",
        },
        "molar_np_formula": {
            "molar_din_srp_ratio": "((nitrate_nitrite_mg_N_L * 1000 + ammonia_ug_N_L) / 14.0067) / (soluble_reactive_p_ug_P_L / 30.97376)",
            "molar_nox_srp_ratio": "((nitrate_nitrite_mg_N_L * 1000) / 14.0067) / (soluble_reactive_p_ug_P_L / 30.97376)",
            "guard": "Computed only when all numerator/denominator terms are non-null and soluble_reactive_p > 0.",
            "verified_examples": din_srp_verification,
        },
    }

    out_log = REPORTS_DIR / "cleaning_log.json"
    out_log.write_text(json.dumps(log, indent=2), encoding="utf-8")

    print(f"All rows cleaned: {len(combined)} | Depth counts: {depth_counts}")
    print(f"Surface total: {len(surface)} | Valid Chl-a label: {len(surf_valid)} | Missing Chl-a: {len(surface) - len(surf_valid)}")
    print("Surface missing Chl-a row(s):", special_records["surface_missing_chla"])
    print("Plus/minus values preserved:", special_records["plus_minus_values"])
    print("Coord anomalies flagged:", special_records["coord_anomaly_rows"])
    print("Station Excel-date rows flagged:", len(special_records["station_excel_date_rows"]))
    print("Wind Excel-date rows flagged:", len(special_records["wind_excel_date_rows"]))
    print("Surface split class counts:", split_class_counts)
    print(f"Saved cleaned CSVs to {PROCESSED_DIR} and log to {out_log}")


if __name__ == "__main__":
    main()
