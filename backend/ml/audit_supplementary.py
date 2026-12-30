"""Quick supplementary audit for Surface vs Bottom vs Scum missingness, class balance, and anomalies."""

from pathlib import Path
import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "backend" / "data" / "raw"

RENAME = {
    "Date": "date",
    "Site": "station_name",
    "Sample Depth (category)": "sample_depth_category",
    "Sample Depth (m)": "sample_depth_m",
    "Latitude (decimal deg)": "lat",
    "Longitude (decimal deg)": "lon",
    "CTD Temperature (°C)": "ctd_temp",
    "CTD Dissolved Oxygen (mg/L)": "ctd_dissolved_oxygen",
    "CTD Specific Conductivity (µS/cm)": "ctd_specific_conductivity",
    "CTD Photosynthetically Active Radiation (µE/m2/s)": "ctd_par",
    "Turbidity (NTU)": "turbidity",
    "Secchi Depth (m)": "secchi_depth",
    "Extracted Chlorophyll a (µg/L)": "extracted_chla",
    "Extracted Phycocyanin (µg/L)": "extracted_phycocyanin",
    "Particulate Microcystin (µg/L)": "particulate_microcystin",
    "Total Phosphorus (µg P/L)": "total_p",
    "Total Dissolved Phosphorus (µg P/L)": "total_dissolved_p",
    "Soluble Reactive Phosphorus (µg P/L)": "soluble_reactive_p",
    "Ammonia (µg N/L)": "ammonia",
    "Nitrate + Nitrite (mg N/L)": "nitrate_nitrite",
}

frames = []
for fname, enc in [
    ("lake_erie_habs_field_sampling_results_2012_2018_v2.csv", "cp1252"),
    ("lake_erie_habs_field_sampling_results_2019.csv", "cp1252"),
    ("noaa-glerl-erie-habs-field-sampling-results-2020-2021.csv", "utf-8-sig"),
    ("noaa-glerl-erie-habs-field-sampling-results-2022.csv", "utf-8-sig"),
]:
    df = pd.read_csv(RAW / fname, encoding=enc, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns=RENAME)
    df["source_file"] = fname
    frames.append(df)

all_df = pd.concat(frames, ignore_index=True, sort=False)
all_df["date_dt"] = pd.to_datetime(all_df["date"], errors="coerce")
all_df["year"] = all_df["date_dt"].dt.year
all_df["depth_cat"] = all_df["sample_depth_category"].astype(str).str.strip().str.title()
all_df["station_clean"] = all_df["station_name"].astype(str).str.strip()

print(f"TOTAL COMBINED ROWS: {len(all_df)} | Date range: {all_df['date_dt'].min().date()} to {all_df['date_dt'].max().date()}")
print("\nDepth categories:")
print(all_df["depth_cat"].value_counts())

print("\nMissingness (%) BY depth category:")
check_cols = [
    "ctd_temp", "ctd_dissolved_oxygen", "ctd_specific_conductivity",
    "nitrate_nitrite", "soluble_reactive_p", "total_p", "total_dissolved_p",
    "ammonia", "turbidity", "secchi_depth", "extracted_chla", "extracted_phycocyanin",
    "particulate_microcystin",
]
for cat, grp in all_df.groupby("depth_cat"):
    pcts = {c: round(100 * grp[c].isna().mean(), 1) for c in check_cols}
    print(f"  {cat} (n={len(grp)}): {pcts}")

print("\nNumeric-looking station names (sample):")
num_st = all_df[all_df["station_clean"].str.match(r"^\d")]
print(num_st[["date", "station_clean", "depth_cat", "source_file"]].head(10).to_string(index=False))

print("\nSuspicious longitude (> -82.0):")
lon_num = pd.to_numeric(all_df["lon"], errors="coerce")
print(all_df.loc[lon_num > -82.0, ["date", "station_clean", "lat", "lon", "source_file"]].to_string(index=False))

print("\nTop 10 Chlorophyll-a values:")
chla_num = pd.to_numeric(all_df["extracted_chla"], errors="coerce")
tmp = all_df.assign(chla_num=chla_num).sort_values("chla_num", ascending=False)
print(tmp[["date", "station_clean", "depth_cat", "chla_num", "source_file"]].head(10).to_string(index=False))

print("\nSURFACE-ONLY yearly row counts & proxy Chl-a risk tiers (<12, 12-50, >50 ug/L):")
surf = all_df[all_df["depth_cat"] == "Surface"].copy()
surf["chla_num"] = pd.to_numeric(surf["extracted_chla"], errors="coerce")
surf_valid = surf.dropna(subset=["chla_num"])
surf_valid = surf_valid.assign(
    risk=pd.cut(surf_valid["chla_num"], bins=[-1, 12, 50, float("inf")], right=False, labels=["Low", "Moderate", "High"])
)
print(pd.crosstab(surf_valid["year"], surf_valid["risk"], margins=True))

print("\nSURFACE-ONLY station counts across years (stations with >= 50 Surface rows):")
vc = surf["station_clean"].value_counts()
print(vc[vc >= 50].to_dict())

print("\nSURFACE-ONLY cross-check: Chl-a risk vs Particulate Microcystin (> 1 ug/L):")
pm_raw = surf_valid["particulate_microcystin"].astype(str).str.strip()
pm_gt1 = pd.to_numeric(pm_raw.replace({"<0.1": "0.05"}), errors="coerce") > 1.0
pm_avail = pm_raw.notna() & (pm_raw != "nan")
chk = surf_valid[pm_avail].assign(mc_gt1=pm_gt1[pm_avail])
print(pd.crosstab(chk["risk"], chk["mc_gt1"], margins=True))
