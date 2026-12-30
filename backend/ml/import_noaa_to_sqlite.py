"""Idempotent loader importing verified cleaned NOAA Surface records into SQLite.

Preserves original raw archives under backend/data/raw/ and reads strictly from
backend/data/processed/noaa_lake_erie_surface_clean.csv. Never creates fake predictions.

Usage:
    python backend/ml/import_noaa_to_sqlite.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import select

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database import SessionLocal, init_db  # noqa: E402
from app.models import WaterQualityReading  # noqa: E402


def _opt_float(val: object) -> float | None:
    if val is None or pd.isna(val):
        return None
    return float(val)


def main() -> None:
    init_db()
    csv_path = BACKEND_DIR / "data" / "processed" / "noaa_lake_erie_surface_clean.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Cleaned CSV not found: {csv_path}. Run clean_data.py first.")

    df = pd.read_csv(csv_path, low_memory=False)
    df["recorded_date"] = pd.to_datetime(df["date"], errors="coerce").dt.date

    imported = 0
    skipped = 0

    with SessionLocal() as db:
        existing_keys = {
            (r[0], r[1], r[2])
            for r in db.execute(
                select(
                    WaterQualityReading.station_id,
                    WaterQualityReading.recorded_date,
                    WaterQualityReading.depth_category,
                )
            ).all()
            if r[0] is not None and r[1] is not None
        }

        for _, row in df.iterrows():
            st = str(row["station_name"]).strip()
            rec_date = row["recorded_date"]
            if not st or pd.isna(rec_date):
                skipped += 1
                continue
            key = (st, rec_date, "Surface")
            if key in existing_keys:
                skipped += 1
                continue

            db.add(
                WaterQualityReading(
                    station_id=st,
                    recorded_date=rec_date,
                    depth_category="Surface",
                    source="noaa_surface_archive",
                    import_batch="noaa_2012_2022_clean",
                    temperature_c=_opt_float(row.get("ctd_temp")),
                    ph=None,  # Absent in official NOAA discrete field-sampling CSVs
                    dissolved_oxygen=_opt_float(row.get("ctd_dissolved_oxygen")),
                    nitrate=_opt_float(row.get("nitrate_nitrite")),
                    phosphate=_opt_float(row.get("soluble_reactive_p")),
                    total_p=_opt_float(row.get("total_p")),
                    ammonia=_opt_float(row.get("ammonia")),
                    specific_conductivity=_opt_float(row.get("ctd_specific_conductivity")),
                    turbidity=_opt_float(row.get("turbidity")),
                    secchi_depth=_opt_float(row.get("secchi_depth")),
                    chlorophyll_a=_opt_float(row.get("extracted_chla")),
                    np_ratio=_opt_float(row.get("molar_din_srp_ratio")),
                )
            )
            existing_keys.add(key)
            imported += 1

        db.commit()

    print(f"NOAA Surface import complete: imported={imported}, skipped_duplicates_or_invalid={skipped}")


if __name__ == "__main__":
    main()
