"""Module 2 FastAPI router: HAB risk prediction, rolling forecasting, CSV import & trends."""

from __future__ import annotations

import csv
import io
import json
import math
import re
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import UPLOADS_DIR
from app.database import get_db
from app.models import HABPrediction, WaterQualityReading
from app.schemas import (
    ActualObservationOut,
    CSVUploadErrorSample,
    CSVUploadResponse,
    HABForecastHistoryPoint,
    HABForecastRequest,
    HABForecastResponse,
    HABHistoryItemOut,
    HABHistoryResponse,
    HABPredictRequest,
    HABPredictResponse,
    StationSummaryOut,
    TrendPointOut,
    TrendsResponse,
)
from app.services.hab_inference import (
    InvalidInputError,
    ModelNotReadyError,
    compute_molar_din_srp,
    forecast_next_chla,
    predict_hab_risk,
)
from app.services.hab_service import (
    HAB_CLASSIFIER_METRICS_FILE,
    HAB_FORECASTER_METRICS_FILE,
    _read_json_if_exists,
)

router = APIRouter(prefix="/api/hab", tags=["Module 2 — HAB Forecasting"])

CORE_REQUIRED = [
    "ctd_temp",
    "ctd_dissolved_oxygen",
    "nitrate_nitrite",
    "soluble_reactive_p",
]
ENRICHED_REQUIRED = [
    "ctd_temp",
    "ctd_dissolved_oxygen",
    "nitrate_nitrite",
    "soluble_reactive_p",
    "total_p",
    "ammonia",
    "ctd_specific_conductivity",
    "turbidity",
    "secchi_depth",
]

MAX_CSV_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_GAP_DAYS = 35

# Canonical & legacy NOAA header mapping for flexible CSV uploads
CSV_HEADER_ALIASES: dict[str, str] = {
    "date": "recorded_date",
    "recorded_date": "recorded_date",
    "sample_date": "recorded_date",
    "site": "station_id",
    "station": "station_id",
    "station_name": "station_id",
    "station_id": "station_id",
    "sample depth (category)": "depth_category",
    "sample_depth_category": "depth_category",
    "depth_category": "depth_category",
    "ctd temperature (°c)": "temperature_c",
    "ctd_temp": "temperature_c",
    "temperature_c": "temperature_c",
    "temperature": "temperature_c",
    "ctd dissolved oxygen (mg/l)": "dissolved_oxygen",
    "ctd_dissolved_oxygen": "dissolved_oxygen",
    "dissolved_oxygen": "dissolved_oxygen",
    "nitrate + nitrite (mg n/l)": "nitrate",
    "nitrate_nitrite": "nitrate",
    "nitrate": "nitrate",
    "soluble reactive phosphorus (µg p/l)": "phosphate",
    "soluble_reactive_p": "phosphate",
    "phosphate": "phosphate",
    "srp": "phosphate",
    "total phosphorus (µg p/l)": "total_p",
    "total_p": "total_p",
    "ammonia (µg n/l)": "ammonia",
    "ammonia": "ammonia",
    "ctd specific conductivity (µs/cm)": "specific_conductivity",
    "ctd_specific_conductivity": "specific_conductivity",
    "specific_conductivity": "specific_conductivity",
    "turbidity (ntu)": "turbidity",
    "turbidity": "turbidity",
    "secchi depth (m)": "secchi_depth",
    "secchi_depth": "secchi_depth",
    "extracted chlorophyll a (µg/l)": "chlorophyll_a",
    "extracted_chla": "chlorophyll_a",
    "chlorophyll_a": "chlorophyll_a",
    "chla": "chlorophyll_a",
    "ph": "ph",
}

NUMERIC_LIMITS: dict[str, tuple[float, float]] = {
    "temperature_c": (-2.0, 45.0),
    "ph": (0.0, 14.0),
    "dissolved_oxygen": (0.0, 25.0),
    "nitrate": (0.0, 50.0),
    "phosphate": (0.0, 2000.0),
    "total_p": (0.0, 10000.0),
    "ammonia": (0.0, 10000.0),
    "specific_conductivity": (0.0, 5000.0),
    "turbidity": (0.0, 5000.0),
    "secchi_depth": (0.0, 30.0),
    "chlorophyll_a": (0.0, 200000.0),
}

LT_PATTERN = re.compile(r"^<\s*(\d+(?:\.\d+)?)$")
NUM_PATTERN = re.compile(r"^-?\d+(?:\.\d+)?$")


def _chla_to_proxy_risk(chla: float | None) -> str | None:
    if chla is None:
        return None
    if chla < 12.0:
        return "Low"
    if chla < 50.0:
        return "Moderate"
    return "High"


def _parse_csv_float(raw: str | None, field: str) -> tuple[float | None, str | None, str | None]:
    """Parse numeric cell from uploaded CSV without inventing detection limits.

    Returns: (value, warning_msg, error_msg)
    """
    if raw is None:
        return (None, None, None)
    s = str(raw).strip()
    if s == "" or s.lower() in {"nan", "na", "n/a", "nd", "n/d", "."}:
        return (None, None, None)
    if s.lower() == "bdl":
        return (None, f"{field}: generic 'bdl' preserved as missing", None)
    lt_m = LT_PATTERN.match(s)
    if lt_m:
        dl = float(lt_m.group(1))
        val = dl / 2.0
        return (val, f"{field}: '<{dl}' substituted with DL/2={val}", None)
    if not NUM_PATTERN.match(s):
        return (None, None, f"Invalid numeric value for '{field}': {s!r}")
    val = float(s)
    if math.isnan(val) or math.isinf(val):
        return (None, None, f"Non-finite value for '{field}': {s!r}")
    lo, hi = NUMERIC_LIMITS[field]
    if not (lo <= val <= hi):
        return (None, None, f"'{field}'={val} outside valid range [{lo}, {hi}]")
    return (val, None, None)


def _safe_filename(name: str) -> str:
    base = Path(name).name
    return re.sub(r"[^A-Za-z0-9._-]+", "_", base)[:80] or "upload.csv"


@router.post("/predict", response_model=HABPredictResponse, summary="Predict HAB biomass-proxy risk")
def predict_hab(payload: HABPredictRequest, db: Session = Depends(get_db)) -> HABPredictResponse:
    """Classify current Surface water-quality conditions into Low / Moderate / High biomass proxy risk.

    Never silently manufactures missing inputs:
    - Uses `hab_classifier_best.joblib` (C_enriched) when all 9 raw inputs (+ SRP > 0) are supplied.
    - Uses `hab_classifier_core.joblib` (A_core fallback) only when explicitly selected or in `auto`
      mode when all 4 core inputs are supplied, clearly flagging `used_fallback=True`.
    """
    raw_inputs = {
        "ctd_temp": payload.ctd_temp,
        "ctd_dissolved_oxygen": payload.ctd_dissolved_oxygen,
        "nitrate_nitrite": payload.nitrate_nitrite,
        "soluble_reactive_p": payload.soluble_reactive_p,
        "total_p": payload.total_p,
        "ammonia": payload.ammonia,
        "ctd_specific_conductivity": payload.ctd_specific_conductivity,
        "turbidity": payload.turbidity,
        "secchi_depth": payload.secchi_depth,
    }

    missing_enriched = [k for k in ENRICHED_REQUIRED if raw_inputs[k] is None]
    missing_core = [k for k in CORE_REQUIRED if raw_inputs[k] is None]

    # Decide model honestly without silent imputation
    use_fallback = False
    fallback_reason: str | None = None

    if payload.model_mode == "best":
        if missing_enriched:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Best enriched model (C_enriched) requires all 9 inputs. "
                    f"Missing: {', '.join(missing_enriched)}. "
                    "Supply all fields or switch model_mode to 'core' / 'auto'."
                ),
            )
        if payload.soluble_reactive_p is not None and payload.soluble_reactive_p <= 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="soluble_reactive_p must be > 0 µg P/L to compute molar DIN:SRP ratio for C_enriched.",
            )
    elif payload.model_mode == "core":
        if missing_core:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Core fallback model (A_core) requires all 4 core inputs. "
                    f"Missing: {', '.join(missing_core)}."
                ),
            )
        use_fallback = True
        fallback_reason = "Caller explicitly selected the 4-feature A_core fallback model."
    else:  # auto
        if not missing_enriched and (payload.soluble_reactive_p or 0) > 0:
            use_fallback = False
        elif not missing_core:
            use_fallback = True
            if missing_enriched:
                fallback_reason = (
                    f"Missing enriched features ({', '.join(missing_enriched)}); "
                    "used verified 4-feature A_core fallback model instead."
                )
            else:
                fallback_reason = (
                    "soluble_reactive_p was 0 (molar DIN:SRP undefined); "
                    "used verified 4-feature A_core fallback model instead."
                )
        else:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Insufficient inputs: missing core required features {', '.join(missing_core)}. "
                    "At minimum, provide ctd_temp, ctd_dissolved_oxygen, nitrate_nitrite, and soluble_reactive_p."
                ),
            )

    din_srp = compute_molar_din_srp(
        payload.nitrate_nitrite, payload.ammonia, payload.soluble_reactive_p
    )
    feature_dict = dict(raw_inputs)
    if not use_fallback:
        feature_dict["molar_din_srp_ratio"] = din_srp

    try:
        result = predict_hab_risk(feature_dict, use_core_fallback=use_fallback)
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except InvalidInputError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    metrics_meta = _read_json_if_exists(HAB_CLASSIFIER_METRICS_FILE) or {}
    limitations = metrics_meta.get(
        "limitations",
        [
            "Predicts project-defined chlorophyll-a biomass proxy tiers, not confirmed toxic blooms.",
            "pH is absent from the NOAA GLERL/CIGLR discrete training archive (2012–2022).",
        ],
    )

    # Persist real prediction & reading to SQLite
    saved = False
    pred_id: int | None = None
    station_clean = payload.station_id.strip() if payload.station_id else None

    reading: WaterQualityReading | None = None
    if station_clean and payload.recorded_date:
        reading = db.scalar(
            select(WaterQualityReading).where(
                WaterQualityReading.station_id == station_clean,
                WaterQualityReading.recorded_date == payload.recorded_date,
                WaterQualityReading.depth_category == "Surface",
            )
        )

    if reading is None:
        reading = WaterQualityReading(
            station_id=station_clean,
            recorded_date=payload.recorded_date,
            depth_category="Surface",
            source="manual_predict",
            temperature_c=payload.ctd_temp,
            dissolved_oxygen=payload.ctd_dissolved_oxygen,
            nitrate=payload.nitrate_nitrite,
            phosphate=payload.soluble_reactive_p,
            total_p=payload.total_p,
            ammonia=payload.ammonia,
            specific_conductivity=payload.ctd_specific_conductivity,
            turbidity=payload.turbidity,
            secchi_depth=payload.secchi_depth,
            np_ratio=din_srp,
        )
        db.add(reading)
        db.flush()

    pred_row = HABPrediction(
        reading_id=reading.id,
        mode="risk_assessment",
        risk_level=result["risk_level"],
        risk_probabilities_json=json.dumps(result["probabilities"]),
        predicted_chlorophyll_a=None,
        horizon_note="concurrent_surface_proxy",
        top_factors_json=json.dumps(
            {
                "feature_set": result["feature_set"],
                "used_fallback": use_fallback,
                "fallback_reason": fallback_reason,
            }
        ),
        model_version=f"{result['model_name']} ({result['artifact_file']})",
    )
    db.add(pred_row)
    db.commit()
    db.refresh(pred_row)
    pred_id = pred_row.id
    saved = True

    return HABPredictResponse(
        prediction_id=pred_id,
        risk_level=result["risk_level"],
        probabilities=result["probabilities"],
        confidence=result["confidence"],
        model_name=result["model_name"],
        feature_set=result["feature_set"],
        artifact_file=result["artifact_file"],
        used_fallback=use_fallback,
        fallback_reason=fallback_reason,
        computed_molar_din_srp_ratio=round(din_srp, 4) if din_srp is not None else None,
        disclaimer=(
            "Estimated chlorophyll-a biomass-proxy risk (Low <12, Moderate 12–<50, High >=50 µg/L) "
            "from abiotic water-quality features — NOT confirmation of cyanotoxins or harmful blooms."
        ),
        limitations=limitations,
        saved_to_history=saved,
    )


@router.post("/forecast", response_model=HABForecastResponse, summary="Rolling 1-step-ahead Chl-a forecast")
def forecast_hab(payload: HABForecastRequest, db: Session = Depends(get_db)) -> HABForecastResponse:
    """Forecast next-visit Surface chlorophyll-a (µg/L) for a specific monitoring station.

    Strict temporal & seasonal-gap rules:
    - Fetches historical Surface observations for `station_id` strictly `<= origin_date`.
    - Requires an origin reading with valid `chlorophyll_a` AND at least 1 prior valid reading
      within 35 days (rejects isolated single measurements and cross-winter gaps).
    - If a future reading exists in SQLite within 35 days after `origin_date`, it is returned
      STRICTLY as post-hoc comparison (`actual_next_observation`) — never passed to the model.
    """
    station = payload.station_id.strip()

    stmt = (
        select(WaterQualityReading)
        .where(
            WaterQualityReading.station_id == station,
            WaterQualityReading.depth_category == "Surface",
            WaterQualityReading.recorded_date.is_not(None),
        )
        .order_by(WaterQualityReading.recorded_date.asc())
    )
    all_rows = list(db.scalars(stmt).all())
    if not all_rows:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No historical Surface readings found for station '{station}'. Import CSV data first.",
        )

    # Determine origin row (default: latest valid row with a <=35d predecessor)
    origin_row: WaterQualityReading | None = None
    origin_idx: int = -1

    if payload.origin_date is None:
        for i in range(len(all_rows) - 1, 0, -1):
            cur = all_rows[i]
            prev = all_rows[i - 1]
            if (
                cur.chlorophyll_a is not None
                and prev.chlorophyll_a is not None
                and cur.recorded_date is not None
                and prev.recorded_date is not None
                and 0 < (cur.recorded_date - prev.recorded_date).days <= MAX_GAP_DAYS
            ):
                origin_row = cur
                origin_idx = i
                break
        if origin_row is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Station '{station}' does not have two valid chlorophyll-a measurements "
                    f"within {MAX_GAP_DAYS} days of each other to build required lag features."
                ),
            )
    else:
        for i, row in enumerate(all_rows):
            if row.recorded_date == payload.origin_date:
                origin_row = row
                origin_idx = i
                break
        if origin_row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No Surface observation found for station '{station}' on {payload.origin_date}.",
            )
        if origin_row.chlorophyll_a is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Origin reading for station '{station}' on {payload.origin_date} "
                    "is missing chlorophyll_a and cannot anchor a forecast."
                ),
            )

    assert origin_row.recorded_date is not None

    # Build strict past-only lag chain (<= origin_idx, resetting across > 35-day gaps)
    lag1_row: WaterQualityReading | None = None
    lag2_row: WaterQualityReading | None = None

    if origin_idx >= 1:
        cand1 = all_rows[origin_idx - 1]
        if cand1.recorded_date is not None:
            gap1 = (origin_row.recorded_date - cand1.recorded_date).days
            if 0 < gap1 <= MAX_GAP_DAYS and cand1.chlorophyll_a is not None:
                lag1_row = cand1
                if origin_idx >= 2:
                    cand2 = all_rows[origin_idx - 2]
                    if cand2.recorded_date is not None:
                        gap2 = (cand1.recorded_date - cand2.recorded_date).days
                        if 0 < gap2 <= MAX_GAP_DAYS and cand2.chlorophyll_a is not None:
                            lag2_row = cand2

    if lag1_row is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Insufficient recent history for station '{station}' at {origin_row.recorded_date}: "
                f"at least 1 prior valid chlorophyll-a measurement within {MAX_GAP_DAYS} days is required "
                "(a single isolated reading cannot satisfy the lag-feature forecaster)."
            ),
        )

    origin_features = {
        "ctd_temp": origin_row.temperature_c,
        "ctd_dissolved_oxygen": origin_row.dissolved_oxygen,
        "nitrate_nitrite": origin_row.nitrate,
        "soluble_reactive_p": origin_row.phosphate,
        "total_p": origin_row.total_p,
        "ammonia": origin_row.ammonia,
        "turbidity": origin_row.turbidity,
        "secchi_depth": origin_row.secchi_depth,
        "ctd_specific_conductivity": origin_row.specific_conductivity,
        "molar_din_srp_ratio": origin_row.np_ratio,
    }

    try:
        result = forecast_next_chla(
            chla_t=origin_row.chlorophyll_a,
            horizon_days=payload.horizon_days,
            chla_lag1=lag1_row.chlorophyll_a,
            chla_lag2=lag2_row.chlorophyll_a if lag2_row else None,
            origin_features=origin_features,
            origin_month=origin_row.recorded_date.month,
        )
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except InvalidInputError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    # Post-hoc actual next reading (STRICTLY after model prediction, for display/validation only!)
    actual_next: ActualObservationOut | None = None
    if origin_idx + 1 < len(all_rows):
        nxt = all_rows[origin_idx + 1]
        if nxt.recorded_date is not None and nxt.chlorophyll_a is not None:
            actual_gap = (nxt.recorded_date - origin_row.recorded_date).days
            if 0 < actual_gap <= MAX_GAP_DAYS:
                actual_risk = _chla_to_proxy_risk(nxt.chlorophyll_a) or "Low"
                actual_next = ActualObservationOut(
                    recorded_date=nxt.recorded_date,
                    chlorophyll_a_ug_L=round(float(nxt.chlorophyll_a), 2),
                    risk_level=actual_risk,  # type: ignore[arg-type]
                    actual_gap_days=actual_gap,
                    error_ug_L=round(
                        float(result["predicted_chlorophyll_a_ug_L"] - nxt.chlorophyll_a), 2
                    ),
                )

    history_used: list[HABForecastHistoryPoint] = []
    if lag2_row and lag2_row.recorded_date:
        history_used.append(
            HABForecastHistoryPoint(
                recorded_date=lag2_row.recorded_date,
                chlorophyll_a_ug_L=round(float(lag2_row.chlorophyll_a), 2)
                if lag2_row.chlorophyll_a is not None
                else None,
                role="lag2",
            )
        )
    if lag1_row.recorded_date:
        history_used.append(
            HABForecastHistoryPoint(
                recorded_date=lag1_row.recorded_date,
                chlorophyll_a_ug_L=round(float(lag1_row.chlorophyll_a), 2)
                if lag1_row.chlorophyll_a is not None
                else None,
                role="lag1",
            )
        )
    history_used.append(
        HABForecastHistoryPoint(
            recorded_date=origin_row.recorded_date,
            chlorophyll_a_ug_L=round(float(origin_row.chlorophyll_a), 2),
            role="origin",
        )
    )

    fc_meta = _read_json_if_exists(HAB_FORECASTER_METRICS_FILE) or {}
    limitations = fc_meta.get(
        "limitations",
        [
            "Predicts next station sampling visit (typical ~7 days; max 35 days).",
            "Does not forecast across winter off-season breaks (> 35 days).",
        ],
    )

    est_target_date = origin_row.recorded_date + timedelta(days=payload.horizon_days)

    pred_row = HABPrediction(
        reading_id=origin_row.id,
        mode="forecast",
        risk_level=result["derived_risk_level"],
        risk_probabilities_json=json.dumps({}),
        predicted_chlorophyll_a=result["predicted_chlorophyll_a_ug_L"],
        horizon_note=f"+{payload.horizon_days}d (est. {est_target_date.isoformat()})",
        top_factors_json=json.dumps(
            {
                "station_id": station,
                "origin_date": origin_row.recorded_date.isoformat(),
                "persistence_baseline_ug_L": result["persistence_baseline_ug_L"],
                "used_lag2": lag2_row is not None,
            }
        ),
        model_version=f"{result['model_name']} ({result['artifact_file']})",
    )
    db.add(pred_row)
    db.commit()
    db.refresh(pred_row)

    return HABForecastResponse(
        prediction_id=pred_row.id,
        station_id=station,
        origin_date=origin_row.recorded_date,
        estimated_target_date=est_target_date,
        horizon_days=payload.horizon_days,
        predicted_chlorophyll_a_ug_L=result["predicted_chlorophyll_a_ug_L"],
        derived_risk_level=result["derived_risk_level"],
        persistence_baseline_ug_L=result["persistence_baseline_ug_L"],
        model_name=result["model_name"],
        best_overall_including_persistence=result.get("best_overall_including_persistence"),
        artifact_file=result["artifact_file"],
        history_points_used=history_used,
        actual_next_observation=actual_next,
        note=result["note"],
        limitations=limitations,
        saved_to_history=True,
    )


@router.post("/upload-csv", response_model=CSVUploadResponse, summary="Import validated water-quality CSV")
async def upload_csv(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> CSVUploadResponse:
    """Validate, preserve original upload, deduplicate, and store water-quality CSV rows in SQLite."""
    orig_name = file.filename or "upload.csv"
    if not orig_name.lower().endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file type. Only .csv files are accepted.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded CSV file is empty.")
    if len(raw_bytes) > MAX_CSV_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File too large ({len(raw_bytes)} bytes). Max allowed size is {MAX_CSV_BYTES // (1024 * 1024)} MB.",
        )

    decoded: str | None = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            decoded = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if decoded is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unable to decode CSV file encoding (expected UTF-8 or Windows-1252).",
        )

    # Preserve original upload file unmodified (never touches backend/data/raw/)
    uploads_dir = UPLOADS_DIR / "csv_imports"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    batch_id = f"csv_{ts}_{uuid.uuid4().hex[:6]}"
    saved_name = f"{batch_id}_{_safe_filename(orig_name)}"
    saved_path = uploads_dir / saved_name
    saved_path.write_bytes(raw_bytes)

    reader = csv.DictReader(io.StringIO(decoded))
    if not reader.fieldnames:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="CSV file is missing a header row.")

    col_map: dict[str, str] = {}
    for hdr in reader.fieldnames:
        key = hdr.strip().lower()
        if key in CSV_HEADER_ALIASES:
            col_map[hdr] = CSV_HEADER_ALIASES[key]

    canonical_present = set(col_map.values())
    missing_id_cols = {"recorded_date", "station_id"} - canonical_present
    if missing_id_cols:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"CSV is missing required identifier column(s): {', '.join(sorted(missing_id_cols))}. "
                "Accepted names include 'date'/'recorded_date' and 'station_id'/'station_name'/'Site'."
            ),
        )
    measurement_cols = canonical_present & set(NUMERIC_LIMITS.keys())
    if not measurement_cols:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="CSV does not contain any recognized water-quality measurement columns.",
        )

    # Existing unique keys from SQLite for fast duplicate check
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
    seen_in_file: set[tuple[str, date, str]] = set()

    total_rows = 0
    imported_rows = 0
    duplicate_rows = 0
    rejected_rows = 0
    warnings: list[str] = []
    errors_sample: list[CSVUploadErrorSample] = []

    def _add_error(row_num: int, reason: str) -> None:
        if len(errors_sample) < 25:
            errors_sample.append(CSVUploadErrorSample(row_number=row_num, reason=reason))

    for row_idx, raw_row in enumerate(reader, start=2):
        total_rows += 1
        mapped: dict[str, str | None] = {}
        for orig_h, canon_h in col_map.items():
            # Prefer non-empty value if multiple aliases map to same column
            val = raw_row.get(orig_h)
            if canon_h not in mapped or (mapped[canon_h] in (None, "") and val not in (None, "")):
                mapped[canon_h] = val

        # Validate date
        raw_date = (mapped.get("recorded_date") or "").strip()
        if not raw_date:
            rejected_rows += 1
            _add_error(row_idx, "Missing recorded_date.")
            continue
        parsed_dt = pd.to_datetime(raw_date, errors="coerce")
        if pd.isna(parsed_dt):
            rejected_rows += 1
            _add_error(row_idx, f"Invalid date value: {raw_date!r}")
            continue
        rec_date = parsed_dt.date()

        # Validate station
        station_val = (mapped.get("station_id") or "").strip()
        if not station_val:
            rejected_rows += 1
            _add_error(row_idx, "Missing station identifier.")
            continue

        depth_cat = (mapped.get("depth_category") or "Surface").strip().title() or "Surface"
        key = (station_val, rec_date, depth_cat)
        if key in existing_keys or key in seen_in_file:
            duplicate_rows += 1
            continue

        # Parse numeric measurements
        parsed_nums: dict[str, float | None] = {}
        row_err: str | None = None
        for num_field in NUMERIC_LIMITS:
            val, warn_msg, err_msg = _parse_csv_float(mapped.get(num_field), num_field)
            if err_msg:
                row_err = err_msg
                break
            if warn_msg and len(warnings) < 20:
                warnings.append(f"Row {row_idx}: {warn_msg}")
            parsed_nums[num_field] = val

        if row_err:
            rejected_rows += 1
            _add_error(row_idx, row_err)
            continue

        din_srp = compute_molar_din_srp(
            parsed_nums.get("nitrate"),
            parsed_nums.get("ammonia"),
            parsed_nums.get("phosphate"),
        )

        db.add(
            WaterQualityReading(
                station_id=station_val,
                recorded_date=rec_date,
                depth_category=depth_cat,
                source="csv_import",
                import_batch=batch_id,
                temperature_c=parsed_nums.get("temperature_c"),
                ph=parsed_nums.get("ph"),
                dissolved_oxygen=parsed_nums.get("dissolved_oxygen"),
                nitrate=parsed_nums.get("nitrate"),
                phosphate=parsed_nums.get("phosphate"),
                total_p=parsed_nums.get("total_p"),
                ammonia=parsed_nums.get("ammonia"),
                specific_conductivity=parsed_nums.get("specific_conductivity"),
                turbidity=parsed_nums.get("turbidity"),
                secchi_depth=parsed_nums.get("secchi_depth"),
                chlorophyll_a=parsed_nums.get("chlorophyll_a"),
                np_ratio=din_srp,
            )
        )
        seen_in_file.add(key)
        imported_rows += 1

    db.commit()

    return CSVUploadResponse(
        filename=orig_name,
        batch_id=batch_id,
        saved_upload_path=f"uploads/csv_imports/{saved_name}",
        total_rows=total_rows,
        imported_rows=imported_rows,
        duplicate_rows=duplicate_rows,
        rejected_rows=rejected_rows,
        warnings=warnings,
        errors_sample=errors_sample,
    )


@router.get("/stations", response_model=list[StationSummaryOut], summary="List stations in SQLite")
def list_stations(
    depth_category: str = Query(default="Surface"),
    db: Session = Depends(get_db),
) -> list[StationSummaryOut]:
    """Return all distinct stations with observation counts and forecast-eligible origins."""
    rows = list(
        db.scalars(
            select(WaterQualityReading)
            .where(
                WaterQualityReading.station_id.is_not(None),
                WaterQualityReading.recorded_date.is_not(None),
                WaterQualityReading.depth_category == depth_category,
            )
            .order_by(WaterQualityReading.station_id.asc(), WaterQualityReading.recorded_date.asc())
        ).all()
    )

    by_station: dict[str, list[WaterQualityReading]] = {}
    for r in rows:
        assert r.station_id is not None
        by_station.setdefault(r.station_id, []).append(r)

    summaries: list[StationSummaryOut] = []
    for st, items in by_station.items():
        dates = [x.recorded_date for x in items if x.recorded_date is not None]
        chla_valid = [x for x in items if x.chlorophyll_a is not None and x.recorded_date is not None]
        eligible = 0
        for i in range(1, len(items)):
            cur, prev = items[i], items[i - 1]
            if (
                cur.chlorophyll_a is not None
                and prev.chlorophyll_a is not None
                and cur.recorded_date is not None
                and prev.recorded_date is not None
                and 0 < (cur.recorded_date - prev.recorded_date).days <= MAX_GAP_DAYS
            ):
                eligible += 1
        summaries.append(
            StationSummaryOut(
                station_id=st,
                reading_count=len(items),
                chla_valid_count=len(chla_valid),
                min_date=min(dates) if dates else None,
                max_date=max(dates) if dates else None,
                forecast_eligible_origins=eligible,
            )
        )

    summaries.sort(key=lambda s: (-s.reading_count, s.station_id))
    return summaries


@router.get("/trends", response_model=TrendsResponse, summary="Chronological water-quality trends")
def get_trends(
    station_id: str | None = Query(default=None),
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    depth_category: str = Query(default="Surface"),
    limit: int = Query(default=500, ge=1, le=2500),
    db: Session = Depends(get_db),
) -> TrendsResponse:
    """Return chronological station measurements preserving missing values as null."""
    stmt = select(WaterQualityReading).where(
        WaterQualityReading.recorded_date.is_not(None),
        WaterQualityReading.station_id.is_not(None),
        WaterQualityReading.depth_category == depth_category,
    )
    if station_id:
        stmt = stmt.where(WaterQualityReading.station_id == station_id.strip())
    if start_date:
        stmt = stmt.where(WaterQualityReading.recorded_date >= start_date)
    if end_date:
        stmt = stmt.where(WaterQualityReading.recorded_date <= end_date)

    stmt = stmt.order_by(WaterQualityReading.recorded_date.asc(), WaterQualityReading.station_id.asc()).limit(limit)
    rows = list(db.scalars(stmt).all())

    points = [
        TrendPointOut(
            recorded_date=r.recorded_date,  # type: ignore[arg-type]
            station_id=r.station_id or "",
            depth_category=r.depth_category,
            source=r.source,
            temperature_c=r.temperature_c,
            dissolved_oxygen=r.dissolved_oxygen,
            nitrate=r.nitrate,
            phosphate=r.phosphate,
            total_p=r.total_p,
            ammonia=r.ammonia,
            specific_conductivity=r.specific_conductivity,
            turbidity=r.turbidity,
            secchi_depth=r.secchi_depth,
            chlorophyll_a=r.chlorophyll_a,
            np_ratio=round(r.np_ratio, 4) if r.np_ratio is not None else None,
            proxy_risk=_chla_to_proxy_risk(r.chlorophyll_a),  # type: ignore[arg-type]
        )
        for r in rows
    ]

    chla_vals = pd.Series([p.chlorophyll_a for p in points], dtype="float64").dropna()
    summary: dict[str, Any] = {
        "chla_valid_count": int(len(chla_vals)),
        "chla_mean": round(float(chla_vals.mean()), 2) if len(chla_vals) else None,
        "chla_median": round(float(chla_vals.median()), 2) if len(chla_vals) else None,
        "chla_max": round(float(chla_vals.max()), 2) if len(chla_vals) else None,
        "risk_counts": {
            "Low": sum(1 for p in points if p.proxy_risk == "Low"),
            "Moderate": sum(1 for p in points if p.proxy_risk == "Moderate"),
            "High": sum(1 for p in points if p.proxy_risk == "High"),
        },
    }

    return TrendsResponse(
        station_id=station_id,
        depth_category=depth_category,
        total_points=len(points),
        points=points,
        summary=summary,
    )


@router.get("/history", response_model=HABHistoryResponse, summary="Stored HAB prediction history")
def get_hab_history(
    limit: int = Query(default=50, ge=1, le=200),
    mode: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> HABHistoryResponse:
    """Return real HAB predictions stored in SQLite (newest first)."""
    stmt = (
        select(HABPrediction, WaterQualityReading)
        .join(WaterQualityReading, HABPrediction.reading_id == WaterQualityReading.id)
        .order_by(HABPrediction.created_at.desc(), HABPrediction.id.desc())
        .limit(limit)
    )
    if mode:
        stmt = stmt.where(HABPrediction.mode == mode)

    pairs = db.execute(stmt).all()
    items = [
        HABHistoryItemOut(
            id=pred.id,
            created_at=pred.created_at,
            mode=pred.mode,
            risk_level=pred.risk_level,
            probabilities=json.loads(pred.risk_probabilities_json or "{}"),
            predicted_chlorophyll_a=pred.predicted_chlorophyll_a,
            horizon_note=pred.horizon_note,
            model_version=pred.model_version,
            station_id=rd.station_id,
            recorded_date=rd.recorded_date,
            temperature_c=rd.temperature_c,
            dissolved_oxygen=rd.dissolved_oxygen,
            nitrate=rd.nitrate,
            phosphate=rd.phosphate,
            chlorophyll_a=rd.chlorophyll_a,
        )
        for pred, rd in pairs
    ]
    return HABHistoryResponse(total=len(items), items=items)
