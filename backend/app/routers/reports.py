"""Phase 6 downloadable scientific report export endpoints (CSV & JSON)."""

from __future__ import annotations

import csv
import io
import json
from datetime import date, datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Classification, HABPrediction, WaterQualityReading
from app.services.hab_service import load_all_model_metrics

router = APIRouter(prefix="/api/reports", tags=["Reports & Exports"])

PHYTO_LIMITATION = (
    "Mixed genus/species classification across 20 Bloombio taxa (15 genera, 5 species; "
    "Microcystis absent). Unknown-taxa screening uses neg_norm_entropy (threshold 0.9124) "
    "calibrated on held-out Bloombio taxa — NOT universal unknown-species detection."
)
HAB_CLASSIFIER_LIMITATION = (
    "Predicts project-defined chlorophyll-a biomass-proxy tiers (<12, 12-<50, >=50 ug/L), "
    "NOT confirmed toxic blooms or exact WHO recreational thresholds. pH absent in NOAA archive."
)
HAB_FORECAST_LIMITATION = (
    "Rolling one-step-ahead station forecast using historical observations strictly <= origin date "
    "(lag chain resets across gaps >35 days). Retrospective actuals, when present, are post-hoc "
    "evaluation only and were NOT available at forecast time."
)


def _csv_response(filename: str, headers: list[str], rows: list[list[Any]]) -> Response:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    writer.writerows(rows)
    return Response(
        content=buf.getvalue().encode("utf-8-sig"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/classifications.csv", summary="Download Module 1 classification history CSV")
def export_classifications_csv(
    uncertain_only: bool = Query(default=False),
    db: Session = Depends(get_db),
) -> Response:
    stmt = select(Classification).order_by(Classification.id.desc())
    if uncertain_only:
        stmt = stmt.where(Classification.is_uncertain.is_(True))
    rows_db = db.scalars(stmt).all()

    headers = [
        "id",
        "created_at_utc",
        "filename",
        "display_label",
        "top_known_taxon",
        "ecological_group",
        "top1_softmax_probability",
        "is_uncertain_ood_rejected",
        "top3_probabilities_json",
        "model_version",
        "limitations",
    ]
    rows = [
        [
            r.id,
            r.created_at.isoformat() if r.created_at else "",
            r.filename,
            "Uncertain / Review Manually" if r.is_uncertain else r.predicted_species,
            r.predicted_species,
            r.ecological_group or "",
            round(r.confidence, 6),
            r.is_uncertain,
            r.top3_json,
            r.model_version,
            PHYTO_LIMITATION,
        ]
        for r in rows_db
    ]
    return _csv_response("phytoplankton_classification_report.csv", headers, rows)


@router.get("/hab-predictions.csv", summary="Download Module 2 HAB risk or forecast report CSV")
def export_hab_predictions_csv(
    mode: str | None = Query(default=None, pattern="^(risk_assessment|forecast)$"),
    db: Session = Depends(get_db),
) -> Response:
    stmt = (
        select(HABPrediction, WaterQualityReading)
        .join(WaterQualityReading, HABPrediction.reading_id == WaterQualityReading.id)
        .order_by(HABPrediction.id.desc())
    )
    if mode:
        stmt = stmt.where(HABPrediction.mode == mode)
    results = db.execute(stmt).all()

    headers = [
        "prediction_id",
        "created_at_utc",
        "mode",
        "station_id",
        "reference_or_origin_date",
        "biomass_proxy_risk_level",
        "predicted_chlorophyll_a_ug_L",
        "horizon_note",
        "probabilities_json",
        "model_version",
        "temperature_c",
        "dissolved_oxygen_mg_L",
        "nitrate_nitrite_mg_N_L",
        "srp_ug_P_L",
        "observed_chla_at_reference_ug_L",
        "limitations",
    ]
    rows = [
        [
            pred.id,
            pred.created_at.isoformat() if pred.created_at else "",
            pred.mode,
            reading.station_id or "",
            reading.recorded_date.isoformat() if reading.recorded_date else "",
            pred.risk_level,
            f"{pred.predicted_chlorophyll_a:.3f}" if pred.predicted_chlorophyll_a is not None else "",
            pred.horizon_note or "",
            pred.risk_probabilities_json,
            pred.model_version,
            reading.temperature_c if reading.temperature_c is not None else "",
            reading.dissolved_oxygen if reading.dissolved_oxygen is not None else "",
            reading.nitrate if reading.nitrate is not None else "",
            reading.phosphate if reading.phosphate is not None else "",
            reading.chlorophyll_a if reading.chlorophyll_a is not None else "",
            HAB_FORECAST_LIMITATION if pred.mode == "forecast" else HAB_CLASSIFIER_LIMITATION,
        ]
        for pred, reading in results
    ]
    fname = (
        "hab_forecast_report.csv"
        if mode == "forecast"
        else "hab_risk_assessment_report.csv"
        if mode == "risk_assessment"
        else "hab_predictions_report.csv"
    )
    return _csv_response(fname, headers, rows)


@router.get("/water-quality.csv", summary="Download historical water-quality summary CSV")
def export_water_quality_csv(
    station_id: str | None = Query(default=None),
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    depth_category: str = Query(default="Surface"),
    db: Session = Depends(get_db),
) -> Response:
    stmt = select(WaterQualityReading).where(
        WaterQualityReading.depth_category == depth_category
    )
    if station_id:
        stmt = stmt.where(WaterQualityReading.station_id == station_id)
    if start_date:
        stmt = stmt.where(WaterQualityReading.recorded_date >= start_date)
    if end_date:
        stmt = stmt.where(WaterQualityReading.recorded_date <= end_date)
    stmt = stmt.order_by(WaterQualityReading.recorded_date.asc(), WaterQualityReading.station_id.asc())
    readings = db.scalars(stmt).all()

    headers = [
        "id",
        "station_id",
        "recorded_date",
        "depth_category",
        "source",
        "temperature_c",
        "dissolved_oxygen_mg_L",
        "nitrate_nitrite_mg_N_L",
        "srp_ug_P_L",
        "total_p_ug_P_L",
        "ammonia_ug_N_L",
        "specific_conductivity_uS_cm",
        "turbidity_NTU",
        "secchi_depth_m",
        "molar_din_srp_ratio",
        "chlorophyll_a_ug_L",
        "project_proxy_risk_tier",
    ]

    def _tier(chla: float | None) -> str:
        if chla is None:
            return ""
        if chla < 12.0:
            return "Low"
        if chla < 50.0:
            return "Moderate"
        return "High"

    rows = [
        [
            r.id,
            r.station_id or "",
            r.recorded_date.isoformat() if r.recorded_date else "",
            r.depth_category,
            r.source,
            r.temperature_c if r.temperature_c is not None else "",
            r.dissolved_oxygen if r.dissolved_oxygen is not None else "",
            r.nitrate if r.nitrate is not None else "",
            r.phosphate if r.phosphate is not None else "",
            r.total_p if r.total_p is not None else "",
            r.ammonia if r.ammonia is not None else "",
            r.specific_conductivity if r.specific_conductivity is not None else "",
            r.turbidity if r.turbidity is not None else "",
            r.secchi_depth if r.secchi_depth is not None else "",
            r.np_ratio if r.np_ratio is not None else "",
            r.chlorophyll_a if r.chlorophyll_a is not None else "",
            _tier(r.chlorophyll_a),
        ]
        for r in readings
    ]
    suffix = f"_{station_id}" if station_id else "_all_stations"
    return _csv_response(f"water_quality_summary{suffix}.csv", headers, rows)


@router.get("/model-comparison.csv", summary="Download cross-module model performance comparison CSV")
def export_model_comparison_csv() -> Response:
    metrics = load_all_model_metrics()
    headers = [
        "module",
        "model_name",
        "feature_set_or_task",
        "split",
        "sample_count",
        "primary_metric_name",
        "primary_metric_value",
        "secondary_metric_name",
        "secondary_metric_value",
        "tertiary_metric_name",
        "tertiary_metric_value",
        "selected_artifact",
        "notes",
    ]
    rows: list[list[Any]] = []

    phyto = metrics.get("phytoplankton_classifier")
    if phyto:
        ts = phyto.get("training_summary") or {}
        pm = phyto.get("metrics") or {}
        for name, m in (ts.get("validation_comparison") or {}).items():
            rows.append([
                "Module 1 — Phytoplankton CNN",
                name,
                "20-class mixed genus/species",
                "validation",
                "",
                "macro_f1",
                m.get("val_macro_f1"),
                "top1_accuracy",
                m.get("val_accuracy"),
                "top3_accuracy",
                m.get("val_top3_accuracy"),
                "Best_model.keras" if name == pm.get("model_name") else "",
                f"Low-support (5) F1={m.get('val_low_support_5_macro_f1')}",
            ])
        rows.append([
            "Module 1 — Phytoplankton CNN",
            pm.get("model_name"),
            "20-class mixed genus/species",
            "test_held_out",
            pm.get("test_sample_count"),
            "macro_f1",
            pm.get("test_macro_f1"),
            "top1_accuracy",
            pm.get("test_top1_accuracy"),
            "top3_accuracy",
            pm.get("test_top3_accuracy"),
            "Best_model.keras",
            "OOD neg_norm_entropy threshold=0.9124; Test AUROC=0.9264",
        ])

    cls = metrics.get("hab_classifier")
    if cls:
        sel = cls.get("selected_model") or {}
        for row in cls.get("validation_comparison_all_9") or []:
            vm = row.get("val_metrics") or {}
            is_sel = row.get("feature_set") == sel.get("feature_set") and row.get("model") == sel.get("model_name")
            rows.append([
                "Module 2 — HAB Risk Classifier",
                row.get("model"),
                row.get("feature_set"),
                "validation_2019_2020",
                (cls.get("sample_counts") or {}).get("val_2019_2020"),
                "macro_f1",
                vm.get("macro_f1"),
                "accuracy",
                vm.get("accuracy"),
                "high_risk_recall",
                vm.get("high_risk_recall"),
                sel.get("artifact_file") if is_sel else "",
                "Chlorophyll-a proxy tiers (<12, 12-<50, >=50 ug/L)",
            ])
        tm = sel.get("test_metrics") or {}
        rows.append([
            "Module 2 — HAB Risk Classifier",
            sel.get("model_name"),
            sel.get("feature_set"),
            "test_2021_2022",
            tm.get("sample_count"),
            "macro_f1",
            tm.get("macro_f1"),
            "accuracy",
            tm.get("accuracy"),
            "high_risk_recall",
            tm.get("high_risk_recall"),
            sel.get("artifact_file"),
            "pH absent in NOAA archive; not confirmed toxic bloom",
        ])

    fc = metrics.get("hab_forecaster")
    if fc:
        saved = (fc.get("saved_ml_artifact") or {}).get("model_name")
        for name, m in (fc.get("test_metrics_2021_2022") or {}).items():
            rows.append([
                "Module 2 — Chl-a Forecaster",
                name,
                "rolling_one_step_ahead_max_35d_gap",
                "test_2021_2022",
                m.get("sample_count"),
                "ug_L_mae",
                (m.get("ug_L") or {}).get("mae"),
                "ug_L_rmse",
                (m.get("ug_L") or {}).get("rmse"),
                "log1p_r2",
                (m.get("log1p") or {}).get("r2"),
                "hab_forecaster_best.joblib" if name == saved else "",
                "Higher log1p R2 / lower MAE better; persistence competitive on raw ug/L",
            ])

    return _csv_response("model_performance_comparison_report.csv", headers, rows)


@router.get("/model-comparison.json", summary="Download complete verified model metrics bundle JSON")
def export_model_comparison_json() -> Response:
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": "AquaSense AI — Phytoplankton Classification & HAB Forecasting",
        "metrics": load_all_model_metrics(),
        "limitations": {
            "module_1_phytoplankton": PHYTO_LIMITATION,
            "module_2_hab_classifier": HAB_CLASSIFIER_LIMITATION,
            "module_2_hab_forecaster": HAB_FORECAST_LIMITATION,
        },
    }
    return Response(
        content=json.dumps(payload, indent=2).encode("utf-8"),
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="model_performance_comparison.json"'},
    )
