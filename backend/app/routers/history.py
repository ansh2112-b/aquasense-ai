"""Dashboard statistics and real model metrics endpoints."""

from typing import Any
from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Classification, HABPrediction, WaterQualityReading
from app.schemas import StatsResponse
from app.services.classifier_service import get_classifier_status
from app.services.hab_service import get_hab_model_statuses, load_all_model_metrics

router = APIRouter(prefix="/api", tags=["History & Stats"])


@router.get("/stats", response_model=StatsResponse, summary="Live database record counts")
def get_stats(db: Session = Depends(get_db)) -> StatsResponse:
    """Return real record counts from SQLite and trained artifact totals."""
    total_classifications = db.scalar(select(func.count(Classification.id))) or 0
    total_readings = db.scalar(select(func.count(WaterQualityReading.id))) or 0
    total_hab = db.scalar(select(func.count(HABPrediction.id))) or 0
    high_risk = (
        db.scalar(
            select(func.count(HABPrediction.id)).where(HABPrediction.risk_level == "High")
        )
        or 0
    )

    models = [get_classifier_status(), *get_hab_model_statuses()]
    models_ready = sum(1 for model in models if model.status == "ready")

    return StatsResponse(
        total_classifications=total_classifications,
        total_water_readings=total_readings,
        total_hab_predictions=total_hab,
        high_risk_alerts=high_risk,
        models_ready=models_ready,
        models_total=len(models),
    )


@router.get("/models/metrics", summary="Verified Phase 2 & Phase 4 evaluation metrics from disk")
def get_models_metrics() -> dict[str, Any]:
    """Return verbatim Phase 2 and Phase 4 metrics JSON files for the Model Registry UI."""
    return load_all_model_metrics()


@router.get("/overview", summary="Unified real database & model analytics summary for Overview dashboard")
def get_overview_summary(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Aggregate real SQLite statistics across both Module 1 and Module 2 (zero fake values)."""
    cls_rows = db.scalars(select(Classification).order_by(Classification.id.desc())).all()
    uncertain_count = sum(1 for r in cls_rows if r.is_uncertain)
    group_counts: dict[str, int] = {}
    for r in cls_rows:
        if r.is_uncertain:
            group_counts["Uncertain / OOD Rejected"] = group_counts.get("Uncertain / OOD Rejected", 0) + 1
        else:
            grp = r.ecological_group or "Unassigned"
            group_counts[grp] = group_counts.get(grp, 0) + 1

    wq_rows = db.scalars(
        select(WaterQualityReading).where(WaterQualityReading.depth_category == "Surface")
    ).all()
    stations = sorted({r.station_id for r in wq_rows if r.station_id})
    dates = [r.recorded_date for r in wq_rows if r.recorded_date is not None]
    risk_tiers = {"Low": 0, "Moderate": 0, "High": 0}
    chla_values: list[float] = []
    for r in wq_rows:
        if r.chlorophyll_a is not None:
            chla_values.append(float(r.chlorophyll_a))
            if r.chlorophyll_a < 12.0:
                risk_tiers["Low"] += 1
            elif r.chlorophyll_a < 50.0:
                risk_tiers["Moderate"] += 1
            else:
                risk_tiers["High"] += 1

    hab_rows = db.execute(
        select(HABPrediction, WaterQualityReading)
        .join(WaterQualityReading, HABPrediction.reading_id == WaterQualityReading.id)
        .order_by(HABPrediction.id.desc())
    ).all()
    hab_mode_counts = {"risk_assessment": 0, "forecast": 0}
    for pred, _ in hab_rows:
        hab_mode_counts[pred.mode] = hab_mode_counts.get(pred.mode, 0) + 1

    return {
        "module_1": {
            "total_scans": len(cls_rows),
            "accepted_known": len(cls_rows) - uncertain_count,
            "uncertain_rejected": uncertain_count,
            "group_breakdown": group_counts,
            "recent_scans": [
                {
                    "id": r.id,
                    "filename": r.filename,
                    "display_label": "Uncertain / Review Manually" if r.is_uncertain else r.predicted_species,
                    "confidence": r.confidence,
                    "is_uncertain": r.is_uncertain,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                }
                for r in cls_rows[:5]
            ],
        },
        "module_2": {
            "total_surface_readings": len(wq_rows),
            "station_count": len(stations),
            "date_min": min(dates).isoformat() if dates else None,
            "date_max": max(dates).isoformat() if dates else None,
            "chla_valid_count": len(chla_values),
            "chla_mean_ug_L": round(sum(chla_values) / len(chla_values), 2) if chla_values else None,
            "chla_max_ug_L": round(max(chla_values), 2) if chla_values else None,
            "proxy_risk_tier_counts": risk_tiers,
            "total_predictions": len(hab_rows),
            "prediction_mode_counts": hab_mode_counts,
            "recent_predictions": [
                {
                    "id": pred.id,
                    "mode": pred.mode,
                    "station_id": wq.station_id,
                    "recorded_date": wq.recorded_date.isoformat() if wq.recorded_date else None,
                    "risk_level": pred.risk_level,
                    "predicted_chlorophyll_a": pred.predicted_chlorophyll_a,
                    "created_at": pred.created_at.isoformat() if pred.created_at else None,
                }
                for pred, wq in hab_rows[:5]
            ],
        },
    }
