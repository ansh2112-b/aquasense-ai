"""Health check endpoint verifying API, SQLite database, and model readiness."""

from datetime import datetime, timezone
from fastapi import APIRouter, Depends
from sqlalchemy import inspect, text
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.schemas import DatabaseStatus, HealthResponse
from app.services.classifier_service import get_classifier_status
from app.services.hab_service import get_hab_model_statuses

router = APIRouter(prefix="/api", tags=["System"])


@router.get("/health", response_model=HealthResponse, summary="Service & DB health check")
def get_health(db: Session = Depends(get_db)) -> HealthResponse:
    """Verify API availability, live SQLite connectivity, tables, and artifact status."""
    try:
        db.execute(text("SELECT 1"))
        inspector = inspect(db.get_bind())
        tables = sorted(inspector.get_table_names())
        db_status = DatabaseStatus(
            connected=True,
            dialect=db.get_bind().dialect.name,
            tables=tables,
        )
        overall_status = "ok"
    except Exception as exc:  # pragma: no cover - defensive health check path
        db_status = DatabaseStatus(
            connected=False,
            dialect="unknown",
            tables=[],
            error=str(exc),
        )
        overall_status = "degraded"

    models = [get_classifier_status(), *get_hab_model_statuses()]

    return HealthResponse(
        status=overall_status,
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        timestamp=datetime.now(timezone.utc),
        phase="Phase 6 — Complete Integrated System",
        database=db_status,
        models=models,
    )
