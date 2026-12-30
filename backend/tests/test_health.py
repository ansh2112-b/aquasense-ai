"""Automated backend health, stats, and model readiness tests (updated Phase 5)."""

from pathlib import Path
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base, get_db
from app.main import app


def test_health_endpoint_ok() -> None:
    """GET /api/health returns 200, live SQLite status, tables, and honest model states."""
    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["database"]["connected"] is True
    assert payload["database"]["dialect"] == "sqlite"
    assert set(payload["database"]["tables"]) >= {
        "classifications",
        "water_quality_readings",
        "hab_predictions",
    }
    assert len(payload["models"]) == 4

    by_file = {m["artifact_file"]: m for m in payload["models"]}
    assert by_file["Best_model.keras"]["status"] == "ready"
    assert by_file["hab_classifier_best.joblib"]["status"] == "ready"
    assert by_file["hab_classifier_core.joblib"]["status"] == "ready"
    assert by_file["hab_forecaster_best.joblib"]["status"] == "ready"


def test_stats_endpoint_on_fresh_db(tmp_path: Path) -> None:
    """GET /api/stats returns genuine counts from SQLite (0 on fresh database)."""
    db_file = tmp_path / "fresh_stats.db"
    engine = create_engine(f"sqlite:///{db_file.as_posix()}", connect_args={"check_same_thread": False})
    FreshSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def _override():
        db = FreshSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override
    try:
        with TestClient(app) as client:
            response = client.get("/api/stats")
    finally:
        app.dependency_overrides.clear()
        engine.dispose()

    assert response.status_code == 200
    payload = response.json()
    assert payload["total_classifications"] == 0
    assert payload["total_water_readings"] == 0
    assert payload["total_hab_predictions"] == 0
    assert payload["high_risk_alerts"] == 0
    assert payload["models_ready"] == 4
    assert payload["models_total"] == 4


def test_models_metrics_includes_module1_and_module2() -> None:
    """GET /api/models/metrics returns real Phase 2 & Phase 4 evaluation payloads."""
    with TestClient(app) as client:
        resp = client.get("/api/models/metrics")

    assert resp.status_code == 200
    data = resp.json()
    assert data["hab_classifier"] is not None
    assert data["hab_forecaster"] is not None
    assert data["phytoplankton_classifier"] is not None
    assert data["phytoplankton_classifier"]["metrics"]["model_name"] == "MobileNetV2"
    assert data["phytoplankton_classifier"]["confidence_threshold"]["selected_method"] == "neg_norm_entropy"
    assert data["phytoplankton_classifier"]["confidence_threshold"]["threshold"] == 0.9124
