"""Comprehensive Phase 3 API integration tests using an isolated temporary SQLite DB."""

from __future__ import annotations

import io
from datetime import date, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base, get_db
from app.main import app
from app.models import WaterQualityReading


@pytest.fixture()
def isolated_client(tmp_path: Path):
    """Provide a FastAPI TestClient wired to a fresh temporary SQLite database."""
    db_file = tmp_path / "test_phase3.db"
    engine = create_engine(f"sqlite:///{db_file.as_posix()}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def _override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as client:
        yield client, TestingSessionLocal
    app.dependency_overrides.clear()
    engine.dispose()


def test_predict_enriched_and_core_fallback_and_validation(isolated_client) -> None:
    client, _ = isolated_client

    # 1) Full C_enriched input -> uses best RandomForest artifact
    r_best = client.post(
        "/api/hab/predict",
        json={
            "station_id": "WE2",
            "recorded_date": "2022-08-15",
            "ctd_temp": 24.5,
            "ctd_dissolved_oxygen": 7.6,
            "nitrate_nitrite": 0.18,
            "soluble_reactive_p": 3.5,
            "total_p": 55.0,
            "ammonia": 8.0,
            "ctd_specific_conductivity": 280.0,
            "turbidity": 14.2,
            "secchi_depth": 0.75,
        },
    )
    assert r_best.status_code == 200
    body = r_best.json()
    assert body["feature_set"] == "C_enriched"
    assert body["used_fallback"] is False
    assert body["risk_level"] in {"Low", "Moderate", "High"}
    assert abs(sum(body["probabilities"].values()) - 1.0) < 0.01
    assert body["saved_to_history"] is True
    assert body["computed_molar_din_srp_ratio"] is not None

    # 2) Auto mode with only 4 core inputs -> explicit fallback to A_core
    r_fb = client.post(
        "/api/hab/predict",
        json={
            "ctd_temp": 23.0,
            "ctd_dissolved_oxygen": 8.1,
            "nitrate_nitrite": 0.4,
            "soluble_reactive_p": 5.0,
        },
    )
    assert r_fb.status_code == 200
    fb = r_fb.json()
    assert fb["feature_set"] == "A_core"
    assert fb["used_fallback"] is True
    assert fb["fallback_reason"] is not None

    # 3) Explicit best mode missing enriched inputs -> 422 (no silent imputation!)
    r_strict = client.post(
        "/api/hab/predict",
        json={
            "model_mode": "best",
            "ctd_temp": 23.0,
            "ctd_dissolved_oxygen": 8.1,
            "nitrate_nitrite": 0.4,
            "soluble_reactive_p": 5.0,
        },
    )
    assert r_strict.status_code == 422

    # 4) Reject leakage field (extra='forbid')
    r_leak = client.post(
        "/api/hab/predict",
        json={"extracted_chla": 65.0, "ctd_temp": 24.0},
    )
    assert r_leak.status_code == 422

    # 5) Check real history persisted
    r_hist = client.get("/api/hab/history")
    assert r_hist.status_code == 200
    assert r_hist.json()["total"] == 2


def test_forecast_history_guards_and_posthoc_actual(isolated_client) -> None:
    client, SessionMaker = isolated_client

    # Insert 1 isolated point + 3 weekly points + 1 post-hoc next point
    with SessionMaker() as db:
        db.add(
            WaterQualityReading(
                station_id="ISO1",
                recorded_date=date(2022, 7, 1),
                chlorophyll_a=18.0,
                temperature_c=22.0,
            )
        )
        base = date(2022, 7, 1)
        for i, chla in enumerate([12.0, 20.0, 32.0, 40.0]):
            db.add(
                WaterQualityReading(
                    station_id="WE2",
                    recorded_date=base + timedelta(days=7 * i),
                    chlorophyll_a=chla,
                    temperature_c=23.0 + i * 0.5,
                    nitrate=0.25,
                    phosphate=3.0,
                )
            )
        db.commit()

    # Single isolated observation must be rejected (422)
    r_iso = client.post("/api/hab/forecast", json={"station_id": "ISO1", "origin_date": "2022-07-01"})
    assert r_iso.status_code == 422

    # Valid rolling 1-step-ahead forecast on 2022-07-15 (has lag1 + lag2 + post-hoc actual 2022-07-22)
    r_ok = client.post(
        "/api/hab/forecast",
        json={"station_id": "WE2", "origin_date": "2022-07-15", "horizon_days": 7},
    )
    assert r_ok.status_code == 200
    data = r_ok.json()
    assert data["predicted_chlorophyll_a_ug_L"] >= 0.0
    assert data["derived_risk_level"] in {"Low", "Moderate", "High"}
    assert len(data["history_points_used"]) == 3
    assert data["actual_next_observation"]["chlorophyll_a_ug_L"] == 40.0

    # Horizon > 35 days rejected
    r_gap = client.post("/api/hab/forecast", json={"station_id": "WE2", "horizon_days": 60})
    assert r_gap.status_code == 422


def test_csv_upload_and_duplicate_rejection_and_trends(isolated_client) -> None:
    client, _ = isolated_client

    csv_content = (
        "date,station_name,ctd_temp,ctd_dissolved_oxygen,nitrate_nitrite,soluble_reactive_p,extracted_chla\n"
        "2022-06-01,WE4,19.5,8.2,<0.002,2.5,9.4\n"
        "2022-06-08,WE4,20.1,7.9,0.22,3.1,15.8\n"
        "2022-06-08,WE4,20.1,7.9,0.22,3.1,15.8\n"  # duplicate within file
        "bad-date,WE4,20.0,7.5,0.1,2.0,10.0\n"     # rejected row
        "2022-06-15,WE4,99.0,7.5,0.1,2.0,10.0\n"   # out-of-range temp
    )
    r1 = client.post(
        "/api/hab/upload-csv",
        files={"file": ("sample_test.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")},
    )
    assert r1.status_code == 200
    u1 = r1.json()
    assert u1["total_rows"] == 5
    assert u1["imported_rows"] == 2
    assert u1["duplicate_rows"] == 1
    assert u1["rejected_rows"] == 2

    # Re-uploading same file rejects both previously imported rows as duplicates
    r2 = client.post(
        "/api/hab/upload-csv",
        files={"file": ("sample_test.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")},
    )
    assert r2.status_code == 200
    assert r2.json()["imported_rows"] == 0
    assert r2.json()["duplicate_rows"] == 3

    # Verify trends endpoint preserves chronological order
    r_tr = client.get("/api/hab/trends", params={"station_id": "WE4"})
    assert r_tr.status_code == 200
    tr = r_tr.json()
    assert tr["total_points"] == 2
    assert tr["points"][0]["recorded_date"] == "2022-06-01"
    assert tr["points"][1]["recorded_date"] == "2022-06-08"


def test_models_metrics_endpoint_returns_real_json(isolated_client) -> None:
    client, _ = isolated_client
    r = client.get("/api/models/metrics")
    assert r.status_code == 200
    payload = r.json()
    assert payload["hab_classifier"]["selected_model"]["test_metrics"]["macro_f1"] == 0.6924
    assert payload["hab_forecaster"]["test_metrics_2021_2022"]["RandomForest"]["ug_L"]["mae"] == 17.052
    assert payload["phytoplankton_classifier"] is not None
    assert payload["phytoplankton_classifier"]["metrics"]["model_name"] == "MobileNetV2"
    assert payload["phytoplankton_classifier"]["metrics"]["test_top1_accuracy"] == 0.9628
    assert payload["phytoplankton_classifier"]["confidence_threshold"]["selected_method"] == "neg_norm_entropy"
