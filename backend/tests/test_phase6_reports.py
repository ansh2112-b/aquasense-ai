"""Phase 6 tests for unified overview analytics and downloadable CSV/JSON reports."""

from __future__ import annotations

import csv
import io
from fastapi.testclient import TestClient

from app.main import app


def test_overview_endpoint_returns_real_db_summary() -> None:
    with TestClient(app) as client:
        resp = client.get("/api/overview")
    assert resp.status_code == 200
    data = resp.json()
    assert data["module_1"]["total_scans"] >= 2
    assert data["module_2"]["total_surface_readings"] >= 1447
    assert data["module_2"]["station_count"] >= 37
    tiers = data["module_2"]["proxy_risk_tier_counts"]
    assert set(tiers.keys()) == {"Low", "Moderate", "High"}
    assert sum(tiers.values()) == data["module_2"]["chla_valid_count"]


def test_report_exports_csv_and_json() -> None:
    with TestClient(app) as client:
        r_cls = client.get("/api/reports/classifications.csv")
        assert r_cls.status_code == 200
        assert "attachment;" in r_cls.headers["content-disposition"]
        cls_rows = list(csv.reader(io.StringIO(r_cls.content.decode("utf-8-sig"))))
        assert cls_rows[0][0] == "id"
        assert "limitations" in cls_rows[0]
        assert len(cls_rows) >= 3  # header + >=2 real saved rows

        r_hab_risk = client.get("/api/reports/hab-predictions.csv?mode=risk_assessment")
        assert r_hab_risk.status_code == 200
        risk_rows = list(csv.reader(io.StringIO(r_hab_risk.content.decode("utf-8-sig"))))
        assert len(risk_rows) >= 2
        assert all(row[2] == "risk_assessment" for row in risk_rows[1:])

        r_hab_fc = client.get("/api/reports/hab-predictions.csv?mode=forecast")
        assert r_hab_fc.status_code == 200
        fc_rows = list(csv.reader(io.StringIO(r_hab_fc.content.decode("utf-8-sig"))))
        assert len(fc_rows) >= 2
        assert all(row[2] == "forecast" for row in fc_rows[1:])

        r_wq = client.get("/api/reports/water-quality.csv?station_id=WE2&start_date=2022-01-01&end_date=2022-12-31")
        assert r_wq.status_code == 200
        wq_rows = list(csv.reader(io.StringIO(r_wq.content.decode("utf-8-sig"))))
        assert wq_rows[0][1] == "station_id"
        assert len(wq_rows) > 1
        assert all(row[1] == "WE2" for row in wq_rows[1:])

        r_mc_csv = client.get("/api/reports/model-comparison.csv")
        assert r_mc_csv.status_code == 200
        mc_rows = list(csv.reader(io.StringIO(r_mc_csv.content.decode("utf-8-sig"))))
        assert len(mc_rows) >= 15

        r_mc_json = client.get("/api/reports/model-comparison.json")
        assert r_mc_json.status_code == 200
        j = r_mc_json.json()
        assert j["metrics"]["phytoplankton_classifier"]["metrics"]["test_top1_accuracy"] == 0.9628
        assert j["metrics"]["hab_classifier"]["selected_model"]["test_metrics"]["macro_f1"] == 0.6924
        assert "Retrospective actuals" in j["limitations"]["module_2_hab_forecaster"]
