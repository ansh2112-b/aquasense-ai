"""Comprehensive tests for Phase 5 Module 1 (Phytoplankton Classification & Grad-CAM).

Uses an isolated tmp_path SQLite database and tmp_path upload directories so
production records and folders remain untouched.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base, get_db
from app.main import app
from app.routers import classify as classify_router
from app.services import classifier_service
from app.services.image_preprocess import MAX_UPLOAD_BYTES, validate_and_preprocess_image

SAMPLES_DIR = Path(
    r"C:\Users\ASUS\.gemini\antigravity\brain\29d3144e-cea3-4018-968d-baa66617f649\scratch\phase5_samples"
)


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide a TestClient backed by a fresh SQLite DB and isolated uploads dir."""
    db_file = tmp_path / "test_classify.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    TestSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def _override_db():
        db = TestSession()
        try:
            yield db
        finally:
            db.close()

    monkeypatch.setenv("KERAS_HOME", str(tmp_path / ".keras"))
    img_dir = tmp_path / "images"
    gcam_dir = tmp_path / "gradcam"
    monkeypatch.setattr(classifier_service, "IMAGES_DIR", img_dir)
    monkeypatch.setattr(classifier_service, "GRADCAM_DIR", gcam_dir)
    monkeypatch.setattr(classify_router, "IMAGES_DIR", img_dir)
    monkeypatch.setattr(classify_router, "GRADCAM_DIR", gcam_dir)

    app.dependency_overrides[get_db] = _override_db
    try:
        with TestClient(app) as client:
            yield client, img_dir, gcam_dir
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_list_classes_metadata(isolated_client) -> None:
    client, _, _ = isolated_client
    resp = client.get("/api/classify/classes")
    assert resp.status_code == 200
    data = resp.json()
    assert data["num_classes"] == 20
    assert len(data["classes"]) == 20
    assert len(data["low_support_classes_lt_100"]) == 5
    assert data["ood_method"] == "neg_norm_entropy"
    assert data["ood_threshold"] == 0.9124


def test_validation_rejects_invalid_and_large_uploads(isolated_client) -> None:
    client, _, _ = isolated_client

    # Unsupported extension
    r_txt = client.post(
        "/api/classify",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )
    assert r_txt.status_code == 400

    # Corrupt PNG bytes
    r_bad = client.post(
        "/api/classify",
        files={"file": ("corrupt.png", b"\x89PNG\r\n\x1a\nbadbytes", "image/png")},
    )
    assert r_bad.status_code == 400

    # Tiny dimensions (<16x16)
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (255, 255, 255)).save(buf, format="PNG")
    r_tiny = client.post(
        "/api/classify",
        files={"file": ("tiny.png", buf.getvalue(), "image/png")},
    )
    assert r_tiny.status_code == 400

    # Oversized upload (>10 MB)
    r_big = client.post(
        "/api/classify",
        files={"file": ("huge.png", b"0" * (MAX_UPLOAD_BYTES + 1024), "image/png")},
    )
    assert r_big.status_code == 413


def test_preprocessing_pads_nonsquare_with_white_border() -> None:
    img = Image.new("RGB", (400, 200), (30, 90, 150))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    prep = validate_and_preprocess_image(buf.getvalue(), "wide.png")
    assert prep.target_size == (224, 224)
    assert prep.model_input.shape == (1, 224, 224, 3)
    assert prep.model_input.dtype.name == "float32"
    # Top row should be white padding
    assert float(prep.model_input[0, 0, 112, :].mean()) > 250.0
    # Center row should be our blue-green region
    assert float(prep.model_input[0, 112, 112, 0]) < 60.0


@pytest.mark.skipif(not SAMPLES_DIR.is_dir(), reason="Extracted Bloombio test samples missing")
def test_classify_real_known_unknown_singleton_gradcam_and_history(isolated_client) -> None:
    client, img_dir, gcam_dir = isolated_client

    # 1) Real held-out known test sample (Anabaena)
    known_bytes = (SAMPLES_DIR / "known_test_anabaena.png").read_bytes()
    r1 = client.post(
        "/api/classify",
        files={"file": ("known_test_anabaena.png", known_bytes, "image/png")},
    )
    assert r1.status_code == 200, r1.text
    d1 = r1.json()
    assert d1["predicted_label"] == "Anabaena"
    assert d1["display_label"] == "Anabaena"
    assert d1["is_uncertain"] is False
    assert d1["ood"]["method"] == "neg_norm_entropy"
    assert d1["ood"]["score"] >= 0.9124
    assert len(d1["top3"]) == 3
    assert d1["gradcam_layer"] == "out_relu"
    assert d1["gradcam_dimensions"] == [224, 224]
    assert d1["preprocessing"]["gradcam_prob_max_diff"] < 1e-4
    assert d1["saved_to_history"] is True
    assert d1["classification_id"] == 1

    # Verify saved Grad-CAM PNG exists and is readable at 224x224
    gcam_file = gcam_dir / Path(d1["gradcam_url"]).name
    assert gcam_file.is_file()
    with Image.open(gcam_file) as gm:
        assert gm.size == (224, 224)

    # Verify safe asset serving & traversal protection
    assert client.get(d1["gradcam_url"]).status_code == 200
    assert client.get(d1["image_url"]).status_code == 200
    assert client.get("/api/classify/files/images/../secret.txt").status_code in (400, 404)
    assert client.get("/api/classify/files/unknown/foo.png").status_code == 404

    bundle_first = classifier_service._BUNDLE
    assert bundle_first is not None

    # 2) Real flagged out-of-scope Aphanocapsa sample -> must be rejected as Uncertain
    aph_bytes = (SAMPLES_DIR / "flagged_aphanocapsa.png").read_bytes()
    r2 = client.post(
        "/api/classify",
        files={"file": ("flagged_aphanocapsa.png", aph_bytes, "image/png")},
    )
    assert r2.status_code == 200, r2.text
    d2 = r2.json()
    assert d2["is_uncertain"] is True
    assert d2["display_label"] == "Uncertain / Review Manually"
    assert d2["ood"]["method"] == "neg_norm_entropy"
    assert d2["ood"]["score"] < 0.9124
    assert d2["classification_id"] == 2

    # Confirm singleton reused exact same loaded bundle (not reloaded per request)
    assert classifier_service._BUNDLE is bundle_first

    # 3) Verify SQLite history endpoint & uncertain_only filter
    hist_all = client.get("/api/classify/history").json()
    assert hist_all["total"] == 2
    assert hist_all["items"][0]["id"] == 2
    assert hist_all["items"][0]["display_label"] == "Uncertain / Review Manually"
    assert hist_all["items"][1]["id"] == 1
    assert hist_all["items"][1]["display_label"] == "Anabaena"

    hist_unc = client.get("/api/classify/history?uncertain_only=true").json()
    assert hist_unc["total"] == 1
    assert hist_unc["items"][0]["id"] == 2
