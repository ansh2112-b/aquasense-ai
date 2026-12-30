"""Module 1 FastAPI router: Phytoplankton classification, Grad-CAM & history."""

from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import UPLOADS_DIR
from app.database import get_db
from app.models import Classification
from app.schemas import (
    ClassificationHistoryItemOut,
    ClassificationHistoryResponse,
    ClassifierClassesResponse,
    ClassifyResponse,
)
from app.services.classifier_service import (
    GRADCAM_DIR,
    IMAGES_DIR,
    get_classes_metadata,
    run_classification,
)
from app.services.image_preprocess import (
    ImageValidationError,
    MAX_UPLOAD_BYTES,
    validate_and_preprocess_image,
)

router = APIRouter(prefix="/api/classify", tags=["Module 1 — Phytoplankton"])

_SAFE_FILENAME_RE = re.compile(r"^[a-zA-Z0-9._-]+$")


@router.get(
    "/classes",
    response_model=ClassifierClassesResponse,
    summary="List the 20 supported phytoplankton classes & OOD scope",
)
def list_classifier_classes() -> ClassifierClassesResponse:
    """Return exact exported class labels, low-support flags, and dataset limitations."""
    try:
        return get_classes_metadata()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.post(
    "",
    response_model=ClassifyResponse,
    summary="Classify a microscopic phytoplankton image with Grad-CAM",
)
async def classify_image(
    file: UploadFile = File(..., description="Microscopic image (PNG, JPEG, TIFF, WEBP; max 10 MB)"),
    db: Session = Depends(get_db),
) -> ClassifyResponse:
    """Validate, preprocess, run MobileNetV2 + neg_norm_entropy OOD gate + Grad-CAM, and log to SQLite."""
    # Read slightly beyond MAX_UPLOAD_BYTES to reject oversized files without exhausting memory.
    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    safe_name = Path(file.filename or "upload.png").name[:255]

    try:
        prep = validate_and_preprocess_image(raw_bytes=raw_bytes, filename=safe_name)
    except ImageValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    try:
        result, img_rel_path, gradcam_rel_path = run_classification(
            prep=prep,
            original_bytes=raw_bytes,
            original_filename=safe_name,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {exc}",
        ) from exc

    record = Classification(
        filename=safe_name,
        image_path=img_rel_path,
        gradcam_path=gradcam_rel_path,
        predicted_species=result.predicted_label,
        ecological_group=result.ecological_group,
        confidence=result.confidence,
        is_uncertain=result.is_uncertain,
        top3_json=json.dumps([item.model_dump() for item in result.top3]),
        model_version=f"{result.model_name} ({result.model_artifact})",
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    result.classification_id = record.id
    result.saved_to_history = True
    return result


@router.get(
    "/history",
    response_model=ClassificationHistoryResponse,
    summary="List saved phytoplankton classification records from SQLite",
)
def get_classification_history(
    limit: int = Query(default=50, ge=1, le=500),
    uncertain_only: bool = Query(default=False),
    db: Session = Depends(get_db),
) -> ClassificationHistoryResponse:
    """Return real persisted Module 1 classification rows ordered newest-first."""
    stmt = select(Classification)
    count_stmt = select(func.count(Classification.id))
    if uncertain_only:
        stmt = stmt.where(Classification.is_uncertain.is_(True))
        count_stmt = count_stmt.where(Classification.is_uncertain.is_(True))

    total = db.scalar(count_stmt) or 0
    rows = db.scalars(stmt.order_by(Classification.id.desc()).limit(limit)).all()

    items: list[ClassificationHistoryItemOut] = []
    for row in rows:
        img_name = Path(row.image_path).name
        gcam_name = Path(row.gradcam_path).name if row.gradcam_path else None
        try:
            top3 = json.loads(row.top3_json) if row.top3_json else []
        except Exception:
            top3 = []

        items.append(
            ClassificationHistoryItemOut(
                id=row.id,
                created_at=row.created_at,
                filename=row.filename,
                image_url=f"/api/classify/files/images/{img_name}",
                gradcam_url=f"/api/classify/files/gradcam/{gcam_name}" if gcam_name else None,
                predicted_species=row.predicted_species,
                display_label=(
                    "Uncertain / Review Manually"
                    if row.is_uncertain
                    else row.predicted_species
                ),
                ecological_group=row.ecological_group,
                confidence=row.confidence,
                is_uncertain=row.is_uncertain,
                top3=top3,
                model_version=row.model_version,
            )
        )

    return ClassificationHistoryResponse(total=total, items=items)


@router.get(
    "/files/{kind}/{filename}",
    summary="Serve stored micrograph or Grad-CAM overlay image safely",
)
def serve_classification_file(kind: str, filename: str) -> FileResponse:
    """Serve images from backend/uploads/{images,gradcam} with strict path-traversal guards."""
    if kind not in ("images", "gradcam"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Invalid asset category.")
    if not _SAFE_FILENAME_RE.match(filename) or ".." in filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid filename.")

    base_dir = (IMAGES_DIR if kind == "images" else GRADCAM_DIR).resolve()
    target = (base_dir / filename).resolve()
    if not target.is_relative_to(base_dir) or not target.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image file not found.")

    # Ensure uploads dir reference stays clear
    _ = UPLOADS_DIR
    return FileResponse(path=target)
