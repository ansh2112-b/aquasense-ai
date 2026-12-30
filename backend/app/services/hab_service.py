"""HAB risk prediction & forecasting artifact registry service (Phase 3)."""

from __future__ import annotations

import json
from typing import Any

from app.config import ARTIFACTS_DIR
from app.schemas import ModelArtifactStatus

HAB_CLASSIFIER_BEST_ARTIFACT = "hab_classifier_best.joblib"
HAB_CLASSIFIER_CORE_ARTIFACT = "hab_classifier_core.joblib"
HAB_FORECASTER_BEST_ARTIFACT = "hab_forecaster_best.joblib"
HAB_CLASSIFIER_METRICS_FILE = "hab_classifier_metrics.json"
HAB_FORECASTER_METRICS_FILE = "hab_forecaster_metrics.json"
PHYTO_METRICS_FILE = "model_metrics.json"
PHYTO_THRESHOLD_FILE = "confidence_threshold.json"
PHYTO_METADATA_FILE = "training_metadata.json"


def _read_json_if_exists(filename: str) -> dict[str, Any] | None:
    path = ARTIFACTS_DIR / filename
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def get_hab_model_statuses() -> list[ModelArtifactStatus]:
    """Return verified on-disk readiness status for the real Phase 2 HAB artifacts."""
    cls_metrics = _read_json_if_exists(HAB_CLASSIFIER_METRICS_FILE)
    fc_metrics = _read_json_if_exists(HAB_FORECASTER_METRICS_FILE)

    best_cls_name = (
        f"{cls_metrics['selected_model']['model_name']} Risk Classifier ({cls_metrics['selected_model']['feature_set']})"
        if cls_metrics
        else "HAB Risk Classifier (best)"
    )
    core_cls_name = (
        f"{cls_metrics['core_reference_model']['model_name']} Core Fallback ({cls_metrics['core_reference_model']['feature_set']})"
        if cls_metrics
        else "HAB Risk Classifier (core fallback)"
    )
    fc_name = (
        f"{fc_metrics['saved_ml_artifact']['model_name']} Chlorophyll-a Forecaster (rolling 1-step)"
        if fc_metrics
        else "HAB Chlorophyll-a Forecaster"
    )

    best_cls_exists = (ARTIFACTS_DIR / HAB_CLASSIFIER_BEST_ARTIFACT).is_file()
    core_cls_exists = (ARTIFACTS_DIR / HAB_CLASSIFIER_CORE_ARTIFACT).is_file()
    fc_exists = (ARTIFACTS_DIR / HAB_FORECASTER_BEST_ARTIFACT).is_file()

    return [
        ModelArtifactStatus(
            module="Module 2 — HAB Risk Assessment",
            name=best_cls_name,
            artifact_file=HAB_CLASSIFIER_BEST_ARTIFACT,
            loaded=best_cls_exists,
            status="ready" if best_cls_exists else "not_trained",
            planned_phase="Phase 2–3",
        ),
        ModelArtifactStatus(
            module="Module 2 — HAB Risk Assessment (Fallback)",
            name=core_cls_name,
            artifact_file=HAB_CLASSIFIER_CORE_ARTIFACT,
            loaded=core_cls_exists,
            status="ready" if core_cls_exists else "not_trained",
            planned_phase="Phase 2–3",
        ),
        ModelArtifactStatus(
            module="Module 2 — HAB Forecasting",
            name=fc_name,
            artifact_file=HAB_FORECASTER_BEST_ARTIFACT,
            loaded=fc_exists,
            status="ready" if fc_exists else "not_trained",
            planned_phase="Phase 2–3",
        ),
    ]


def load_all_model_metrics() -> dict[str, Any]:
    """Return exact Phase 2 & Phase 4 evaluation JSON payloads from disk without alteration."""
    phyto_metrics = _read_json_if_exists(PHYTO_METRICS_FILE)
    phyto_threshold = _read_json_if_exists(PHYTO_THRESHOLD_FILE)
    phyto_meta = _read_json_if_exists(PHYTO_METADATA_FILE)

    phyto_payload: dict[str, Any] | None = None
    if phyto_metrics is not None:
        phyto_payload = {
            "metrics": phyto_metrics,
            "confidence_threshold": phyto_threshold,
            "training_summary": (
                {
                    "best_model_name": phyto_meta.get("best_model_name"),
                    "artifact_file": phyto_meta.get("artifact_file"),
                    "selection_criterion": phyto_meta.get("selection_criterion"),
                    "random_seed": phyto_meta.get("random_seed"),
                    "hardware_detected": phyto_meta.get("hardware_detected"),
                    "tensorflow_version": phyto_meta.get("tensorflow_version"),
                    "python_version": phyto_meta.get("python_version"),
                    "dataset_repo": phyto_meta.get("dataset_repo"),
                    "dataset_revision_sha": phyto_meta.get("dataset_revision_sha"),
                    "dataset_doi": phyto_meta.get("dataset_doi"),
                    "dataset_licence": phyto_meta.get("dataset_licence"),
                    "class_weights_used": phyto_meta.get("class_weights_used"),
                    "train_imbalance_ratio": phyto_meta.get("train_imbalance_ratio"),
                    "batch_size": phyto_meta.get("batch_size"),
                    "epochs_config": phyto_meta.get("epochs_config"),
                    "validation_comparison": phyto_meta.get("validation_comparison"),
                }
                if phyto_meta is not None
                else None
            ),
        }

    return {
        "hab_classifier": _read_json_if_exists(HAB_CLASSIFIER_METRICS_FILE),
        "hab_forecaster": _read_json_if_exists(HAB_FORECASTER_METRICS_FILE),
        "phytoplankton_classifier": phyto_payload,
    }
