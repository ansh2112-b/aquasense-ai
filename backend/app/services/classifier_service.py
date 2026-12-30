"""Module 1 singleton inference & Grad-CAM service for Best_model.keras (MobileNetV2).

Strict scientific & integrity rules:
- Never modifies model weights or retrains.
- Loads Best_model.keras and JSON metadata ONCE per process (thread-safe lazy singleton).
- Uses the exact preprocessing contract from preprocessing_config.json.
- Uses the exact exported unknown-image rejection method from confidence_threshold.json:
  ``neg_norm_entropy`` with threshold ``0.9124`` (``higher_is_known``).
- Computes Grad-CAM on MobileNetV2's final 4D activation layer (``out_relu``, 7x7x1280)
  using the exact pre-softmax logits of the ``probs`` Dense layer so heatmaps remain
  informative even on high-confidence predictions, while verifying the reconstructed
  softmax output matches the outer model probabilities.
"""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from app.config import ARTIFACTS_DIR, UPLOADS_DIR
from app.schemas import (
    ClassificationTopKItem,
    ClassifierClassesResponse,
    ClassifierClassInfo,
    ClassifyResponse,
    ModelArtifactStatus,
    OODRejectionInfo,
)
from app.services.image_preprocess import PreprocessedImage

MODEL_ARTIFACT = "Best_model.keras"
CLASS_LABELS_FILE = "class_labels.json"
CONFIDENCE_THRESHOLD_FILE = "confidence_threshold.json"
MODEL_METRICS_FILE = "model_metrics.json"
TRAINING_METADATA_FILE = "training_metadata.json"

IMAGES_DIR = UPLOADS_DIR / "images"
GRADCAM_DIR = UPLOADS_DIR / "gradcam"

_LOAD_LOCK = threading.Lock()
_INFER_LOCK = threading.Lock()
_BUNDLE: "_ClassifierBundle | None" = None


@dataclass
class _ClassifierBundle:
    model: Any
    bb_grad_model: Any
    pre_layers: list[Any]
    head_layers: list[Any]
    dense_kernel: np.ndarray
    dense_bias: np.ndarray
    gradcam_layer_name: str
    classes_meta: dict[str, Any]
    classes_sorted: list[dict[str, Any]]
    threshold_meta: dict[str, Any]
    model_name: str
    artifact_file: str


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required artifact file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def get_classifier_status() -> ModelArtifactStatus:
    """Return honest on-disk readiness status for Module 1 classifier."""
    exists = (ARTIFACTS_DIR / MODEL_ARTIFACT).is_file()
    meta_path = ARTIFACTS_DIR / TRAINING_METADATA_FILE
    model_name = "MobileNetV2 Transfer Learning Classifier (20 classes)"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            arch = meta.get("best_model_name", "MobileNetV2")
            n_cls = meta.get("num_classes", 20)
            model_name = f"{arch} Transfer Learning Classifier ({n_cls} classes)"
        except Exception:
            pass

    return ModelArtifactStatus(
        module="Module 1 — Phytoplankton Classification",
        name=model_name,
        artifact_file=MODEL_ARTIFACT,
        loaded=_BUNDLE is not None,
        status="ready" if exists else "not_trained",
        planned_phase="Phase 4–5",
    )


def get_classes_metadata(artifacts_dir: Path = ARTIFACTS_DIR) -> ClassifierClassesResponse:
    """Return the exact 20 supported classes and OOD rejection scope from disk."""
    labels_cfg = _read_json(artifacts_dir / CLASS_LABELS_FILE)
    thr_cfg = _read_json(artifacts_dir / CONFIDENCE_THRESHOLD_FILE)
    classes_sorted = sorted(labels_cfg["classes"], key=lambda c: int(c["index"]))
    return ClassifierClassesResponse(
        dataset=str(labels_cfg["dataset"]),
        revision_sha=str(labels_cfg["revision_sha"]),
        doi=str(labels_cfg["doi"]),
        licence=str(labels_cfg["licence"]),
        taxonomy_scope=str(labels_cfg["taxonomy_scope"]),
        num_classes=int(labels_cfg["num_classes"]),
        low_support_classes_lt_100=[str(x) for x in labels_cfg["low_support_classes_lt_100"]],
        excluded_known_gap_note=str(labels_cfg["excluded_known_gap_note"]),
        ood_method=str(thr_cfg["selected_method"]),
        ood_threshold=float(thr_cfg["threshold"]),
        ood_limitation=str(thr_cfg["limitation"]),
        classes=[
            ClassifierClassInfo(
                index=int(c["index"]),
                label=str(c["label"]),
                slug=str(c["slug"]),
                taxonomic_level=str(c["taxonomic_level"]),
                is_low_support=bool(c["is_low_support"]),
                group=str(c["group"]),
                hab_note=str(c["hab_note"]),
            )
            for c in classes_sorted
        ],
    )


def _load_bundle() -> _ClassifierBundle:
    """Load Best_model.keras and construct reusable Grad-CAM sub-model once."""
    global _BUNDLE
    if _BUNDLE is not None:
        return _BUNDLE

    with _LOAD_LOCK:
        if _BUNDLE is not None:
            return _BUNDLE

        # Delayed import keeps FastAPI startup & non-TF tests fast.
        import tensorflow as tf  # noqa: F401
        from tensorflow import keras

        model_path = ARTIFACTS_DIR / MODEL_ARTIFACT
        if not model_path.is_file():
            raise FileNotFoundError(f"Classifier model artifact missing: {model_path}")

        labels_cfg = _read_json(ARTIFACTS_DIR / CLASS_LABELS_FILE)
        thr_cfg = _read_json(ARTIFACTS_DIR / CONFIDENCE_THRESHOLD_FILE)
        meta_cfg = (
            _read_json(ARTIFACTS_DIR / TRAINING_METADATA_FILE)
            if (ARTIFACTS_DIR / TRAINING_METADATA_FILE).is_file()
            else {}
        )
        classes_sorted = sorted(labels_cfg["classes"], key=lambda c: int(c["index"]))

        model = keras.models.load_model(str(model_path), compile=False)
        model_name = str(meta_cfg.get("best_model_name", model.name or "MobileNetV2"))

        # Locate the nested MobileNetV2 functional backbone inside the outer wrapper model.
        backbone_idx: int | None = None
        backbone_layer: Any = None
        for idx, layer in enumerate(model.layers):
            if isinstance(layer, keras.Model) and len(layer.layers) > 10:
                backbone_idx = idx
                backbone_layer = layer
                break

        if backbone_layer is None or backbone_idx is None:
            raise RuntimeError("Could not locate nested CNN backbone for Grad-CAM.")

        # Prefer MobileNetV2 final 4D activation layer (`out_relu`, 7x7x1280).
        target_layer = None
        for sub in reversed(backbone_layer.layers):
            if sub.name in ("out_relu", "Conv_1_bn", "Conv_1"):
                target_layer = sub
                break
        if target_layer is None:
            for sub in reversed(backbone_layer.layers):
                if isinstance(sub, (keras.layers.Conv2D, keras.layers.DepthwiseConv2D)):
                    target_layer = sub
                    break
        if target_layer is None:
            raise RuntimeError("Could not find a convolutional layer for Grad-CAM.")

        bb_grad_model = keras.Model(
            inputs=backbone_layer.input,
            outputs=[target_layer.output, backbone_layer.output],
        )
        pre_layers = list(model.layers[1:backbone_idx])
        head_layers = list(model.layers[backbone_idx + 1 :])

        # Extract final Dense (`probs`) weights for pre-softmax logit Grad-CAM.
        probs_layer = head_layers[-1]
        kernel, bias = probs_layer.get_weights()

        _BUNDLE = _ClassifierBundle(
            model=model,
            bb_grad_model=bb_grad_model,
            pre_layers=pre_layers,
            head_layers=head_layers[:-1],  # GlobalAveragePooling2D + Dropout
            dense_kernel=np.asarray(kernel, dtype=np.float32),
            dense_bias=np.asarray(bias, dtype=np.float32),
            gradcam_layer_name=str(target_layer.name),
            classes_meta=labels_cfg,
            classes_sorted=classes_sorted,
            threshold_meta=thr_cfg,
            model_name=model_name,
            artifact_file=MODEL_ARTIFACT,
        )
        return _BUNDLE


def compute_neg_norm_entropy(probs: np.ndarray) -> float:
    """Exact NB03 OOD score: 1 - (-sum(p * log(clip(p, 1e-12, 1))) / log(K))."""
    p = np.clip(probs.astype(np.float64), 1e-12, 1.0)
    ent = -float(np.sum(p * np.log(p)))
    max_ent = float(np.log(len(probs)))
    return float(1.0 - (ent / max_ent))


def _apply_jet_colormap(heatmap_01: np.ndarray) -> np.ndarray:
    """Vectorized NumPy Jet colormap returning RGB uint8 in [0, 255] (no matplotlib needed)."""
    v = np.clip(heatmap_01, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def _generate_gradcam_overlay(
    bundle: _ClassifierBundle,
    prep: PreprocessedImage,
    target_class_index: int,
    outer_probs: np.ndarray,
) -> tuple[Image.Image, float]:
    """Compute pixel-aligned Grad-CAM overlay using exact graph preprocessing + logits."""
    import tensorflow as tf
    from tensorflow import keras

    x = tf.constant(prep.model_input, dtype=tf.float32)
    for lyr in bundle.pre_layers:
        try:
            x = lyr(x, training=False)
        except TypeError:
            x = lyr(x)

    # Best_model.keras serializes mobilenet_v2.preprocess_input as inline
    # Functional ops (TrueDivide 127.5, Subtract 1.0) between augmentation and backbone.
    x = keras.applications.mobilenet_v2.preprocess_input(x)

    kernel_t = tf.constant(bundle.dense_kernel, dtype=tf.float32)
    bias_t = tf.constant(bundle.dense_bias, dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_out, bb_out = bundle.bb_grad_model(x, training=False)
        h = bb_out
        for lyr in bundle.head_layers:
            try:
                h = lyr(h, training=False)
            except TypeError:
                h = lyr(h)
        logits = tf.linalg.matmul(h, kernel_t) + bias_t
        class_logit = logits[:, target_class_index]

    reconstructed_probs = tf.nn.softmax(logits, axis=-1).numpy()[0]
    max_diff = float(np.max(np.abs(reconstructed_probs - outer_probs)))

    grads = tape.gradient(class_logit, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.squeeze(conv_out[0] @ pooled_grads[..., tf.newaxis]).numpy()
    heatmap = np.maximum(heatmap, 0.0)
    hmax = float(np.max(heatmap))
    if hmax > 1e-8:
        heatmap = heatmap / hmax

    target_h, target_w = prep.target_size
    heatmap_img = Image.fromarray((heatmap * 255.0).astype(np.uint8), mode="L").resize(
        (target_w, target_h), resample=Image.Resampling.BICUBIC
    )
    heatmap_01 = np.asarray(heatmap_img, dtype=np.float32) / 255.0
    color_rgb = _apply_jet_colormap(heatmap_01).astype(np.float32)
    base_rgb = np.asarray(prep.resized_rgb, dtype=np.float32)

    # Blend smoothly so cell morphology stays clearly readable beneath warm activation zones.
    alpha = 0.42
    blended = np.clip((1.0 - alpha) * base_rgb + alpha * color_rgb, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB"), max_diff


def run_classification(
    prep: PreprocessedImage,
    original_bytes: bytes,
    original_filename: str,
) -> tuple[ClassifyResponse, str, str]:
    """Run singleton MobileNetV2 inference, entropy OOD gate, and Grad-CAM overlay.

    Returns:
        (response_payload_without_db_id, saved_image_rel_path, saved_gradcam_rel_path)
    """
    bundle = _load_bundle()

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

    file_stem = uuid.uuid4().hex
    ext_map = {"PNG": ".png", "JPEG": ".jpg", "TIFF": ".tif", "WEBP": ".webp"}
    img_ext = ext_map.get(prep.original_format, ".png")
    saved_img_name = f"{file_stem}{img_ext}"
    saved_img_path = IMAGES_DIR / saved_img_name
    saved_img_path.write_bytes(original_bytes)

    with _INFER_LOCK:
        probs = np.asarray(bundle.model(prep.model_input, training=False))[0].astype(np.float64)
        top_indices = np.argsort(probs)[::-1][:3]
        pred_idx = int(top_indices[0])
        pred_meta = bundle.classes_sorted[pred_idx]
        confidence = float(probs[pred_idx])

        # Exact exported entropy-based OOD rejection (never replaced with arbitrary softmax).
        ood_method = str(bundle.threshold_meta["selected_method"])
        ood_threshold = float(bundle.threshold_meta["threshold"])
        ood_direction = str(bundle.threshold_meta.get("direction", "higher_is_known"))
        if ood_method != "neg_norm_entropy":
            raise RuntimeError(f"Unsupported exported OOD method: {ood_method}")
        ood_score = compute_neg_norm_entropy(probs)
        is_uncertain = (
            ood_score < ood_threshold
            if ood_direction == "higher_is_known"
            else ood_score > ood_threshold
        )

        # Generate aligned Grad-CAM overlay on the exact 224x224 model input.
        overlay_img, prob_match_diff = _generate_gradcam_overlay(
            bundle=bundle,
            prep=prep,
            target_class_index=pred_idx,
            outer_probs=probs,
        )
        if prob_match_diff > 1e-3:
            raise RuntimeError(
                f"Grad-CAM forward pass mismatch ({prob_match_diff:.6f}) against outer model."
            )

    saved_gradcam_name = f"{file_stem}_gradcam.png"
    saved_gradcam_path = GRADCAM_DIR / saved_gradcam_name
    overlay_img.save(saved_gradcam_path, format="PNG")

    top3_items = [
        ClassificationTopKItem(
            index=int(idx),
            label=str(bundle.classes_sorted[int(idx)]["label"]),
            probability=round(float(probs[int(idx)]), 6),
            taxonomic_level=str(bundle.classes_sorted[int(idx)]["taxonomic_level"]),
            group=str(bundle.classes_sorted[int(idx)]["group"]),
            hab_note=str(bundle.classes_sorted[int(idx)]["hab_note"]),
            is_low_support=bool(bundle.classes_sorted[int(idx)]["is_low_support"]),
        )
        for idx in top_indices
    ]

    display_label = (
        "Uncertain / Review Manually" if is_uncertain else str(pred_meta["label"])
    )
    image_url = f"/api/classify/files/images/{saved_img_name}"
    gradcam_url = f"/api/classify/files/gradcam/{saved_gradcam_name}"

    resp = ClassifyResponse(
        classification_id=None,
        filename=original_filename,
        image_url=image_url,
        gradcam_url=gradcam_url,
        display_label=display_label,
        predicted_label=str(pred_meta["label"]),
        predicted_index=pred_idx,
        confidence=round(confidence, 6),
        taxonomic_level=str(pred_meta["taxonomic_level"]),
        ecological_group=str(pred_meta["group"]),
        hab_note=str(pred_meta["hab_note"]),
        is_low_support=bool(pred_meta["is_low_support"]),
        is_uncertain=is_uncertain,
        top3=top3_items,
        ood=OODRejectionInfo(
            method=ood_method,
            score=round(ood_score, 6),
            threshold=ood_threshold,
            direction="higher_is_known" if ood_direction == "higher_is_known" else "lower_is_known",
            is_uncertain=is_uncertain,
            status_label="Uncertain / Review Manually" if is_uncertain else "Accepted as Known Taxon",
            limitation=str(bundle.threshold_meta["limitation"]),
        ),
        preprocessing={
            "original_format": prep.original_format,
            "original_size": [prep.original_width, prep.original_height],
            "model_input_size": [prep.target_size[0], prep.target_size[1]],
            "aspect_ratio_strategy": prep.aspect_ratio_strategy,
            "pixel_range_before_model_preprocess": "[0, 255]",
            "gradcam_prob_max_diff": round(prob_match_diff, 8),
        },
        gradcam_layer=bundle.gradcam_layer_name,
        gradcam_dimensions=[overlay_img.width, overlay_img.height],
        model_name=bundle.model_name,
        model_artifact=bundle.artifact_file,
        dataset_scope_note=str(bundle.classes_meta["taxonomy_scope"]),
        saved_to_history=False,
    )

    return resp, f"uploads/images/{saved_img_name}", f"uploads/gradcam/{saved_gradcam_name}"
