"""Image validation and preprocessing for Module 1 (Phytoplankton Classification).

Matches the exact exported preprocessing contract in
``backend/artifacts/preprocessing_config.json``:
- color_mode: RGB
- aspect_ratio_strategy: pad_to_square_white_border_then_bicubic_resize
- target_size: [224, 224]
- pixel_range_before_model_preprocess: [0, 255]
- preprocessing_embedded_in_keras: true (do NOT divide by 255 or apply
  mobilenet_v2.preprocess_input here — the saved .keras model does it internally).
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import ARTIFACTS_DIR

ALLOWED_FORMATS = {"PNG", "JPEG", "TIFF", "WEBP"}
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MIN_DIMENSION = 16
MAX_DIMENSION = 8000

PREPROCESSING_CONFIG_FILE = "preprocessing_config.json"


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails format, size, or dimension checks."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class PreprocessedImage:
    """Validated original and model-ready preprocessed image bundle."""

    original_format: str
    original_width: int
    original_height: int
    target_size: tuple[int, int]
    aspect_ratio_strategy: str
    padded_rgb: Image.Image  # square white-padded RGB image at original max side
    resized_rgb: Image.Image  # exact model input image (224x224 RGB)
    model_input: np.ndarray  # shape (1, H, W, 3), float32 in [0, 255]


def load_preprocessing_config(artifacts_dir: Path = ARTIFACTS_DIR) -> dict:
    """Read preprocessing_config.json exported alongside Best_model.keras."""
    cfg_path = artifacts_dir / PREPROCESSING_CONFIG_FILE
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"Missing preprocessing configuration: {cfg_path}"
        )
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def _to_rgb_white_bg(image: Image.Image) -> Image.Image:
    """Convert any PIL mode to RGB, compositing transparency onto white."""
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        return background
    if image.mode != "RGB":
        return image.convert("RGB")
    return image


def pad_to_square_white_border(image: Image.Image) -> Image.Image:
    """Pad an RGB image to a square canvas using pure white borders (255, 255, 255)."""
    width, height = image.size
    if width == height:
        return image.copy()
    side = max(width, height)
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    offset_x = (side - width) // 2
    offset_y = (side - height) // 2
    canvas.paste(image, (offset_x, offset_y))
    return canvas


def validate_and_preprocess_image(
    raw_bytes: bytes,
    filename: str | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> PreprocessedImage:
    """Validate uploaded bytes and prepare exact float32 [0, 255] model input tensor."""
    if not raw_bytes:
        raise ImageValidationError("Uploaded file is empty.", status_code=400)

    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        mb = len(raw_bytes) / (1024 * 1024)
        raise ImageValidationError(
            f"File is too large ({mb:.2f} MB). Maximum allowed size is 10 MB.",
            status_code=413,
        )

    if filename:
        ext = Path(filename).suffix.lower()
        if ext and ext not in ALLOWED_EXTENSIONS:
            allowed_str = ", ".join(sorted(ALLOWED_EXTENSIONS))
            raise ImageValidationError(
                f"Unsupported file extension '{ext}'. Allowed: {allowed_str}.",
                status_code=400,
            )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            img_format = (probe.format or "").upper()
            width, height = probe.size
            probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ImageValidationError(
            "Invalid or corrupted image file. Please upload a valid PNG, JPEG, TIFF, or WEBP micrograph.",
            status_code=400,
        ) from exc

    if img_format not in ALLOWED_FORMATS:
        allowed_fmt = ", ".join(sorted(ALLOWED_FORMATS))
        raise ImageValidationError(
            f"Unsupported image format '{img_format or 'unknown'}'. Allowed: {allowed_fmt}.",
            status_code=400,
        )

    if width < MIN_DIMENSION or height < MIN_DIMENSION:
        raise ImageValidationError(
            f"Image dimensions ({width}×{height}) are too small. Minimum is {MIN_DIMENSION}×{MIN_DIMENSION} px.",
            status_code=400,
        )
    if width > MAX_DIMENSION or height > MAX_DIMENSION:
        raise ImageValidationError(
            f"Image dimensions ({width}×{height}) exceed the maximum of {MAX_DIMENSION}×{MAX_DIMENSION} px.",
            status_code=400,
        )

    # Re-open after verify() to decode pixel data cleanly.
    with Image.open(io.BytesIO(raw_bytes)) as decoded:
        # Handle EXIF orientation for camera/phone microscope captures
        decoded = ImageOps.exif_transpose(decoded)
        rgb = _to_rgb_white_bg(decoded)

    cfg = load_preprocessing_config(artifacts_dir)
    target_h, target_w = int(cfg["target_size"][0]), int(cfg["target_size"][1])
    strategy = str(cfg.get("aspect_ratio_strategy", "pad_to_square_white_border_then_bicubic_resize"))

    if strategy == "pad_to_square_white_border_then_bicubic_resize":
        padded = pad_to_square_white_border(rgb)
        resized = padded.resize((target_w, target_h), resample=Image.Resampling.BICUBIC)
    else:
        padded = rgb.copy()
        resized = rgb.resize((target_w, target_h), resample=Image.Resampling.BICUBIC)

    arr = np.asarray(resized, dtype=np.float32)
    # Keep pixel range strictly in [0, 255] because preprocessing is embedded in Best_model.keras.
    arr = np.clip(arr, 0.0, 255.0)
    batch_tensor = np.expand_dims(arr, axis=0)

    return PreprocessedImage(
        original_format=img_format,
        original_width=width,
        original_height=height,
        target_size=(target_h, target_w),
        aspect_ratio_strategy=strategy,
        padded_rgb=padded,
        resized_rgb=resized,
        model_input=batch_tensor,
    )
