"""Standalone HAB risk classification & Chl-a forecasting inference utilities.

Prepared in Phase 2 for future FastAPI integration (Phase 3).
Does NOT modify FastAPI routes or frontend code.

All artifacts loaded here contain complete scikit-learn preprocessing + estimator
pipelines fitted strictly on the 2012–2018 NOAA GLERL/CIGLR Surface training split.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.config import ARTIFACTS_DIR

CLASSIFIER_BEST_FILE = "hab_classifier_best.joblib"
CLASSIFIER_CORE_FILE = "hab_classifier_core.joblib"
FORECASTER_BEST_FILE = "hab_forecaster_best.joblib"

ATOMIC_WEIGHT_N = 14.0067
ATOMIC_WEIGHT_P = 30.97376

# Physical sanity validation bounds (generous field-monitoring limits)
FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "ctd_temp": (-2.0, 45.0),
    "ctd_dissolved_oxygen": (0.0, 25.0),
    "nitrate_nitrite": (0.0, 50.0),
    "soluble_reactive_p": (0.0, 2000.0),
    "total_p": (0.0, 10000.0),
    "ammonia": (0.0, 10000.0),
    "ctd_specific_conductivity": (0.0, 5000.0),
    "turbidity": (0.0, 5000.0),
    "secchi_depth": (0.0, 30.0),
    "molar_din_srp_ratio": (0.0, 100000.0),
    "month_sin": (-1.0, 1.0),
    "month_cos": (-1.0, 1.0),
    "chla_t": (0.0, 20000.0),
    "chla_lag1": (0.0, 20000.0),
    "chla_lag2": (0.0, 20000.0),
    "horizon_days": (1.0, 35.0),
}


class ModelNotReadyError(RuntimeError):
    """Raised when a required trained artifact file is missing from backend/artifacts/."""


class InvalidInputError(ValueError):
    """Raised when caller inputs violate required schema, physical bounds, or gap rules."""


@dataclass
class LoadedBundle:
    raw: dict[str, Any]
    artifact_path: Path


def _load_bundle(filename: str) -> LoadedBundle:
    path = ARTIFACTS_DIR / filename
    if not path.is_file():
        raise ModelNotReadyError(
            f"Required model artifact not found: {path}. "
            "Run Phase 2 training scripts before invoking inference."
        )
    data = joblib.load(path)
    return LoadedBundle(raw=data, artifact_path=path)


def compute_molar_din_srp(
    nitrate_nitrite_mg_n_l: float | None,
    ammonia_ug_n_l: float | None,
    soluble_reactive_p_ug_p_l: float | None,
) -> float | None:
    """Compute molar DIN:SRP ratio using IUPAC atomic weights when all inputs are valid and SRP > 0."""
    if (
        nitrate_nitrite_mg_n_l is None
        or ammonia_ug_n_l is None
        or soluble_reactive_p_ug_p_l is None
    ):
        return None
    if soluble_reactive_p_ug_p_l <= 0:
        return None
    din_umol = (nitrate_nitrite_mg_n_l * 1000.0 + ammonia_ug_n_l) / ATOMIC_WEIGHT_N
    srp_umol = soluble_reactive_p_ug_p_l / ATOMIC_WEIGHT_P
    return float(din_umol / srp_umol)


def _validate_value(name: str, value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise InvalidInputError(f"Feature '{name}' must be numeric or None, got bool.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise InvalidInputError(f"Feature '{name}' must be numeric, got {value!r}.") from exc
    if np.isnan(num) or np.isinf(num):
        return None
    if name in FEATURE_BOUNDS:
        lo, hi = FEATURE_BOUNDS[name]
        if not (lo <= num <= hi):
            raise InvalidInputError(
                f"Feature '{name}'={num} is outside allowed physical range [{lo}, {hi}]."
            )
    return num


def _chla_to_proxy_tier(chla_ug_l: float) -> str:
    if chla_ug_l < 12.0:
        return "Low"
    if chla_ug_l < 50.0:
        return "Moderate"
    return "High"


def predict_hab_risk(
    features: dict[str, float | None],
    *,
    use_core_fallback: bool = False,
    month: int | None = None,
) -> dict[str, Any]:
    """Predict project-defined chlorophyll-a biomass proxy risk (Low/Moderate/High).

    Args:
        features: Mapping of canonical NOAA snake_case feature names to values.
            Never pass extracted_chla, phycocyanin, or microcystin — they are ignored/rejected.
        use_core_fallback: When True, uses hab_classifier_core.joblib (4 core features).
        month: Optional sampling month (1–12) used to derive month_sin/month_cos if needed.
    """
    forbidden_passed = set(features) & {
        "extracted_chla",
        "extracted_phycocyanin",
        "particulate_microcystin",
        "dissolved_microcystin",
    }
    if forbidden_passed:
        raise InvalidInputError(
            f"Leakage-prone columns are forbidden in classification inputs: {sorted(forbidden_passed)}"
        )

    artifact_file = CLASSIFIER_CORE_FILE if use_core_fallback else CLASSIFIER_BEST_FILE
    bundle = _load_bundle(artifact_file).raw
    expected_features: list[str] = bundle["feature_names"]
    class_labels: list[str] = bundle["class_labels"]
    pipeline = bundle["pipeline"]

    row: dict[str, float | None] = {}
    for fname in expected_features:
        row[fname] = _validate_value(fname, features.get(fname))

    # Derive seasonal cyclical features if requested and month was provided
    if month is not None:
        if not (1 <= int(month) <= 12):
            raise InvalidInputError(f"month must be between 1 and 12, got {month}.")
        if "month_sin" in expected_features and row.get("month_sin") is None:
            row["month_sin"] = float(np.sin(2.0 * np.pi * (int(month) - 1.0) / 12.0))
        if "month_cos" in expected_features and row.get("month_cos") is None:
            row["month_cos"] = float(np.cos(2.0 * np.pi * (int(month) - 1.0) / 12.0))

    # Auto-compute molar DIN:SRP ratio if missing and components are valid
    if "molar_din_srp_ratio" in expected_features and row.get("molar_din_srp_ratio") is None:
        row["molar_din_srp_ratio"] = compute_molar_din_srp(
            row.get("nitrate_nitrite"),
            row.get("ammonia"),
            row.get("soluble_reactive_p"),
        )

    present_count = sum(1 for v in row.values() if v is not None)
    if present_count == 0:
        raise InvalidInputError("At least one valid water-quality feature value must be provided.")

    missing_features = [k for k, v in row.items() if v is None]
    X_input = pd.DataFrame([row], columns=expected_features)
    probs = pipeline.predict_proba(X_input)[0]
    pred_idx = int(np.argmax(probs))

    return {
        "risk_level": class_labels[pred_idx],
        "probabilities": {
            lbl: round(float(probs[i]), 4) for i, lbl in enumerate(class_labels)
        },
        "confidence": round(float(probs[pred_idx]), 4),
        "model_name": bundle["model_name"],
        "feature_set": bundle["feature_set"],
        "artifact_file": artifact_file,
        "missing_features_imputed_with_train_median": missing_features,
        "note": bundle.get(
            "disclaimer",
            "Project-defined chlorophyll-a biomass proxy prediction, not confirmation of toxicity.",
        ),
    }


def forecast_next_chla(
    *,
    chla_t: float,
    horizon_days: int = 7,
    chla_lag1: float | None = None,
    chla_lag2: float | None = None,
    origin_features: dict[str, float | None] | None = None,
    origin_month: int | None = None,
) -> dict[str, Any]:
    """Forecast next-visit Surface chlorophyll-a (µg/L) at a monitoring station.

    All inputs MUST reflect observations collected strictly at or before origin date t.
    Forecasts across gaps > 35 days (winter breaks) are rejected.
    """
    bundle = _load_bundle(FORECASTER_BEST_FILE).raw
    max_gap = int(bundle.get("max_gap_days", 35))

    chla_t_val = _validate_value("chla_t", chla_t)
    if chla_t_val is None:
        raise InvalidInputError("chla_t (origin Chlorophyll-a µg/L) is required for forecasting.")

    horizon_val = _validate_value("horizon_days", horizon_days)
    if horizon_val is None or horizon_val < 1 or horizon_val > max_gap:
        raise InvalidInputError(
            f"horizon_days must be between 1 and {max_gap} days (cannot forecast across seasonal breaks)."
        )

    lag1_val = _validate_value("chla_lag1", chla_lag1)
    lag2_val = _validate_value("chla_lag2", chla_lag2)
    orig = origin_features or {}

    chla_diff1 = (chla_t_val - lag1_val) if lag1_val is not None else None
    chla_roll2 = (chla_t_val + lag1_val) / 2.0 if lag1_val is not None else chla_t_val

    row: dict[str, float | None] = {
        "chla_t": chla_t_val,
        "chla_lag1": lag1_val,
        "chla_lag2": lag2_val,
        "chla_diff1": chla_diff1,
        "chla_roll2_mean": chla_roll2,
        "horizon_days": horizon_val,
        "ctd_temp_t": _validate_value("ctd_temp", orig.get("ctd_temp")),
        "ctd_dissolved_oxygen_t": _validate_value("ctd_dissolved_oxygen", orig.get("ctd_dissolved_oxygen")),
        "nitrate_nitrite_t": _validate_value("nitrate_nitrite", orig.get("nitrate_nitrite")),
        "soluble_reactive_p_t": _validate_value("soluble_reactive_p", orig.get("soluble_reactive_p")),
        "total_p_t": _validate_value("total_p", orig.get("total_p")),
        "ammonia_t": _validate_value("ammonia", orig.get("ammonia")),
        "turbidity_t": _validate_value("turbidity", orig.get("turbidity")),
        "secchi_depth_t": _validate_value("secchi_depth", orig.get("secchi_depth")),
        "ctd_specific_conductivity_t": _validate_value(
            "ctd_specific_conductivity", orig.get("ctd_specific_conductivity")
        ),
        "molar_din_srp_ratio_t": _validate_value(
            "molar_din_srp_ratio", orig.get("molar_din_srp_ratio")
        ),
        "month_sin_t": None,
        "month_cos_t": None,
    }

    if row["molar_din_srp_ratio_t"] is None:
        row["molar_din_srp_ratio_t"] = compute_molar_din_srp(
            row["nitrate_nitrite_t"], row["ammonia_t"], row["soluble_reactive_p_t"]
        )

    if origin_month is not None:
        if not (1 <= int(origin_month) <= 12):
            raise InvalidInputError(f"origin_month must be between 1 and 12, got {origin_month}.")
        row["month_sin_t"] = float(np.sin(2.0 * np.pi * (int(origin_month) - 1.0) / 12.0))
        row["month_cos_t"] = float(np.cos(2.0 * np.pi * (int(origin_month) - 1.0) / 12.0))

    expected_features: list[str] = bundle["feature_names"]
    X_input = pd.DataFrame([row], columns=expected_features)
    pred_log = float(bundle["pipeline"].predict(X_input)[0])
    pred_chla = max(0.0, float(np.expm1(pred_log)))

    return {
        "predicted_chlorophyll_a_ug_L": round(pred_chla, 2),
        "derived_risk_level": _chla_to_proxy_tier(pred_chla),
        "horizon_days": int(horizon_val),
        "persistence_baseline_ug_L": round(chla_t_val, 2),
        "model_name": bundle["model_name"],
        "best_overall_including_persistence": bundle.get("best_overall_including_persistence"),
        "artifact_file": FORECASTER_BEST_FILE,
        "note": (
            "Rolling one-step-ahead station forecast trained in log1p space on "
            "2012–2018 NOAA GLERL/CIGLR Surface samples (typical horizon ~7 days)."
        ),
    }
