"""Automated Phase 2 verification tests for saved HAB artifacts & inference helpers."""

import json
import pytest

from app.config import ARTIFACTS_DIR
from app.services.hab_inference import (
    InvalidInputError,
    compute_molar_din_srp,
    forecast_next_chla,
    predict_hab_risk,
)


def test_classifier_metrics_zero_leakage() -> None:
    """Saved classifier metadata strictly excludes target and independent pigment/toxin columns."""
    metrics_path = ARTIFACTS_DIR / "hab_classifier_metrics.json"
    assert metrics_path.is_file()
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))

    forbidden = {
        "extracted_chla",
        "extracted_phycocyanin",
        "particulate_microcystin",
        "dissolved_microcystin",
    }
    for entry in payload["validation_comparison_all_9"]:
        assert not (set(entry["features"]) & forbidden)
    assert payload["sample_counts"]["test_2021_2022"] == 310


def test_predict_hab_risk_valid_and_validation_guards() -> None:
    """Inference returns valid probability distribution and rejects leakage/invalid inputs."""
    res = predict_hab_risk(
        {
            "ctd_temp": 24.5,
            "ctd_dissolved_oxygen": 7.8,
            "nitrate_nitrite": 0.25,
            "soluble_reactive_p": 4.2,
        },
        use_core_fallback=True,
    )
    assert res["risk_level"] in {"Low", "Moderate", "High"}
    assert abs(sum(res["probabilities"].values()) - 1.0) < 0.01

    # Best artifact works even with partial inputs (missing imputed with train medians)
    res_best = predict_hab_risk(
        {"ctd_temp": 25.0, "nitrate_nitrite": 0.1, "soluble_reactive_p": 3.0},
        month=8,
    )
    assert res_best["risk_level"] in {"Low", "Moderate", "High"}

    # Rejects leakage columns
    with pytest.raises(InvalidInputError):
        predict_hab_risk({"extracted_chla": 40.0})

    # Rejects all-empty input
    with pytest.raises(InvalidInputError):
        predict_hab_risk({})

    # Rejects physically impossible temperature
    with pytest.raises(InvalidInputError):
        predict_hab_risk({"ctd_temp": 120.0})


def test_forecast_next_chla_valid_and_gap_guard() -> None:
    """Forecaster predicts non-negative Chl-a and rejects seasonal gaps > 35 days."""
    res = forecast_next_chla(
        chla_t=28.0,
        chla_lag1=20.0,
        horizon_days=7,
        origin_month=8,
        origin_features={"ctd_temp": 24.8, "nitrate_nitrite": 0.15, "soluble_reactive_p": 2.5},
    )
    assert res["predicted_chlorophyll_a_ug_L"] >= 0.0
    assert res["derived_risk_level"] in {"Low", "Moderate", "High"}

    with pytest.raises(InvalidInputError):
        forecast_next_chla(chla_t=28.0, horizon_days=90)


def test_molar_din_srp_math() -> None:
    """Verify exact unit conversion (mg N/L -> ug N/L) and IUPAC atomic weight ratio."""
    ratio = compute_molar_din_srp(
        nitrate_nitrite_mg_n_l=0.140067,  # 10 umol N/L
        ammonia_ug_n_l=14.0067,           # 1 umol N/L -> total DIN = 11 umol N/L
        soluble_reactive_p_ug_p_l=30.97376,  # 1 umol P/L
    )
    assert ratio is not None
    assert abs(ratio - 11.0) < 1e-6
    assert compute_molar_din_srp(0.1, 10.0, 0.0) is None
    assert compute_molar_din_srp(0.1, None, 5.0) is None
