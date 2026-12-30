"""Step 5: Reproducible rolling one-step-ahead Surface Chlorophyll-a forecasting pipeline.

Framing:
    Rolling one-step-ahead forecasting per monitoring station.
    Given observations up to sampling date t (origin), predict extracted_chla (µg/L)
    at the SAME station's next sampling date t+1 within the same season.

Strict anti-leakage & seasonal-gap rules:
    - Lag chains are computed separately per station, sorted chronologically.
    - Any gap > 35 days resets lag features to NaN and excludes the target pair (no
      cross-winter forecasting from October to April/May).
    - Origin date t and target date t+1 MUST fall in the same chronological split
      (Train: 2012–2018, Val: 2019–2020, Test: 2021–2022).
    - Zero target-date (t+1) or future measurements are ever used as predictors.
    - Imputers are fitted on Train data only.

Usage:
    python backend/ml/train_hab_forecaster.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = REPO_ROOT / "backend" / "data" / "processed"
ARTIFACTS_DIR = REPO_ROOT / "backend" / "artifacts"
FIG_DIR = REPO_ROOT / "reports" / "figures"

RANDOM_SEED = 42
MAX_GAP_DAYS = 35
CLASS_LABELS = ["Low", "Moderate", "High"]

FORECAST_FEATURES = [
    "chla_t",
    "chla_lag1",
    "chla_lag2",
    "chla_diff1",
    "chla_roll2_mean",
    "horizon_days",
    "ctd_temp_t",
    "ctd_dissolved_oxygen_t",
    "nitrate_nitrite_t",
    "soluble_reactive_p_t",
    "total_p_t",
    "ammonia_t",
    "turbidity_t",
    "secchi_depth_t",
    "ctd_specific_conductivity_t",
    "molar_din_srp_ratio_t",
    "month_sin_t",
    "month_cos_t",
]

FEATURE_UNITS = {
    "chla_t": "µg/L (origin t)",
    "chla_lag1": "µg/L (t-1, <=35d gap)",
    "chla_lag2": "µg/L (t-2, <=35d gaps)",
    "chla_diff1": "µg/L (chla_t - chla_lag1)",
    "chla_roll2_mean": "µg/L (mean of t & t-1)",
    "horizon_days": "days (target_date - origin_date)",
    "ctd_temp_t": "°C",
    "ctd_dissolved_oxygen_t": "mg/L",
    "nitrate_nitrite_t": "mg N/L",
    "soluble_reactive_p_t": "µg P/L",
    "total_p_t": "µg P/L",
    "ammonia_t": "µg N/L",
    "turbidity_t": "NTU",
    "secchi_depth_t": "m",
    "ctd_specific_conductivity_t": "µS/cm",
    "molar_din_srp_ratio_t": "mol N / mol P",
    "month_sin_t": "unitless [-1, 1]",
    "month_cos_t": "unitless [-1, 1]",
}

NAVY = "#0a2540"
BLUE = "#0369a1"
CYAN = "#06b6d4"
ROSE = "#e11d48"
AMBER = "#d97706"


def to_risk_int(chla_vals: np.ndarray) -> np.ndarray:
    return np.where(chla_vals < 12.0, 0, np.where(chla_vals < 50.0, 1, 2))


def build_forecast_table(surface: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Construct rolling one-step-ahead station pairs resetting lags across gaps > 35 days."""
    df = surface.copy()
    df["date_dt"] = pd.to_datetime(df["date"])
    df = df.sort_values(["station_name", "date_dt"]).reset_index(drop=True)

    rows = []
    excluded = {
        "missing_origin_chla": 0,
        "missing_target_chla": 0,
        "gap_gt_35_days_seasonal": 0,
        "cross_split_pair": 0,
        "last_visit_of_station": 0,
        "excel_date_corrupt_station": 0,
    }

    for st, grp in df.groupby("station_name", sort=True):
        grp = grp.sort_values("date_dt").reset_index(drop=True)
        if bool(grp["station_excel_date_flag"].any()):
            excluded["excel_date_corrupt_station"] += int(len(grp))
            continue

        n = len(grp)
        for i in range(n):
            if i == n - 1:
                excluded["last_visit_of_station"] += 1
                continue

            cur = grp.iloc[i]
            nxt = grp.iloc[i + 1]

            gap_next = int((nxt["date_dt"] - cur["date_dt"]).days)
            if gap_next <= 0:
                continue
            if gap_next > MAX_GAP_DAYS:
                excluded["gap_gt_35_days_seasonal"] += 1
                continue
            if cur["split"] != nxt["split"]:
                excluded["cross_split_pair"] += 1
                continue
            if pd.isna(cur["extracted_chla"]):
                excluded["missing_origin_chla"] += 1
                continue
            if pd.isna(nxt["extracted_chla"]):
                excluded["missing_target_chla"] += 1
                continue

            # Historical lag1 (strictly <= 35 days prior)
            lag1_chla = np.nan
            lag2_chla = np.nan
            if i >= 1:
                prev1 = grp.iloc[i - 1]
                gap1 = int((cur["date_dt"] - prev1["date_dt"]).days)
                if 0 < gap1 <= MAX_GAP_DAYS and pd.notna(prev1["extracted_chla"]):
                    lag1_chla = float(prev1["extracted_chla"])
                    if i >= 2:
                        prev2 = grp.iloc[i - 2]
                        gap2 = int((prev1["date_dt"] - prev2["date_dt"]).days)
                        if 0 < gap2 <= MAX_GAP_DAYS and pd.notna(prev2["extracted_chla"]):
                            lag2_chla = float(prev2["extracted_chla"])

            chla_t = float(cur["extracted_chla"])
            chla_diff1 = chla_t - lag1_chla if not np.isnan(lag1_chla) else np.nan
            chla_roll2 = (chla_t + lag1_chla) / 2.0 if not np.isnan(lag1_chla) else chla_t

            rows.append(
                {
                    "station_name": st,
                    "origin_date": str(cur["date"]),
                    "target_date": str(nxt["date"]),
                    "split": str(cur["split"]),
                    "horizon_days": gap_next,
                    "chla_t": chla_t,
                    "chla_lag1": lag1_chla,
                    "chla_lag2": lag2_chla,
                    "chla_diff1": chla_diff1,
                    "chla_roll2_mean": chla_roll2,
                    "ctd_temp_t": cur["ctd_temp"],
                    "ctd_dissolved_oxygen_t": cur["ctd_dissolved_oxygen"],
                    "nitrate_nitrite_t": cur["nitrate_nitrite"],
                    "soluble_reactive_p_t": cur["soluble_reactive_p"],
                    "total_p_t": cur["total_p"],
                    "ammonia_t": cur["ammonia"],
                    "turbidity_t": cur["turbidity"],
                    "secchi_depth_t": cur["secchi_depth"],
                    "ctd_specific_conductivity_t": cur["ctd_specific_conductivity"],
                    "molar_din_srp_ratio_t": cur["molar_din_srp_ratio"],
                    "month_sin_t": cur["month_sin"],
                    "month_cos_t": cur["month_cos"],
                    "target_chla_next": float(nxt["extracted_chla"]),
                }
            )

    out_df = pd.DataFrame(rows).sort_values(["origin_date", "station_name"]).reset_index(drop=True)
    # Programmatic anti-leakage assertion
    assert (pd.to_datetime(out_df["origin_date"]) < pd.to_datetime(out_df["target_date"])).all()
    assert (out_df["horizon_days"] <= MAX_GAP_DAYS).all()
    return out_df, excluded


def eval_regression(y_true_ug: np.ndarray, y_pred_ug: np.ndarray) -> dict:
    y_pred_ug = np.clip(y_pred_ug, 0.0, None)
    yt_log = np.log1p(y_true_ug)
    yp_log = np.log1p(y_pred_ug)

    y_true_cls = to_risk_int(y_true_ug)
    y_pred_cls = to_risk_int(y_pred_ug)

    return {
        "sample_count": int(len(y_true_ug)),
        "ug_L": {
            "mae": round(float(mean_absolute_error(y_true_ug, y_pred_ug)), 3),
            "rmse": round(float(np.sqrt(mean_squared_error(y_true_ug, y_pred_ug))), 3),
            "r2": round(float(r2_score(y_true_ug, y_pred_ug)), 4),
        },
        "log1p": {
            "mae": round(float(mean_absolute_error(yt_log, yp_log)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(yt_log, yp_log))), 4),
            "r2": round(float(r2_score(yt_log, yp_log)), 4),
        },
        "derived_next_step_risk": {
            "macro_f1": round(float(f1_score(y_true_cls, y_pred_cls, average="macro", zero_division=0)), 4),
            "high_risk_recall": round(float(recall_score(y_true_cls == 2, y_pred_cls == 2, zero_division=0)), 4),
        },
    }


def build_regressor(name: str) -> Pipeline:
    if name == "RandomForest":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=400,
                        max_depth=8,
                        min_samples_leaf=3,
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    if name == "XGBoost":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    XGBRegressor(
                        n_estimators=300,
                        max_depth=4,
                        learning_rate=0.04,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        min_child_weight=3,
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown regressor: {name}")


def plot_timeseries(test_df: pd.DataFrame, pred_persist: np.ndarray, pred_best: np.ndarray, best_name: str) -> None:
    tmp = test_df.copy()
    tmp["pred_persist"] = pred_persist
    tmp["pred_best"] = pred_best
    tmp["target_dt"] = pd.to_datetime(tmp["target_date"])

    fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.6), sharex=False)
    for ax, st in zip(axes, ["WE2", "WE8"]):
        sub = tmp[tmp["station_name"] == st].sort_values("target_dt")
        ax.plot(sub["target_dt"], sub["target_chla_next"], marker="o", color=NAVY, linewidth=2, label="Actual Chl-a (t+1)")
        ax.plot(sub["target_dt"], sub["pred_persist"], linestyle=":", marker="s", markersize=4, color=AMBER, alpha=0.85, label="Persistence (Chl-a t)")
        ax.plot(sub["target_dt"], sub["pred_best"], linestyle="--", marker="^", markersize=5, color=CYAN, linewidth=1.8, label=f"{best_name} Forecast")
        ax.axhline(12, color="#94a3b8", linestyle="--", linewidth=0.8, label="12 µg/L (Moderate)")
        ax.axhline(50, color=ROSE, linestyle="--", linewidth=0.8, label="50 µg/L (High)")
        ax.set_ylabel("Chlorophyll-a (µg/L)")
        ax.set_title(f"Rolling One-Step-Ahead Test Forecast (2021–2022) — Station {st}", fontweight="bold")
        ax.grid(color="#e2e8f0")
        ax.legend(fontsize=8, ncol=3, loc="upper left", frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "11_forecast_comparison_timeseries.png", dpi=150)
    plt.close(fig)


def plot_pred_vs_actual(y_true: np.ndarray, pred_persist: np.ndarray, pred_best: np.ndarray, best_name: str, metrics_p: dict, metrics_b: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    for ax, pred, title, color in [
        (axes[0], pred_persist, f"Persistence Baseline\nRMSE={metrics_p['ug_L']['rmse']:.1f} µg/L | log1p R²={metrics_p['log1p']['r2']:.3f}", AMBER),
        (axes[1], pred_best, f"{best_name} (Selected)\nRMSE={metrics_b['ug_L']['rmse']:.1f} µg/L | log1p R²={metrics_b['log1p']['r2']:.3f}", BLUE),
    ]:
        yt = np.log1p(y_true)
        yp = np.log1p(np.clip(pred, 0.0, None))
        lo, hi = 0.0, max(yt.max(), yp.max()) * 1.05
        ax.scatter(yt, yp, s=22, alpha=0.65, color=color, edgecolors="white", linewidth=0.4)
        ax.plot([lo, hi], [lo, hi], color=NAVY, linestyle="--", linewidth=1.2, label="1:1 Perfect")
        ax.axhline(np.log1p(12), color="#94a3b8", linestyle=":", linewidth=0.9)
        ax.axvline(np.log1p(12), color="#94a3b8", linestyle=":", linewidth=0.9)
        ax.axhline(np.log1p(50), color=ROSE, linestyle=":", linewidth=0.9)
        ax.axvline(np.log1p(50), color=ROSE, linestyle=":", linewidth=0.9)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("Actual log1p(Chl-a µg/L)")
        ax.set_ylabel("Predicted log1p(Chl-a µg/L)")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(color="#e2e8f0")
        ax.legend(fontsize=8, frameon=True, facecolor="white")

    fig.suptitle("Final Test Set (2021–2022) — Rolling One-Step-Ahead Forecast Accuracy", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "12_forecast_predicted_vs_actual.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    surface = pd.read_csv(PROCESSED_DIR / "noaa_lake_erie_surface_clean.csv", low_memory=False)
    fc_df, excluded_counts = build_forecast_table(surface)

    # Save engineered forecasting table separately for full reproducibility
    fc_path = PROCESSED_DIR / "noaa_lake_erie_forecast_pairs.csv"
    fc_df.to_csv(fc_path, index=False)

    train_df = fc_df[fc_df["split"] == "train"].copy()
    val_df = fc_df[fc_df["split"] == "val"].copy()
    test_df = fc_df[fc_df["split"] == "test"].copy()

    # Verify strict temporal separation
    assert train_df["target_date"].max() < val_df["origin_date"].min()
    assert val_df["target_date"].max() < test_df["origin_date"].min()

    X_tr, y_tr_ug = train_df[FORECAST_FEATURES], train_df["target_chla_next"].to_numpy()
    X_va, y_va_ug = val_df[FORECAST_FEATURES], val_df["target_chla_next"].to_numpy()
    X_te, y_te_ug = test_df[FORECAST_FEATURES], test_df["target_chla_next"].to_numpy()

    y_tr_log = np.log1p(y_tr_ug)

    # Horizon statistics
    horizon_stats = {}
    for sp, sub in [("train", train_df), ("val", val_df), ("test", test_df), ("all", fc_df)]:
        h = sub["horizon_days"]
        horizon_stats[sp] = {
            "n_pairs": int(len(sub)),
            "min_days": int(h.min()),
            "p25_days": float(h.quantile(0.25)),
            "median_days": float(h.median()),
            "mean_days": round(float(h.mean()), 2),
            "p75_days": float(h.quantile(0.75)),
            "max_days": int(h.max()),
        }

    # Evaluate Persistence + RandomForest + XGBoost on Validation ONLY
    val_results: dict[str, dict] = {}
    fitted_models: dict[str, Pipeline] = {}

    persist_val = val_df["chla_t"].to_numpy()
    val_results["Persistence"] = eval_regression(y_va_ug, persist_val)
    print(f"[VAL] Persistence   | log1p RMSE={val_results['Persistence']['log1p']['rmse']:.4f} | log1p R²={val_results['Persistence']['log1p']['r2']:.4f} | ug/L RMSE={val_results['Persistence']['ug_L']['rmse']:.2f}")

    for name in ("RandomForest", "XGBoost"):
        pipe = build_regressor(name)
        pipe.fit(X_tr, y_tr_log)
        val_pred_ug = np.clip(np.expm1(pipe.predict(X_va)), 0.0, None)
        val_results[name] = eval_regression(y_va_ug, val_pred_ug)
        fitted_models[name] = pipe
        print(f"[VAL] {name:13s} | log1p RMSE={val_results[name]['log1p']['rmse']:.4f} | log1p R²={val_results[name]['log1p']['r2']:.4f} | ug/L RMSE={val_results[name]['ug_L']['rmse']:.2f}")

    # Select best model on Validation log1p RMSE (most appropriate for skewed algal biomass)
    best_name = min(val_results, key=lambda n: val_results[n]["log1p"]["rmse"])
    print(f"\n>>> SELECTED FORECASTER ON VALIDATION (lowest log1p RMSE): {best_name}")

    # Final untouched Test evaluation (2021–2022)
    persist_test = test_df["chla_t"].to_numpy()
    test_results: dict[str, dict] = {
        "Persistence": eval_regression(y_te_ug, persist_test)
    }
    for name in ("RandomForest", "XGBoost"):
        pred_te_ug = np.clip(np.expm1(fitted_models[name].predict(X_te)), 0.0, None)
        test_results[name] = eval_regression(y_te_ug, pred_te_ug)

    for name, res in test_results.items():
        print(
            f"[TEST 2021–22] {name:13s} | "
            f"log1p RMSE={res['log1p']['rmse']:.4f} | log1p R²={res['log1p']['r2']:.4f} | "
            f"ug/L MAE={res['ug_L']['mae']:.2f} | ug/L RMSE={res['ug_L']['rmse']:.2f} | "
            f"Next-Risk F1={res['derived_next_step_risk']['macro_f1']:.4f}"
        )

    # Save best ML regressor bundle (if Persistence won, still save best ML pipeline with honest note!)
    best_ml_name = min(["RandomForest", "XGBoost"], key=lambda n: val_results[n]["log1p"]["rmse"])
    chosen_ml_for_artifact = best_name if best_name in fitted_models else best_ml_name
    chosen_pipe = fitted_models[chosen_ml_for_artifact]
    chosen_pred_test = np.clip(np.expm1(chosen_pipe.predict(X_te)), 0.0, None)

    plot_timeseries(test_df, persist_test, chosen_pred_test, chosen_ml_for_artifact)
    plot_pred_vs_actual(
        y_te_ug,
        persist_test,
        chosen_pred_test,
        chosen_ml_for_artifact,
        test_results["Persistence"],
        test_results[chosen_ml_for_artifact],
    )

    artifact_name = "hab_forecaster_best.joblib"
    artifact_path = ARTIFACTS_DIR / artifact_name
    bundle = {
        "pipeline": chosen_pipe,
        "model_name": chosen_ml_for_artifact,
        "best_overall_including_persistence": best_name,
        "target_transform": "log1p",
        "inverse_transform": "expm1 (clipped >= 0)",
        "forecast_framing": "rolling_one_step_ahead_per_station",
        "max_gap_days": MAX_GAP_DAYS,
        "feature_names": FORECAST_FEATURES,
        "feature_units": FEATURE_UNITS,
        "random_seed": RANDOM_SEED,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_period": "2012-2018",
        "val_period": "2019-2020",
        "test_period": "2021-2022",
    }
    joblib.dump(bundle, artifact_path)

    metrics_payload = {
        "task": "Rolling One-Step-Ahead Surface Chlorophyll-a Forecasting",
        "evaluation_design": "Rolling one-step-ahead per station; lag chains reset across gaps > 35 days; origin and target strictly within same chronological split.",
        "trained_at_utc": bundle["trained_at_utc"],
        "random_seed": RANDOM_SEED,
        "max_gap_days": MAX_GAP_DAYS,
        "forecast_pairs_csv": str(fc_path.relative_to(REPO_ROOT)),
        "excluded_observations": excluded_counts,
        "horizon_stats": horizon_stats,
        "feature_names": FORECAST_FEATURES,
        "feature_units": FEATURE_UNITS,
        "selected_model_val": best_name,
        "saved_ml_artifact": {
            "artifact_file": artifact_name,
            "model_name": chosen_ml_for_artifact,
            "selection_criterion": "Lowest Validation (2019–2020) log1p RMSE",
        },
        "validation_metrics": val_results,
        "test_metrics_2021_2022": test_results,
        "note_on_outliers": (
            "Training period (2012–2018) contains one extreme real Surface reading "
            "(6,784 µg/L at WE8 on 2015-08-10). Models are trained in log1p space to "
            "stabilize extreme bloom skewness while evaluation is reported honestly on "
            "both log1p and original µg/L scales with zero test-set filtering."
        ),
        "limitations": [
            "Forecasting predicts the next station sampling visit (typical horizon 7 days; max 35 days), not fixed daily intervals.",
            "Cannot forecast across winter off-season gaps (> 35 days).",
            "Does not incorporate meteorological forecasts (wind, river discharge, solar radiation), which drive rapid bloom transport/scum events.",
        ],
    }

    metrics_path = ARTIFACTS_DIR / "hab_forecaster_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"\nSaved forecaster bundle -> {artifact_path}")
    print(f"Saved metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
