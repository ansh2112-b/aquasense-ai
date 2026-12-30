"""Step 4: Reproducible HAB biomass-proxy risk classification training & evaluation.

Compares Feature Sets A (Core), B (Core + Seasonal), and C (Enriched) across
Logistic Regression, Random Forest, and XGBoost on strict chronological splits:
    - Train: 2012–2018
    - Validation: 2019–2020 (model selection)
    - Test: 2021–2022 (final evaluation ONLY)

Also performs BDL sensitivity comparison (DL/2 vs 0 vs DL) on Train -> Val for the
selected winner and cross-checks final Test predictions against independent
particulate_microcystin (> 1 ug/L).

Usage:
    python backend/ml/train_hab_classifier.py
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = REPO_ROOT / "backend" / "data" / "processed"
ARTIFACTS_DIR = REPO_ROOT / "backend" / "artifacts"
REPORTS_DIR = REPO_ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

RANDOM_SEED = 42
ATOMIC_WEIGHT_N = 14.0067
ATOMIC_WEIGHT_P = 30.97376

CLASS_LABELS = ["Low", "Moderate", "High"]
LABEL_TO_INT = {lbl: idx for idx, lbl in enumerate(CLASS_LABELS)}

FORBIDDEN_LEAKAGE_COLS = {
    "extracted_chla",
    "extracted_chla_raw",
    "extracted_phycocyanin",
    "extracted_phycocyanin_raw",
    "particulate_microcystin",
    "particulate_microcystin_raw",
    "dissolved_microcystin",
    "dissolved_microcystin_raw",
    "chla_proxy_risk",
}

FEATURE_SETS: dict[str, list[str]] = {
    "A_core": [
        "ctd_temp",
        "ctd_dissolved_oxygen",
        "nitrate_nitrite",
        "soluble_reactive_p",
    ],
    "B_core_seasonal": [
        "ctd_temp",
        "ctd_dissolved_oxygen",
        "nitrate_nitrite",
        "soluble_reactive_p",
        "month_sin",
        "month_cos",
    ],
    "C_enriched": [
        "ctd_temp",
        "ctd_dissolved_oxygen",
        "nitrate_nitrite",
        "soluble_reactive_p",
        "total_p",
        "ammonia",
        "ctd_specific_conductivity",
        "turbidity",
        "secchi_depth",
        "molar_din_srp_ratio",
    ],
}

FEATURE_UNITS: dict[str, str] = {
    "ctd_temp": "°C",
    "ctd_dissolved_oxygen": "mg/L",
    "nitrate_nitrite": "mg N/L",
    "soluble_reactive_p": "µg P/L",
    "month_sin": "unitless [-1, 1]",
    "month_cos": "unitless [-1, 1]",
    "total_p": "µg P/L",
    "ammonia": "µg N/L",
    "ctd_specific_conductivity": "µS/cm",
    "turbidity": "NTU",
    "secchi_depth": "m",
    "molar_din_srp_ratio": "mol N / mol P",
}

NAVY = "#0a2540"
BLUE = "#0369a1"
CYAN = "#06b6d4"


def build_pipeline(model_name: str) -> Pipeline:
    """Create a complete leak-free preprocessing + estimator pipeline."""
    if model_name == "LogisticRegression":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=2000,
                        C=1.0,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        )
    if model_name == "RandomForest":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=400,
                        max_depth=8,
                        min_samples_leaf=3,
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    if model_name == "XGBoost":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=300,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        min_child_weight=2,
                        objective="multi:softprob",
                        num_class=len(CLASS_LABELS),
                        eval_metric="mlogloss",
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def fit_pipeline(pipe: Pipeline, model_name: str, X_train: pd.DataFrame, y_train: np.ndarray) -> Pipeline:
    if model_name == "XGBoost":
        # Sample weights computed strictly from training labels
        weights = compute_sample_weight(class_weight="balanced", y=y_train)
        pipe.fit(X_train, y_train, model__sample_weight=weights)
    else:
        pipe.fit(X_train, y_train)
    return pipe


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1s, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    per_class = {
        lbl: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1s[i]), 4),
            "support": int(sup[i]),
        }
        for i, lbl in enumerate(CLASS_LABELS)
    }
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "high_risk_recall": round(float(rec[2]), 4),
        "high_risk_precision": round(float(prec[2]), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "sample_count": int(len(y_true)),
    }


def apply_bdl_strategy(df: pd.DataFrame, strategy: str) -> pd.DataFrame:
    """Return copy of df substituting documented-DL BDL entries with 0, DL/2, or DL.

    Generic 'bdl_undocumented_dl' rows ALWAYS remain NaN (no invented DL).
    Recomputes molar_din_srp_ratio consistently after substitution.
    """
    out = df.copy()
    factor = {"zero": 0.0, "half_dl": 0.5, "full_dl": 1.0}[strategy]

    for col in ("nitrate_nitrite", "soluble_reactive_p", "ammonia", "secchi_depth"):
        status_col = f"{col}_parse_status"
        dl_col = f"{col}_dl"
        if status_col in out.columns and dl_col in out.columns:
            mask = (out[status_col] == "bdl_documented_dl") & out[dl_col].notna()
            out.loc[mask, col] = out.loc[mask, dl_col].astype(float) * factor

    # Recompute molar_din_srp_ratio consistently (strictly where SRP > 0)
    valid = (
        out["nitrate_nitrite"].notna()
        & out["ammonia"].notna()
        & out["soluble_reactive_p"].notna()
        & (out["soluble_reactive_p"] > 0)
    )
    din_umol = (out["nitrate_nitrite"] * 1000.0 + out["ammonia"]) / ATOMIC_WEIGHT_N
    srp_umol = out["soluble_reactive_p"] / ATOMIC_WEIGHT_P
    out["molar_din_srp_ratio"] = np.where(valid, din_umol / srp_umol, np.nan)
    return out


def plot_model_comparison(results: list[dict]) -> None:
    set_order = ["A_core", "B_core_seasonal", "C_enriched"]
    set_labels = ["Set A: Core\n(4 features)", "Set B: Core + Seasonal\n(6 features)", "Set C: Enriched\n(10 features)"]
    models = ["LogisticRegression", "RandomForest", "XGBoost"]
    colors = [NAVY, BLUE, CYAN]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(set_order))
    width = 0.25

    for ax, metric, title in [
        (axes[0], "macro_f1", "Validation Macro-F1 (2019–2020)"),
        (axes[1], "high_risk_recall", "Validation High-Risk Recall (2019–2020)"),
    ]:
        for i, (m, c) in enumerate(zip(models, colors)):
            vals = [
                next(r["val_metrics"][metric] for r in results if r["feature_set"] == s and r["model"] == m)
                for s in set_order
            ]
            bars = ax.bar(x + (i - 1) * width, vals, width, label=m, color=c)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(set_labels)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", color="#e2e8f0")
        ax.legend(fontsize=8, frameon=True, facecolor="white")

    fig.suptitle("HAB Biomass-Proxy Risk Classifier Comparison (Chronological Val Split)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "08_classifier_model_comparison.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrices(val_res: dict, test_res: dict, winner_title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, res, title in [
        (axes[0], val_res, f"Validation (2019–2020, n={val_res['sample_count']})\nMacro-F1={val_res['macro_f1']:.3f} | High Recall={val_res['high_risk_recall']:.3f}"),
        (axes[1], test_res, f"Final Test (2021–2022, n={test_res['sample_count']})\nMacro-F1={test_res['macro_f1']:.3f} | High Recall={test_res['high_risk_recall']:.3f}"),
    ]:
        cm = np.array(res["confusion_matrix"])
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
        ax.imshow(cm_pct, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(CLASS_LABELS)
        ax.set_yticklabels(CLASS_LABELS)
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(False)
        for i in range(3):
            for j in range(3):
                val = cm[i, j]
                pct = cm_pct[i, j] * 100
                txt_color = "white" if cm_pct[i, j] > 0.55 else "#0f172a"
                ax.text(j, i, f"{val}\n({pct:.0f}%)", ha="center", va="center", fontsize=9.5, fontweight="bold", color=txt_color)

    fig.suptitle(f"Winning HAB Proxy Classifier Confusion Matrices — {winner_title}", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "09_classifier_confusion_matrices.png", dpi=150)
    plt.close(fig)


def plot_feature_importance(pipe: Pipeline, model_name: str, feature_names: list[str], set_name: str) -> list[dict]:
    est = pipe.named_steps["model"]
    if hasattr(est, "feature_importances_"):
        importances = est.feature_importances_.astype(float)
        metric_label = "Feature Importance (Gain/Gini)"
    elif hasattr(est, "coef_"):
        importances = np.mean(np.abs(est.coef_), axis=0).astype(float)
        metric_label = "Mean |Standardized Coefficient|"
    else:
        return []

    order = np.argsort(importances)
    names_sorted = [feature_names[i] for i in order]
    vals_sorted = [float(importances[i]) for i in order]

    fig, ax = plt.subplots(figsize=(8.8, max(3.6, 0.48 * len(names_sorted) + 1.2)))
    ax.barh(names_sorted, vals_sorted, color=BLUE, edgecolor="white")
    ax.set_xlabel(metric_label)
    ax.set_title(f"Feature Influence — {model_name} ({set_name})", fontweight="bold")
    ax.grid(axis="x", color="#e2e8f0")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "10_classifier_feature_importance.png", dpi=150)
    plt.close(fig)

    return [
        {"feature": feature_names[i], "importance": round(float(importances[i]), 4)}
        for i in reversed(order)
    ]


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Anti-leakage assertion on every feature set
    for sname, cols in FEATURE_SETS.items():
        overlap = set(cols) & FORBIDDEN_LEAKAGE_COLS
        assert not overlap, f"LEAKAGE DETECTED in {sname}: {overlap}"

    df_all = pd.read_csv(PROCESSED_DIR / "noaa_lake_erie_surface_clean.csv", low_memory=False)
    n_surface_total = int(len(df_all))
    df = df_all.dropna(subset=["chla_proxy_risk"]).copy()
    n_excluded_no_label = n_surface_total - int(len(df))

    # Strict chronological split verification
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()
    assert train_df["date"].max() < val_df["date"].min(), "Chronological violation train/val"
    assert val_df["date"].max() < test_df["date"].min(), "Chronological violation val/test"

    y_train = train_df["chla_proxy_risk"].map(LABEL_TO_INT).to_numpy()
    y_val = val_df["chla_proxy_risk"].map(LABEL_TO_INT).to_numpy()
    y_test = test_df["chla_proxy_risk"].map(LABEL_TO_INT).to_numpy()

    # Train & compare all 9 combinations on baseline DL/2 strategy (Validation ONLY!)
    comparison_results: list[dict] = []
    trained_pipelines: dict[tuple[str, str], Pipeline] = {}

    for set_name, cols in FEATURE_SETS.items():
        X_tr = train_df[cols]
        X_va = val_df[cols]
        for model_name in ("LogisticRegression", "RandomForest", "XGBoost"):
            pipe = build_pipeline(model_name)
            fit_pipeline(pipe, model_name, X_tr, y_train)
            val_pred = pipe.predict(X_va)
            val_metrics = evaluate_predictions(y_val, val_pred)

            comparison_results.append(
                {
                    "feature_set": set_name,
                    "features": cols,
                    "model": model_name,
                    "val_metrics": val_metrics,
                }
            )
            trained_pipelines[(set_name, model_name)] = pipe
            print(
                f"[VAL] {set_name:16s} | {model_name:18s} | "
                f"Macro-F1={val_metrics['macro_f1']:.4f} | "
                f"HighRecall={val_metrics['high_risk_recall']:.4f} | "
                f"Acc={val_metrics['accuracy']:.4f}"
            )

    # Select winning model strictly by Validation Macro-F1 (tie-break: High-Risk Recall)
    best_entry = max(
        comparison_results,
        key=lambda r: (r["val_metrics"]["macro_f1"], r["val_metrics"]["high_risk_recall"]),
    )
    best_set = best_entry["feature_set"]
    best_model = best_entry["model"]
    best_cols = best_entry["features"]
    best_pipe = trained_pipelines[(best_set, best_model)]

    print(f"\n>>> SELECTED ON VALIDATION: {best_set} + {best_model} (Val Macro-F1={best_entry['val_metrics']['macro_f1']:.4f})")

    # BDL sensitivity comparison on winner (Train -> Val ONLY, Test untouched!)
    bdl_sensitivity: dict[str, dict] = {}
    for strategy in ("zero", "half_dl", "full_dl"):
        df_sub = apply_bdl_strategy(df, strategy)
        tr_s = df_sub[df_sub["split"] == "train"]
        va_s = df_sub[df_sub["split"] == "val"]
        pipe_s = build_pipeline(best_model)
        fit_pipeline(pipe_s, best_model, tr_s[best_cols], y_train)
        va_pred_s = pipe_s.predict(va_s[best_cols])
        bdl_sensitivity[strategy] = evaluate_predictions(y_val, va_pred_s)
        print(
            f"[BDL SENSITIVITY / VAL] {strategy:8s} | "
            f"Macro-F1={bdl_sensitivity[strategy]['macro_f1']:.4f} | "
            f"HighRecall={bdl_sensitivity[strategy]['high_risk_recall']:.4f}"
        )

    # Final ONE-TIME evaluation on untouched 2021-2022 Test split
    test_pred = best_pipe.predict(test_df[best_cols])
    test_metrics = evaluate_predictions(y_test, test_pred)
    print(
        f"\n>>> FINAL TEST (2021–2022, n={test_metrics['sample_count']}): "
        f"Macro-F1={test_metrics['macro_f1']:.4f} | "
        f"HighRecall={test_metrics['high_risk_recall']:.4f} | "
        f"Acc={test_metrics['accuracy']:.4f}"
    )

    # Also compute final Test metrics on Core (Set A) winner for honest deployment reference
    best_core = max(
        [r for r in comparison_results if r["feature_set"] == "A_core"],
        key=lambda r: (r["val_metrics"]["macro_f1"], r["val_metrics"]["high_risk_recall"]),
    )
    core_pipe = trained_pipelines[("A_core", best_core["model"])]
    core_test_metrics = evaluate_predictions(y_test, core_pipe.predict(test_df[FEATURE_SETS["A_core"]]))

    # Independent cross-check: predicted High risk vs actual particulate_microcystin > 1 ug/L on Test
    mc_check = {}
    test_mc = test_df["particulate_microcystin"]
    mc_valid_mask = test_mc.notna().to_numpy()
    for i, lbl in enumerate(CLASS_LABELS):
        sel = (test_pred == i) & mc_valid_mask
        n_sel = int(sel.sum())
        n_gt1 = int((test_mc.to_numpy()[sel] > 1.0).sum()) if n_sel else 0
        mc_check[lbl] = {
            "n_predicted_with_mc": n_sel,
            "n_mc_gt_1_ug_L": n_gt1,
            "pct_mc_gt_1_ug_L": round(100.0 * n_gt1 / n_sel, 1) if n_sel else 0.0,
        }

    # Generate charts
    plot_model_comparison(comparison_results)
    plot_confusion_matrices(best_entry["val_metrics"], test_metrics, f"{best_model} ({best_set})")
    importances = plot_feature_importance(best_pipe, best_model, best_cols, best_set)

    # Save complete preprocessing + model pipeline artifact + metadata
    artifact_name = "hab_classifier_best.joblib"
    artifact_path = ARTIFACTS_DIR / artifact_name
    bundle = {
        "pipeline": best_pipe,
        "model_name": best_model,
        "feature_set": best_set,
        "feature_names": best_cols,
        "feature_units": {c: FEATURE_UNITS[c] for c in best_cols},
        "class_labels": CLASS_LABELS,
        "proxy_thresholds_ug_L": {"Low": "<12", "Moderate": "12 to <50", "High": ">=50"},
        "random_seed": RANDOM_SEED,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_period": "2012-2018",
        "val_period": "2019-2020",
        "test_period": "2021-2022",
        "bdl_baseline_strategy": "half_dl (documented DL only; generic bdl kept NaN)",
        "disclaimer": (
            "Predicts project-defined chlorophyll-a algal biomass proxy tiers from abiotic "
            "surface water-quality features. Does NOT directly confirm cyanotoxin presence."
        ),
    }
    joblib.dump(bundle, artifact_path)

    # Also save core-set fallback bundle transparently
    core_artifact_name = "hab_classifier_core.joblib"
    joblib.dump(
        {
            **bundle,
            "pipeline": core_pipe,
            "model_name": best_core["model"],
            "feature_set": "A_core",
            "feature_names": FEATURE_SETS["A_core"],
            "feature_units": {c: FEATURE_UNITS[c] for c in FEATURE_SETS["A_core"]},
        },
        ARTIFACTS_DIR / core_artifact_name,
    )

    metrics_payload = {
        "task": "HAB Biomass-Proxy Risk Classification (Surface samples only)",
        "trained_at_utc": bundle["trained_at_utc"],
        "random_seed": RANDOM_SEED,
        "excluded_forbidden_leakage_columns": sorted(FORBIDDEN_LEAKAGE_COLS),
        "sample_counts": {
            "surface_total": n_surface_total,
            "excluded_missing_chla_label": n_excluded_no_label,
            "train_2012_2018": int(len(train_df)),
            "val_2019_2020": int(len(val_df)),
            "test_2021_2022": int(len(test_df)),
        },
        "class_labels": CLASS_LABELS,
        "proxy_thresholds_ug_L": bundle["proxy_thresholds_ug_L"],
        "selected_model": {
            "artifact_file": artifact_name,
            "model_name": best_model,
            "feature_set": best_set,
            "feature_names": best_cols,
            "feature_units": bundle["feature_units"],
            "selection_criterion": "Highest Validation (2019–2020) Macro-F1; tie-break High-Risk Recall",
            "val_metrics": best_entry["val_metrics"],
            "test_metrics": test_metrics,
            "feature_importances": importances,
            "test_microcystin_crosscheck": mc_check,
        },
        "core_reference_model": {
            "artifact_file": core_artifact_name,
            "model_name": best_core["model"],
            "feature_set": "A_core",
            "feature_names": FEATURE_SETS["A_core"],
            "val_metrics": best_core["val_metrics"],
            "test_metrics": core_test_metrics,
        },
        "validation_comparison_all_9": comparison_results,
        "bdl_sensitivity_val": bdl_sensitivity,
        "limitations": [
            "pH is absent from official NOAA GLERL/CIGLR discrete field-sampling CSVs (2012–2022) and was not fabricated.",
            "Target labels reflect chlorophyll-a biomass proxy categories, not confirmed toxin presence.",
            "Set C includes total_p, turbidity, and secchi_depth, which are optical/total measurements physically correlated with suspended algal cells.",
            "Model trained on Western Lake Erie surface waters (Apr–Nov); generalization to other lakes or Scum mats is unvalidated.",
        ],
    }

    metrics_path = ARTIFACTS_DIR / "hab_classifier_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"\nSaved classifier bundle -> {artifact_path}")
    print(f"Saved core fallback bundle -> {ARTIFACTS_DIR / core_artifact_name}")
    print(f"Saved metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
