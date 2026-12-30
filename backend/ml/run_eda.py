"""Step 3: Reproducible Exploratory Data Analysis (EDA) on cleaned Surface NOAA Lake Erie data.

Generates descriptive statistics, correlation tables, missingness/censored summaries,
and publication-grade matplotlib figures under reports/figures/.

Usage:
    python backend/ml/run_eda.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = REPO_ROOT / "backend" / "data" / "processed"
REPORTS_DIR = REPO_ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

# Ocean scientific palette matching the frontend
NAVY = "#0a2540"
BLUE = "#0369a1"
CYAN = "#06b6d4"
EMERALD = "#059669"
AMBER = "#d97706"
ROSE = "#e11d48"
SLATE = "#64748b"

RISK_COLORS = {"Low": EMERALD, "Moderate": AMBER, "High": ROSE}
RISK_ORDER = ["Low", "Moderate", "High"]

EDA_FEATURES = [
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
    "extracted_chla",
    "extracted_phycocyanin",
    "particulate_microcystin",
]

FEATURE_LABELS = {
    "ctd_temp": "CTD Temp (°C)",
    "ctd_dissolved_oxygen": "Dissolved O2 (mg/L)",
    "nitrate_nitrite": "Nitrate+Nitrite (mg N/L)",
    "soluble_reactive_p": "SRP (µg P/L)",
    "total_p": "Total P (µg P/L)",
    "ammonia": "Ammonia (µg N/L)",
    "ctd_specific_conductivity": "Conductivity (µS/cm)",
    "turbidity": "Turbidity (NTU)",
    "secchi_depth": "Secchi Depth (m)",
    "molar_din_srp_ratio": "Molar DIN:SRP",
    "extracted_chla": "Chlorophyll-a (µg/L)",
    "extracted_phycocyanin": "Phycocyanin (µg/L)",
    "particulate_microcystin": "Part. Microcystin (µg/L)",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#f8fafc",
            "axes.edgecolor": "#cbd5e1",
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
        }
    )


def plot_missingness_by_split(surface: pd.DataFrame) -> None:
    feats = [f for f in EDA_FEATURES if f != "particulate_microcystin"] + [
        "particulate_microcystin",
        "dissolved_microcystin",
    ]
    splits = ["train", "val", "test"]
    split_labels = ["Train (2012–2018)", "Val (2019–2020)", "Test (2021–2022)"]

    x = np.arange(len(feats))
    width = 0.25
    fig, ax = plt.subplots(figsize=(12, 5.2))
    for i, (sp, lbl, color) in enumerate(zip(splits, split_labels, [NAVY, BLUE, CYAN])):
        sub = surface[surface["split"] == sp]
        pcts = [100.0 * sub[f].isna().mean() for f in feats]
        ax.bar(x + (i - 1) * width, pcts, width, label=f"{lbl} (n={len(sub)})", color=color)

    ax.set_xticks(x)
    ax.set_xticklabels([FEATURE_LABELS.get(f, f.replace("_", " ").title()) for f in feats], rotation=35, ha="right")
    ax.set_ylabel("Missing Values (%)")
    ax.set_ylim(0, max(25, ax.get_ylim()[1] * 1.15))
    ax.set_title("Surface Sample Missingness (%) by Chronological Split")
    ax.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_missingness_by_split.png", dpi=150)
    plt.close(fig)


def plot_distributions(surface: pd.DataFrame) -> None:
    plot_cols = [
        ("ctd_temp", False),
        ("ctd_dissolved_oxygen", False),
        ("nitrate_nitrite", True),
        ("soluble_reactive_p", True),
        ("total_p", True),
        ("ammonia", True),
        ("ctd_specific_conductivity", False),
        ("turbidity", True),
        ("secchi_depth", False),
        ("molar_din_srp_ratio", True),
        ("extracted_chla", True),
        ("extracted_phycocyanin", True),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(14, 9.5))
    for ax, (col, use_log) in zip(axes.flat, plot_cols):
        vals = surface[col].dropna()
        if use_log:
            vals = vals[vals > 0]
            data = np.log10(vals)
            xlabel = f"log10({FEATURE_LABELS[col]})"
        else:
            data = vals
            xlabel = FEATURE_LABELS[col]
        ax.hist(data, bins=28, color=BLUE, alpha=0.82, edgecolor="white", linewidth=0.5)
        ax.axvline(float(data.median()), color=ROSE, linestyle="--", linewidth=1.2, label=f"med={vals.median():.2g}")
        ax.set_title(FEATURE_LABELS[col], fontsize=10)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel("Count", fontsize=8)
        ax.legend(fontsize=7.5, frameon=True, facecolor="white")
    fig.suptitle("Surface Feature Distributions (2012–2022, Right-Skewed Features Log10-Scaled)", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_feature_distributions.png", dpi=150)
    plt.close(fig)


def plot_correlation_heatmap(surface: pd.DataFrame) -> dict[str, dict[str, float]]:
    corr_df = surface[EDA_FEATURES].corr(method="spearman")
    labels = [FEATURE_LABELS[c] for c in EDA_FEATURES]

    fig, ax = plt.subplots(figsize=(10.5, 8.6))
    im = ax.imshow(corr_df.values, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr_df.iloc[i, j]
            txt_color = "white" if abs(val) > 0.55 else "#0f172a"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.2, color=txt_color)
    cbar = fig.colorbar(im, ax=ax, shrink=0.82)
    cbar.set_label("Spearman Rank Correlation (ρ)")
    ax.set_title("Spearman Correlation Matrix — Surface Water Quality & Bloom Pigments/Toxins", pad=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    return corr_df.round(4).to_dict()


def plot_seasonal_and_yearly(surface: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))

    # 1) Monthly log10 Chl-a boxplots
    ax = axes[0, 0]
    months = sorted(surface["month"].dropna().astype(int).unique())
    chla_by_month = [np.log10(surface.loc[(surface["month"] == m) & (surface["extracted_chla"] > 0), "extracted_chla"]) for m in months]
    ax.boxplot(chla_by_month, tick_labels=[str(m) for m in months], patch_artist=True,
               boxprops=dict(facecolor=CYAN, alpha=0.55, edgecolor=NAVY),
               medianprops=dict(color=ROSE, linewidth=1.5))
    ax.axhline(np.log10(12), color=AMBER, linestyle="--", linewidth=1, label="12 µg/L (Moderate)")
    ax.axhline(np.log10(50), color=ROSE, linestyle="--", linewidth=1, label="50 µg/L (High)")
    ax.set_title("Seasonal Chlorophyll-a (log10 µg/L) by Month")
    ax.set_xlabel("Month")
    ax.set_ylabel("log10(Chlorophyll-a)")
    ax.legend(fontsize=8, frameon=True, facecolor="white")

    # 2) Monthly Temperature boxplots
    ax = axes[0, 1]
    temp_by_month = [surface.loc[surface["month"] == m, "ctd_temp"].dropna() for m in months]
    ax.boxplot(temp_by_month, tick_labels=[str(m) for m in months], patch_artist=True,
               boxprops=dict(facecolor=BLUE, alpha=0.45, edgecolor=NAVY),
               medianprops=dict(color=NAVY, linewidth=1.5))
    ax.set_title("Seasonal Water Temperature (°C) by Month")
    ax.set_xlabel("Month")
    ax.set_ylabel("CTD Temperature (°C)")

    # 3) Monthly Median Nitrate+Nitrite & SRP (dual axis)
    ax = axes[1, 0]
    med_nox = surface.groupby("month")["nitrate_nitrite"].median()
    med_srp = surface.groupby("month")["soluble_reactive_p"].median()
    ax.plot(med_nox.index, med_nox.values, marker="o", color=NAVY, linewidth=2, label="Nitrate+Nitrite (mg N/L)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Median Nitrate+Nitrite (mg N/L)", color=NAVY)
    ax2 = ax.twinx()
    ax2.plot(med_srp.index, med_srp.values, marker="s", color=AMBER, linewidth=2, linestyle="--", label="SRP (µg P/L)")
    ax2.set_ylabel("Median SRP (µg P/L)", color=AMBER)
    ax.set_title("Seasonal Median Nutrients (Drawdown During Summer Blooms)")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper right", frameon=True, facecolor="white")

    # 4) Yearly Proxy Risk Counts (Train / Val / Test boundaries)
    ax = axes[1, 1]
    valid = surface.dropna(subset=["chla_proxy_risk"])
    ct = pd.crosstab(valid["year"], valid["chla_proxy_risk"]).reindex(columns=RISK_ORDER, fill_value=0)
    years = ct.index.astype(int).tolist()
    bottom = np.zeros(len(years))
    for risk in RISK_ORDER:
        vals = ct[risk].values
        ax.bar(years, vals, bottom=bottom, color=RISK_COLORS[risk], label=risk, edgecolor="white", linewidth=0.5)
        bottom += vals
    ax.axvline(2018.5, color=NAVY, linestyle="--", linewidth=1.4)
    ax.axvline(2020.5, color=NAVY, linestyle="--", linewidth=1.4)
    ax.text(2015, ax.get_ylim()[1] * 0.92, "TRAIN", ha="center", fontsize=8, fontweight="bold", color=NAVY)
    ax.text(2019.5, ax.get_ylim()[1] * 0.92, "VAL", ha="center", fontsize=8, fontweight="bold", color=NAVY)
    ax.text(2021.5, ax.get_ylim()[1] * 0.92, "TEST", ha="center", fontsize=8, fontweight="bold", color=NAVY)
    ax.set_title("Yearly Surface Biomass Proxy Risk Counts & Splits")
    ax.set_xlabel("Year")
    ax.set_ylabel("Surface Samples")
    ax.set_xticks(years)
    ax.set_xticklabels([str(y) for y in years], rotation=30)
    ax.legend(fontsize=8, loc="upper left", frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_seasonal_and_yearly_trends.png", dpi=150)
    plt.close(fig)


def plot_chla_vs_drivers(surface: pd.DataFrame) -> None:
    drivers = [
        ("ctd_temp", False),
        ("ctd_dissolved_oxygen", False),
        ("nitrate_nitrite", True),
        ("soluble_reactive_p", True),
        ("total_p", True),
        ("turbidity", True),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8))
    valid = surface.dropna(subset=["chla_proxy_risk"])
    valid = valid[valid["extracted_chla"] > 0]

    for ax, (col, log_x) in zip(axes.flat, drivers):
        for risk in RISK_ORDER:
            sub = valid[valid["chla_proxy_risk"] == risk]
            xv = sub[col]
            yv = np.log10(sub["extracted_chla"])
            mask = xv.notna() & ((xv > 0) if log_x else True)
            xplot = np.log10(xv[mask]) if log_x else xv[mask]
            ax.scatter(xplot, yv[mask], s=18, alpha=0.55, color=RISK_COLORS[risk], label=risk, edgecolors="none")
        ax.axhline(np.log10(12), color=SLATE, linestyle=":", linewidth=0.9)
        ax.axhline(np.log10(50), color=SLATE, linestyle=":", linewidth=0.9)
        ax.set_xlabel(f"log10({FEATURE_LABELS[col]})" if log_x else FEATURE_LABELS[col])
        ax.set_ylabel("log10(Chlorophyll-a µg/L)")
        ax.set_title(f"Chl-a vs {FEATURE_LABELS[col]}")
        ax.legend(fontsize=7.5, frameon=True, facecolor="white")

    fig.suptitle("Surface Chlorophyll-a Relationships with Key Abiotic Drivers (2012–2022)", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_chla_vs_key_drivers.png", dpi=150)
    plt.close(fig)


def plot_proxy_vs_microcystin(surface: pd.DataFrame) -> dict:
    valid = surface.dropna(subset=["chla_proxy_risk", "particulate_microcystin"]).copy()
    valid = valid[valid["particulate_microcystin"] > 0]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Boxplot
    ax = axes[0]
    data = [np.log10(valid.loc[valid["chla_proxy_risk"] == r, "particulate_microcystin"]) for r in RISK_ORDER]
    bp = ax.boxplot(data, tick_labels=RISK_ORDER, patch_artist=True, medianprops=dict(color=NAVY, linewidth=1.6))
    for patch, r in zip(bp["boxes"], RISK_ORDER):
        patch.set_facecolor(RISK_COLORS[r])
        patch.set_alpha(0.6)
    ax.axhline(np.log10(1.0), color=ROSE, linestyle="--", linewidth=1.2, label="1 µg/L Microcystin ref.")
    ax.set_ylabel("log10(Particulate Microcystin µg/L)")
    ax.set_title("Microcystin Distribution by Chl-a Proxy Tier")
    ax.legend(fontsize=8, frameon=True, facecolor="white")

    # Exceedance rate bar chart
    ax = axes[1]
    rates = {}
    pct_vals = []
    counts_txt = []
    for r in RISK_ORDER:
        sub = valid[valid["chla_proxy_risk"] == r]
        gt1 = int((sub["particulate_microcystin"] > 1.0).sum())
        n = int(len(sub))
        pct = round(100.0 * gt1 / n, 1) if n else 0.0
        rates[r] = {"n_total": n, "n_gt_1_ug_L": gt1, "pct_gt_1_ug_L": pct}
        pct_vals.append(pct)
        counts_txt.append(f"{gt1}/{n}\n({pct:.1f}%)")

    bars = ax.bar(RISK_ORDER, pct_vals, color=[RISK_COLORS[r] for r in RISK_ORDER], alpha=0.85, edgecolor="white")
    for bar, txt in zip(bars, counts_txt):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.0, txt, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 100)
    ax.set_ylabel("% Samples with Microcystin > 1 µg/L")
    ax.set_title("Independent Validation: Proxy Risk vs Toxin Exceedance")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_proxy_risk_vs_microcystin.png", dpi=150)
    plt.close(fig)
    return rates


def plot_stations_and_gaps(surface: pd.DataFrame) -> dict:
    # Core stations with >= 40 Surface rows
    vc = surface["station_name"].value_counts()
    top_stations = vc[vc >= 40].index.tolist()
    sub = surface[surface["station_name"].isin(top_stations)]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    ct = pd.crosstab(sub["station_name"], sub["split"]).reindex(index=top_stations, columns=["train", "val", "test"], fill_value=0)
    bottom = np.zeros(len(top_stations))
    for sp, lbl, color in [("train", "Train 2012–18", NAVY), ("val", "Val 2019–20", BLUE), ("test", "Test 2021–22", CYAN)]:
        ax.bar(top_stations, ct[sp].values, bottom=bottom, label=lbl, color=color)
        bottom += ct[sp].values
    ax.set_title("Surface Samples per Core Station by Split")
    ax.set_ylabel("Number of Surface Samples")
    ax.legend(fontsize=8, frameon=True, facecolor="white")

    # Within-season sampling gap histogram
    ax = axes[1]
    s_sorted = surface.copy()
    s_sorted["date_dt"] = pd.to_datetime(s_sorted["date"])
    s_sorted = s_sorted.sort_values(["station_name", "date_dt"])
    gaps = s_sorted.groupby("station_name")["date_dt"].diff().dt.days.dropna()
    in_season = gaps[gaps <= 35]
    ax.hist(in_season, bins=range(0, 36, 1), color=BLUE, alpha=0.82, edgecolor="white")
    ax.axvline(float(in_season.median()), color=ROSE, linestyle="--", linewidth=1.4, label=f"Median = {in_season.median():.0f} days")
    ax.set_title("Within-Season Sampling Interval (≤ 35 days)")
    ax.set_xlabel("Days Since Previous Visit (Same Station)")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8.5, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_sampling_gaps_and_stations.png", dpi=150)
    plt.close(fig)

    return {
        "core_stations_ge_40_rows": ct.to_dict(orient="index"),
        "within_season_gap_days_le_35": {
            "count": int(len(in_season)),
            "median": float(in_season.median()),
            "mean": round(float(in_season.mean()), 2),
            "pct_5_to_9_days": round(100.0 * ((in_season >= 5) & (in_season <= 9)).mean(), 2),
            "pct_10_to_21_days": round(100.0 * ((in_season >= 10) & (in_season <= 21)).mean(), 2),
            "count_over_35_days_seasonal_breaks": int((gaps > 35).sum()),
        },
    }


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()

    surface = pd.read_csv(PROCESSED_DIR / "noaa_lake_erie_surface_clean.csv", low_memory=False)
    scum = pd.read_csv(PROCESSED_DIR / "noaa_lake_erie_scum_clean.csv", low_memory=False)
    bottom = pd.read_csv(PROCESSED_DIR / "noaa_lake_erie_bottom_clean.csv", low_memory=False)
    mid = pd.read_csv(PROCESSED_DIR / "noaa_lake_erie_midcolumn_clean.csv", low_memory=False)

    # Descriptive statistics on Surface dataset
    desc_cols = EDA_FEATURES + ["dissolved_microcystin", "molar_nox_srp_ratio"]
    desc = (
        surface[desc_cols]
        .describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
        .T[["count", "mean", "std", "min", "5%", "25%", "50%", "75%", "95%", "max"]]
        .round(4)
        .to_dict(orient="index")
    )

    plot_missingness_by_split(surface)
    plot_distributions(surface)
    spearman_corr = plot_correlation_heatmap(surface)
    plot_seasonal_and_yearly(surface)
    plot_chla_vs_drivers(surface)
    microcystin_validation = plot_proxy_vs_microcystin(surface)
    station_gap_summary = plot_stations_and_gaps(surface)

    # Compare Surface vs Scum Chl-a stats
    depth_comparison = {
        "Surface": {
            "n": int(len(surface)),
            "chla_valid": int(surface["extracted_chla"].notna().sum()),
            "chla_median": round(float(surface["extracted_chla"].median()), 2),
            "chla_p95": round(float(surface["extracted_chla"].quantile(0.95)), 2),
            "chla_max": round(float(surface["extracted_chla"].max()), 2),
        },
        "Scum": {
            "n": int(len(scum)),
            "chla_valid": int(scum["extracted_chla"].notna().sum()),
            "chla_median": round(float(scum["extracted_chla"].median()), 2),
            "chla_p95": round(float(scum["extracted_chla"].quantile(0.95)), 2),
            "chla_max": round(float(scum["extracted_chla"].max()), 2),
        },
        "Bottom": {
            "n": int(len(bottom)),
            "chla_valid": int(bottom["extracted_chla"].notna().sum()),
            "chla_median": round(float(bottom["extracted_chla"].median()), 2),
            "chla_max": round(float(bottom["extracted_chla"].max()), 2),
        },
        "Mid-Column": {
            "n": int(len(mid)),
            "chla_valid": int(mid["extracted_chla"].notna().sum()),
            "chla_median": round(float(mid["extracted_chla"].median()), 2),
            "chla_max": round(float(mid["extracted_chla"].max()), 2),
        },
    }

    # Spearman correlations specifically with extracted_chla (sorted)
    chla_corrs = {
        k: v
        for k, v in sorted(
            spearman_corr["extracted_chla"].items(),
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )
        if k != "extracted_chla"
    }

    summary = {
        "depth_comparison_chla": depth_comparison,
        "surface_descriptive_stats": desc,
        "spearman_corr_with_chla": chla_corrs,
        "microcystin_validation_by_proxy_tier": microcystin_validation,
        "station_and_gap_summary": station_gap_summary,
        "figures_saved": sorted(p.name for p in FIG_DIR.glob("*.png")),
    }
    out_json = REPORTS_DIR / "eda_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Top Spearman correlations with Surface extracted_chla:")
    for k, v in chla_corrs.items():
        print(f"  {k:28s}: {v:+.4f}")
    print("\nDepth comparison (Chl-a µg/L):", depth_comparison)
    print("\nMicrocystin >1 µg/L by proxy tier:", microcystin_validation)
    print("\nSampling gap summary:", station_gap_summary["within_season_gap_days_le_35"])
    print(f"\nSaved {len(summary['figures_saved'])} figures to {FIG_DIR} and summary to {out_json}")


if __name__ == "__main__":
    main()
