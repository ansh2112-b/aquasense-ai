import { useEffect, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  Cpu,
  Database,
  Download,
  Droplets,
  Microscope,
  Server,
  ShieldCheck,
  Waves,
} from 'lucide-react';
import { getModelsMetrics, getOverview } from '../api/client';
import { StatCard } from '../components/StatCard';
import { StatusBadge } from '../components/StatusBadge';
import { getReportExportUrl } from '../utils/reports';
import type {
  HealthResponse,
  ModelsMetricsResponse,
  OverviewSummary,
  RouteId,
  StatsResponse,
} from '../types/api';

interface DashboardProps {
  health: HealthResponse | null;
  stats: StatsResponse | null;
  error: string | null;
  onNavigate: (route: RouteId) => void;
}

const ROADMAP_PHASES = [
  { phase: 'Phase 1', title: 'Scaffolding, FastAPI + SQLite, React Shell', state: 'done' as const },
  { phase: 'Phase 2', title: 'HAB Water-Quality Data & ML Pipeline', state: 'done' as const },
  { phase: 'Phase 3', title: 'HAB Forecasting API & Charts UI', state: 'done' as const },
  { phase: 'Phase 4', title: 'Phytoplankton CNN Training (Colab)', state: 'done' as const },
  { phase: 'Phase 5', title: 'Image Classifier API & Grad-CAM UI', state: 'done' as const },
  { phase: 'Phase 6', title: 'Unified Analytics, Reports & Final Polish', state: 'done' as const },
];

export function Dashboard({ health, stats, error, onNavigate }: DashboardProps) {
  const [overview, setOverview] = useState<OverviewSummary | null>(null);
  const [metrics, setMetrics] = useState<ModelsMetricsResponse | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([
      getOverview(controller.signal).catch(() => null),
      getModelsMetrics(controller.signal).catch(() => null),
    ]).then(([ov, mt]) => {
      setOverview(ov);
      setMetrics(mt);
    });
    return () => controller.abort();
  }, [stats?.total_classifications, stats?.total_hab_predictions, stats?.total_water_readings]);

  const phyto = metrics?.phytoplankton_classifier;
  const habCls = metrics?.hab_classifier;
  const habFc = metrics?.hab_forecaster;

  const tiers = overview?.module_2.proxy_risk_tier_counts ?? { Low: 0, Moderate: 0, High: 0 };
  const tierTotal = tiers.Low + tiers.Moderate + tiers.High;

  return (
    <div className="space-y-6">
      {/* Hero Banner */}
      <section className="relative overflow-hidden rounded-2xl bg-gradient-to-br from-[#0a2540] via-[#0d3b66] to-[#0369a1] p-6 text-white shadow-sm sm:p-8">
        <div
          className="ocean-grid-pattern pointer-events-none absolute inset-0"
          aria-hidden="true"
        />
        <div className="relative z-10 flex flex-col justify-between gap-6 lg:flex-row lg:items-center">
          <div className="max-w-2xl space-y-3">
            <div className="inline-flex items-center gap-2 rounded-full bg-white/10 px-3 py-1 text-xs font-medium text-cyan-200 ring-1 ring-white/20">
              <Waves className="h-3.5 w-3.5 text-cyan-300" aria-hidden="true" />
              <span>Phase 6 • Unified Aquatic Biosurveillance Platform</span>
            </div>
            <h2 className="text-2xl font-bold tracking-tight sm:text-3xl">
              AI-Based Phytoplankton Classification &amp; Harmful Algal Bloom Forecasting
            </h2>
            <p className="text-sm leading-relaxed text-sky-100/90 sm:text-base">
              Integrated dual-module monitoring combining MobileNetV2 microscopic classification
              (20 taxa, entropy OOD rejection &amp; Grad-CAM) with NOAA Western Lake Erie
              water-quality bloom risk prediction, rolling Chlorophyll-a forecasting, and
              downloadable scientific reports.
            </p>
          </div>

          <div className="flex shrink-0 flex-wrap gap-3">
            <button
              type="button"
              onClick={() => onNavigate('classifier')}
              className="inline-flex items-center gap-2 rounded-lg bg-cyan-400 px-4 py-2.5 text-sm font-semibold text-[#06182c] shadow-xs transition-colors hover:bg-cyan-300"
            >
              <Microscope className="h-4 w-4" aria-hidden="true" />
              Open Module 1
            </button>
            <button
              type="button"
              onClick={() => onNavigate('hab')}
              className="inline-flex items-center gap-2 rounded-lg bg-white/10 px-4 py-2.5 text-sm font-semibold text-white ring-1 ring-white/25 transition-colors hover:bg-white/20"
            >
              <Droplets className="h-4 w-4" aria-hidden="true" />
              Open Module 2
            </button>
          </div>
        </div>
      </section>

      {/* Connection error alert */}
      {error ? (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800"
        >
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-600" aria-hidden="true" />
          <div>
            <p className="font-semibold">Unable to reach FastAPI backend</p>
            <p className="mt-0.5 text-xs text-rose-700">
              {error}. Ensure <code className="rounded bg-rose-100 px-1 py-0.5">uvicorn app.main:app</code> is running on port 8000.
            </p>
          </div>
        </div>
      ) : null}

      {/* Live SQLite KPI Cards */}
      <section aria-label="Live database statistics">
        <div className="mb-3 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-[#0a2540]">Live Database &amp; Model Counts</h3>
          <span className="text-xs text-slate-500">Source: SQLite &amp; backend/artifacts/</span>
        </div>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <StatCard
            label="Phytoplankton Scans"
            value={stats ? stats.total_classifications : '—'}
            sublabel={
              overview
                ? `${overview.module_1.accepted_known} accepted · ${overview.module_1.uncertain_rejected} uncertain`
                : 'Saved rows in classifications'
            }
            icon={Microscope}
            accent="cyan"
          />
          <StatCard
            label="Water-Quality Samples"
            value={stats ? stats.total_water_readings : '—'}
            sublabel={
              overview
                ? `${overview.module_2.station_count} stations (${overview.module_2.date_min?.slice(0, 4) ?? ''}–${overview.module_2.date_max?.slice(0, 4) ?? ''})`
                : 'NOAA Lake Erie Surface archive'
            }
            icon={Droplets}
            accent="blue"
          />
          <StatCard
            label="HAB Predictions"
            value={stats ? stats.total_hab_predictions : '—'}
            sublabel={
              overview
                ? `${overview.module_2.prediction_mode_counts.risk_assessment ?? 0} risk · ${overview.module_2.prediction_mode_counts.forecast ?? 0} forecast`
                : 'Logged in hab_predictions'
            }
            icon={Waves}
            accent="navy"
          />
          <StatCard
            label="Models Ready"
            value={stats ? `${stats.models_ready} / ${stats.models_total}` : '—'}
            sublabel="Verified trained artifacts on disk"
            icon={Cpu}
            accent="amber"
          />
        </div>
      </section>

      {/* Core Modules Performance Summary */}
      <section className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <article className="flex flex-col justify-between rounded-xl border border-slate-200/80 bg-white p-6 shadow-xs">
          <div>
            <div className="flex items-start justify-between gap-3">
              <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-cyan-50 text-cyan-700 ring-1 ring-cyan-100">
                <Microscope className="h-5 w-5" aria-hidden="true" />
              </div>
              <StatusBadge variant="emerald">Live • MobileNetV2</StatusBadge>
            </div>
            <h3 className="mt-4 text-lg font-semibold text-[#0a2540]">
              Module 1 — Phytoplankton Classification
            </h3>
            <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
              20 mixed genus/species Bloombio taxa with white-padded 224×224 preprocessing,
              entropy-based OOD rejection (<code className="font-mono">neg_norm_entropy</code> ≥ 0.9124), and Grad-CAM attribution.
            </p>

            {phyto ? (
              <div className="mt-4 grid grid-cols-3 gap-2.5 text-center">
                <div className="rounded-lg bg-slate-50 p-2.5 ring-1 ring-slate-200/70">
                  <p className="text-[10px] font-medium uppercase text-slate-500">Top-1 Acc</p>
                  <p className="mt-0.5 text-base font-bold tabular-nums text-[#0a2540]">
                    {(phyto.metrics.test_top1_accuracy * 100).toFixed(2)}%
                  </p>
                </div>
                <div className="rounded-lg bg-slate-50 p-2.5 ring-1 ring-slate-200/70">
                  <p className="text-[10px] font-medium uppercase text-slate-500">Macro-F1</p>
                  <p className="mt-0.5 text-base font-bold tabular-nums text-[#0a2540]">
                    {phyto.metrics.test_macro_f1.toFixed(4)}
                  </p>
                </div>
                <div className="rounded-lg bg-slate-50 p-2.5 ring-1 ring-slate-200/70">
                  <p className="text-[10px] font-medium uppercase text-slate-500">OOD AUROC</p>
                  <p className="mt-0.5 text-base font-bold tabular-nums text-[#0a2540]">
                    {phyto.metrics.ood_rejection_comparison.neg_norm_entropy?.test_auroc.toFixed(4) ?? '—'}
                  </p>
                </div>
              </div>
            ) : null}

            {overview && overview.module_1.recent_scans.length > 0 ? (
              <div className="mt-4 border-t border-slate-100 pt-3">
                <p className="mb-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                  Recent Scans
                </p>
                <ul className="space-y-1.5 text-xs">
                  {overview.module_1.recent_scans.slice(0, 3).map((scan) => (
                    <li key={scan.id} className="flex items-center justify-between gap-2 rounded bg-slate-50 px-2.5 py-1.5">
                      <span className="truncate font-medium text-[#0a2540]">
                        {scan.is_uncertain ? scan.display_label : <em>{scan.display_label}</em>}
                      </span>
                      <span className="shrink-0 font-mono text-[11px] text-slate-500">
                        {(scan.confidence * 100).toFixed(1)}%
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}
          </div>

          <div className="mt-5 flex items-center justify-between border-t border-slate-100 pt-4">
            <a
              href={getReportExportUrl('/api/reports/classifications.csv')}
              download
              className="inline-flex items-center gap-1 text-xs font-medium text-slate-600 hover:text-[#0a2540]"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" /> Export CSV
            </a>
            <button
              type="button"
              onClick={() => onNavigate('classifier')}
              className="inline-flex items-center gap-1 text-xs font-semibold text-sky-700 hover:text-sky-900"
            >
              Open classifier <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </article>

        <article className="flex flex-col justify-between rounded-xl border border-slate-200/80 bg-white p-6 shadow-xs">
          <div>
            <div className="flex items-start justify-between gap-3">
              <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-sky-50 text-sky-700 ring-1 ring-sky-100">
                <Waves className="h-5 w-5" aria-hidden="true" />
              </div>
              <StatusBadge variant="emerald">Live • RandomForest</StatusBadge>
            </div>
            <h3 className="mt-4 text-lg font-semibold text-[#0a2540]">
              Module 2 — Harmful Algal Bloom Forecasting
            </h3>
            <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
              Real NOAA Western Lake Erie Surface archive (2012–2022) for chlorophyll-a biomass-proxy
              risk classification and rolling one-step-ahead forecasting (max 35-day gap).
            </p>

            <div className="mt-4 grid grid-cols-3 gap-2.5 text-center">
              <div className="rounded-lg bg-slate-50 p-2.5 ring-1 ring-slate-200/70">
                <p className="text-[10px] font-medium uppercase text-slate-500">Risk Macro-F1</p>
                <p className="mt-0.5 text-base font-bold tabular-nums text-[#0a2540]">
                  {habCls ? habCls.selected_model.test_metrics.macro_f1.toFixed(4) : '—'}
                </p>
              </div>
              <div className="rounded-lg bg-slate-50 p-2.5 ring-1 ring-slate-200/70">
                <p className="text-[10px] font-medium uppercase text-slate-500">Forecast MAE</p>
                <p className="mt-0.5 text-base font-bold tabular-nums text-[#0a2540]">
                  {habFc ? `${habFc.test_metrics_2021_2022.RandomForest.ug_L.mae.toFixed(2)}` : '—'}
                  <span className="ml-0.5 text-[10px] font-normal text-slate-500">µg/L</span>
                </p>
              </div>
              <div className="rounded-lg bg-slate-50 p-2.5 ring-1 ring-slate-200/70">
                <p className="text-[10px] font-medium uppercase text-slate-500">Max Chl-a</p>
                <p className="mt-0.5 text-base font-bold tabular-nums text-[#0a2540]">
                  {overview?.module_2.chla_max_ug_L !== null && overview?.module_2.chla_max_ug_L !== undefined
                    ? overview.module_2.chla_max_ug_L.toFixed(1)
                    : '—'}
                  <span className="ml-0.5 text-[10px] font-normal text-slate-500">µg/L</span>
                </p>
              </div>
            </div>

            {tierTotal > 0 ? (
              <div className="mt-4 border-t border-slate-100 pt-3">
                <div className="mb-1.5 flex items-center justify-between text-[11px]">
                  <span className="font-semibold uppercase tracking-wide text-slate-500">
                    Observed Surface Biomass-Proxy Distribution
                  </span>
                  <span className="tabular-nums text-slate-500">n={tierTotal}</span>
                </div>
                <div className="flex h-3 w-full overflow-hidden rounded-full bg-slate-100">
                  <div
                    className="bg-emerald-500"
                    style={{ width: `${(tiers.Low / tierTotal) * 100}%` }}
                    title={`Low (<12 µg/L): ${tiers.Low}`}
                  />
                  <div
                    className="bg-amber-500"
                    style={{ width: `${(tiers.Moderate / tierTotal) * 100}%` }}
                    title={`Moderate (12–<50 µg/L): ${tiers.Moderate}`}
                  />
                  <div
                    className="bg-rose-500"
                    style={{ width: `${(tiers.High / tierTotal) * 100}%` }}
                    title={`High (≥50 µg/L): ${tiers.High}`}
                  />
                </div>
                <div className="mt-1.5 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-slate-600">
                  <span>
                    <span className="mr-1 inline-block h-2 w-2 rounded-full bg-emerald-500" />
                    Low: <strong>{tiers.Low}</strong>
                  </span>
                  <span>
                    <span className="mr-1 inline-block h-2 w-2 rounded-full bg-amber-500" />
                    Moderate: <strong>{tiers.Moderate}</strong>
                  </span>
                  <span>
                    <span className="mr-1 inline-block h-2 w-2 rounded-full bg-rose-500" />
                    High: <strong>{tiers.High}</strong>
                  </span>
                </div>
              </div>
            ) : null}
          </div>

          <div className="mt-5 flex items-center justify-between border-t border-slate-100 pt-4">
            <a
              href={getReportExportUrl('/api/reports/water-quality.csv')}
              download
              className="inline-flex items-center gap-1 text-xs font-medium text-slate-600 hover:text-[#0a2540]"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" /> Export CSV
            </a>
            <button
              type="button"
              onClick={() => onNavigate('hab')}
              className="inline-flex items-center gap-1 text-xs font-semibold text-sky-700 hover:text-sky-900"
            >
              Open HAB module <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </article>
      </section>

      {/* Downloadable Scientific Reports Hub */}
      <section className="rounded-xl border border-slate-200/80 bg-white p-6 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3.5">
          <div>
            <h3 className="text-sm font-semibold text-[#0a2540]">Downloadable Project Reports</h3>
            <p className="text-xs text-slate-500">
              Generated live from SQLite records and verified Phase 2 / Phase 4 metrics JSON files (includes units &amp; limitations).
            </p>
          </div>
          <StatusBadge variant="sky">CSV &amp; JSON</StatusBadge>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
          {[
            { label: 'Phytoplankton Report', href: '/api/reports/classifications.csv', meta: 'Module 1 CSV' },
            { label: 'HAB Risk Report', href: '/api/reports/hab-predictions.csv?mode=risk_assessment', meta: 'Risk CSV' },
            { label: 'Forecast Report', href: '/api/reports/hab-predictions.csv?mode=forecast', meta: 'Forecast CSV' },
            { label: 'Water-Quality Archive', href: '/api/reports/water-quality.csv', meta: 'NOAA Surface CSV' },
            { label: 'Model Comparison', href: '/api/reports/model-comparison.csv', meta: 'All Models CSV' },
          ].map((item) => (
            <a
              key={item.href}
              href={getReportExportUrl(item.href)}
              download
              className="flex items-center justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50/70 px-3.5 py-2.5 text-xs transition hover:border-sky-300 hover:bg-sky-50"
            >
              <div className="min-w-0">
                <p className="truncate font-semibold text-[#0a2540]">{item.label}</p>
                <p className="text-[11px] text-slate-500">{item.meta}</p>
              </div>
              <Download className="h-4 w-4 shrink-0 text-sky-700" aria-hidden="true" />
            </a>
          ))}
        </div>
      </section>

      {/* Infrastructure Health & Roadmap */}
      <section className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-200/80 bg-white p-6 shadow-xs lg:col-span-2">
          <div className="flex items-center justify-between gap-3 border-b border-slate-100 pb-4">
            <div className="flex items-center gap-2.5">
              <Server className="h-4.5 w-4.5 text-sky-700" aria-hidden="true" />
              <h3 className="text-sm font-semibold text-[#0a2540]">
                Live System Diagnostics (/api/health)
              </h3>
            </div>
            {health ? (
              <StatusBadge variant={health.status === 'ok' ? 'emerald' : 'rose'}>
                Status: {health.status.toUpperCase()}
              </StatusBadge>
            ) : (
              <StatusBadge variant="slate">Unavailable</StatusBadge>
            )}
          </div>

          <dl className="mt-4 grid grid-cols-1 gap-4 text-sm sm:grid-cols-2">
            <div className="rounded-lg bg-slate-50 p-3.5 ring-1 ring-slate-200/70">
              <dt className="text-xs font-medium text-slate-500">Service &amp; Version</dt>
              <dd className="mt-1 font-semibold text-[#0a2540]">
                {health ? `v${health.version} (${health.environment})` : '—'}
              </dd>
            </div>
            <div className="rounded-lg bg-slate-50 p-3.5 ring-1 ring-slate-200/70">
              <dt className="flex items-center gap-1.5 text-xs font-medium text-slate-500">
                <Database className="h-3.5 w-3.5" aria-hidden="true" />
                SQLite Database
              </dt>
              <dd className="mt-1 font-semibold text-[#0a2540]">
                {health?.database.connected
                  ? `Connected (${health.database.dialect})`
                  : 'Disconnected'}
              </dd>
            </div>
            <div className="rounded-lg bg-slate-50 p-3.5 ring-1 ring-slate-200/70 sm:col-span-2">
              <dt className="text-xs font-medium text-slate-500">Verified Schema Tables</dt>
              <dd className="mt-2 flex flex-wrap gap-2">
                {health?.database.tables.length ? (
                  health.database.tables.map((table) => (
                    <span
                      key={table}
                      className="inline-flex items-center gap-1 rounded-md bg-white px-2.5 py-1 font-mono text-xs text-sky-800 ring-1 ring-sky-200"
                    >
                      <ShieldCheck className="h-3 w-3 text-emerald-600" aria-hidden="true" />
                      {table}
                    </span>
                  ))
                ) : (
                  <span className="text-xs text-slate-500">No tables detected yet</span>
                )}
              </dd>
            </div>
          </dl>
        </div>

        <div className="rounded-xl border border-slate-200/80 bg-white p-6 shadow-xs">
          <h3 className="border-b border-slate-100 pb-4 text-sm font-semibold text-[#0a2540]">
            Development Roadmap
          </h3>
          <ol className="mt-4 space-y-3">
            {ROADMAP_PHASES.map((item) => (
              <li key={item.phase} className="flex items-start gap-3">
                <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-emerald-600 text-[10px] font-bold text-white">
                  ✓
                </span>
                <div className="min-w-0">
                  <p className="text-xs font-semibold text-emerald-700">{item.phase} • Done</p>
                  <p className="text-xs text-slate-500">{item.title}</p>
                </div>
              </li>
            ))}
          </ol>
        </div>
      </section>
    </div>
  );
}
