import { useEffect, useState } from 'react';
import { Cpu, Download, FileCode2 } from 'lucide-react';
import { getModelsMetrics } from '../api/client';
import { StatusBadge } from '../components/StatusBadge';
import { getReportExportUrl } from '../utils/reports';
import type { HealthResponse, ModelsMetricsResponse } from '../types/api';

interface ModelsPageProps {
  health: HealthResponse | null;
}

export function ModelsPage({ health }: ModelsPageProps) {
  const [metrics, setMetrics] = useState<ModelsMetricsResponse | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    getModelsMetrics(controller.signal)
      .then((res) => setMetrics(res))
      .catch(() => setMetrics(null));
    return () => controller.abort();
  }, []);

  const models = health?.models ?? [];
  const phyto = metrics?.phytoplankton_classifier;
  const cls = metrics?.hab_classifier;
  const fc = metrics?.hab_forecaster;

  return (
    <div className="space-y-6">
      {/* Artifact Readiness Table */}
      <div className="rounded-xl border border-slate-200/80 bg-white p-6 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Cpu className="h-5 w-5 text-sky-700" aria-hidden="true" />
            <div>
              <h2 className="text-base font-semibold text-[#0a2540]">Model Artifact Registry</h2>
              <p className="text-xs text-slate-500">
                Verified directly from disk (<code className="rounded bg-slate-100 px-1 py-0.5">backend/artifacts/</code>). Metrics come verbatim from Phase 2 &amp; Phase 4 JSON logs.
              </p>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <a
              href={getReportExportUrl('/api/reports/model-comparison.csv')}
              download
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-sky-50 hover:text-sky-900"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" /> Comparison CSV
            </a>
            <a
              href={getReportExportUrl('/api/reports/model-comparison.json')}
              download
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-sky-50 hover:text-sky-900"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" /> Metrics JSON
            </a>
            <StatusBadge variant={models.some((m) => m.status === 'ready') ? 'emerald' : 'slate'}>
              {models.filter((m) => m.status === 'ready').length} / {models.length} Ready
            </StatusBadge>
          </div>
        </div>

        {models.length ? (
          <div className="mt-5 overflow-x-auto rounded-lg border border-slate-200">
            <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
              <thead className="bg-slate-50 text-xs font-semibold uppercase tracking-wide text-slate-500">
                <tr>
                  <th className="px-4 py-3">Model</th>
                  <th className="px-4 py-3">Artifact File</th>
                  <th className="px-4 py-3">Planned Phase</th>
                  <th className="px-4 py-3">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {models.map((model) => (
                  <tr key={model.artifact_file} className="hover:bg-slate-50/70">
                    <td className="px-4 py-3.5">
                      <p className="font-semibold text-[#0a2540]">{model.name}</p>
                      <p className="text-xs text-slate-500">{model.module}</p>
                    </td>
                    <td className="px-4 py-3.5">
                      <span className="inline-flex items-center gap-1.5 font-mono text-xs text-slate-700">
                        <FileCode2 className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
                        {model.artifact_file}
                      </span>
                    </td>
                    <td className="px-4 py-3.5 text-xs font-medium text-slate-600">
                      {model.planned_phase}
                    </td>
                    <td className="px-4 py-3.5">
                      {model.status === 'ready' ? (
                        <StatusBadge variant="emerald">Ready</StatusBadge>
                      ) : (
                        <StatusBadge variant="amber">Not Trained</StatusBadge>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : null}
      </div>

      {/* Real Phase 4 Phytoplankton Classifier Metrics */}
      {phyto ? (
        <section className="rounded-xl border border-slate-200/80 bg-white p-6 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-4">
            <div>
              <h3 className="text-base font-semibold text-[#0a2540]">
                Phytoplankton Classifier (Module 1) — Real Test Metrics
              </h3>
              <p className="text-xs text-slate-500">
                Selected: <strong>{phyto.metrics.model_name}</strong> ({phyto.metrics.num_classes} classes,
                mixed genus/species) · Held-out Test n={phyto.metrics.test_sample_count} ·{' '}
                {phyto.training_summary?.hardware_detected ?? 'GPU'} · TF{' '}
                {phyto.training_summary?.tensorflow_version ?? '2.22'}
              </p>
            </div>
            <StatusBadge variant="sky">Cluster-Grouped Split</StatusBadge>
          </div>

          <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="rounded-lg bg-slate-50 p-3.5 ring-1 ring-slate-200/70">
              <p className="text-[11px] text-slate-500">Test Top-1 Acc</p>
              <p className="mt-1 text-2xl font-bold text-[#0a2540] tabular-nums">
                {(phyto.metrics.test_top1_accuracy * 100).toFixed(2)}%
              </p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3.5 ring-1 ring-slate-200/70">
              <p className="text-[11px] text-slate-500">Test Top-3 Acc</p>
              <p className="mt-1 text-2xl font-bold text-[#0a2540] tabular-nums">
                {(phyto.metrics.test_top3_accuracy * 100).toFixed(2)}%
              </p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3.5 ring-1 ring-slate-200/70">
              <p className="text-[11px] text-slate-500">Test Macro-F1</p>
              <p className="mt-1 text-2xl font-bold text-[#0a2540] tabular-nums">
                {phyto.metrics.test_macro_f1.toFixed(4)}
              </p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3.5 ring-1 ring-slate-200/70">
              <p className="text-[11px] text-slate-500">Low-Support (5) F1</p>
              <p className="mt-1 text-2xl font-bold text-[#0a2540] tabular-nums">
                {phyto.metrics.test_low_support_5_macro_f1.toFixed(4)}
              </p>
            </div>
          </div>

          {phyto.training_summary?.validation_comparison ? (
            <div className="mt-5 overflow-x-auto rounded-lg border border-slate-200">
              <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                <thead className="bg-slate-50 font-semibold uppercase tracking-wide text-slate-500">
                  <tr>
                    <th className="px-3 py-2.5">Architecture</th>
                    <th className="px-3 py-2.5">Val Accuracy</th>
                    <th className="px-3 py-2.5">Val Macro-F1</th>
                    <th className="px-3 py-2.5">High-Support (15) F1</th>
                    <th className="px-3 py-2.5">Low-Support (5) F1</th>
                    <th className="px-3 py-2.5">Val Top-3</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {Object.entries(phyto.training_summary.validation_comparison).map(([name, m]) => (
                    <tr
                      key={name}
                      className={name === phyto.metrics.model_name ? 'bg-sky-50/70 font-semibold' : ''}
                    >
                      <td className="px-3 py-2">{name}</td>
                      <td className="px-3 py-2 tabular-nums">{(m.val_accuracy * 100).toFixed(2)}%</td>
                      <td className="px-3 py-2 tabular-nums">{m.val_macro_f1.toFixed(4)}</td>
                      <td className="px-3 py-2 tabular-nums">{m.val_high_support_15_macro_f1.toFixed(4)}</td>
                      <td className="px-3 py-2 tabular-nums">{m.val_low_support_5_macro_f1.toFixed(4)}</td>
                      <td className="px-3 py-2 tabular-nums">{(m.val_top3_accuracy * 100).toFixed(2)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : null}

          {phyto.confidence_threshold ? (
            <div className="mt-4 rounded-lg bg-slate-50 p-3.5 text-xs text-slate-700 ring-1 ring-slate-200/70">
              <p className="font-semibold text-[#0a2540]">
                Unknown-Taxa Rejection (<code className="font-mono">{phyto.confidence_threshold.selected_method}</code>)
              </p>
              <p className="mt-1">
                Threshold: <strong className="tabular-nums">{phyto.confidence_threshold.threshold}</strong>{' '}
                (higher = known) · Test OOD AUROC:{' '}
                <strong className="tabular-nums">
                  {phyto.metrics.ood_rejection_comparison[phyto.confidence_threshold.selected_method]?.test_auroc.toFixed(4) ?? '—'}
                </strong>{' '}
                · Test unknown rejection:{' '}
                <strong className="tabular-nums">
                  {(phyto.confidence_threshold.test_unknown_rejection_rate * 100).toFixed(2)}%
                </strong>{' '}
                · Test known false rejection:{' '}
                <strong className="tabular-nums">
                  {(phyto.confidence_threshold.test_known_false_rejection_rate * 100).toFixed(2)}%
                </strong>
              </p>
              <p className="mt-1 text-[11px] text-slate-500">{phyto.confidence_threshold.limitation}</p>
            </div>
          ) : null}
        </section>
      ) : null}

      {/* Real Phase 2 Classifier Metrics */}
      {cls ? (
        <section className="rounded-xl border border-slate-200/80 bg-white p-6 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-4">
            <div>
              <h3 className="text-base font-semibold text-[#0a2540]">
                HAB Biomass-Proxy Risk Classifier — Real Evaluation Metrics
              </h3>
              <p className="text-xs text-slate-500">
                Selected: <strong>{cls.selected_model.model_name}</strong> ({cls.selected_model.feature_set}) ·
                Train {cls.sample_counts.train_2012_2018} · Val {cls.sample_counts.val_2019_2020} · Test {cls.sample_counts.test_2021_2022}
              </p>
            </div>
            <StatusBadge variant="sky">Chronological Split</StatusBadge>
          </div>

          <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="rounded-lg bg-slate-50 p-3.5 ring-1 ring-slate-200/70">
              <p className="text-[11px] text-slate-500">Test Macro-F1</p>
              <p className="mt-1 text-2xl font-bold text-[#0a2540] tabular-nums">
                {cls.selected_model.test_metrics.macro_f1.toFixed(4)}
              </p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3.5 ring-1 ring-slate-200/70">
              <p className="text-[11px] text-slate-500">Test Accuracy</p>
              <p className="mt-1 text-2xl font-bold text-[#0a2540] tabular-nums">
                {(cls.selected_model.test_metrics.accuracy * 100).toFixed(2)}%
              </p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3.5 ring-1 ring-slate-200/70">
              <p className="text-[11px] text-slate-500">High-Risk Recall</p>
              <p className="mt-1 text-2xl font-bold text-[#0a2540] tabular-nums">
                {cls.selected_model.test_metrics.high_risk_recall.toFixed(4)}
              </p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3.5 ring-1 ring-slate-200/70">
              <p className="text-[11px] text-slate-500">High-Risk Precision</p>
              <p className="mt-1 text-2xl font-bold text-[#0a2540] tabular-nums">
                {cls.selected_model.test_metrics.high_risk_precision.toFixed(4)}
              </p>
            </div>
          </div>

          <div className="mt-5 overflow-x-auto rounded-lg border border-slate-200">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-slate-50 font-semibold uppercase tracking-wide text-slate-500">
                <tr>
                  <th className="px-3 py-2.5">Feature Set</th>
                  <th className="px-3 py-2.5">Model</th>
                  <th className="px-3 py-2.5">Val Accuracy</th>
                  <th className="px-3 py-2.5">Val Macro-F1</th>
                  <th className="px-3 py-2.5">Val High Recall</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {cls.validation_comparison_all_9.map((row) => {
                  const isWin =
                    row.feature_set === cls.selected_model.feature_set &&
                    row.model === cls.selected_model.model_name;
                  return (
                    <tr
                      key={`${row.feature_set}_${row.model}`}
                      className={isWin ? 'bg-sky-50/70 font-semibold' : ''}
                    >
                      <td className="px-3 py-2 font-mono">{row.feature_set}</td>
                      <td className="px-3 py-2">{row.model}</td>
                      <td className="px-3 py-2 tabular-nums">{row.val_metrics.accuracy.toFixed(4)}</td>
                      <td className="px-3 py-2 tabular-nums">{row.val_metrics.macro_f1.toFixed(4)}</td>
                      <td className="px-3 py-2 tabular-nums">{row.val_metrics.high_risk_recall.toFixed(4)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      ) : null}

      {/* Real Phase 2 Forecaster Metrics */}
      {fc ? (
        <section className="rounded-xl border border-slate-200/80 bg-white p-6 shadow-xs">
          <div className="border-b border-slate-100 pb-4">
            <h3 className="text-base font-semibold text-[#0a2540]">
              Rolling One-Step-Ahead Chl-a Forecaster — 2021–2022 Test Metrics
            </h3>
            <p className="text-xs text-slate-500">
              Selected ML model: <strong>{fc.saved_ml_artifact.model_name}</strong> · Max gap: {fc.max_gap_days} days ·
              Median horizon: {fc.horizon_stats.test.median_days} days (n={fc.horizon_stats.test.n_pairs} pairs)
            </p>
          </div>

          <div className="mt-4 overflow-x-auto rounded-lg border border-slate-200">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-slate-50 font-semibold uppercase tracking-wide text-slate-500">
                <tr>
                  <th className="px-3 py-2.5">Model</th>
                  <th className="px-3 py-2.5"><span className="normal-case">µg/L</span> MAE</th>
                  <th className="px-3 py-2.5"><span className="normal-case">µg/L</span> RMSE</th>
                  <th className="px-3 py-2.5"><span className="normal-case">µg/L</span> R²</th>
                  <th className="px-3 py-2.5">log1p RMSE</th>
                  <th className="px-3 py-2.5">log1p R²</th>
                  <th className="px-3 py-2.5">Next-Risk High Recall</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {Object.entries(fc.test_metrics_2021_2022).map(([name, m]) => (
                  <tr
                    key={name}
                    className={name === fc.saved_ml_artifact.model_name ? 'bg-sky-50/70 font-semibold' : ''}
                  >
                    <td className="px-3 py-2">{name}</td>
                    <td className="px-3 py-2 tabular-nums">{m.ug_L.mae.toFixed(3)}</td>
                    <td className="px-3 py-2 tabular-nums">{m.ug_L.rmse.toFixed(3)}</td>
                    <td className="px-3 py-2 tabular-nums">{m.ug_L.r2.toFixed(4)}</td>
                    <td className="px-3 py-2 tabular-nums">{m.log1p.rmse.toFixed(4)}</td>
                    <td className="px-3 py-2 tabular-nums">{m.log1p.r2.toFixed(4)}</td>
                    <td className="px-3 py-2 tabular-nums">{m.derived_next_step_risk.high_risk_recall.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      ) : null}
    </div>
  );
}
