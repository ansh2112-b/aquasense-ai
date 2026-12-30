import { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  Database,
  Download,
  History,
  Loader2,
  Microscope,
  RefreshCw,
  Waves,
} from 'lucide-react';
import {
  getClassificationHistory,
  getHabHistory,
  resolveApiAssetUrl,
} from '../api/client';
import { StatusBadge } from '../components/StatusBadge';
import { getReportExportUrl } from '../utils/reports';
import type {
  ClassificationHistoryResponse,
  HABHistoryResponse,
  StatsResponse,
} from '../types/api';

interface HistoryPageProps {
  stats: StatsResponse | null;
}

type HistoryTab = 'classifications' | 'hab';

export function HistoryPage({ stats }: HistoryPageProps) {
  const [activeTab, setActiveTab] = useState<HistoryTab>('classifications');

  // Module 1 state
  const [uncertainOnly, setUncertainOnly] = useState(false);
  const [clsHistory, setClsHistory] = useState<ClassificationHistoryResponse | null>(null);
  const [clsLoading, setClsLoading] = useState(true);
  const [clsError, setClsError] = useState<string | null>(null);

  // Module 2 state (preserved)
  const [modeFilter, setModeFilter] = useState<string>('');
  const [habHistory, setHabHistory] = useState<HABHistoryResponse | null>(null);
  const [habLoading, setHabLoading] = useState(true);
  const [habError, setHabError] = useState<string | null>(null);

  const loadClassifications = useCallback(
    async (signal?: AbortSignal) => {
      setClsLoading(true);
      setClsError(null);
      try {
        const res = await getClassificationHistory(
          { limit: 100, uncertain_only: uncertainOnly },
          signal,
        );
        setClsHistory(res);
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setClsError(err instanceof Error ? err.message : 'Failed to load classification history.');
      } finally {
        setClsLoading(false);
      }
    },
    [uncertainOnly],
  );

  const loadHabHistory = useCallback(
    async (signal?: AbortSignal) => {
      setHabLoading(true);
      setHabError(null);
      try {
        const res = await getHabHistory(
          { limit: 100, mode: modeFilter || undefined },
          signal,
        );
        setHabHistory(res);
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setHabError(err instanceof Error ? err.message : 'Failed to load HAB history.');
      } finally {
        setHabLoading(false);
      }
    },
    [modeFilter],
  );

  useEffect(() => {
    const controller = new AbortController();
    void loadClassifications(controller.signal);
    return () => controller.abort();
  }, [loadClassifications]);

  useEffect(() => {
    const controller = new AbortController();
    void loadHabHistory(controller.signal);
    return () => controller.abort();
  }, [loadHabHistory]);

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <div className="rounded-xl border border-slate-200/80 bg-white p-4 shadow-xs">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
            Phytoplankton Scans
          </p>
          <p className="mt-1 text-2xl font-bold text-[#0a2540] tabular-nums">
            {stats?.total_classifications ?? '—'}
          </p>
        </div>
        <div className="rounded-xl border border-slate-200/80 bg-white p-4 shadow-xs">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
            Water-Quality Samples
          </p>
          <p className="mt-1 text-2xl font-bold text-[#0a2540] tabular-nums">
            {stats?.total_water_readings ?? '—'}
          </p>
        </div>
        <div className="rounded-xl border border-slate-200/80 bg-white p-4 shadow-xs">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
            Saved HAB Predictions
          </p>
          <p className="mt-1 text-2xl font-bold text-[#0a2540] tabular-nums">
            {stats?.total_hab_predictions ?? '—'}
          </p>
        </div>
      </div>

      {/* Tab Switcher */}
      <div className="flex flex-wrap gap-2 rounded-xl border border-slate-200/80 bg-white p-1.5 shadow-xs">
        <button
          type="button"
          onClick={() => setActiveTab('classifications')}
          className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-xs font-semibold transition-colors ${
            activeTab === 'classifications'
              ? 'bg-[#0a2540] text-white'
              : 'text-slate-600 hover:bg-slate-100'
          }`}
        >
          <Microscope className="h-4 w-4" aria-hidden="true" />
          Phytoplankton Classifications
          <span className="rounded-full bg-white/15 px-1.5 py-0.5 text-[10px] tabular-nums">
            {clsHistory?.total ?? 0}
          </span>
        </button>
        <button
          type="button"
          onClick={() => setActiveTab('hab')}
          className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-xs font-semibold transition-colors ${
            activeTab === 'hab'
              ? 'bg-[#0a2540] text-white'
              : 'text-slate-600 hover:bg-slate-100'
          }`}
        >
          <Waves className="h-4 w-4" aria-hidden="true" />
          HAB Predictions (Module 2)
          <span className="rounded-full bg-white/15 px-1.5 py-0.5 text-[10px] tabular-nums">
            {habHistory?.total ?? 0}
          </span>
        </button>
      </div>

      {activeTab === 'classifications' ? (
        <section className="rounded-xl border border-slate-200/80 bg-white p-6 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
            <div className="flex items-center gap-2">
              <Microscope className="h-5 w-5 text-cyan-700" aria-hidden="true" />
              <div>
                <h2 className="text-base font-semibold text-[#0a2540]">
                  Phytoplankton Classification History
                </h2>
                <p className="text-xs text-slate-500">
                  Real records persisted in SQLite (
                  <code className="rounded bg-slate-100 px-1 py-0.5">classifications</code>).
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700">
                <input
                  type="checkbox"
                  checked={uncertainOnly}
                  onChange={(e) => setUncertainOnly(e.target.checked)}
                  className="rounded border-slate-300 text-sky-600"
                />
                Uncertain only
              </label>
              <button
                type="button"
                onClick={() => void loadClassifications()}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50"
              >
                <RefreshCw className="h-3.5 w-3.5" /> Refresh
              </button>
              <a
                href={getReportExportUrl(`/api/reports/classifications.csv${uncertainOnly ? '?uncertain_only=true' : ''}`)}
                download
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-sky-50"
              >
                <Download className="h-3.5 w-3.5" aria-hidden="true" /> CSV
              </a>
            </div>
          </div>

          {clsError ? (
            <div
              role="alert"
              className="mt-4 flex items-center gap-2 rounded-lg bg-rose-50 p-3 text-xs text-rose-800"
            >
              <AlertTriangle className="h-4 w-4 shrink-0" />
              {clsError}
            </div>
          ) : null}

          {clsLoading ? (
            <div className="flex items-center justify-center gap-2 py-12 text-sm text-slate-500">
              <Loader2 className="h-4 w-4 animate-spin text-sky-600" /> Loading classification
              history…
            </div>
          ) : clsHistory && clsHistory.items.length > 0 ? (
            <div className="mt-4 overflow-x-auto rounded-lg border border-slate-200">
              <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                <thead className="bg-slate-50 font-semibold uppercase tracking-wide text-slate-500">
                  <tr>
                    <th className="px-3 py-2.5">ID</th>
                    <th className="px-3 py-2.5">Images</th>
                    <th className="px-3 py-2.5">File</th>
                    <th className="px-3 py-2.5">Prediction</th>
                    <th className="px-3 py-2.5">Status</th>
                    <th className="px-3 py-2.5">Top-1 Prob</th>
                    <th className="px-3 py-2.5">Model</th>
                    <th className="px-3 py-2.5">Created</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {clsHistory.items.map((item) => (
                    <tr key={item.id} className="hover:bg-slate-50/70">
                      <td className="px-3 py-2.5 font-mono text-slate-500">#{item.id}</td>
                      <td className="px-3 py-2.5">
                        <div className="flex items-center gap-1.5">
                          <img
                            src={resolveApiAssetUrl(item.image_url)}
                            alt={item.filename}
                            className="h-10 w-10 rounded border border-slate-200 bg-white object-contain"
                          />
                          {item.gradcam_url ? (
                            <img
                              src={resolveApiAssetUrl(item.gradcam_url)}
                              alt={`Grad-CAM for ${item.filename}`}
                              className="h-10 w-10 rounded border border-slate-200 bg-white object-contain"
                            />
                          ) : null}
                        </div>
                      </td>
                      <td className="max-w-[160px] truncate px-3 py-2.5 text-slate-700" title={item.filename}>
                        {item.filename}
                      </td>
                      <td className="px-3 py-2.5">
                        <p className="font-semibold text-[#0a2540]">
                          {item.is_uncertain ? (
                            'Uncertain / Review Manually'
                          ) : (
                            <em>{item.predicted_species}</em>
                          )}
                        </p>
                        {item.is_uncertain ? (
                          <p className="text-[11px] text-slate-500">
                            Top guess: <em>{item.predicted_species}</em>
                          </p>
                        ) : (
                          <p className="text-[11px] text-slate-500">
                            {item.ecological_group ?? 'Phytoplankton'}
                          </p>
                        )}
                      </td>
                      <td className="px-3 py-2.5">
                        {item.is_uncertain ? (
                          <StatusBadge variant="amber">Uncertain</StatusBadge>
                        ) : (
                          <StatusBadge variant="emerald">Known</StatusBadge>
                        )}
                      </td>
                      <td className="px-3 py-2.5 font-mono tabular-nums text-slate-700">
                        {(item.confidence * 100).toFixed(2)}%
                      </td>
                      <td className="px-3 py-2.5 font-mono text-[11px] text-slate-600">
                        {item.model_version}
                      </td>
                      <td className="px-3 py-2.5 text-slate-500">
                        {new Date(item.created_at).toLocaleString()}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="flex flex-col items-center py-12 text-center">
              <Database className="h-7 w-7 text-slate-400" />
              <p className="mt-3 text-sm font-semibold text-[#0a2540]">
                No Phytoplankton Classifications Logged Yet
              </p>
              <p className="mt-1 max-w-md text-xs text-slate-500">
                Upload a microscopic image in the Phytoplankton ID module to store real predictions
                and Grad-CAM overlays here. Zero fabricated entries exist.
              </p>
            </div>
          )}
        </section>
      ) : (
        <section className="rounded-xl border border-slate-200/80 bg-white p-6 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
            <div className="flex items-center gap-2">
              <History className="h-5 w-5 text-sky-700" />
              <div>
                <h2 className="text-base font-semibold text-[#0a2540]">HAB Prediction History</h2>
                <p className="text-xs text-slate-500">
                  Real records persisted in SQLite (
                  <code className="rounded bg-slate-100 px-1 py-0.5">hab_predictions</code>).
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <select
                value={modeFilter}
                onChange={(e) => setModeFilter(e.target.value)}
                aria-label="Filter prediction history by mode"
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700"
              >
                <option value="">All Modes</option>
                <option value="risk_assessment">Risk Assessment</option>
                <option value="forecast">Forecast</option>
              </select>
              <button
                type="button"
                onClick={() => void loadHabHistory()}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50"
              >
                <RefreshCw className="h-3.5 w-3.5" /> Refresh
              </button>
              <a
                href={getReportExportUrl(`/api/reports/hab-predictions.csv${modeFilter ? `?mode=${encodeURIComponent(modeFilter)}` : ''}`)}
                download
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-sky-50"
              >
                <Download className="h-3.5 w-3.5" aria-hidden="true" /> CSV
              </a>
            </div>
          </div>

          {habError ? (
            <div
              role="alert"
              className="mt-4 flex items-center gap-2 rounded-lg bg-rose-50 p-3 text-xs text-rose-800"
            >
              <AlertTriangle className="h-4 w-4 shrink-0" />
              {habError}
            </div>
          ) : null}

          {habLoading ? (
            <div className="flex items-center justify-center gap-2 py-12 text-sm text-slate-500">
              <Loader2 className="h-4 w-4 animate-spin text-sky-600" /> Loading prediction history…
            </div>
          ) : habHistory && habHistory.items.length > 0 ? (
            <div className="mt-4 overflow-x-auto rounded-lg border border-slate-200">
              <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                <thead className="bg-slate-50 font-semibold uppercase tracking-wide text-slate-500">
                  <tr>
                    <th className="px-3 py-2.5">ID</th>
                    <th className="px-3 py-2.5">Mode</th>
                    <th className="px-3 py-2.5">Station / Date</th>
                    <th className="px-3 py-2.5">Proxy Risk</th>
                    <th className="px-3 py-2.5">Predicted Chl-a</th>
                    <th className="px-3 py-2.5">Model Artifact</th>
                    <th className="px-3 py-2.5">Created</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {habHistory.items.map((item) => (
                    <tr key={item.id} className="hover:bg-slate-50/70">
                      <td className="px-3 py-2.5 font-mono text-slate-500">#{item.id}</td>
                      <td className="px-3 py-2.5 font-medium text-[#0a2540]">
                        {item.mode === 'forecast' ? 'Forecast' : 'Risk Assessment'}
                      </td>
                      <td className="px-3 py-2.5 text-slate-700">
                        {item.station_id ?? 'Manual'} · {item.recorded_date ?? '—'}
                      </td>
                      <td className="px-3 py-2.5">
                        <StatusBadge
                          variant={
                            item.risk_level === 'High'
                              ? 'rose'
                              : item.risk_level === 'Moderate'
                                ? 'amber'
                                : 'emerald'
                          }
                        >
                          {item.risk_level}
                        </StatusBadge>
                      </td>
                      <td className="px-3 py-2.5 tabular-nums text-slate-700">
                        {item.predicted_chlorophyll_a !== null
                          ? `${item.predicted_chlorophyll_a.toFixed(2)} µg/L`
                          : '—'}
                      </td>
                      <td className="px-3 py-2.5 font-mono text-[11px] text-slate-600">
                        {item.model_version}
                      </td>
                      <td className="px-3 py-2.5 text-slate-500">
                        {new Date(item.created_at).toLocaleString()}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="flex flex-col items-center py-12 text-center">
              <Database className="h-7 w-7 text-slate-400" />
              <p className="mt-3 text-sm font-semibold text-[#0a2540]">No HAB Predictions Logged Yet</p>
              <p className="mt-1 max-w-md text-xs text-slate-500">
                Run a real Risk Assessment or Time-Series Forecast in the HAB Forecasting module to
                log predictions here. Zero fabricated entries exist.
              </p>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
