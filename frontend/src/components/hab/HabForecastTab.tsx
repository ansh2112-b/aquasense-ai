import { useEffect, useState, type FormEvent } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AlertTriangle, Download, Loader2, TrendingUp } from 'lucide-react';
import { forecastHab } from '../../api/client';
import { buildHabForecastMarkdownReport, downloadJsonReport, downloadTextReport } from '../../utils/reports';
import type { HABForecastResponse, StationSummary } from '../../types/api';
import { StatusBadge } from '../StatusBadge';

interface HabForecastTabProps {
  stations: StationSummary[];
  onSaved: () => void;
}

export function HabForecastTab({ stations, onSaved }: HabForecastTabProps) {
  const [stationId, setStationId] = useState(stations[0]?.station_id ?? '');
  const [originDate, setOriginDate] = useState('');
  const [horizonDays, setHorizonDays] = useState(7);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<HABForecastResponse | null>(null);

  useEffect(() => {
    if (!stationId && stations.length > 0) {
      setStationId(stations[0].station_id);
    }
  }, [stations, stationId]);

  const selectedStation = stations.find((s) => s.station_id === stationId);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (!stationId) {
      setError('Select a monitoring station first.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await forecastHab({
        station_id: stationId,
        origin_date: originDate || null,
        horizon_days: horizonDays,
      });
      setResult(res);
      onSaved();
    } catch (err) {
      setResult(null);
      setError(err instanceof Error ? err.message : 'Forecast request failed.');
    } finally {
      setLoading(false);
    }
  };

  const chartData = result
    ? [
        ...result.history_points_used.map((pt) => ({
          label: `${pt.recorded_date} (${pt.role})`,
          value: pt.chlorophyll_a_ug_L ?? 0,
          color: pt.role === 'origin' ? '#0a2540' : '#64748b',
        })),
        {
          label: `Persistence (+${result.horizon_days}d)`,
          value: result.persistence_baseline_ug_L,
          color: '#d97706',
        },
        {
          label: `Forecast (+${result.horizon_days}d)`,
          value: result.predicted_chlorophyll_a_ug_L,
          color: '#0284c7',
        },
        ...(result.actual_next_observation
          ? [
              {
                label: `Actual (${result.actual_next_observation.recorded_date})`,
                value: result.actual_next_observation.chlorophyll_a_ug_L,
                color: '#059669',
              },
            ]
          : []),
      ]
    : [];

  return (
    <div className="space-y-6">
      <form
        onSubmit={(e) => void handleSubmit(e)}
        className="rounded-xl border border-slate-200/80 bg-white p-6 shadow-xs"
      >
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-4">
          <div>
            <h3 className="text-base font-semibold text-[#0a2540]">
              Rolling One-Step-Ahead Station Forecast
            </h3>
            <p className="text-xs text-slate-500">
              Uses historical station visits strictly ≤ origin date (lag chain resets across gaps &gt; 35 days).
            </p>
          </div>
          <StatusBadge variant="sky">Max horizon: 35 days</StatusBadge>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-4">
          <div>
            <label className="block text-xs font-medium text-slate-700" htmlFor="fc-station">
              Monitoring Station
            </label>
            <select
              id="fc-station"
              value={stationId}
              onChange={(e) => setStationId(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-500/20"
            >
              {stations.length === 0 ? (
                <option value="">No stations imported</option>
              ) : (
                stations.map((st) => (
                  <option key={st.station_id} value={st.station_id}>
                    {st.station_id} ({st.forecast_eligible_origins} eligible)
                  </option>
                ))
              )}
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-700" htmlFor="fc-date">
              Origin Date (blank = latest eligible)
            </label>
            <input
              id="fc-date"
              type="date"
              value={originDate}
              min={selectedStation?.min_date ?? undefined}
              max={selectedStation?.max_date ?? undefined}
              onChange={(e) => setOriginDate(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-500/20"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-700" htmlFor="fc-horizon">
              Forecast Horizon (days)
            </label>
            <input
              id="fc-horizon"
              type="number"
              min={1}
              max={35}
              value={horizonDays}
              onChange={(e) => setHorizonDays(Number(e.target.value))}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 tabular-nums focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-500/20"
            />
          </div>

          <div className="flex items-end">
            <button
              type="submit"
              disabled={loading || stations.length === 0}
              className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-[#0369a1] px-4 py-2 text-sm font-semibold text-white transition-colors hover:bg-[#0284c7] disabled:opacity-60"
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <TrendingUp className="h-4 w-4" />}
              {loading ? 'Forecasting…' : 'Run Forecast'}
            </button>
          </div>
        </div>

        {error ? (
          <div role="alert" className="mt-4 flex items-start gap-2.5 rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
            <span>{error}</span>
          </div>
        ) : null}
      </form>

      {result ? (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
          <div className="rounded-xl border border-slate-200/80 bg-white p-6 shadow-xs lg:col-span-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h4 className="text-sm font-semibold text-[#0a2540]">
                  Station {result.station_id} — History vs. Forecast (µg/L)
                </h4>
                <p className="text-xs text-slate-500">
                  Origin: {result.origin_date} → Target est.: {result.estimated_target_date} (+{result.horizon_days}d)
                </p>
              </div>
              <StatusBadge
                variant={
                  result.derived_risk_level === 'High'
                    ? 'rose'
                    : result.derived_risk_level === 'Moderate'
                      ? 'amber'
                      : 'emerald'
                }
              >
                {result.derived_risk_level} Proxy Tier
              </StatusBadge>
            </div>

            <div className="mt-5 h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 10, right: 20, left: 0, bottom: 25 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="label" tick={{ fontSize: 10 }} angle={-15} textAnchor="end" interval={0} />
                  <YAxis tick={{ fontSize: 11 }} label={{ value: 'Chl-a (µg/L)', angle: -90, position: 'insideLeft', fontSize: 11 }} />
                  <Tooltip formatter={(val: unknown) => [`${Number(val).toFixed(2)} µg/L`, 'Chlorophyll-a']} />
                  <ReferenceLine y={12} stroke="#d97706" strokeDasharray="4 4" label={{ value: '12', position: 'right', fontSize: 10 }} />
                  <ReferenceLine y={50} stroke="#e11d48" strokeDasharray="4 4" label={{ value: '50', position: 'right', fontSize: 10 }} />
                  <Bar dataKey="value" radius={[6, 6, 0, 0]}>
                    {chartData.map((entry, idx) => (
                      <Cell key={idx} fill={entry.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="space-y-4">
            <div className="rounded-xl border border-slate-200/80 bg-white p-5 shadow-xs">
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">Forecast Summary</p>
              <p className="mt-2 text-3xl font-bold text-[#0a2540] tabular-nums">
                {result.predicted_chlorophyll_a_ug_L.toFixed(2)} <span className="text-sm font-medium text-slate-500">µg/L</span>
              </p>
              <dl className="mt-4 space-y-2 border-t border-slate-100 pt-3 text-xs">
                <div className="flex justify-between">
                  <dt className="text-slate-500">Persistence baseline</dt>
                  <dd className="font-semibold tabular-nums">{result.persistence_baseline_ug_L.toFixed(2)} µg/L</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-500">Model</dt>
                  <dd className="font-semibold text-[#0a2540]">{result.model_name}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-500">Saved record</dt>
                  <dd className="font-mono text-emerald-700">#{result.prediction_id}</dd>
                </div>
                {result.actual_next_observation ? (
                  <>
                    <div className="border-t border-slate-100 pt-2">
                      <p className="mb-1 text-[10px] font-semibold uppercase tracking-wide text-emerald-700">
                        Retrospective Evaluation Only (Not Used at Forecast Time)
                      </p>
                      <div className="flex justify-between">
                        <dt className="font-medium text-emerald-700">Observed ({result.actual_next_observation.recorded_date})</dt>
                        <dd className="font-bold text-emerald-800 tabular-nums">
                          {result.actual_next_observation.chlorophyll_a_ug_L.toFixed(2)} µg/L
                        </dd>
                      </div>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-slate-500">Forecast − Actual error</dt>
                      <dd className="font-mono tabular-nums">
                        {result.actual_next_observation.error_ug_L >= 0 ? '+' : ''}
                        {result.actual_next_observation.error_ug_L.toFixed(2)} µg/L
                      </dd>
                    </div>
                  </>
                ) : null}
              </dl>
              <div className="mt-3 flex flex-wrap gap-2 border-t border-slate-100 pt-3">
                <button
                  type="button"
                  onClick={() =>
                    downloadTextReport(
                      buildHabForecastMarkdownReport(result),
                      `hab_forecast_report_${result.station_id}_${result.origin_date}.md`,
                    )
                  }
                  className="inline-flex items-center gap-1 rounded-md bg-slate-50 px-2.5 py-1 text-[11px] font-semibold text-[#0a2540] ring-1 ring-slate-300 hover:bg-sky-50"
                >
                  <Download className="h-3 w-3" aria-hidden="true" /> Report (.md)
                </button>
                <button
                  type="button"
                  onClick={() =>
                    downloadJsonReport(
                      result,
                      `hab_forecast_report_${result.station_id}_${result.origin_date}.json`,
                    )
                  }
                  className="inline-flex items-center gap-1 rounded-md bg-slate-50 px-2.5 py-1 text-[11px] font-medium text-slate-700 ring-1 ring-slate-300 hover:bg-sky-50"
                >
                  <Download className="h-3 w-3" aria-hidden="true" /> JSON
                </button>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200/80 bg-white p-4 text-[11px] leading-relaxed text-slate-600 shadow-xs">
              <p className="font-semibold text-[#0a2540]">Model Limitations</p>
              <ul className="mt-1.5 list-disc space-y-1 pl-4">
                {result.limitations.map((lim, i) => (
                  <li key={i}>{lim}</li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
