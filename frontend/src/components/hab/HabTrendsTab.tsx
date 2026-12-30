import { useEffect, useState } from 'react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AlertTriangle, Download, Loader2 } from 'lucide-react';
import { getHabTrends } from '../../api/client';
import { getReportExportUrl } from '../../utils/reports';
import type { StationSummary, TrendsResponse } from '../../types/api';

const DRIVER_OPTIONS = [
  { key: 'temperature_c', label: 'CTD Temperature (°C)', color: '#0a2540' },
  { key: 'dissolved_oxygen', label: 'Dissolved Oxygen (mg/L)', color: '#06b6d4' },
  { key: 'nitrate', label: 'Nitrate + Nitrite (mg N/L)', color: '#0369a1' },
  { key: 'phosphate', label: 'Soluble Reactive P (µg P/L)', color: '#d97706' },
  { key: 'total_p', label: 'Total Phosphorus (µg P/L)', color: '#e11d48' },
  { key: 'turbidity', label: 'Turbidity (NTU)', color: '#7c3aed' },
] as const;

type DriverKey = (typeof DRIVER_OPTIONS)[number]['key'];

interface HabTrendsTabProps {
  stations: StationSummary[];
}

export function HabTrendsTab({ stations }: HabTrendsTabProps) {
  const [stationId, setStationId] = useState(stations[0]?.station_id ?? 'WE2');
  const [startDate, setStartDate] = useState('2021-01-01');
  const [endDate, setEndDate] = useState('2022-12-31');
  const [driverKey, setDriverKey] = useState<DriverKey>('temperature_c');
  const [data, setData] = useState<TrendsResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!stationId && stations.length > 0) {
      setStationId(stations[0].station_id);
    }
  }, [stations, stationId]);

  useEffect(() => {
    if (!stationId) return;
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    getHabTrends(
      {
        station_id: stationId,
        start_date: startDate || undefined,
        end_date: endDate || undefined,
        depth_category: 'Surface',
        limit: 1000,
      },
      controller.signal,
    )
      .then((res) => setData(res))
      .catch((err) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setError(err instanceof Error ? err.message : 'Failed to load trends.');
      })
      .finally(() => setLoading(false));

    return () => controller.abort();
  }, [stationId, startDate, endDate]);

  const activeDriver = DRIVER_OPTIONS.find((d) => d.key === driverKey) ?? DRIVER_OPTIONS[0];

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end gap-4 rounded-xl border border-slate-200/80 bg-white p-5 shadow-xs">
        <div>
          <label className="block text-xs font-medium text-slate-600" htmlFor="tr-station">
            Station
          </label>
          <select
            id="tr-station"
            value={stationId}
            onChange={(e) => setStationId(e.target.value)}
            className="mt-1 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
          >
            {stations.map((st) => (
              <option key={st.station_id} value={st.station_id}>
                {st.station_id} ({st.reading_count} rows)
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-600" htmlFor="tr-start">
            Start Date
          </label>
          <input
            id="tr-start"
            type="date"
            value={startDate}
            onChange={(e) => setStartDate(e.target.value)}
            className="mt-1 rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900"
          />
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-600" htmlFor="tr-end">
            End Date
          </label>
          <input
            id="tr-end"
            type="date"
            value={endDate}
            onChange={(e) => setEndDate(e.target.value)}
            className="mt-1 rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900"
          />
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-600" htmlFor="tr-driver">
            Water-Quality Driver
          </label>
          <select
            id="tr-driver"
            value={driverKey}
            onChange={(e) => setDriverKey(e.target.value as DriverKey)}
            className="mt-1 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
          >
            {DRIVER_OPTIONS.map((opt) => (
              <option key={opt.key} value={opt.key}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>

        <a
          href={getReportExportUrl(
            `/api/reports/water-quality.csv?station_id=${encodeURIComponent(stationId)}${startDate ? `&start_date=${encodeURIComponent(startDate)}` : ''}${endDate ? `&end_date=${encodeURIComponent(endDate)}` : ''}`,
          )}
          download
          className="ml-auto inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-slate-50 px-3 py-2 text-xs font-semibold text-[#0a2540] hover:bg-sky-50"
        >
          <Download className="h-3.5 w-3.5" aria-hidden="true" /> Export Water-Quality CSV
        </a>
      </div>

      {error ? (
        <div role="alert" className="flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-800">
          <AlertTriangle className="h-4 w-4 shrink-0 text-rose-600" />
          <span>{error}</span>
        </div>
      ) : null}

      {loading ? (
        <div className="flex items-center justify-center gap-2 rounded-xl border border-slate-200 bg-white py-16 text-sm text-slate-500">
          <Loader2 className="h-4 w-4 animate-spin text-sky-600" /> Loading historical observations…
        </div>
      ) : data && data.points.length > 0 ? (
        <>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="rounded-lg border border-slate-200 bg-white p-3.5 text-xs">
              <p className="text-slate-500">Surface Readings</p>
              <p className="mt-1 text-xl font-bold text-[#0a2540] tabular-nums">{data.total_points}</p>
            </div>
            <div className="rounded-lg border border-slate-200 bg-white p-3.5 text-xs">
              <p className="text-slate-500">Median Chl-a</p>
              <p className="mt-1 text-xl font-bold text-[#0a2540] tabular-nums">
                {data.summary.chla_median !== null ? `${data.summary.chla_median} µg/L` : '—'}
              </p>
            </div>
            <div className="rounded-lg border border-slate-200 bg-white p-3.5 text-xs">
              <p className="text-slate-500">Peak Chl-a</p>
              <p className="mt-1 text-xl font-bold text-rose-700 tabular-nums">
                {data.summary.chla_max !== null ? `${data.summary.chla_max} µg/L` : '—'}
              </p>
            </div>
            <div className="rounded-lg border border-slate-200 bg-white p-3.5 text-xs">
              <p className="text-slate-500">Proxy Risk Split</p>
              <p className="mt-1 text-xs font-semibold text-slate-700 tabular-nums">
                <span className="text-emerald-700">{data.summary.risk_counts.Low}L</span> ·{' '}
                <span className="text-amber-700">{data.summary.risk_counts.Moderate}M</span> ·{' '}
                <span className="text-rose-700">{data.summary.risk_counts.High}H</span>
              </p>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200/80 bg-white p-5 shadow-xs">
            <h4 className="text-sm font-semibold text-[#0a2540]">
              Surface Chlorophyll-a (µg/L) — Station {data.station_id}
            </h4>
            <p className="text-xs text-slate-500">Missing observations are preserved as gaps (not interpolated).</p>
            <div className="mt-4 h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={data.points} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="recorded_date" tick={{ fontSize: 10 }} minTickGap={30} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <ReferenceLine y={12} stroke="#d97706" strokeDasharray="4 4" label={{ value: '12', position: 'right', fontSize: 10 }} />
                  <ReferenceLine y={50} stroke="#e11d48" strokeDasharray="4 4" label={{ value: '50', position: 'right', fontSize: 10 }} />
                  <Line type="monotone" dataKey="chlorophyll_a" name="Chl-a (µg/L)" stroke="#0284c7" strokeWidth={2} dot={{ r: 2.5 }} connectNulls={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200/80 bg-white p-5 shadow-xs">
            <h4 className="text-sm font-semibold text-[#0a2540]">
              {activeDriver.label} — Station {data.station_id}
            </h4>
            <div className="mt-4 h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={data.points} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="recorded_date" tick={{ fontSize: 10 }} minTickGap={30} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Line type="monotone" dataKey={activeDriver.key} name={activeDriver.label} stroke={activeDriver.color} strokeWidth={2} dot={{ r: 2.5 }} connectNulls={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </>
      ) : (
        <div className="rounded-xl border border-dashed border-slate-300 bg-white p-10 text-center text-sm text-slate-500">
          No historical Surface observations matched the selected station and date range.
        </div>
      )}
    </div>
  );
}
