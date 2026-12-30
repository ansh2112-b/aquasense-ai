import { useState, type FormEvent } from 'react';
import { AlertTriangle, CheckCircle2, Download, Info, Loader2, ShieldAlert } from 'lucide-react';
import { predictHab } from '../../api/client';
import { buildHabRiskMarkdownReport, downloadJsonReport, downloadTextReport } from '../../utils/reports';
import type { HABPredictRequest, HABPredictResponse, RiskLevel } from '../../types/api';
import { StatusBadge } from '../StatusBadge';

interface FieldSpec {
  key: keyof Pick<
    HABPredictRequest,
    | 'ctd_temp'
    | 'ctd_dissolved_oxygen'
    | 'nitrate_nitrite'
    | 'soluble_reactive_p'
    | 'total_p'
    | 'ammonia'
    | 'ctd_specific_conductivity'
    | 'turbidity'
    | 'secchi_depth'
  >;
  label: string;
  unit: string;
  placeholder: string;
  step: string;
  group: 'core' | 'enriched';
}

const FIELDS: FieldSpec[] = [
  { key: 'ctd_temp', label: 'Water Temperature', unit: '°C', placeholder: 'e.g. 24.5', step: '0.1', group: 'core' },
  { key: 'ctd_dissolved_oxygen', label: 'Dissolved Oxygen', unit: 'mg/L', placeholder: 'e.g. 7.6', step: '0.1', group: 'core' },
  { key: 'nitrate_nitrite', label: 'Nitrate + Nitrite', unit: 'mg N/L', placeholder: 'e.g. 0.18', step: '0.001', group: 'core' },
  { key: 'soluble_reactive_p', label: 'Soluble Reactive P (SRP)', unit: 'µg P/L', placeholder: 'e.g. 3.5', step: '0.01', group: 'core' },
  { key: 'total_p', label: 'Total Phosphorus', unit: 'µg P/L', placeholder: 'e.g. 55.0', step: '0.1', group: 'enriched' },
  { key: 'ammonia', label: 'Ammonia (NH4)', unit: 'µg N/L', placeholder: 'e.g. 8.0', step: '0.1', group: 'enriched' },
  { key: 'ctd_specific_conductivity', label: 'Specific Conductivity', unit: 'µS/cm', placeholder: 'e.g. 280', step: '0.1', group: 'enriched' },
  { key: 'turbidity', label: 'Turbidity', unit: 'NTU', placeholder: 'e.g. 14.2', step: '0.1', group: 'enriched' },
  { key: 'secchi_depth', label: 'Secchi Depth', unit: 'm', placeholder: 'e.g. 0.75', step: '0.01', group: 'enriched' },
];

const RISK_STYLE: Record<RiskLevel, { badge: 'emerald' | 'amber' | 'rose'; bar: string; card: string }> = {
  Low: { badge: 'emerald', bar: 'bg-emerald-500', card: 'border-emerald-200 bg-emerald-50/70' },
  Moderate: { badge: 'amber', bar: 'bg-amber-500', card: 'border-amber-200 bg-amber-50/70' },
  High: { badge: 'rose', bar: 'bg-rose-500', card: 'border-rose-200 bg-rose-50/70' },
};

interface HabPredictTabProps {
  onSaved: () => void;
}

export function HabPredictTab({ onSaved }: HabPredictTabProps) {
  const [modelMode, setModelMode] = useState<'auto' | 'best' | 'core'>('auto');
  const [stationId, setStationId] = useState('');
  const [recordedDate, setRecordedDate] = useState('');
  const [values, setValues] = useState<Record<string, string>>({});
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<HABPredictResponse | null>(null);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setLoading(true);

    const payload: HABPredictRequest = {
      model_mode: modelMode,
      station_id: stationId.trim() || null,
      recorded_date: recordedDate || null,
    };
    for (const f of FIELDS) {
      const raw = (values[f.key] ?? '').trim();
      payload[f.key] = raw === '' ? null : Number(raw);
    }

    try {
      const res = await predictHab(payload);
      setResult(res);
      onSaved();
    } catch (err) {
      setResult(null);
      setError(err instanceof Error ? err.message : 'Prediction failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-5">
      <form
        onSubmit={(e) => void handleSubmit(e)}
        className="rounded-xl border border-slate-200/80 bg-white p-6 shadow-xs lg:col-span-3"
      >
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
          <div>
            <h3 className="text-base font-semibold text-[#0a2540]">Water-Quality Risk Assessment</h3>
            <p className="text-xs text-slate-500">
              Predicts current chlorophyll-a biomass-proxy tier (pH absent in NOAA training archive).
            </p>
          </div>
          <select
            value={modelMode}
            onChange={(e) => setModelMode(e.target.value as 'auto' | 'best' | 'core')}
            aria-label="Select classification model mode"
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-500/20"
          >
            <option value="auto">Auto (Best → Core Fallback)</option>
            <option value="best">Best Only (C_enriched, 9 inputs)</option>
            <option value="core">Core Only (A_core, 4 inputs)</option>
          </select>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div>
            <label className="block text-xs font-medium text-slate-600" htmlFor="pred-station">
              Station ID (optional)
            </label>
            <input
              id="pred-station"
              type="text"
              value={stationId}
              onChange={(e) => setStationId(e.target.value)}
              placeholder="e.g. WE2"
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-500/20"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600" htmlFor="pred-date">
              Sample Date (optional)
            </label>
            <input
              id="pred-date"
              type="date"
              value={recordedDate}
              onChange={(e) => setRecordedDate(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-500/20"
            />
          </div>
        </div>

        <div className="mt-5">
          <p className="text-xs font-semibold uppercase tracking-wider text-sky-700">
            Core Parameters (Required for both A_core &amp; C_enriched)
          </p>
          <div className="mt-2.5 grid grid-cols-1 gap-3 sm:grid-cols-2">
            {FIELDS.filter((f) => f.group === 'core').map((field) => (
              <div key={field.key}>
                <label className="block text-xs font-medium text-slate-700" htmlFor={field.key}>
                  {field.label}{' '}
                  <span className="font-normal text-slate-400">({field.unit})</span>
                </label>
                <input
                  id={field.key}
                  type="number"
                  step={field.step}
                  value={values[field.key] ?? ''}
                  onChange={(e) => setValues((prev) => ({ ...prev, [field.key]: e.target.value }))}
                  placeholder={field.placeholder}
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 tabular-nums focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-500/20"
                />
              </div>
            ))}
          </div>
        </div>

        <div className="mt-5">
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Enriched Parameters (Required for best RandomForest C_enriched model)
          </p>
          <div className="mt-2.5 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {FIELDS.filter((f) => f.group === 'enriched').map((field) => (
              <div key={field.key} className="flex flex-col justify-end">
                <label className="block text-xs font-medium text-slate-700" htmlFor={field.key}>
                  {field.label}{' '}
                  <span className="font-normal text-slate-400">({field.unit})</span>
                </label>
                <input
                  id={field.key}
                  type="number"
                  step={field.step}
                  disabled={modelMode === 'core'}
                  value={values[field.key] ?? ''}
                  onChange={(e) => setValues((prev) => ({ ...prev, [field.key]: e.target.value }))}
                  placeholder={field.placeholder}
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 tabular-nums focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-500/20 disabled:bg-slate-100 disabled:text-slate-400"
                />
              </div>
            ))}
          </div>
          <p className="mt-2 text-[11px] text-slate-500">
            Molar DIN:SRP ratio is computed automatically on the backend from Nitrate+Nitrite, Ammonia, and SRP (&gt; 0). No chlorophyll-a or toxin inputs are accepted (anti-leakage).
          </p>
        </div>

        {error ? (
          <div role="alert" className="mt-4 flex items-start gap-2.5 rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
            <span>{error}</span>
          </div>
        ) : null}

        <div className="mt-5 flex flex-wrap items-center gap-3">
          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-lg bg-[#0369a1] px-4 py-2.5 text-sm font-semibold text-white shadow-xs transition-colors hover:bg-[#0284c7] disabled:opacity-60"
          >
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : null}
            {loading ? 'Running Model…' : 'Predict Proxy Risk'}
          </button>
          <button
            type="button"
            onClick={() => {
              setValues({});
              setResult(null);
              setError(null);
            }}
            className="rounded-lg border border-slate-200 px-3.5 py-2.5 text-xs font-medium text-slate-600 hover:bg-slate-50"
          >
            Clear Fields
          </button>
        </div>
      </form>

      {/* Prediction Result Panel */}
      <section className="space-y-4 lg:col-span-2">
        {result ? (
          <div className={`rounded-xl border p-5 shadow-xs ${RISK_STYLE[result.risk_level].card}`}>
            <div className="flex items-start justify-between gap-2">
              <div>
                <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-600">
                  Predicted Biomass-Proxy Risk
                </p>
                <p className="mt-1 text-2xl font-bold text-[#0a2540]">{result.risk_level} Risk</p>
              </div>
              <StatusBadge variant={RISK_STYLE[result.risk_level].badge}>
                {(result.confidence * 100).toFixed(1)}% conf.
              </StatusBadge>
            </div>

            {result.used_fallback ? (
              <div className="mt-3 flex items-start gap-2 rounded-lg bg-amber-100/80 p-2.5 text-[11px] text-amber-900">
                <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span>
                  <strong>Core fallback used:</strong> {result.fallback_reason}
                </span>
              </div>
            ) : null}

            <div className="mt-4 space-y-2.5">
              {(['Low', 'Moderate', 'High'] as RiskLevel[]).map((tier) => {
                const prob = result.probabilities[tier] ?? 0;
                return (
                  <div key={tier}>
                    <div className="flex justify-between text-xs font-medium text-slate-700">
                      <span>{tier}</span>
                      <span className="tabular-nums">{(prob * 100).toFixed(1)}%</span>
                    </div>
                    <div className="mt-1 h-2 overflow-hidden rounded-full bg-white/80 ring-1 ring-slate-200/70">
                      <div
                        className={`h-full rounded-full transition-all ${RISK_STYLE[tier].bar}`}
                        style={{ width: `${Math.min(100, prob * 100)}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>

            <dl className="mt-4 space-y-1.5 border-t border-slate-200/70 pt-3 text-xs text-slate-700">
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">Model</dt>
                <dd className="font-semibold text-[#0a2540]">{result.model_name}</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">Feature Set</dt>
                <dd className="font-mono text-[11px]">{result.feature_set}</dd>
              </div>
              {result.computed_molar_din_srp_ratio !== null ? (
                <div className="flex justify-between gap-2">
                  <dt className="text-slate-500">Molar DIN:SRP</dt>
                  <dd className="font-mono text-[11px] tabular-nums">
                    {result.computed_molar_din_srp_ratio.toFixed(2)}
                  </dd>
                </div>
              ) : null}
              <div className="flex items-center justify-between gap-2 pt-1">
                <dt className="text-slate-500">Saved to SQLite</dt>
                <dd className="inline-flex items-center gap-1 font-medium text-emerald-700">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  Record #{result.prediction_id}
                </dd>
              </div>
            </dl>
            <div className="mt-3 flex flex-wrap gap-2 border-t border-slate-200/70 pt-3">
              <button
                type="button"
                onClick={() =>
                  downloadTextReport(
                    buildHabRiskMarkdownReport(result, stationId || undefined, recordedDate || undefined),
                    `hab_risk_report_${result.prediction_id ?? 'assessment'}.md`,
                  )
                }
                className="inline-flex items-center gap-1 rounded-md bg-white px-2.5 py-1 text-[11px] font-semibold text-[#0a2540] ring-1 ring-slate-300 hover:bg-slate-50"
              >
                <Download className="h-3 w-3" aria-hidden="true" /> Report (.md)
              </button>
              <button
                type="button"
                onClick={() =>
                  downloadJsonReport(
                    result,
                    `hab_risk_report_${result.prediction_id ?? 'assessment'}.json`,
                  )
                }
                className="inline-flex items-center gap-1 rounded-md bg-white px-2.5 py-1 text-[11px] font-medium text-slate-700 ring-1 ring-slate-300 hover:bg-slate-50"
              >
                <Download className="h-3 w-3" aria-hidden="true" /> JSON
              </button>
            </div>
          </div>
        ) : (
          <div className="rounded-xl border border-dashed border-slate-300 bg-white p-6 text-center">
            <Info className="mx-auto h-6 w-6 text-sky-600" />
            <p className="mt-2 text-sm font-semibold text-[#0a2540]">Awaiting Measurement Input</p>
            <p className="mt-1 text-xs text-slate-500">
              Enter real water-quality measurements to run the trained Phase 2 model. Missing values are never silently invented.
            </p>
          </div>
        )}

        <div className="rounded-xl border border-slate-200/80 bg-white p-4 text-xs text-slate-600 shadow-xs">
          <p className="font-semibold text-[#0a2540]">Biomass-Proxy Disclaimer</p>
          <p className="mt-1 leading-relaxed">
            Risk tiers represent <strong>project-defined chlorophyll-a biomass proxies</strong> (Low &lt;12, Moderate 12–&lt;50, High ≥50 µg/L), not exact WHO alert levels or confirmation of cyanotoxins.
          </p>
        </div>
      </section>
    </div>
  );
}
