import { useState, type ChangeEvent } from 'react';
import { AlertTriangle, CheckCircle2, FileUp, Loader2 } from 'lucide-react';
import { uploadHabCsv } from '../../api/client';
import type { CSVUploadResponse } from '../../types/api';

interface HabCsvTabProps {
  onImported: () => void;
}

export function HabCsvTab({ onImported }: HabCsvTabProps) {
  const [file, setFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [summary, setSummary] = useState<CSVUploadResponse | null>(null);

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    setError(null);
    setSummary(null);
    setFile(e.target.files?.[0] ?? null);
  };

  const handleUpload = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const res = await uploadHabCsv(file);
      setSummary(res);
      onImported();
    } catch (err) {
      setSummary(null);
      setError(err instanceof Error ? err.message : 'Upload failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
      <section className="rounded-xl border border-slate-200/80 bg-white p-6 shadow-xs">
        <h3 className="text-base font-semibold text-[#0a2540]">Upload Water-Quality CSV</h3>
        <p className="mt-1 text-xs text-slate-500">
          Original uploaded CSVs are preserved untouched in <code className="rounded bg-slate-100 px-1 py-0.5">backend/uploads/csv_imports/</code>. Duplicate <code className="rounded bg-slate-100 px-1 py-0.5">(station, date, depth)</code> rows are rejected automatically.
        </p>

        <div className="mt-5 flex flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-300 bg-slate-50/70 px-6 py-10 text-center">
          <FileUp className="h-8 w-8 text-sky-600" />
          <p className="mt-3 text-sm font-medium text-[#0a2540]">
            {file ? file.name : 'Choose a .csv file (max 10 MB)'}
          </p>
          <input
            type="file"
            accept=".csv,text/csv"
            onChange={handleFileChange}
            className="mt-3 text-xs text-slate-600 file:mr-3 file:rounded-lg file:border-0 file:bg-sky-50 file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-sky-700 hover:file:bg-sky-100"
          />
          <button
            type="button"
            disabled={!file || loading}
            onClick={() => void handleUpload()}
            className="mt-4 inline-flex items-center gap-2 rounded-lg bg-[#0369a1] px-4 py-2 text-sm font-semibold text-white transition-colors hover:bg-[#0284c7] disabled:opacity-50"
          >
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : null}
            {loading ? 'Validating & Importing…' : 'Validate & Import CSV'}
          </button>
        </div>

        {error ? (
          <div role="alert" className="mt-4 flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
            <span>{error}</span>
          </div>
        ) : null}

        <div className="mt-5 rounded-lg bg-slate-50 p-3.5 text-[11px] text-slate-600 ring-1 ring-slate-200/70">
          <p className="font-semibold text-[#0a2540]">Accepted Column Names (canonical or legacy NOAA):</p>
          <p className="mt-1 font-mono leading-relaxed">
            date / recorded_date, station_name / station_id / Site, ctd_temp / temperature_c, ctd_dissolved_oxygen, nitrate_nitrite (mg N/L), soluble_reactive_p (µg P/L), total_p (µg P/L), ammonia (µg N/L), ctd_specific_conductivity (µS/cm), turbidity (NTU), secchi_depth (m), extracted_chla (µg/L)
          </p>
        </div>
      </section>

      <section className="rounded-xl border border-slate-200/80 bg-white p-6 shadow-xs">
        <h3 className="text-base font-semibold text-[#0a2540]">Import Validation Summary</h3>
        {summary ? (
          <div className="mt-4 space-y-4">
            <div className="flex items-center gap-2 rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-xs font-medium text-emerald-800">
              <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
              <span>Processed {summary.filename} (batch <code className="font-mono">{summary.batch_id}</code>)</span>
            </div>

            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 text-center">
              <div className="rounded-lg bg-slate-50 p-3 ring-1 ring-slate-200">
                <p className="text-[11px] text-slate-500">Total</p>
                <p className="mt-1 text-xl font-bold text-[#0a2540] tabular-nums">{summary.total_rows}</p>
              </div>
              <div className="rounded-lg bg-emerald-50 p-3 ring-1 ring-emerald-200">
                <p className="text-[11px] text-emerald-700">Imported</p>
                <p className="mt-1 text-xl font-bold text-emerald-800 tabular-nums">{summary.imported_rows}</p>
              </div>
              <div className="rounded-lg bg-amber-50 p-3 ring-1 ring-amber-200">
                <p className="text-[11px] text-amber-700">Duplicates</p>
                <p className="mt-1 text-xl font-bold text-amber-800 tabular-nums">{summary.duplicate_rows}</p>
              </div>
              <div className="rounded-lg bg-rose-50 p-3 ring-1 ring-rose-200">
                <p className="text-[11px] text-rose-700">Rejected</p>
                <p className="mt-1 text-xl font-bold text-rose-800 tabular-nums">{summary.rejected_rows}</p>
              </div>
            </div>

            {summary.errors_sample.length > 0 ? (
              <div>
                <p className="text-xs font-semibold text-rose-700">Rejected Row Details (sample):</p>
                <ul className="mt-1.5 max-h-40 space-y-1 overflow-y-auto rounded-lg border border-rose-200 bg-rose-50/50 p-3 text-xs text-rose-800">
                  {summary.errors_sample.map((err, i) => (
                    <li key={i}>
                      <strong>Row {err.row_number}:</strong> {err.reason}
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}

            {summary.warnings.length > 0 ? (
              <div>
                <p className="text-xs font-semibold text-amber-800">Censored / BDL Notes (sample):</p>
                <ul className="mt-1.5 max-h-36 space-y-1 overflow-y-auto rounded-lg border border-amber-200 bg-amber-50/50 p-3 text-xs text-amber-900">
                  {summary.warnings.map((w, i) => (
                    <li key={i}>{w}</li>
                  ))}
                </ul>
              </div>
            ) : null}
          </div>
        ) : (
          <p className="mt-4 text-sm text-slate-500">
            Upload a CSV file on the left to inspect validation counts, duplicate protection, and row-level errors.
          </p>
        )}
      </section>
    </div>
  );
}
