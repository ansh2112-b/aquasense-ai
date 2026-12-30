import { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Download,
  Eye,
  ImageUp,
  Info,
  Loader2,
  Microscope,
  ShieldAlert,
  Sparkles,
  X,
} from 'lucide-react';
import {
  classifyPhytoplanktonImage,
  getClassifierClasses,
  resolveApiAssetUrl,
} from '../api/client';
import { StatusBadge } from '../components/StatusBadge';
import { buildPhytoMarkdownReport, downloadJsonReport, downloadTextReport } from '../utils/reports';
import type { ClassifierClassesResponse, ClassifyResponse } from '../types/api';

const ACCEPTED_TYPES = 'image/png,image/jpeg,image/tiff,image/webp,.png,.jpg,.jpeg,.tif,.tiff,.webp';

interface ClassifierPageProps {
  onClassificationSaved?: () => void;
}

export function ClassifierPage({ onClassificationSaved }: ClassifierPageProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ClassifyResponse | null>(null);

  const [classesInfo, setClassesInfo] = useState<ClassifierClassesResponse | null>(null);
  const [showClassesTable, setShowClassesTable] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    getClassifierClasses(controller.signal)
      .then((data) => setClassesInfo(data))
      .catch(() => setClassesInfo(null));
    return () => controller.abort();
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleSelectFile = useCallback(
    (file: File | null) => {
      setError(null);
      setResult(null);
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      if (!file) {
        setSelectedFile(null);
        setPreviewUrl(null);
        return;
      }
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
    },
    [previewUrl],
  );

  const handleInputChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0] ?? null;
    handleSelectFile(file);
  };

  const handleDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    const file = event.dataTransfer.files?.[0] ?? null;
    handleSelectFile(file);
  };

  const handleClassify = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const response = await classifyPhytoplanktonImage(selectedFile);
      setResult(response);
      onClassificationSaved?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Classification failed.');
    } finally {
      setLoading(false);
    }
  };

  const handleClear = () => {
    handleSelectFile(null);
    if (inputRef.current) inputRef.current.value = '';
  };

  const entropyPct = result ? Math.max(0, Math.min(100, result.ood.score * 100)) : 0;
  const thresholdPct = result ? Math.max(0, Math.min(100, result.ood.threshold * 100)) : 91.24;

  return (
    <div className="space-y-6">
      {/* Scope & Scientific Disclaimer */}
      <div className="rounded-xl border border-sky-200 bg-sky-50/70 p-4 text-sm text-sky-950">
        <div className="flex items-start gap-3">
          <Info className="mt-0.5 h-5 w-5 shrink-0 text-sky-700" aria-hidden="true" />
          <div className="space-y-1 text-xs leading-relaxed text-sky-900/90">
            <p className="text-sm font-semibold text-[#0a2540]">
              MobileNetV2 Transfer Learning Classifier (20 Bloombio Taxa)
            </p>
            <p>
              Supports <strong>mixed genus- and species-level</strong> classification (15 genera, 5
              species — not pure species-level). Unknown-taxa screening uses the exported{' '}
              <code className="rounded bg-sky-100 px-1 py-0.5 font-mono">neg_norm_entropy</code>{' '}
              score (threshold{' '}
              <strong className="tabular-nums">
                {classesInfo ? classesInfo.ood_threshold.toFixed(4) : '0.9124'}
              </strong>
              ). This is a dataset-based rejection check and{' '}
              <strong>cannot guarantee detection of all unknown species</strong>.
            </p>
            <p className="text-sky-800/80">
              Note: <em>Microcystis</em> is absent from the Bloombio dataset;{' '}
              <em>Aphanocapsa</em>, <em>Ulnaria ulna</em>, <em>Thalassionema nitzschiodes</em>, and{' '}
              <em>Pseudo nitzschia</em> are held strictly outside the 20 training classes.
            </p>
          </div>
        </div>
      </div>

      {/* Upload + Result Split */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Upload & Controls */}
        <section className="flex flex-col rounded-xl border border-slate-200/80 bg-white p-6 shadow-xs lg:col-span-5">
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <Microscope className="h-5 w-5 text-cyan-700" aria-hidden="true" />
              <h2 className="text-base font-semibold text-[#0a2540]">Microscopic Image Upload</h2>
            </div>
            <StatusBadge variant="emerald">Live • MobileNetV2</StatusBadge>
          </div>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            onClick={() => inputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                inputRef.current?.click();
              }
            }}
            aria-label="Upload microscopic phytoplankton image"
            className={`mt-4 flex flex-1 cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-5 text-center transition-colors ${
              isDragging
                ? 'border-cyan-500 bg-cyan-50/70'
                : 'border-slate-300 bg-slate-50/70 hover:border-sky-400 hover:bg-sky-50/40'
            }`}
          >
            <input
              ref={inputRef}
              type="file"
              accept={ACCEPTED_TYPES}
              onChange={handleInputChange}
              className="hidden"
            />

            {previewUrl ? (
              <div className="relative w-full">
                <img
                  src={previewUrl}
                  alt="Selected phytoplankton micrograph preview"
                  className="mx-auto max-h-64 w-auto rounded-lg border border-slate-200 bg-white object-contain shadow-xs"
                />
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    handleClear();
                  }}
                  aria-label="Remove selected image"
                  className="absolute right-1 top-1 rounded-full bg-[#0a2540]/80 p-1.5 text-white transition hover:bg-[#0a2540]"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
                <p className="mt-3 truncate text-xs font-medium text-slate-700">
                  {selectedFile?.name}{' '}
                  <span className="text-slate-400">
                    ({selectedFile ? (selectedFile.size / 1024).toFixed(1) : '0'} KB)
                  </span>
                </p>
                <p className="mt-0.5 text-[11px] text-slate-500">Click or drop another image to replace</p>
              </div>
            ) : (
              <div className="py-8">
                <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-cyan-50 text-cyan-700 ring-1 ring-cyan-200">
                  <ImageUp className="h-6 w-6" aria-hidden="true" />
                </div>
                <p className="mt-4 text-sm font-semibold text-[#0a2540]">
                  Drop a micrograph here or click to browse
                </p>
                <p className="mt-1 text-xs text-slate-500">
                  PNG, JPEG, TIFF, or WEBP · Max 10 MB · Padded white-border to 224×224 RGB
                </p>
              </div>
            )}
          </div>

          {error ? (
            <div
              role="alert"
              className="mt-4 flex items-start gap-2.5 rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" aria-hidden="true" />
              <span>{error}</span>
            </div>
          ) : null}

          <div className="mt-4 flex flex-wrap gap-2.5">
            <button
              type="button"
              onClick={() => void handleClassify()}
              disabled={!selectedFile || loading}
              className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg bg-[#0369a1] px-4 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:bg-[#075985] disabled:cursor-not-allowed disabled:bg-slate-300"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                  Running CNN &amp; Grad-CAM…
                </>
              ) : (
                <>
                  <Sparkles className="h-4 w-4" aria-hidden="true" />
                  Classify Micrograph
                </>
              )}
            </button>
            {selectedFile ? (
              <button
                type="button"
                onClick={handleClear}
                disabled={loading}
                className="rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
              >
                Clear
              </button>
            ) : null}
          </div>

          <p className="mt-3 text-[11px] text-slate-500">
            Preprocessing contract: RGB conversion, aspect-ratio-preserving white padding, bicubic
            resize to 224×224 ([0, 255] embedded MobileNetV2 preprocess layer).
          </p>
        </section>

        {/* Right: Results Panel */}
        <section className="rounded-xl border border-slate-200/80 bg-white p-6 shadow-xs lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-4">
            <div>
              <h2 className="text-base font-semibold text-[#0a2540]">Classification Result</h2>
              <p className="text-xs text-slate-500">
                Top-3 probabilities, entropy OOD gate, and SQLite audit logging
              </p>
            </div>
            {result ? (
              result.is_uncertain ? (
                <StatusBadge variant="amber">Uncertain / Review Manually</StatusBadge>
              ) : (
                <StatusBadge variant="emerald">Known Taxon</StatusBadge>
              )
            ) : null}
          </div>

          {loading ? (
            <div className="flex flex-col items-center justify-center py-20 text-center">
              <Loader2 className="h-8 w-8 animate-spin text-sky-600" aria-hidden="true" />
              <p className="mt-3 text-sm font-semibold text-[#0a2540]">
                Analyzing micrograph with MobileNetV2…
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Computing 20-class probabilities, normalized entropy score, and Grad-CAM overlay.
              </p>
            </div>
          ) : result ? (
            <div className="mt-5 space-y-5">
              {/* Primary Prediction Card */}
              <div
                className={`rounded-xl border p-4 ${
                  result.is_uncertain
                    ? 'border-amber-200 bg-amber-50/70'
                    : 'border-emerald-200 bg-emerald-50/60'
                }`}
              >
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="space-y-1">
                    <div className="flex items-center gap-2">
                      {result.is_uncertain ? (
                        <ShieldAlert className="h-5 w-5 text-amber-700" aria-hidden="true" />
                      ) : (
                        <CheckCircle2 className="h-5 w-5 text-emerald-700" aria-hidden="true" />
                      )}
                      <h3 className="text-lg font-bold text-[#0a2540]">
                        {result.is_uncertain ? (
                          'Uncertain / Review Manually'
                        ) : (
                          <em>{result.predicted_label}</em>
                        )}
                      </h3>
                    </div>
                    {result.is_uncertain ? (
                      <p className="text-xs text-amber-900">
                        Top known guess: <em>{result.predicted_label}</em> (
                        {(result.confidence * 100).toFixed(2)}%) — rejected because{' '}
                        <code className="rounded bg-amber-100 px-1 py-0.5 font-mono">
                          neg_norm_entropy = {result.ood.score.toFixed(4)}
                        </code>{' '}
                        is below threshold <strong>{result.ood.threshold.toFixed(4)}</strong>.
                      </p>
                    ) : (
                      <p className="text-xs text-emerald-900">{result.hab_note}</p>
                    )}
                  </div>
                  <div className="text-right">
                    <p className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
                      Top-1 Softmax
                    </p>
                    <p className="text-2xl font-bold tabular-nums text-[#0a2540]">
                      {(result.confidence * 100).toFixed(2)}%
                    </p>
                  </div>
                </div>

                <div className="mt-3 flex flex-wrap gap-2 text-[11px]">
                  <span className="rounded-full bg-white/90 px-2.5 py-0.5 font-medium text-slate-700 ring-1 ring-slate-200">
                    Level: {result.taxonomic_level}
                  </span>
                  <span className="rounded-full bg-white/90 px-2.5 py-0.5 font-medium text-slate-700 ring-1 ring-slate-200">
                    Group: {result.ecological_group}
                  </span>
                  {result.is_low_support ? (
                    <span className="rounded-full bg-amber-100 px-2.5 py-0.5 font-semibold text-amber-900 ring-1 ring-amber-300">
                      Low-Support Class (&lt;100 clusters)
                    </span>
                  ) : null}
                  {result.classification_id ? (
                    <span className="rounded-full bg-white/90 px-2.5 py-0.5 font-mono text-slate-600 ring-1 ring-slate-200">
                      Saved #{result.classification_id}
                    </span>
                  ) : null}
                </div>
                <div className="mt-3 flex flex-wrap gap-2 border-t border-black/5 pt-2.5">
                  <button
                    type="button"
                    onClick={() =>
                      downloadTextReport(
                        buildPhytoMarkdownReport(result),
                        `phytoplankton_report_${result.classification_id ?? 'scan'}.md`,
                      )
                    }
                    className="inline-flex items-center gap-1 rounded-md bg-white px-2.5 py-1 text-[11px] font-semibold text-[#0a2540] ring-1 ring-slate-300 hover:bg-slate-50"
                  >
                    <Download className="h-3 w-3" aria-hidden="true" /> Download Report (.md)
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      downloadJsonReport(
                        result,
                        `phytoplankton_report_${result.classification_id ?? 'scan'}.json`,
                      )
                    }
                    className="inline-flex items-center gap-1 rounded-md bg-white px-2.5 py-1 text-[11px] font-medium text-slate-700 ring-1 ring-slate-300 hover:bg-slate-50"
                  >
                    <Download className="h-3 w-3" aria-hidden="true" /> JSON
                  </button>
                </div>
              </div>

              {/* Entropy OOD Rejection Meter */}
              <div className="rounded-lg border border-slate-200/80 bg-slate-50/70 p-4">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="font-semibold text-[#0a2540]">
                    Unknown-Taxa Gate (<code className="font-mono">{result.ood.method}</code>)
                  </span>
                  <span className="font-mono tabular-nums text-slate-700">
                    Score: <strong>{result.ood.score.toFixed(4)}</strong> / Threshold:{' '}
                    <strong>{result.ood.threshold.toFixed(4)}</strong>
                  </span>
                </div>
                <div className="relative mt-2.5 h-3 w-full overflow-hidden rounded-full bg-slate-200">
                  <div
                    className={`h-full transition-all duration-300 ${
                      result.is_uncertain ? 'bg-amber-500' : 'bg-emerald-500'
                    }`}
                    style={{ width: `${entropyPct}%` }}
                  />
                  <div
                    className="absolute inset-y-0 w-0.5 bg-[#0a2540]"
                    style={{ left: `${thresholdPct}%` }}
                    title={`Rejection threshold: ${result.ood.threshold}`}
                  />
                </div>
                <div className="mt-1.5 flex justify-between text-[11px] text-slate-500">
                  <span>0.0 (High uncertainty / spread probs)</span>
                  <span>Threshold {result.ood.threshold.toFixed(4)} →</span>
                  <span>1.0 (Peaked known)</span>
                </div>
              </div>

              {/* Top-3 Probabilities */}
              <div>
                <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                  Top-3 Class Probabilities
                </h3>
                <div className="mt-2.5 space-y-2.5">
                  {result.top3.map((item, idx) => (
                    <div key={item.label} className="space-y-1">
                      <div className="flex items-center justify-between gap-2 text-xs">
                        <span className="flex flex-wrap items-center gap-1.5 font-medium text-[#0a2540]">
                          <span className="font-mono text-slate-400">#{idx + 1}</span>
                          <em>{item.label}</em>
                          <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-normal text-slate-600">
                            {item.taxonomic_level}
                          </span>
                          {item.is_low_support ? (
                            <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-medium text-amber-800">
                              low-support
                            </span>
                          ) : null}
                        </span>
                        <span className="font-mono font-semibold tabular-nums text-slate-700">
                          {(item.probability * 100).toFixed(2)}%
                        </span>
                      </div>
                      <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
                        <div
                          className={`h-full rounded-full ${
                            idx === 0
                              ? result.is_uncertain
                                ? 'bg-amber-500'
                                : 'bg-[#0369a1]'
                              : 'bg-cyan-500/75'
                          }`}
                          style={{ width: `${Math.max(1, item.probability * 100)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            <div className="flex flex-col items-center justify-center py-20 text-center">
              <div className="flex h-12 w-12 items-center justify-center rounded-full bg-slate-100 text-slate-400">
                <Microscope className="h-6 w-6" aria-hidden="true" />
              </div>
              <p className="mt-3 text-sm font-semibold text-[#0a2540]">Ready for Micrograph Analysis</p>
              <p className="mt-1 max-w-sm text-xs text-slate-500">
                Select a microscopic image on the left and click <strong>Classify Micrograph</strong>{' '}
                to run real MobileNetV2 inference, entropy-based unknown rejection, and Grad-CAM.
              </p>
            </div>
          )}
        </section>
      </div>

      {/* Grad-CAM Explainability Side-by-Side */}
      {result ? (
        <section className="rounded-xl border border-slate-200/80 bg-white p-6 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-4">
            <div className="flex items-center gap-2">
              <Eye className="h-5 w-5 text-sky-700" aria-hidden="true" />
              <div>
                <h2 className="text-base font-semibold text-[#0a2540]">
                  Grad-CAM Visual Attribution
                </h2>
                <p className="text-xs text-slate-500">
                  Target layer:{' '}
                  <code className="rounded bg-slate-100 px-1 py-0.5 font-mono">
                    {result.gradcam_layer ?? 'N/A'}
                  </code>{' '}
                  · Aligned size:{' '}
                  {result.gradcam_dimensions
                    ? `${result.gradcam_dimensions[0]}×${result.gradcam_dimensions[1]} px`
                    : 'N/A'}
                </p>
              </div>
            </div>
            <StatusBadge variant="sky">Model Explainability</StatusBadge>
          </div>

          <div className="mt-5 grid grid-cols-1 gap-5 sm:grid-cols-2">
            <figure className="rounded-xl border border-slate-200 bg-slate-50 p-3 text-center">
              <img
                src={resolveApiAssetUrl(result.image_url)}
                alt="Original uploaded phytoplankton micrograph"
                className="mx-auto aspect-square w-full max-w-xs rounded-lg border border-slate-200 bg-white object-contain"
              />
              <figcaption className="mt-2 text-xs font-medium text-slate-600">
                Uploaded Micrograph ({result.filename})
              </figcaption>
            </figure>

            <figure className="rounded-xl border border-slate-200 bg-slate-50 p-3 text-center">
              {result.gradcam_url ? (
                <img
                  src={resolveApiAssetUrl(result.gradcam_url)}
                  alt="Grad-CAM heatmap overlay showing important cellular regions"
                  className="mx-auto aspect-square w-full max-w-xs rounded-lg border border-slate-200 bg-white object-contain"
                />
              ) : (
                <div className="mx-auto flex aspect-square w-full max-w-xs items-center justify-center rounded-lg border border-dashed border-slate-300 bg-white text-xs text-slate-500">
                  Grad-CAM overlay unavailable
                </div>
              )}
              <figcaption className="mt-2 text-xs font-medium text-slate-600">
                Grad-CAM Overlay — Class: <em>{result.predicted_label}</em> (warm regions = stronger
                activation)
              </figcaption>
            </figure>
          </div>
          <p className="mt-3 text-[11px] text-slate-500">
            Grad-CAM highlights the spatial regions in the 224×224 padded input that contributed most
            strongly to the top predicted logit. Heatmaps indicate model attention — they do not
            replace expert taxonomic verification.
          </p>
        </section>
      ) : null}

      {/* Expandable 20 Supported Classes Reference */}
      <section className="rounded-xl border border-slate-200/80 bg-white p-6 shadow-xs">
        <button
          type="button"
          onClick={() => setShowClassesTable((prev) => !prev)}
          className="flex w-full items-center justify-between gap-3 text-left"
          aria-expanded={showClassesTable}
        >
          <div>
            <h2 className="text-base font-semibold text-[#0a2540]">
              Supported 20 Taxonomic Classes (Mixed Genus / Species)
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              {classesInfo
                ? `${classesInfo.dataset} · DOI ${classesInfo.doi} · ${classesInfo.licence} · 5 low-support classes (<100 clusters)`
                : 'Loading supported taxa list from GET /api/classify/classes…'}
            </p>
          </div>
          <span className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50">
            {showClassesTable ? (
              <>
                Hide Classes <ChevronUp className="h-3.5 w-3.5" />
              </>
            ) : (
              <>
                View All 20 <ChevronDown className="h-3.5 w-3.5" />
              </>
            )}
          </span>
        </button>

        {showClassesTable && classesInfo ? (
          <div className="mt-4 space-y-3">
            <p className="rounded-lg bg-amber-50/80 p-3 text-xs text-amber-900 ring-1 ring-amber-200/80">
              <strong>Scope Note:</strong> {classesInfo.taxonomy_scope}.{' '}
              {classesInfo.excluded_known_gap_note}
            </p>
            <div className="overflow-x-auto rounded-lg border border-slate-200">
              <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                <thead className="bg-slate-50 font-semibold uppercase tracking-wide text-slate-500">
                  <tr>
                    <th className="px-3 py-2">#</th>
                    <th className="px-3 py-2">Taxon Label</th>
                    <th className="px-3 py-2">Level</th>
                    <th className="px-3 py-2">Group</th>
                    <th className="px-3 py-2">Support</th>
                    <th className="px-3 py-2">Ecological / HAB Note</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {classesInfo.classes.map((cls) => (
                    <tr key={cls.index} className="hover:bg-slate-50/70">
                      <td className="px-3 py-2 font-mono text-slate-400">{cls.index}</td>
                      <td className="px-3 py-2 font-medium text-[#0a2540]">
                        <em>{cls.label}</em>
                      </td>
                      <td className="px-3 py-2 capitalize text-slate-600">{cls.taxonomic_level}</td>
                      <td className="px-3 py-2 text-slate-700">{cls.group}</td>
                      <td className="px-3 py-2">
                        {cls.is_low_support ? (
                          <StatusBadge variant="amber">Low (&lt;100)</StatusBadge>
                        ) : (
                          <StatusBadge variant="emerald">Standard</StatusBadge>
                        )}
                      </td>
                      <td className="px-3 py-2 text-slate-600">{cls.hab_note}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : null}
      </section>
    </div>
  );
}
