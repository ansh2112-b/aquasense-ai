import type {
  CSVUploadResponse,
  ClassificationHistoryResponse,
  ClassifierClassesResponse,
  ClassifyResponse,
  HABForecastRequest,
  HABForecastResponse,
  HABHistoryResponse,
  HABPredictRequest,
  HABPredictResponse,
  HealthResponse,
  ModelsMetricsResponse,
  OverviewSummary,
  StationSummary,
  StatsResponse,
  TrendsResponse,
} from '../types/api';

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? '';

async function handleResponse<T>(response: Response, path: string): Promise<T> {
  if (!response.ok) {
    let detail = `API request failed (${response.status}) for ${path}`;
    try {
      const body = (await response.json()) as { detail?: string | { msg?: string }[] };
      if (typeof body.detail === 'string') {
        detail = body.detail;
      } else if (Array.isArray(body.detail) && body.detail.length > 0) {
        detail = body.detail.map((d) => d.msg ?? JSON.stringify(d)).join('; ');
      }
    } catch {
      // Fallback to HTTP status text
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

async function fetchJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { Accept: 'application/json' },
    signal,
  });
  return handleResponse<T>(response, path);
}

async function postJson<T>(path: string, payload: unknown): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
    body: JSON.stringify(payload),
  });
  return handleResponse<T>(response, path);
}

export function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return fetchJson<HealthResponse>('/api/health', signal);
}

export function getStats(signal?: AbortSignal): Promise<StatsResponse> {
  return fetchJson<StatsResponse>('/api/stats', signal);
}

export function getModelsMetrics(signal?: AbortSignal): Promise<ModelsMetricsResponse> {
  return fetchJson<ModelsMetricsResponse>('/api/models/metrics', signal);
}

export function getOverview(signal?: AbortSignal): Promise<OverviewSummary> {
  return fetchJson<OverviewSummary>('/api/overview', signal);
}

export function predictHab(payload: HABPredictRequest): Promise<HABPredictResponse> {
  return postJson<HABPredictResponse>('/api/hab/predict', payload);
}

export function forecastHab(payload: HABForecastRequest): Promise<HABForecastResponse> {
  return postJson<HABForecastResponse>('/api/hab/forecast', payload);
}

export async function uploadHabCsv(file: File): Promise<CSVUploadResponse> {
  const form = new FormData();
  form.append('file', file);
  const response = await fetch(`${API_BASE}/api/hab/upload-csv`, {
    method: 'POST',
    body: form,
  });
  return handleResponse<CSVUploadResponse>(response, '/api/hab/upload-csv');
}

export function getHabStations(signal?: AbortSignal): Promise<StationSummary[]> {
  return fetchJson<StationSummary[]>('/api/hab/stations', signal);
}

export function getHabTrends(
  params: {
    station_id?: string;
    start_date?: string;
    end_date?: string;
    depth_category?: string;
    limit?: number;
  },
  signal?: AbortSignal,
): Promise<TrendsResponse> {
  const qs = new URLSearchParams();
  if (params.station_id) qs.set('station_id', params.station_id);
  if (params.start_date) qs.set('start_date', params.start_date);
  if (params.end_date) qs.set('end_date', params.end_date);
  if (params.depth_category) qs.set('depth_category', params.depth_category);
  if (params.limit) qs.set('limit', String(params.limit));
  return fetchJson<TrendsResponse>(`/api/hab/trends?${qs.toString()}`, signal);
}

export function getHabHistory(
  params?: { limit?: number; mode?: string },
  signal?: AbortSignal,
): Promise<HABHistoryResponse> {
  const qs = new URLSearchParams();
  if (params?.limit) qs.set('limit', String(params.limit));
  if (params?.mode) qs.set('mode', params.mode);
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  return fetchJson<HABHistoryResponse>(`/api/hab/history${suffix}`, signal);
}

export async function classifyPhytoplanktonImage(file: File): Promise<ClassifyResponse> {
  const form = new FormData();
  form.append('file', file);
  const response = await fetch(`${API_BASE}/api/classify`, {
    method: 'POST',
    body: form,
  });
  return handleResponse<ClassifyResponse>(response, '/api/classify');
}

export function getClassifierClasses(signal?: AbortSignal): Promise<ClassifierClassesResponse> {
  return fetchJson<ClassifierClassesResponse>('/api/classify/classes', signal);
}

export function getClassificationHistory(
  params?: { limit?: number; uncertain_only?: boolean },
  signal?: AbortSignal,
): Promise<ClassificationHistoryResponse> {
  const qs = new URLSearchParams();
  if (params?.limit) qs.set('limit', String(params.limit));
  if (params?.uncertain_only) qs.set('uncertain_only', 'true');
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  return fetchJson<ClassificationHistoryResponse>(`/api/classify/history${suffix}`, signal);
}

export function resolveApiAssetUrl(path: string | null | undefined): string {
  if (!path) return '';
  if (path.startsWith('http://') || path.startsWith('https://')) return path;
  return `${API_BASE}${path}`;
}
