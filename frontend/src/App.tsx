import { lazy, Suspense, useCallback, useEffect, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { getHealth, getStats } from './api/client';
import { Sidebar } from './components/Sidebar';
import { TopBar } from './components/TopBar';
import { ClassifierPage } from './pages/ClassifierPage';
import { Dashboard } from './pages/Dashboard';
import { HistoryPage } from './pages/HistoryPage';
import { ModelsPage } from './pages/ModelsPage';
import type { HealthResponse, RouteId, StatsResponse } from './types/api';

const HabForecastPage = lazy(() =>
  import('./pages/HabForecastPage').then((mod) => ({ default: mod.HabForecastPage })),
);

const PAGE_META: Record<RouteId, { title: string; subtitle: string }> = {
  dashboard: {
    title: 'Environmental Monitoring Overview',
    subtitle: 'Live backend health, SQLite table status, and project phase tracker',
  },
  classifier: {
    title: 'Phytoplankton Classification',
    subtitle: 'Module 1 live — MobileNetV2 20-class taxonomy, entropy OOD rejection & Grad-CAM',
  },
  hab: {
    title: 'Harmful Algal Bloom Forecasting',
    subtitle: 'Module 2 live — biomass-proxy risk assessment, station forecasts, trends & CSV import',
  },
  history: {
    title: 'Records & Logs',
    subtitle: 'Persistent SQLite history of classifications and water-quality predictions',
  },
  models: {
    title: 'Model Registry',
    subtitle: 'On-disk model artifact readiness and evaluation status',
  },
};

export default function App() {
  const [activeRoute, setActiveRoute] = useState<RouteId>('dashboard');
  const [mobileOpen, setMobileOpen] = useState(false);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [lastChecked, setLastChecked] = useState<string | null>(null);

  const fetchBackendStatus = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    try {
      const [healthData, statsData] = await Promise.all([
        getHealth(signal),
        getStats(signal),
      ]);
      setHealth(healthData);
      setStats(statsData);
      setError(null);
      setLastChecked(new Date().toLocaleTimeString());
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        return;
      }
      setHealth(null);
      setStats(null);
      setError(err instanceof Error ? err.message : 'Network error');
      setLastChecked(new Date().toLocaleTimeString());
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void fetchBackendStatus(controller.signal);
    return () => controller.abort();
  }, [fetchBackendStatus]);

  const apiOnline = error ? false : health ? health.status === 'ok' : null;
  const meta = PAGE_META[activeRoute];

  return (
    <div className="flex min-h-screen bg-[#f3f7fb] text-slate-900">
      <Sidebar
        activeRoute={activeRoute}
        onSelectRoute={setActiveRoute}
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
        apiOnline={apiOnline}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar
          title={meta.title}
          subtitle={meta.subtitle}
          onOpenMobile={() => setMobileOpen(true)}
          apiOnline={apiOnline}
          lastChecked={lastChecked}
          loading={loading}
          onRefresh={() => void fetchBackendStatus()}
        />

        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6 lg:px-8">
          {activeRoute === 'dashboard' ? (
            <Dashboard
              health={health}
              stats={stats}
              error={error}
              onNavigate={setActiveRoute}
            />
          ) : activeRoute === 'classifier' ? (
            <ClassifierPage onClassificationSaved={() => void fetchBackendStatus()} />
          ) : activeRoute === 'hab' ? (
            <Suspense
              fallback={
                <div className="flex items-center justify-center gap-2 py-20 text-sm text-slate-500">
                  <Loader2 className="h-5 w-5 animate-spin text-sky-600" aria-hidden="true" />
                  Loading HAB analytics &amp; charts…
                </div>
              }
            >
              <HabForecastPage onDataChanged={() => void fetchBackendStatus()} />
            </Suspense>
          ) : activeRoute === 'history' ? (
            <HistoryPage stats={stats} />
          ) : (
            <ModelsPage health={health} />
          )}
        </main>

        <footer className="border-t border-slate-200/80 bg-white py-3.5">
          <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-1 px-4 text-xs text-slate-500 sm:flex-row sm:px-6 lg:px-8">
            <span>AquaSense AI • B.Sc. AI &amp; ML Capstone Project</span>
            <span>Phase 6 • Unified Analytics, Reports &amp; Both AI Modules Live</span>
          </div>
        </footer>
      </div>
    </div>
  );
}
