import { useCallback, useEffect, useState } from 'react';
import { Activity, FileUp, LineChart, TrendingUp } from 'lucide-react';
import { getHabStations } from '../api/client';
import { HabCsvTab } from '../components/hab/HabCsvTab';
import { HabForecastTab } from '../components/hab/HabForecastTab';
import { HabPredictTab } from '../components/hab/HabPredictTab';
import { HabTrendsTab } from '../components/hab/HabTrendsTab';
import type { StationSummary } from '../types/api';

type TabId = 'predict' | 'forecast' | 'trends' | 'csv';

interface HabForecastPageProps {
  onDataChanged: () => void;
}

const TABS: { id: TabId; label: string; icon: typeof Activity }[] = [
  { id: 'predict', label: 'Risk Assessment', icon: Activity },
  { id: 'forecast', label: 'Time-Series Forecast', icon: TrendingUp },
  { id: 'trends', label: 'Historical Trends', icon: LineChart },
  { id: 'csv', label: 'CSV Import', icon: FileUp },
];

export function HabForecastPage({ onDataChanged }: HabForecastPageProps) {
  const [activeTab, setActiveTab] = useState<TabId>('predict');
  const [stations, setStations] = useState<StationSummary[]>([]);

  const loadStations = useCallback(async (signal?: AbortSignal) => {
    try {
      const list = await getHabStations(signal);
      setStations(list);
    } catch {
      // Handled gracefully by empty dropdowns inside tabs
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadStations(controller.signal);
    return () => controller.abort();
  }, [loadStations]);

  const handleDataChanged = () => {
    void loadStations();
    onDataChanged();
  };

  return (
    <div className="space-y-6">
      <nav
        aria-label="HAB module tabs"
        className="flex flex-wrap gap-2 rounded-xl border border-slate-200/80 bg-white p-1.5 shadow-xs"
      >
        {TABS.map((tab) => {
          const Icon = tab.icon;
          const active = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              aria-current={active ? 'page' : undefined}
              className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-semibold transition-colors sm:text-sm ${
                active
                  ? 'bg-[#0a2540] text-white shadow-xs'
                  : 'text-slate-600 hover:bg-slate-100 hover:text-[#0a2540]'
              }`}
            >
              <Icon className="h-4 w-4" aria-hidden="true" />
              {tab.label}
            </button>
          );
        })}
      </nav>

      {activeTab === 'predict' ? (
        <HabPredictTab onSaved={handleDataChanged} />
      ) : activeTab === 'forecast' ? (
        <HabForecastTab stations={stations} onSaved={handleDataChanged} />
      ) : activeTab === 'trends' ? (
        <HabTrendsTab stations={stations} />
      ) : (
        <HabCsvTab onImported={handleDataChanged} />
      )}
    </div>
  );
}
