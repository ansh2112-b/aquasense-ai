import { Menu, RefreshCw } from 'lucide-react';
import { StatusBadge } from './StatusBadge';

interface TopBarProps {
  title: string;
  subtitle: string;
  onOpenMobile: () => void;
  apiOnline: boolean | null;
  lastChecked: string | null;
  loading: boolean;
  onRefresh: () => void;
}

export function TopBar({
  title,
  subtitle,
  onOpenMobile,
  apiOnline,
  lastChecked,
  loading,
  onRefresh,
}: TopBarProps) {
  return (
    <header className="sticky top-0 z-20 border-b border-slate-200/80 bg-white/95 backdrop-blur">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-4 px-4 sm:px-6 lg:px-8">
        <div className="flex min-w-0 items-center gap-3">
          <button
            type="button"
            onClick={onOpenMobile}
            className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-slate-200 text-slate-600 hover:bg-slate-50 lg:hidden"
            aria-label="Open navigation menu"
          >
            <Menu className="h-5 w-5" />
          </button>
          <div className="min-w-0">
            <h1 className="truncate text-base font-semibold tracking-tight text-[#0a2540] sm:text-lg">
              {title}
            </h1>
            <p className="hidden truncate text-xs text-slate-500 sm:block">{subtitle}</p>
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-2.5 sm:gap-3">
          {lastChecked ? (
            <span className="hidden text-xs text-slate-400 md:inline">
              Checked {lastChecked}
            </span>
          ) : null}

          {apiOnline === true ? (
            <StatusBadge variant="emerald" pulse>
              API Connected
            </StatusBadge>
          ) : apiOnline === false ? (
            <StatusBadge variant="rose">API Disconnected</StatusBadge>
          ) : (
            <StatusBadge variant="slate">Connecting…</StatusBadge>
          )}

          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 shadow-2xs transition-colors hover:border-sky-300 hover:text-sky-700 disabled:opacity-60"
            aria-label="Refresh backend status"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            <span className="hidden sm:inline">Refresh</span>
          </button>
        </div>
      </div>
    </header>
  );
}
