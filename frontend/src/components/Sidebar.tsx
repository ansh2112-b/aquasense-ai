import {
  Activity,
  Cpu,
  History,
  LayoutDashboard,
  Microscope,
  Waves,
  X,
} from 'lucide-react';
import type { RouteId } from '../types/api';

interface NavItem {
  id: RouteId;
  label: string;
  description: string;
  icon: typeof LayoutDashboard;
  badge?: string;
}

const NAV_ITEMS: NavItem[] = [
  {
    id: 'dashboard',
    label: 'Overview',
    description: 'System status & live counts',
    icon: LayoutDashboard,
  },
  {
    id: 'classifier',
    label: 'Phytoplankton ID',
    description: 'Microscopy CNN module',
    icon: Microscope,
    badge: 'Live',
  },
  {
    id: 'hab',
    label: 'HAB Forecasting',
    description: 'Water-quality ML module',
    icon: Waves,
    badge: 'Live',
  },
  {
    id: 'history',
    label: 'Records & Logs',
    description: 'SQLite analysis history',
    icon: History,
  },
  {
    id: 'models',
    label: 'Model Registry',
    description: 'Artifact readiness',
    icon: Cpu,
  },
];

interface SidebarProps {
  activeRoute: RouteId;
  onSelectRoute: (route: RouteId) => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  apiOnline: boolean | null;
}

export function Sidebar({
  activeRoute,
  onSelectRoute,
  mobileOpen,
  onCloseMobile,
  apiOnline,
}: SidebarProps) {
  const handleSelect = (route: RouteId) => {
    onSelectRoute(route);
    onCloseMobile();
  };

  return (
    <>
      {mobileOpen ? (
        <div
          className="fixed inset-0 z-30 bg-[#06182c]/50 backdrop-blur-[1px] lg:hidden"
          onClick={onCloseMobile}
          aria-hidden="true"
        />
      ) : null}

      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-72 flex-col bg-[#0a2540] text-slate-100 transition-transform duration-200 lg:static lg:translate-x-0 ${
          mobileOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
        aria-label="Primary navigation"
      >
        <div className="flex h-16 items-center justify-between border-b border-white/10 px-5">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-br from-cyan-400 to-sky-600 shadow-sm">
              <Waves className="h-5 w-5 text-white" aria-hidden="true" />
            </div>
            <div>
              <p className="text-sm font-semibold leading-tight tracking-tight text-white">
                AquaSense AI
              </p>
              <p className="text-[11px] font-medium text-cyan-300/90">
                Aquatic Biosurveillance
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onCloseMobile}
            className="rounded-md p-1.5 text-slate-300 hover:bg-white/10 hover:text-white lg:hidden"
            aria-label="Close navigation menu"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <nav className="flex-1 space-y-1.5 overflow-y-auto px-3 py-5">
          <p className="px-3 pb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Monitoring Modules
          </p>
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeRoute === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleSelect(item.id)}
                aria-current={isActive ? 'page' : undefined}
                className={`flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left transition-colors ${
                  isActive
                    ? 'bg-sky-600/25 text-white ring-1 ring-inset ring-cyan-400/40'
                    : 'text-slate-300 hover:bg-white/8 hover:text-white'
                }`}
              >
                <Icon
                  className={`h-4.5 w-4.5 shrink-0 ${isActive ? 'text-cyan-300' : 'text-slate-400'}`}
                  aria-hidden="true"
                />
                <div className="min-w-0 flex-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate text-sm font-medium">{item.label}</span>
                    {item.badge ? (
                      <span className="rounded bg-white/10 px-1.5 py-0.5 text-[10px] font-semibold text-cyan-200">
                        {item.badge}
                      </span>
                    ) : null}
                  </div>
                  <p className="truncate text-[11px] text-slate-400">{item.description}</p>
                </div>
              </button>
            );
          })}
        </nav>

        <div className="border-t border-white/10 p-4">
          <div className="rounded-lg bg-white/5 p-3 ring-1 ring-white/10">
            <div className="flex items-center gap-2 text-xs font-medium text-slate-200">
              <Activity className="h-3.5 w-3.5 text-cyan-300" aria-hidden="true" />
              <span>Phase 6 Complete</span>
            </div>
            <p className="mt-1.5 text-[11px] leading-relaxed text-slate-400">
              FastAPI API:{' '}
              <span
                className={
                  apiOnline === true
                    ? 'font-semibold text-emerald-300'
                    : apiOnline === false
                      ? 'font-semibold text-rose-300'
                      : 'text-slate-300'
                }
              >
                {apiOnline === true ? 'Online' : apiOnline === false ? 'Offline' : 'Checking…'}
              </span>
            </p>
            <p className="mt-0.5 text-[11px] text-slate-400">
              Models: <span className="text-emerald-300">4/4 Ready</span> · Both Modules Live
            </p>
          </div>
        </div>
      </aside>
    </>
  );
}
