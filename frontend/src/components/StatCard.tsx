import { type LucideIcon } from 'lucide-react';

interface StatCardProps {
  label: string;
  value: string | number;
  sublabel: string;
  icon: LucideIcon;
  accent?: 'blue' | 'cyan' | 'navy' | 'amber';
}

const ACCENT_MAP = {
  blue: 'bg-sky-50 text-sky-700 ring-sky-100',
  cyan: 'bg-cyan-50 text-cyan-700 ring-cyan-100',
  navy: 'bg-slate-100 text-[#0a2540] ring-slate-200',
  amber: 'bg-amber-50 text-amber-700 ring-amber-100',
};

export function StatCard({ label, value, sublabel, icon: Icon, accent = 'blue' }: StatCardProps) {
  return (
    <article className="rounded-xl border border-slate-200/80 bg-white p-5 shadow-xs transition-shadow hover:shadow-sm">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">{label}</p>
          <p className="mt-2 text-3xl font-bold tracking-tight text-[#0a2540] tabular-nums">
            {value}
          </p>
        </div>
        <div
          className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-lg ring-1 ${ACCENT_MAP[accent]}`}
        >
          <Icon className="h-5 w-5" aria-hidden="true" />
        </div>
      </div>
      <p className="mt-3 text-xs text-slate-500">{sublabel}</p>
    </article>
  );
}
