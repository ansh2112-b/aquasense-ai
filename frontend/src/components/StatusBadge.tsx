import { type ReactNode } from 'react';

type BadgeVariant = 'emerald' | 'amber' | 'sky' | 'rose' | 'slate';

const VARIANT_CLASSES: Record<BadgeVariant, string> = {
  emerald: 'bg-emerald-50 text-emerald-700 ring-emerald-200',
  amber: 'bg-amber-50 text-amber-800 ring-amber-200',
  sky: 'bg-sky-50 text-sky-700 ring-sky-200',
  rose: 'bg-rose-50 text-rose-700 ring-rose-200',
  slate: 'bg-slate-100 text-slate-700 ring-slate-200',
};

const DOT_CLASSES: Record<BadgeVariant, string> = {
  emerald: 'bg-emerald-500',
  amber: 'bg-amber-500',
  sky: 'bg-cyan-500',
  rose: 'bg-rose-500',
  slate: 'bg-slate-400',
};

interface StatusBadgeProps {
  variant: BadgeVariant;
  children: ReactNode;
  pulse?: boolean;
}

export function StatusBadge({ variant, children, pulse = false }: StatusBadgeProps) {
  return (
    <span
      className={`inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full px-2.5 py-1 text-xs font-medium ring-1 ring-inset ${VARIANT_CLASSES[variant]}`}
    >
      <span className="relative flex h-2 w-2">
        {pulse ? (
          <span
            className={`absolute inline-flex h-full w-full animate-ping rounded-full opacity-60 ${DOT_CLASSES[variant]}`}
          />
        ) : null}
        <span className={`relative inline-flex h-2 w-2 rounded-full ${DOT_CLASSES[variant]}`} />
      </span>
      {children}
    </span>
  );
}
