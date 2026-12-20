import type { ReactNode } from "react";
import { SurfaceCard } from "@/components/ui/SurfaceCard";

type MetricAccent = "default" | "brand" | "violet" | "amber" | "success";

export interface MetricCardProps {
  label: string;
  value: string | number;
  unit?: string;
  detail?: string;
  icon?: ReactNode;
  accent?: MetricAccent;
  spotlight?: boolean;
  className?: string;
}

const VALUE_ACCENTS: Record<MetricAccent, string> = {
  default: "text-[var(--text)]",
  brand: "text-[var(--brand)]",
  violet: "text-[var(--violet)]",
  amber: "text-[var(--amber)]",
  success: "text-[var(--success)]",
};

export function MetricCard({
  label,
  value,
  unit,
  detail,
  icon,
  accent = "default",
  spotlight = false,
  className = "",
}: MetricCardProps) {
  return (
    <SurfaceCard spotlight={spotlight} hover className={`p-5 ${className}`}>
      <div className="flex items-center justify-between gap-2 text-xs font-medium text-[var(--text-tertiary)]">
        <span className="truncate">{label}</span>
        {icon && (
          <span className="shrink-0 text-[var(--text-tertiary)]" aria-hidden="true">
            {icon}
          </span>
        )}
      </div>
      <div className="mt-2.5 flex items-baseline gap-1.5">
        <span
          className={`tabular-nums-mono text-2xl font-semibold tracking-tight sm:text-[1.75rem] ${VALUE_ACCENTS[accent]}`}
        >
          {value}
        </span>
        {unit && (
          <span className="font-mono text-xs text-[var(--text-tertiary)]">{unit}</span>
        )}
      </div>
      {detail && (
        <p className="mt-1.5 text-xs leading-relaxed text-[var(--text-secondary)]">
          {detail}
        </p>
      )}
    </SurfaceCard>
  );
}
