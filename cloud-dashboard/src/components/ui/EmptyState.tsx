import type { ReactNode } from "react";
import { SurfaceCard } from "@/components/ui/SurfaceCard";

export interface EmptyStateProps {
  icon: ReactNode;
  title: string;
  description: ReactNode;
  action?: ReactNode;
  secondaryAction?: ReactNode;
  className?: string;
}

export function EmptyState({
  icon,
  title,
  description,
  action,
  secondaryAction,
  className = "",
}: EmptyStateProps) {
  return (
    <SurfaceCard
      variant="default"
      className={`flex flex-col items-center justify-center px-6 py-12 text-center ${className}`}
    >
      <div
        className="flex h-12 w-12 items-center justify-center rounded-2xl border border-[var(--brand)]/25 bg-[var(--brand)]/10 text-[var(--brand)]"
        aria-hidden="true"
      >
        {icon}
      </div>
      <h2 className="mt-4 text-base font-semibold text-[var(--text)]">{title}</h2>
      <p className="mt-1.5 max-w-md text-sm leading-relaxed text-[var(--text-secondary)]">
        {description}
      </p>
      {(action || secondaryAction) && (
        <div className="mt-6 flex flex-wrap items-center justify-center gap-2.5">
          {action}
          {secondaryAction}
        </div>
      )}
    </SurfaceCard>
  );
}
