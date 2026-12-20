import { AlertTriangle, RefreshCw } from "lucide-react";
import { SecondaryButton } from "@/components/ui/SecondaryButton";

export interface ErrorStateProps {
  title?: string;
  message: string;
  onRetry?: () => void;
  retryLabel?: string;
  className?: string;
}

export function ErrorState({
  title = "Unable to load data",
  message,
  onRetry,
  retryLabel = "Try again",
  className = "",
}: ErrorStateProps) {
  return (
    <div
      role="alert"
      className={`flex flex-col gap-3 rounded-2xl border border-[var(--danger)]/35 bg-[var(--danger)]/10 p-4 sm:flex-row sm:items-center sm:justify-between ${className}`}
    >
      <div className="flex items-start gap-3 min-w-0">
        <AlertTriangle
          className="mt-0.5 h-4 w-4 shrink-0 text-[var(--danger)]"
          aria-hidden="true"
        />
        <div className="min-w-0 space-y-0.5">
          <p className="text-sm font-medium text-[var(--text)]">{title}</p>
          <p className="text-xs leading-relaxed text-[var(--text-secondary)] break-words">
            {message}
          </p>
        </div>
      </div>

      {onRetry && (
        <SecondaryButton
          size="sm"
          onClick={onRetry}
          className="self-start sm:self-center shrink-0"
        >
          <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
          <span>{retryLabel}</span>
        </SecondaryButton>
      )}
    </div>
  );
}
