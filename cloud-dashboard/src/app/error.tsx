"use client";

import { useEffect } from "react";
import Link from "next/link";
import { AlertTriangle, RotateCcw } from "lucide-react";
import { SutraLogo } from "@/components/SutraLogo";

export default function AppError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  useEffect(() => {
    console.error("[SutraDB Cloud] Unhandled route error:", error.digest ?? error.message);
  }, [error]);

  return (
    <main className="flex min-h-screen flex-col items-center justify-center bg-[var(--canvas)] px-4 text-[var(--text)]">
      <div className="w-full max-w-md rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] p-8 text-center shadow-2xl">
        <div className="mx-auto mb-5 flex w-fit items-center gap-2.5">
          <SutraLogo size={28} />
          <span className="text-sm font-semibold tracking-tight text-[var(--text)]">
            SutraDB Cloud
          </span>
        </div>
        <div className="mx-auto mb-4 flex h-11 w-11 items-center justify-center rounded-xl border border-[var(--danger)]/35 bg-[var(--danger)]/10 text-[var(--danger)]">
          <AlertTriangle className="h-5 w-5" aria-hidden="true" />
        </div>
        <h1 className="text-xl font-semibold tracking-tight">Something went wrong</h1>
        <p className="mt-2 text-sm leading-relaxed text-[var(--text-secondary)]">
          An unexpected error occurred while rendering this view. Retry the request or
          return to the dashboard.
        </p>
        {error.digest && (
          <p className="mt-3 font-mono text-[11px] text-[var(--text-tertiary)]">
            Ref: {error.digest}
          </p>
        )}
        <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
          <button
            type="button"
            onClick={reset}
            className="btn-primary-brand inline-flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium"
          >
            <RotateCcw className="h-4 w-4" aria-hidden="true" />
            Try again
          </button>
          <Link
            href="/"
            className="inline-flex items-center rounded-lg border border-[var(--line)] bg-[var(--surface-2)] px-4 py-2 text-sm font-medium text-[var(--text)] transition-colors hover:border-[var(--line-strong)]"
          >
            Go home
          </Link>
        </div>
      </div>
    </main>
  );
}
