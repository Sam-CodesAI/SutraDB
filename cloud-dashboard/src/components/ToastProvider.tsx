"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  Clock,
  Info,
  RotateCcw,
  X,
} from "lucide-react";

export type ToastVariant = "success" | "info" | "warning" | "error";

export interface ToastOptions {
  title: string;
  description?: string;
  details?: string;
  variant?: ToastVariant;
  durationMs?: number;
}

export interface CountdownToastOptions {
  title: string;
  description?: string;
  durationSeconds?: number;
  undoLabel?: string;
  onCommit: () => Promise<void> | void;
  onUndo?: () => void;
}

interface ActiveToast {
  id: string;
  kind: "standard" | "countdown";
  title: string;
  description?: string;
  details?: string;
  variant: ToastVariant;
  detailsOpen: boolean;
  secondsLeft?: number;
  totalSeconds?: number;
  undoLabel?: string;
}

interface CountdownHandles {
  intervalId: ReturnType<typeof setInterval>;
  timeoutId: ReturnType<typeof setTimeout>;
  onUndo?: () => void;
  cancelled: boolean;
}

interface ToastContextValue {
  toast: (opts: ToastOptions) => string;
  countdownToast: (opts: CountdownToastOptions) => { id: string; cancel: () => void };
  dismiss: (id: string) => void;
}

const ToastContext = createContext<ToastContextValue | null>(null);

function nextToastId(): string {
  return `toast_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<ActiveToast[]>([]);
  const timersRef = useRef<Map<string, ReturnType<typeof setTimeout>>>(new Map());
  const countdownsRef = useRef<Map<string, CountdownHandles>>(new Map());

  const dismiss = useCallback((id: string) => {
    const stdTimer = timersRef.current.get(id);
    if (stdTimer) {
      clearTimeout(stdTimer);
      timersRef.current.delete(id);
    }
    const cd = countdownsRef.current.get(id);
    if (cd) {
      cd.cancelled = true;
      clearInterval(cd.intervalId);
      clearTimeout(cd.timeoutId);
      countdownsRef.current.delete(id);
    }
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const toast = useCallback(
    (opts: ToastOptions): string => {
      const id = nextToastId();
      const variant: ToastVariant = opts.variant ?? "info";
      const durationMs = opts.durationMs ?? (variant === "error" ? 6500 : 4500);

      setToasts((prev) => [
        ...prev.slice(-4),
        {
          id,
          kind: "standard",
          title: opts.title,
          description: opts.description,
          details: opts.details,
          variant,
          detailsOpen: false,
        },
      ]);

      if (durationMs > 0) {
        const timer = setTimeout(() => {
          timersRef.current.delete(id);
          setToasts((prev) => prev.filter((t) => t.id !== id));
        }, durationMs);
        timersRef.current.set(id, timer);
      }

      return id;
    },
    [],
  );

  const cancelCountdown = useCallback(
    (id: string) => {
      const cd = countdownsRef.current.get(id);
      if (!cd || cd.cancelled) return;
      cd.cancelled = true;
      clearInterval(cd.intervalId);
      clearTimeout(cd.timeoutId);
      countdownsRef.current.delete(id);
      setToasts((prev) => prev.filter((t) => t.id !== id));
      cd.onUndo?.();
    },
    [],
  );

  const countdownToast = useCallback(
    (opts: CountdownToastOptions): { id: string; cancel: () => void } => {
      const id = nextToastId();
      const totalSeconds = Math.max(1, Math.round(opts.durationSeconds ?? 5));
      const undoLabel = opts.undoLabel || "Undo / Cancel";

      setToasts((prev) => [
        ...prev.slice(-4),
        {
          id,
          kind: "countdown",
          title: opts.title,
          description: opts.description,
          variant: "warning",
          detailsOpen: false,
          secondsLeft: totalSeconds,
          totalSeconds,
          undoLabel,
        },
      ]);

      let remaining = totalSeconds;
      const intervalId = setInterval(() => {
        remaining = Math.max(0, remaining - 1);
        setToasts((prev) =>
          prev.map((item) =>
            item.id === id ? { ...item, secondsLeft: remaining } : item,
          ),
        );
      }, 1000);

      const handle: CountdownHandles = {
        intervalId,
        timeoutId: setTimeout(() => {
          if (handle.cancelled) return;
          clearInterval(intervalId);
          countdownsRef.current.delete(id);
          setToasts((prev) => prev.filter((t) => t.id !== id));
          void opts.onCommit();
        }, totalSeconds * 1000),
        onUndo: opts.onUndo,
        cancelled: false,
      };

      countdownsRef.current.set(id, handle);

      return {
        id,
        cancel: () => cancelCountdown(id),
      };
    },
    [cancelCountdown],
  );

  useEffect(() => {
    const timers = timersRef.current;
    const countdowns = countdownsRef.current;
    return () => {
      timers.forEach((t) => clearTimeout(t));
      timers.clear();
      countdowns.forEach((c) => {
        c.cancelled = true;
        clearInterval(c.intervalId);
        clearTimeout(c.timeoutId);
      });
      countdowns.clear();
    };
  }, []);

  const toggleDetails = (id: string) => {
    setToasts((prev) =>
      prev.map((t) => (t.id === id ? { ...t, detailsOpen: !t.detailsOpen } : t)),
    );
  };

  return (
    <ToastContext.Provider value={{ toast, countdownToast, dismiss }}>
      {children}

      {/* Bottom-Right Stacked Toast Viewport */}
      <div
        aria-live="polite"
        aria-label="Notifications"
        className="pointer-events-none fixed bottom-4 right-4 z-[70] flex w-full max-w-sm flex-col gap-2.5 px-4 sm:px-0"
      >
        {toasts.map((item) => {
          const isError = item.variant === "error";
          const isSuccess = item.variant === "success";
          const isWarning = item.variant === "warning" || item.kind === "countdown";

          const borderClass = isError
            ? "border-[var(--danger)]/45"
            : isSuccess
              ? "border-[var(--success)]/45"
              : isWarning
                ? "border-[var(--warning)]/45"
                : "border-[var(--line-strong)]";

          const Icon = isError
            ? AlertTriangle
            : isSuccess
              ? CheckCircle2
              : item.kind === "countdown"
                ? Clock
                : Info;

          const iconColor = isError
            ? "text-[var(--danger)]"
            : isSuccess
              ? "text-[var(--success)]"
              : isWarning
                ? "text-[var(--warning)]"
                : "text-[var(--text-secondary)]";

          return (
            <div
              key={item.id}
              role={isError ? "alert" : "status"}
              className={`pointer-events-auto relative overflow-hidden rounded-xl border ${borderClass} bg-[var(--surface-1)] p-3.5 shadow-2xl shadow-black/50`}
            >
              <div className="flex items-start gap-2.5">
                <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${iconColor}`} aria-hidden="true" />
                <div className="min-w-0 flex-1 space-y-1">
                  <div className="flex items-start justify-between gap-2">
                    <p className="text-xs font-semibold text-[var(--text)]">{item.title}</p>
                    <button
                      type="button"
                      onClick={() =>
                        item.kind === "countdown"
                          ? cancelCountdown(item.id)
                          : dismiss(item.id)
                      }
                      aria-label={
                        item.kind === "countdown"
                          ? "Cancel action and dismiss"
                          : "Dismiss notification"
                      }
                      className="rounded p-0.5 text-[var(--text-tertiary)] hover:bg-[var(--surface-2)] hover:text-[var(--text)] cursor-pointer"
                    >
                      <X className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </div>

                  {item.description && (
                    <p className="text-[11px] leading-relaxed text-[var(--text-secondary)]">
                      {item.description}
                    </p>
                  )}

                  {item.kind === "countdown" && (
                    <div className="flex items-center justify-between gap-3 pt-1">
                      <span className="font-mono-tabular text-[11px] text-[var(--warning)]">
                        Executing in {item.secondsLeft ?? 0}s
                      </span>
                      <button
                        type="button"
                        onClick={() => cancelCountdown(item.id)}
                        className="inline-flex items-center gap-1 rounded-lg border border-[var(--warning)]/45 bg-[var(--warning)]/12 px-2.5 py-1 text-[11px] font-semibold text-[var(--warning)] hover:bg-[var(--warning)] hover:text-[#171204] transition-colors cursor-pointer"
                      >
                        <RotateCcw className="h-3 w-3" aria-hidden="true" />
                        <span>{item.undoLabel}</span>
                      </button>
                    </div>
                  )}

                  {item.details && (
                    <div className="pt-1">
                      <button
                        type="button"
                        onClick={() => toggleDetails(item.id)}
                        className="inline-flex items-center gap-1 text-[11px] font-medium text-[var(--brand)] hover:underline cursor-pointer"
                      >
                        <span>{item.detailsOpen ? "Hide details" : "Details"}</span>
                        <ChevronDown
                          className={`h-3 w-3 transition-transform ${
                            item.detailsOpen ? "rotate-180" : ""
                          }`}
                          aria-hidden="true"
                        />
                      </button>
                      {item.detailsOpen && (
                        <pre className="mt-1.5 max-h-28 overflow-auto rounded-lg border border-[var(--line)] bg-[var(--canvas)] p-2 font-mono text-[10px] text-[var(--text-secondary)] whitespace-pre-wrap break-all">
                          {item.details}
                        </pre>
                      )}
                    </div>
                  )}
                </div>
              </div>

              {item.kind === "countdown" && item.totalSeconds && (
                <div
                  className="absolute bottom-0 left-0 h-0.5 bg-[var(--warning)]"
                  style={{
                    animation: `toast-progress ${item.totalSeconds}s linear forwards`,
                  }}
                />
              )}
            </div>
          );
        })}
      </div>
    </ToastContext.Provider>
  );
}

export function useToast(): ToastContextValue {
  const ctx = useContext(ToastContext);
  if (!ctx) {
    throw new Error("useToast must be used inside ToastProvider");
  }
  return ctx;
}
