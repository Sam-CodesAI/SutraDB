import type { ReactNode } from "react";

export type StatusTone = "brand" | "violet" | "amber" | "success" | "warning" | "danger" | "neutral";

export interface StatusPillProps {
  children: ReactNode;
  tone?: StatusTone;
  dot?: boolean;
  mono?: boolean;
  className?: string;
}

const TONE_STYLES: Record<StatusTone, { pill: string; dot: string }> = {
  brand: {
    pill: "border-[var(--brand)]/30 bg-[var(--brand)]/10 text-[var(--brand)]",
    dot: "bg-[var(--brand)]",
  },
  violet: {
    pill: "border-[var(--violet)]/30 bg-[var(--violet)]/10 text-[var(--violet)]",
    dot: "bg-[var(--violet)]",
  },
  amber: {
    pill: "border-[var(--amber)]/35 bg-[var(--amber)]/10 text-[var(--amber)]",
    dot: "bg-[var(--amber)]",
  },
  success: {
    pill: "border-[var(--success)]/35 bg-[var(--success)]/10 text-[var(--success)]",
    dot: "bg-[var(--success)]",
  },
  warning: {
    pill: "border-[var(--warning)]/35 bg-[var(--warning)]/10 text-[var(--warning)]",
    dot: "bg-[var(--warning)]",
  },
  danger: {
    pill: "border-[var(--danger)]/35 bg-[var(--danger)]/10 text-[var(--danger)]",
    dot: "bg-[var(--danger)]",
  },
  neutral: {
    pill: "border-[var(--line)] bg-[var(--surface-2)] text-[var(--text-secondary)]",
    dot: "bg-[var(--text-tertiary)]",
  },
};

export function StatusPill({
  children,
  tone = "neutral",
  dot = false,
  mono = true,
  className = "",
}: StatusPillProps) {
  const styles = TONE_STYLES[tone];
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium whitespace-nowrap ${
        mono ? "font-mono" : ""
      } ${styles.pill} ${className}`}
    >
      {dot && (
        <span
          className={`h-1.5 w-1.5 shrink-0 rounded-full ${styles.dot}`}
          aria-hidden="true"
        />
      )}
      <span>{children}</span>
    </span>
  );
}
