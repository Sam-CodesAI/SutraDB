import type { ReactNode } from "react";

export interface EyebrowProps {
  children: ReactNode;
  tone?: "brand" | "violet" | "amber";
  className?: string;
}

const EYEBROW_TONES = {
  brand: "text-[var(--brand)]",
  violet: "text-[var(--violet)]",
  amber: "text-[var(--amber)]",
} as const;

export function Eyebrow({ children, tone = "brand", className = "" }: EyebrowProps) {
  return (
    <p
      className={`font-mono text-[11px] font-semibold uppercase tracking-[0.14em] ${EYEBROW_TONES[tone]} ${className}`}
    >
      {children}
    </p>
  );
}

export interface SectionHeadingProps {
  eyebrow?: string;
  eyebrowTone?: "brand" | "violet" | "amber";
  title: ReactNode;
  description?: ReactNode;
  align?: "left" | "center";
  className?: string;
}

export function SectionHeading({
  eyebrow,
  eyebrowTone = "brand",
  title,
  description,
  align = "left",
  className = "",
}: SectionHeadingProps) {
  const aligned = align === "center" ? "text-center mx-auto" : "text-left";
  return (
    <div className={`max-w-2xl space-y-2.5 ${aligned} ${className}`}>
      {eyebrow && <Eyebrow tone={eyebrowTone}>{eyebrow}</Eyebrow>}
      <h2 className="text-[clamp(1.9rem,3.4vw,2.9rem)] font-semibold leading-[1.08] tracking-[-0.025em] text-[var(--text)]">
        {title}
      </h2>
      {description && (
        <p className="text-[15px] leading-relaxed text-[var(--text-secondary)]">
          {description}
        </p>
      )}
    </div>
  );
}
