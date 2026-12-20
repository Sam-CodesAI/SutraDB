"use client";

import type { HTMLAttributes, MouseEvent, ReactNode } from "react";

type SurfaceVariant = "default" | "raised" | "inset" | "popover";
type SurfaceElement = "div" | "article" | "section";

export interface SurfaceCardProps extends HTMLAttributes<HTMLElement> {
  children: ReactNode;
  variant?: SurfaceVariant;
  as?: SurfaceElement;
  spotlight?: boolean;
  beam?: boolean;
  hover?: boolean;
  className?: string;
}

const VARIANT_CLASSES: Record<SurfaceVariant, string> = {
  default: "bg-[var(--surface-1)]",
  raised: "bg-[var(--canvas-raised)]",
  inset: "bg-[var(--surface-2)]",
  popover: "bg-[var(--surface-3)] shadow-2xl shadow-black/50",
};

export function SurfaceCard({
  children,
  variant = "default",
  as: Tag = "div",
  spotlight = false,
  beam = false,
  hover = false,
  className = "",
  onMouseMove,
  ...rest
}: SurfaceCardProps) {
  const handleMouseMove = (e: MouseEvent<HTMLElement>) => {
    if (spotlight) {
      const rect = e.currentTarget.getBoundingClientRect();
      e.currentTarget.style.setProperty("--mx", `${e.clientX - rect.left}px`);
      e.currentTarget.style.setProperty("--my", `${e.clientY - rect.top}px`);
    }
    onMouseMove?.(e);
  };

  const borderClass = beam
    ? "border-beam"
    : hover
      ? "border border-[var(--line)] hover:border-[var(--line-strong)] transition-colors duration-200"
      : "border border-[var(--line)]";

  return (
    <Tag
      onMouseMove={spotlight || onMouseMove ? handleMouseMove : undefined}
      className={`min-w-0 rounded-2xl ${VARIANT_CLASSES[variant]} ${borderClass} ${
        spotlight ? "spotlight-card" : ""
      } ${className}`}
      {...rest}
    >
      {children}
    </Tag>
  );
}
