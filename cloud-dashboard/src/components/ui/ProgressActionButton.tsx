"use client";

import type { MouseEventHandler, ReactNode } from "react";
import { Loader2 } from "lucide-react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";

type ProgressButtonSize = "sm" | "md" | "lg";

const SIZE_CLASSES: Record<ProgressButtonSize, string> = {
  sm: "px-4 py-2 text-xs gap-2",
  md: "px-4 py-2.5 text-xs gap-2",
  lg: "px-4 py-2.5 text-sm gap-2",
};

export interface ProgressActionButtonProps {
  loading: boolean;
  idleLabel: ReactNode;
  loadingLabel: ReactNode;
  idleIcon?: ReactNode;
  size?: ProgressButtonSize;
  type?: "button" | "submit" | "reset";
  disabled?: boolean;
  onClick?: MouseEventHandler<HTMLButtonElement>;
  ariaLabel?: string;
  className?: string;
}

export function ProgressActionButton({
  loading,
  idleLabel,
  loadingLabel,
  idleIcon,
  size = "sm",
  type = "button",
  disabled = false,
  onClick,
  ariaLabel,
  className = "",
}: ProgressActionButtonProps) {
  const reduced = useReducedMotion();
  const contentTransition = reduced
    ? { duration: 0 }
    : { type: "spring" as const, stiffness: 420, damping: 32, mass: 0.7 };

  return (
    <motion.button
      type={type}
      layout={reduced ? false : "size"}
      disabled={disabled || loading}
      aria-busy={loading}
      aria-label={ariaLabel}
      onClick={onClick}
      transition={contentTransition}
      className={`btn-primary-brand inline-flex items-center justify-center rounded-[10px] font-semibold disabled:opacity-60 disabled:cursor-not-allowed cursor-pointer ${SIZE_CLASSES[size]} ${className}`}
    >
      <AnimatePresence mode="wait" initial={false}>
        {loading ? (
          <motion.span
            key="loading"
            initial={reduced ? { opacity: 0 } : { opacity: 0, y: 6, scale: 0.96 }}
            animate={reduced ? { opacity: 1 } : { opacity: 1, y: 0, scale: 1 }}
            exit={reduced ? { opacity: 0 } : { opacity: 0, y: -6, scale: 0.96 }}
            transition={contentTransition}
            className="inline-flex min-w-0 items-center justify-center gap-2"
          >
            <Loader2
              className={`${size === "lg" ? "h-4 w-4" : "h-3.5 w-3.5"} shrink-0 ${
                reduced ? "" : "animate-spin"
              }`}
              aria-hidden="true"
            />
            <span className="truncate">{loadingLabel}</span>
          </motion.span>
        ) : (
          <motion.span
            key="idle"
            initial={reduced ? { opacity: 0 } : { opacity: 0, y: -6, scale: 0.96 }}
            animate={reduced ? { opacity: 1 } : { opacity: 1, y: 0, scale: 1 }}
            exit={reduced ? { opacity: 0 } : { opacity: 0, y: 6, scale: 0.96 }}
            transition={contentTransition}
            className="inline-flex min-w-0 items-center justify-center gap-2"
          >
            {idleIcon}
            <span className="truncate">{idleLabel}</span>
          </motion.span>
        )}
      </AnimatePresence>
    </motion.button>
  );
}
