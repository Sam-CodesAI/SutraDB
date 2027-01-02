"use client";

import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent,
  type ReactNode,
} from "react";
import { motion, useReducedMotion } from "motion/react";

export interface HoldToConfirmButtonProps {
  onConfirm: () => void;
  durationMs?: number;
  disabled?: boolean;
  label: string;
  holdingLabel?: string;
  ariaLabel?: string;
  className?: string;
  icon?: ReactNode;
}

export function HoldToConfirmButton({
  onConfirm,
  durationMs = 850,
  disabled = false,
  label,
  holdingLabel = "Keep holding...",
  ariaLabel,
  className = "",
  icon,
}: HoldToConfirmButtonProps) {
  const reduced = useReducedMotion();
  const [holding, setHolding] = useState(false);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const confirmedRef = useRef(false);

  const clearTimer = useCallback(() => {
    if (timerRef.current) {
      clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  useEffect(() => clearTimer, [clearTimer]);

  const cancelHold = useCallback(() => {
    clearTimer();
    confirmedRef.current = false;
    setHolding(false);
  }, [clearTimer]);

  const startHold = useCallback(() => {
    if (disabled || timerRef.current) return;
    confirmedRef.current = false;
    setHolding(true);
    timerRef.current = setTimeout(() => {
      timerRef.current = null;
      confirmedRef.current = true;
      setHolding(false);
      onConfirm();
    }, durationMs);
  }, [disabled, durationMs, onConfirm]);

  const handlePointerDown = (e: PointerEvent<HTMLButtonElement>) => {
    if (disabled) return;
    if (e.pointerType === "mouse" && e.button !== 0) return;
    startHold();
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLButtonElement>) => {
    if (disabled) return;
    if (e.key === " " || e.key === "Enter") {
      e.preventDefault();
      if (!e.repeat && !confirmedRef.current) {
        startHold();
      }
    } else if (e.key === "Escape") {
      cancelHold();
    }
  };

  const handleKeyUp = (e: KeyboardEvent<HTMLButtonElement>) => {
    if (e.key === " " || e.key === "Enter") {
      e.preventDefault();
      if (!confirmedRef.current) {
        cancelHold();
      } else {
        confirmedRef.current = false;
      }
    }
  };

  const seconds = (durationMs / 1000).toFixed(2).replace(/0$/, "");

  return (
    <button
      type="button"
      disabled={disabled}
      aria-label={ariaLabel ?? `Hold for ${seconds} seconds to ${label.toLowerCase()}`}
      aria-pressed={holding}
      title={`Hold for ${seconds}s to confirm (or hold Space/Enter)`}
      onPointerDown={handlePointerDown}
      onPointerUp={cancelHold}
      onPointerLeave={cancelHold}
      onPointerCancel={cancelHold}
      onKeyDown={handleKeyDown}
      onKeyUp={handleKeyUp}
      onBlur={cancelHold}
      onContextMenu={(e) => {
        if (holding) e.preventDefault();
      }}
      className={`relative overflow-hidden select-none touch-none inline-flex items-center justify-center gap-1.5 border border-[var(--danger)]/50 bg-[var(--danger)]/10 text-[var(--danger)] font-semibold transition-colors hover:border-[var(--danger)]/80 disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer ${
        holding && reduced ? "bg-[var(--danger)] text-[var(--on-danger)]" : ""
      } ${className}`}
    >
      {!reduced && (
        <motion.span
          aria-hidden="true"
          initial={{ scaleX: 0 }}
          animate={{ scaleX: holding ? 1 : 0 }}
          transition={
            holding
              ? { duration: durationMs / 1000, ease: "linear" }
              : { duration: 0.16, ease: "easeOut" }
          }
          style={{ transformOrigin: "left center" }}
          className="pointer-events-none absolute inset-0 bg-[var(--danger)]"
        />
      )}
      <span
        className={`relative z-10 inline-flex items-center gap-1.5 transition-colors duration-150 ${
          holding ? "text-[var(--on-danger)]" : ""
        }`}
      >
        {icon}
        <span>{holding ? holdingLabel : label}</span>
      </span>
      <span className="sr-only" aria-live="polite">
        {holding ? `Holding to confirm ${label.toLowerCase()}. Keep holding.` : ""}
      </span>
    </button>
  );
}
