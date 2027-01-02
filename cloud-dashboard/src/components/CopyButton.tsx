"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Check, Copy } from "lucide-react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";

interface CopyButtonProps {
  value: string;
  label?: string;
  copiedLabel?: string;
  ariaLabel?: string;
  className?: string;
  iconOnly?: boolean;
}

export function CopyButton({
  value,
  label = "Copy",
  copiedLabel = "Copied",
  ariaLabel,
  className = "",
  iconOnly = false,
}: CopyButtonProps) {
  const [copied, setCopied] = useState(false);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const reduced = useReducedMotion();

  useEffect(() => {
    return () => {
      if (timerRef.current) {
        clearTimeout(timerRef.current);
      }
    };
  }, []);

  const handleCopy = useCallback(async () => {
    try {
      await navigator.clipboard.writeText(value);
      setCopied(true);
      if (timerRef.current) {
        clearTimeout(timerRef.current);
      }
      timerRef.current = setTimeout(() => setCopied(false), 1800);
    } catch {
      // Fallback for restricted clipboard environments
      const textarea = document.createElement("textarea");
      textarea.value = value;
      textarea.style.position = "fixed";
      textarea.style.opacity = "0";
      document.body.appendChild(textarea);
      textarea.select();
      try {
        document.execCommand("copy");
        setCopied(true);
        if (timerRef.current) {
          clearTimeout(timerRef.current);
        }
        timerRef.current = setTimeout(() => setCopied(false), 1800);
      } finally {
        document.body.removeChild(textarea);
      }
    }
  }, [value]);

  const iconTransition = reduced
    ? { duration: 0 }
    : { type: "spring" as const, stiffness: 520, damping: 28, mass: 0.65 };

  return (
    <button
      type="button"
      onClick={handleCopy}
      aria-label={ariaLabel ?? (copied ? copiedLabel : `${label} to clipboard`)}
      className={`inline-flex items-center justify-center gap-1.5 rounded-lg border border-[var(--line)] bg-[var(--surface-2)] px-2.5 py-1.5 text-xs font-medium text-[var(--text)] transition-colors hover:border-[var(--line-strong)] hover:bg-[var(--surface-3)] active:scale-[0.98] cursor-pointer ${className}`}
    >
      <span className="relative inline-flex h-3.5 w-3.5 items-center justify-center">
        <AnimatePresence mode="wait" initial={false}>
          {copied ? (
            <motion.span
              key="check"
              initial={reduced ? { opacity: 0 } : { opacity: 0, scale: 0.55, rotate: -25 }}
              animate={reduced ? { opacity: 1 } : { opacity: 1, scale: 1, rotate: 0 }}
              exit={reduced ? { opacity: 0 } : { opacity: 0, scale: 0.65, rotate: 15 }}
              transition={iconTransition}
              className="inline-flex items-center justify-center"
            >
              <Check className="h-3.5 w-3.5 text-[var(--success)]" aria-hidden="true" />
            </motion.span>
          ) : (
            <motion.span
              key="copy"
              initial={reduced ? { opacity: 0 } : { opacity: 0, scale: 0.7, rotate: 12 }}
              animate={reduced ? { opacity: 1 } : { opacity: 1, scale: 1, rotate: 0 }}
              exit={reduced ? { opacity: 0 } : { opacity: 0, scale: 0.7, rotate: -12 }}
              transition={iconTransition}
              className="inline-flex items-center justify-center"
            >
              <Copy className="h-3.5 w-3.5 text-[var(--text-secondary)]" aria-hidden="true" />
            </motion.span>
          )}
        </AnimatePresence>
      </span>
      {!iconOnly && (
        <span className={`transition-colors ${copied ? "text-[var(--success)]" : "text-[var(--text)]"}`}>
          {copied ? copiedLabel : label}
        </span>
      )}
      <span className="sr-only" aria-live="polite">
        {copied ? `${copiedLabel} to clipboard` : ""}
      </span>
    </button>
  );
}
