"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Check, Copy } from "lucide-react";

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

  return (
    <button
      type="button"
      onClick={handleCopy}
      aria-label={ariaLabel ?? (copied ? copiedLabel : `${label} to clipboard`)}
      className={`inline-flex items-center justify-center gap-1.5 rounded-md border border-[#27272A] bg-[#111114] px-2.5 py-1.5 text-xs font-medium text-[#FAFAFA] transition-colors hover:border-[#3F3F46] hover:bg-[#18181C] active:scale-[0.98] cursor-pointer ${className}`}
    >
      {copied ? (
        <Check className="h-3.5 w-3.5 text-[#22C55E]" aria-hidden="true" />
      ) : (
        <Copy className="h-3.5 w-3.5 text-[#A1A1AA]" aria-hidden="true" />
      )}
      {!iconOnly && (
        <span className={copied ? "text-[#22C55E]" : "text-[#FAFAFA]"}>
          {copied ? copiedLabel : label}
        </span>
      )}
      <span className="sr-only" aria-live="polite">
        {copied ? `${copiedLabel} to clipboard` : ""}
      </span>
    </button>
  );
}
