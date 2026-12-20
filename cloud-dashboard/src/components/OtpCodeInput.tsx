"use client";

import {
  useEffect,
  useRef,
  useState,
  type ClipboardEvent,
  type KeyboardEvent,
} from "react";
import { CheckCircle2 } from "lucide-react";

export type OtpInputStatus = "idle" | "verifying" | "success" | "error";

interface OtpCodeInputProps {
  value: string;
  onChange: (code: string) => void;
  onComplete: (code: string) => void;
  status?: OtpInputStatus;
  errorMessage?: string | null;
  disabled?: boolean;
  autoFocus?: boolean;
  label?: string;
}

const LENGTH = 6;

export function OtpCodeInput({
  value,
  onChange,
  onComplete,
  status = "idle",
  errorMessage,
  disabled = false,
  autoFocus = true,
  label = "6-digit verification code",
}: OtpCodeInputProps) {
  const inputRefs = useRef<Array<HTMLInputElement | null>>([]);
  const popTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [poppedSet, setPoppedSet] = useState<number[]>([]);

  const normalized = value.replace(/\D/g, "").slice(0, LENGTH);
  const chars = Array.from({ length: LENGTH }, (_, idx) => normalized[idx] ?? "");
  const isDisabled = disabled || status === "verifying" || status === "success";

  useEffect(() => {
    if (autoFocus) {
      inputRefs.current[0]?.focus();
    }
  }, [autoFocus]);

  useEffect(() => {
    if (status === "error") {
      inputRefs.current[0]?.focus();
      inputRefs.current[0]?.select();
    }
  }, [status]);

  useEffect(() => {
    return () => {
      if (popTimerRef.current) clearTimeout(popTimerRef.current);
    };
  }, []);

  const triggerPop = (indices: number[]) => {
    setPoppedSet(indices);
    if (popTimerRef.current) clearTimeout(popTimerRef.current);
    popTimerRef.current = setTimeout(() => {
      setPoppedSet([]);
    }, 200);
  };

  const commitDigits = (nextDigits: string[], focusIdx: number, popped: number[]) => {
    const joined = nextDigits.join("").slice(0, LENGTH);
    onChange(joined);
    if (popped.length > 0) {
      triggerPop(popped);
    }
    const clampedFocus = Math.max(0, Math.min(LENGTH - 1, focusIdx));
    inputRefs.current[clampedFocus]?.focus();

    if (joined.length === LENGTH && nextDigits.every((d) => /^\d$/.test(d))) {
      onComplete(joined);
    }
  };

  const applyChunk = (startIdx: number, raw: string) => {
    const digits = raw.replace(/\D/g, "");
    if (!digits) return;

    const next = [...chars];
    const popped: number[] = [];

    if (digits.length >= LENGTH) {
      for (let i = 0; i < LENGTH; i++) {
        next[i] = digits[i]!;
        popped.push(i);
      }
      commitDigits(next, LENGTH - 1, popped);
      return;
    }

    let cursor = startIdx;
    for (let i = 0; i < digits.length && cursor < LENGTH; i++) {
      next[cursor] = digits[i]!;
      popped.push(cursor);
      cursor++;
    }
    commitDigits(next, Math.min(LENGTH - 1, cursor), popped);
  };

  const handlePaste = (idx: number, e: ClipboardEvent<HTMLInputElement>) => {
    e.preventDefault();
    if (isDisabled) return;
    const raw = e.clipboardData.getData("text");
    applyChunk(idx, raw);
  };

  const handleBoxChange = (idx: number, raw: string) => {
    if (isDisabled) return;
    const cleaned = raw.replace(/\D/g, "");
    if (!cleaned) {
      const next = [...chars];
      next[idx] = "";
      onChange(next.join(""));
      return;
    }
    applyChunk(idx, cleaned);
  };

  const handleKeyDown = (idx: number, e: KeyboardEvent<HTMLInputElement>) => {
    if (isDisabled) return;
    if (e.key === "Backspace") {
      e.preventDefault();
      const next = [...chars];
      if (next[idx]) {
        next[idx] = "";
        onChange(next.join(""));
        inputRefs.current[idx]?.focus();
      } else if (idx > 0) {
        next[idx - 1] = "";
        onChange(next.join(""));
        inputRefs.current[idx - 1]?.focus();
      }
      return;
    }
    if (e.key === "ArrowLeft" && idx > 0) {
      e.preventDefault();
      inputRefs.current[idx - 1]?.focus();
      return;
    }
    if (e.key === "ArrowRight" && idx < LENGTH - 1) {
      e.preventDefault();
      inputRefs.current[idx + 1]?.focus();
    }
  };

  const boxStatusClass =
    status === "success"
      ? "border-[var(--success)] bg-[var(--success)]/12 text-[var(--success)]"
      : status === "error"
        ? "border-[var(--danger)] bg-[var(--danger)]/10 text-[var(--danger)]"
        : status === "verifying"
          ? "border-[var(--brand)]/60 bg-[var(--brand)]/10 text-[var(--brand)]"
          : "border-[var(--line)] bg-[var(--canvas)] text-[var(--text)] focus:border-[var(--brand)]";

  return (
    <div className="space-y-3">
      <div
        role="group"
        aria-label={label}
        className={`relative overflow-hidden rounded-xl border border-[var(--line)] bg-[var(--canvas-raised)] p-3 ${
          status === "error" ? "otp-shake" : ""
        }`}
      >
        {status === "verifying" && (
          <div
            aria-hidden="true"
            className="otp-shimmer pointer-events-none absolute inset-0"
          />
        )}

        <div className="relative z-10 grid grid-cols-6 gap-1.5 sm:gap-2.5">
          {chars.map((digit, idx) => {
            const popped = poppedSet.includes(idx);
            return (
              <input
                key={idx}
                ref={(el) => {
                  inputRefs.current[idx] = el;
                }}
                type="text"
                inputMode="numeric"
                pattern="[0-9]*"
                autoComplete={idx === 0 ? "one-time-code" : "off"}
                maxLength={LENGTH}
                value={digit}
                disabled={isDisabled}
                aria-label={`${label} digit ${idx + 1}`}
                onPaste={(e) => handlePaste(idx, e)}
                onChange={(e) => handleBoxChange(idx, e.target.value)}
                onKeyDown={(e) => handleKeyDown(idx, e)}
                onFocus={(e) => e.currentTarget.select()}
                className={`h-11 sm:h-14 w-full rounded-lg border text-center font-mono-tabular text-lg sm:text-xl font-semibold transition-all duration-150 disabled:cursor-not-allowed ${boxStatusClass} ${
                  popped ? "otp-digit-pop" : ""
                }`}
              />
            );
          })}
        </div>
      </div>

      {status === "verifying" && (
        <p role="status" className="font-mono text-xs text-[var(--brand)]">
          Verifying code...
        </p>
      )}

      {status === "success" && (
        <p role="status" className="inline-flex items-center gap-1.5 font-mono text-xs font-medium text-[var(--success)]">
          <CheckCircle2 className="h-4 w-4" aria-hidden="true" />
          <span>Code verified</span>
        </p>
      )}

      {status === "error" && errorMessage && (
        <p role="alert" className="text-xs text-[var(--danger)]">
          {errorMessage}
        </p>
      )}
    </div>
  );
}
