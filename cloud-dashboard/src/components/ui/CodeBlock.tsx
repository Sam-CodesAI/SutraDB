import { Terminal } from "lucide-react";
import { CopyButton } from "@/components/CopyButton";

export interface CodeBlockProps {
  code: string;
  language?: string;
  title?: string;
  ariaLabel?: string;
  className?: string;
  showCopy?: boolean;
}

export function CodeBlock({
  code,
  language,
  title,
  ariaLabel,
  className = "",
  showCopy = true,
}: CodeBlockProps) {
  const heading = title || language;
  return (
    <div
      className={`min-w-0 max-w-full rounded-2xl border border-[var(--line)] bg-[var(--canvas-raised)] overflow-hidden ${className}`}
    >
      {(heading || showCopy) && (
        <div className="flex items-center justify-between gap-3 border-b border-[var(--line)] bg-[var(--surface-1)]/80 px-4 py-2.5">
          <div className="flex min-w-0 items-center gap-2">
            <Terminal
              className="h-3.5 w-3.5 shrink-0 text-[var(--brand)]"
              aria-hidden="true"
            />
            {title && (
              <span className="truncate font-mono text-xs text-[var(--text-secondary)]">
                {title}
              </span>
            )}
            {language && (
              <span className="rounded-md border border-[var(--line)] bg-[var(--surface-2)] px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-[var(--text-tertiary)] shrink-0">
                {language}
              </span>
            )}
          </div>

          {showCopy && (
            <CopyButton
              value={code}
              label="Copy"
              ariaLabel={ariaLabel ?? `Copy ${heading ?? "code"} snippet`}
              className="shrink-0 !border-[var(--line)] !bg-[var(--surface-2)] !text-[var(--text)] hover:!border-[var(--line-strong)] hover:!bg-[var(--surface-3)]"
            />
          )}
        </div>
      )}

      <div className="w-full max-w-full overflow-x-auto bg-[var(--canvas)]">
        <pre className="w-max min-w-full p-4 sm:p-5 font-mono text-xs leading-relaxed text-[var(--text)]">
          <code>{code}</code>
        </pre>
      </div>
    </div>
  );
}
