import { CopyButton } from "@/components/CopyButton";

export interface CopyCommandProps {
  command: string;
  prefix?: string;
  ariaLabel?: string;
  className?: string;
}

export function CopyCommand({
  command,
  prefix = "$",
  ariaLabel,
  className = "",
}: CopyCommandProps) {
  return (
    <div
      className={`flex min-w-0 max-w-full items-center justify-between gap-2 rounded-[11px] border border-[var(--line)] bg-[var(--canvas)] px-3.5 py-2 ${className}`}
    >
      <div className="flex min-w-0 items-center gap-2 overflow-hidden">
        {prefix && (
          <span
            className="select-none font-mono text-xs text-[var(--brand)] shrink-0"
            aria-hidden="true"
          >
            {prefix}
          </span>
        )}
        <code className="truncate font-mono text-xs text-[var(--text)]" title={command}>
          {command}
        </code>
      </div>
      <CopyButton
        value={command}
        iconOnly
        ariaLabel={ariaLabel ?? `Copy command: ${command}`}
        className="shrink-0 !border-[var(--line)] !bg-[var(--surface-1)] hover:!border-[var(--line-strong)] hover:!bg-[var(--surface-2)]"
      />
    </div>
  );
}
