"use client";

import { useState } from "react";
import { ChevronDown, ListTree } from "lucide-react";

export interface DocSectionItem {
  id: string;
  label: string;
  group?: string;
}

export interface DocsSidebarProps {
  sections: readonly DocSectionItem[];
}

export function DocsSidebar({ sections }: DocsSidebarProps) {
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <aside className="min-w-0 lg:sticky lg:top-24 lg:self-start space-y-5">
      {/* Mobile / Tablet Collapsible Nav */}
      <div className="lg:hidden">
        <button
          type="button"
          aria-expanded={mobileOpen}
          aria-controls="docs-mobile-nav"
          onClick={() => setMobileOpen((prev) => !prev)}
          className="flex w-full items-center justify-between gap-2 rounded-xl border border-[var(--line)] bg-[var(--surface-1)] px-4 py-3 text-xs font-medium text-[var(--text)] transition-colors hover:border-[var(--line-strong)] cursor-pointer"
        >
          <span className="inline-flex items-center gap-2">
            <ListTree className="h-4 w-4 text-[var(--brand)]" aria-hidden="true" />
            <span>Documentation sections</span>
          </span>
          <ChevronDown
            className={`h-4 w-4 text-[var(--text-tertiary)] transition-transform duration-200 ${
              mobileOpen ? "rotate-180 text-[var(--brand)]" : ""
            }`}
            aria-hidden="true"
          />
        </button>

        {mobileOpen && (
          <nav
            id="docs-mobile-nav"
            aria-label="Documentation sections"
            className="mt-2 rounded-xl border border-[var(--line)] bg-[var(--surface-1)] p-2 space-y-0.5"
          >
            {sections.map((sec) => (
              <a
                key={sec.id}
                href={`#${sec.id}`}
                onClick={() => setMobileOpen(false)}
                className="block rounded-lg px-3 py-2 text-xs font-medium text-[var(--text-secondary)] transition-colors hover:bg-[var(--surface-2)] hover:text-[var(--text)]"
              >
                {sec.label}
              </a>
            ))}
          </nav>
        )}
      </div>

      {/* Desktop Sticky Left Navigation */}
      <div className="hidden lg:block space-y-6">
        <div>
          <p className="font-mono text-[11px] font-semibold uppercase tracking-[0.14em] text-[var(--brand)]">
            Documentation
          </p>
          <nav aria-label="Documentation sections" className="mt-3 space-y-0.5">
            {sections.map((sec) => (
              <a
                key={sec.id}
                href={`#${sec.id}`}
                className="block rounded-lg border border-transparent px-3 py-2 text-xs font-medium text-[var(--text-secondary)] transition-colors hover:border-[var(--line)] hover:bg-[var(--surface-1)] hover:text-[var(--text)]"
              >
                {sec.label}
              </a>
            ))}
          </nav>
        </div>

        <div className="rounded-xl border border-[var(--line)] bg-[var(--surface-1)] p-4 space-y-2 overflow-hidden">
          <div className="font-mono text-[10px] font-semibold uppercase tracking-[0.12em] text-[var(--text)]">
            Engine Endpoint
          </div>
          <div className="w-full max-w-full overflow-hidden rounded-lg border border-[var(--line)] bg-[var(--canvas)] px-2.5 py-1.5">
            <code
              title="Authorization: Bearer sk_sutra_..."
              className="block w-full truncate font-mono text-[11px] text-[var(--brand)]"
            >
              Authorization: Bearer sk_sutra_...
            </code>
          </div>
          <p className="text-[11px] leading-relaxed text-[var(--text-tertiary)]">
            All tenant keys enforce prefix isolation and token-bucket rate limits (HTTP 429).
          </p>
        </div>
      </div>
    </aside>
  );
}
