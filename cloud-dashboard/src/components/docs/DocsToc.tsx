"use client";

import { useEffect, useState } from "react";
import type { DocSectionItem } from "@/components/docs/DocsSidebar";

export interface DocsTocProps {
  sections: readonly DocSectionItem[];
}

export function DocsToc({ sections }: DocsTocProps) {
  const [activeId, setActiveId] = useState<string>(sections[0]?.id ?? "");

  useEffect(() => {
    if (typeof IntersectionObserver === "undefined") return;

    const elements = sections
      .map((sec) => document.getElementById(sec.id))
      .filter((el): el is HTMLElement => el !== null);

    if (elements.length === 0) return;

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((entry) => entry.isIntersecting)
          .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (visible[0]?.target?.id) {
          setActiveId(visible[0].target.id);
        }
      },
      { rootMargin: "-88px 0px -65% 0px", threshold: [0, 1] },
    );

    for (const el of elements) {
      observer.observe(el);
    }

    return () => observer.disconnect();
  }, [sections]);

  return (
    <aside className="hidden xl:block min-w-0 xl:sticky xl:top-24 xl:self-start">
      <p className="font-mono text-[10px] font-semibold uppercase tracking-[0.14em] text-[var(--text-tertiary)]">
        On this page
      </p>
      <nav aria-label="On this page" className="mt-3 border-l border-[var(--line)] space-y-1">
        {sections.map((sec) => {
          const active = sec.id === activeId;
          return (
            <a
              key={sec.id}
              href={`#${sec.id}`}
              aria-current={active ? "location" : undefined}
              className={`-ml-px block border-l-2 py-1.5 pl-3 text-[11px] leading-snug transition-colors ${
                active
                  ? "border-[var(--brand)] font-medium text-[var(--brand)]"
                  : "border-transparent text-[var(--text-tertiary)] hover:border-[var(--line-strong)] hover:text-[var(--text-secondary)]"
              }`}
            >
              {sec.label}
            </a>
          );
        })}
      </nav>
    </aside>
  );
}
