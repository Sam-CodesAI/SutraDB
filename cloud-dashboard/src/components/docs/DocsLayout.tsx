import type { ReactNode } from "react";
import { DocsSidebar, type DocSectionItem } from "@/components/docs/DocsSidebar";
import { DocsToc } from "@/components/docs/DocsToc";

export interface DocsLayoutProps {
  sections: readonly DocSectionItem[];
  children: ReactNode;
}

export function DocsLayout({ sections, children }: DocsLayoutProps) {
  return (
    <div className="mx-auto w-full max-w-[1240px] flex-1 px-4 py-8 sm:px-6 lg:py-12">
      <div className="grid grid-cols-1 gap-8 lg:grid-cols-[220px_minmax(0,1fr)] lg:gap-10 xl:grid-cols-[220px_minmax(0,740px)_190px] xl:justify-between">
        <DocsSidebar sections={sections} />
        <main className="min-w-0 max-w-full space-y-14">{children}</main>
        <DocsToc sections={sections} />
      </div>
    </div>
  );
}
