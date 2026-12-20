import { Suspense } from "react";
import { QueryLabClient } from "@/components/QueryLabClient";

function QueryLabSkeleton() {
  return (
    <div className="space-y-6">
      <div className="h-8 w-44 rounded-lg skeleton-shimmer" />
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <div className="xl:col-span-6 h-[520px] rounded-2xl border border-[var(--line)] skeleton-shimmer" />
        <div className="xl:col-span-6 h-[520px] rounded-2xl border border-[var(--line)] skeleton-shimmer" />
      </div>
    </div>
  );
}

export default function PlaygroundPage() {
  return (
    <Suspense fallback={<QueryLabSkeleton />}>
      <QueryLabClient />
    </Suspense>
  );
}
