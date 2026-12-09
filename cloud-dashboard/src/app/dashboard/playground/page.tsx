import { Suspense } from "react";
import { QueryLabClient } from "@/components/QueryLabClient";

function QueryLabSkeleton() {
  return (
    <div className="space-y-6 animate-pulse">
      <div className="h-8 w-44 rounded bg-[#111114]" />
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <div className="xl:col-span-6 h-[520px] rounded-lg border border-[#27272A] bg-[#111114]" />
        <div className="xl:col-span-6 h-[520px] rounded-lg border border-[#27272A] bg-[#111114]" />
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
