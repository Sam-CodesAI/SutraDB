import { Suspense } from "react";
import { CollectionDetailClient } from "@/components/CollectionDetailClient";
import { SutraLoader } from "@/components/SutraLogo";

export const metadata = {
  title: "Collection Settings",
};

export function generateStaticParams() {
  return [{ name: "default" }];
}

export default function CollectionDetailPage() {
  return (
    <Suspense
      fallback={
        <div className="flex min-h-[40vh] items-center justify-center rounded-2xl border border-[var(--line)] bg-[var(--surface-1)]">
          <SutraLoader size="md" label="Loading collection settings..." />
        </div>
      }
    >
      <CollectionDetailClient />
    </Suspense>
  );
}
