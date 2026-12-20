import { Suspense } from "react";
import { CollectionsClient } from "@/components/CollectionsClient";
import { SutraLoader } from "@/components/SutraLogo";

export default function CollectionsPage() {
  return (
    <Suspense
      fallback={
        <div className="flex min-h-[40vh] items-center justify-center rounded-2xl border border-[var(--line)] bg-[var(--surface-1)]">
          <SutraLoader size="md" label="Loading collections..." />
        </div>
      }
    >
      <CollectionsClient />
    </Suspense>
  );
}
