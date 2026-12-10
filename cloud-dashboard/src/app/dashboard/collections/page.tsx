import { Suspense } from "react";
import { CollectionsClient } from "@/components/CollectionsClient";
import { SutraLoader } from "@/components/SutraLogo";

export default function CollectionsPage() {
  return (
    <Suspense
      fallback={
        <div className="flex min-h-[40vh] items-center justify-center rounded-lg border border-[#27272A] bg-[#111114]">
          <SutraLoader size="md" label="Loading collections..." />
        </div>
      }
    >
      <CollectionsClient />
    </Suspense>
  );
}
