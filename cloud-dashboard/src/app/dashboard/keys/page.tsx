import { Suspense } from "react";
import { KeysClient } from "@/components/KeysClient";
import { SutraLoader } from "@/components/SutraLogo";

export default function KeysPage() {
  return (
    <Suspense
      fallback={
        <div className="flex min-h-[40vh] items-center justify-center rounded-2xl border border-[var(--line)] bg-[var(--surface-1)]">
          <SutraLoader size="md" label="Loading API keys..." />
        </div>
      }
    >
      <KeysClient />
    </Suspense>
  );
}
