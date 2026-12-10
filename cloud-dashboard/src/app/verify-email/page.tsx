import { Suspense } from "react";
import { SutraLoader } from "@/components/SutraLogo";
import { VerifyEmailClient } from "@/components/VerifyEmailClient";

export const metadata = {
  title: "Verify Email",
};

export default function VerifyEmailPage() {
  return (
    <div className="min-h-screen bg-[#09090B] px-4 py-12 flex items-center justify-center">
      <Suspense fallback={<SutraLoader size="md" label="Loading email verification..." />}>
        <VerifyEmailClient />
      </Suspense>
    </div>
  );
}
