import { Suspense } from "react";
import { MfaVerifyClient } from "@/components/MfaVerifyClient";
import { SutraLoader } from "@/components/SutraLogo";

export const metadata = {
  title: "Two-Factor Verification",
};

export default function MfaVerifyPage() {
  return (
    <div className="min-h-screen bg-[#09090B] px-4 py-12 flex items-center justify-center">
      <Suspense fallback={<SutraLoader size="md" label="Loading 2FA challenge..." />}>
        <MfaVerifyClient />
      </Suspense>
    </div>
  );
}
