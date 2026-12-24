import { Suspense } from "react";
import { AuthLayout } from "@/components/auth";
import { MfaVerifyClient } from "@/components/MfaVerifyClient";
import { SutraLoader } from "@/components/SutraLogo";

export const metadata = {
  title: "Two-Factor Verification",
  robots: { index: false, follow: false },
};

export default function MfaVerifyPage() {
  return (
    <AuthLayout
      eyebrow="Security Challenge"
      headline="Verify your second factor."
      description="Your SutraDB Cloud account enforces TOTP two-factor authentication before accessing workspace keys and collections."
    >
      <Suspense fallback={<SutraLoader size="md" label="Loading 2FA challenge..." />}>
        <MfaVerifyClient />
      </Suspense>
    </AuthLayout>
  );
}
