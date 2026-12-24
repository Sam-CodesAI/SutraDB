import { Suspense } from "react";
import { AuthLayout } from "@/components/auth";
import { SutraLoader } from "@/components/SutraLogo";
import { VerifyEmailClient } from "@/components/VerifyEmailClient";

export const metadata = {
  title: "Verify Email",
  robots: { index: false, follow: false },
};

export default function VerifyEmailPage() {
  return (
    <AuthLayout
      eyebrow="Email Verification"
      headline="One quick check to unlock your workspace."
      description="Enter or paste the 6-digit verification code sent to your inbox to finish creating your SutraDB Cloud account."
    >
      <Suspense fallback={<SutraLoader size="md" label="Loading email verification..." />}>
        <VerifyEmailClient />
      </Suspense>
    </AuthLayout>
  );
}
