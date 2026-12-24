import { Suspense } from "react";
import { redirect } from "next/navigation";
import { AuthLayout } from "@/components/auth";
import { OnboardingWizard } from "@/components/OnboardingWizard";
import { SutraLoader } from "@/components/SutraLogo";
import { getAuthenticatedProfile } from "@/lib/supabase/server";

export const metadata = {
  title: "Workspace Onboarding",
  robots: { index: false, follow: false },
};

async function OnboardingGate() {
  const auth = await getAuthenticatedProfile();
  if (!auth) {
    redirect("/login");
  }
  if (auth.mfaRequired) {
    redirect("/mfa-verify?next=%2Fonboarding");
  }

  if (auth.profile.onboarding_completed) {
    redirect("/dashboard");
  }

  const { count } = await auth.supabase
    .from("api_keys")
    .select("id", { count: "exact", head: true })
    .eq("user_id", auth.user.id);

  return <OnboardingWizard profile={auth.profile} hasApiKeys={(count ?? 0) > 0} />;
}

export default function OnboardingPage() {
  return (
    <AuthLayout
      wide
      eyebrow="Workspace Onboarding"
      headline="Configure once. Build locally or in the cloud."
      description="Choose your locked workspace namespace prefix and preferred embedding dimension so every collection, API key, and MCP config is ready immediately."
    >
      <Suspense fallback={<SutraLoader size="md" label="Loading onboarding setup..." />}>
        <OnboardingGate />
      </Suspense>
    </AuthLayout>
  );
}
