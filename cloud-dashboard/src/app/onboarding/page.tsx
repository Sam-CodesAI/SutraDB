import { Suspense } from "react";
import { redirect } from "next/navigation";
import { OnboardingWizard } from "@/components/OnboardingWizard";
import { SutraLoader } from "@/components/SutraLogo";
import { getAuthenticatedProfile } from "@/lib/supabase/server";

export const metadata = {
  title: "Workspace Onboarding",
};

async function OnboardingGate() {
  const auth = await getAuthenticatedProfile();
  if (!auth) {
    redirect("/login");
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
    <div className="min-h-screen bg-[#09090B] px-4 py-12 flex items-center justify-center">
      <Suspense fallback={<SutraLoader size="md" label="Loading onboarding setup..." />}>
        <OnboardingGate />
      </Suspense>
    </div>
  );
}
