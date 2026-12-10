import { Suspense, type ReactNode } from "react";
import { redirect } from "next/navigation";
import { DashboardShell } from "@/components/DashboardShell";
import { SutraLoader } from "@/components/SutraLogo";
import { getAuthenticatedProfile } from "@/lib/supabase/server";
import { getSutraPublicUrl } from "@/lib/sutradb";

function DashboardShellSkeleton() {
  return (
    <div className="flex min-h-screen bg-[#09090B] text-[#FAFAFA]">
      <aside className="hidden lg:flex lg:w-60 lg:flex-col border-r border-[#27272A] bg-[#111114] p-4 animate-pulse">
        <div className="h-8 w-32 rounded bg-[#18181C]" />
        <div className="mt-8 space-y-2">
          <div className="h-9 w-full rounded bg-[#18181C]" />
          <div className="h-9 w-full rounded bg-[#18181C]" />
          <div className="h-9 w-full rounded bg-[#18181C]" />
          <div className="h-9 w-full rounded bg-[#18181C]" />
        </div>
      </aside>
      <div className="flex-1 flex flex-col">
        <header className="h-14 border-b border-[#27272A] px-6 flex items-center justify-between animate-pulse">
          <div className="h-6 w-40 rounded bg-[#111114]" />
          <div className="h-7 w-32 rounded bg-[#111114]" />
        </header>
        <main className="p-6 max-w-6xl w-full mx-auto space-y-4">
          <div className="flex min-h-[45vh] items-center justify-center rounded-lg border border-[#27272A] bg-[#111114]/70">
            <SutraLoader size="md" label="Loading SutraDB Cloud workspace..." />
          </div>
        </main>
      </div>
    </div>
  );
}

async function AuthenticatedDashboardGate({ children }: { children: ReactNode }) {
  const auth = await getAuthenticatedProfile();
  if (!auth) {
    redirect("/login");
  }
  if (!auth.profile.onboarding_completed) {
    redirect("/onboarding");
  }

  return (
    <DashboardShell profile={auth.profile} sutraPublicUrl={getSutraPublicUrl()}>
      {children}
    </DashboardShell>
  );
}

export default function DashboardLayout({ children }: LayoutProps<"/dashboard">) {
  return (
    <Suspense fallback={<DashboardShellSkeleton />}>
      <AuthenticatedDashboardGate>{children}</AuthenticatedDashboardGate>
    </Suspense>
  );
}
