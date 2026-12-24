import type { Metadata } from "next";
import { Suspense, type ReactNode } from "react";
import { redirect } from "next/navigation";
import { DashboardShell } from "@/components/DashboardShell";
import { SutraLoader } from "@/components/SutraLogo";
import { getAuthenticatedProfile } from "@/lib/supabase/server";
import { getSutraPublicUrl } from "@/lib/sutradb";

export const metadata: Metadata = {
  robots: { index: false, follow: false },
};

function DashboardShellSkeleton() {
  return (
    <div className="flex min-h-screen bg-[var(--canvas)] text-[var(--text)]">
      <aside className="hidden lg:flex lg:w-[248px] lg:flex-col border-r border-[var(--line)] bg-[var(--canvas-raised)] p-4">
        <div className="h-8 w-32 rounded-lg skeleton-shimmer" />
        <div className="mt-8 space-y-2">
          <div className="h-9 w-full rounded-lg skeleton-shimmer" />
          <div className="h-9 w-full rounded-lg skeleton-shimmer" />
          <div className="h-9 w-full rounded-lg skeleton-shimmer" />
          <div className="h-9 w-full rounded-lg skeleton-shimmer" />
        </div>
      </aside>
      <div className="flex-1 flex flex-col">
        <header className="h-14 border-b border-[var(--line)] px-6 flex items-center justify-between">
          <div className="h-6 w-40 rounded-lg skeleton-shimmer" />
          <div className="h-7 w-32 rounded-lg skeleton-shimmer" />
        </header>
        <main className="p-6 max-w-6xl w-full mx-auto space-y-4">
          <div className="flex min-h-[45vh] items-center justify-center rounded-2xl border border-[var(--line)] bg-[var(--surface-1)]/70">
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
  if (auth.mfaRequired) {
    redirect("/mfa-verify?next=%2Fdashboard");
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
