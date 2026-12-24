import type { Metadata } from "next";
import { Suspense, type ReactNode } from "react";
import { redirect } from "next/navigation";
import { DashboardShell } from "@/components/DashboardShell";
import { isAdminUser } from "@/lib/admin";
import { getAuthenticatedProfile } from "@/lib/supabase/server";
import { getSutraPublicUrl } from "@/lib/sutradb";

export const metadata: Metadata = {
  robots: { index: false, follow: false },
};

function AdminShellSkeleton() {
  return (
    <div className="min-h-screen bg-[var(--canvas)] p-8">
      <div className="max-w-6xl mx-auto space-y-4">
        <div className="h-8 w-56 rounded-lg skeleton-shimmer" />
        <div className="h-32 rounded-2xl border border-[var(--line)] skeleton-shimmer" />
      </div>
    </div>
  );
}

async function OwnerAdminGate({ children }: { children: ReactNode }) {
  const auth = await getAuthenticatedProfile();
  if (!auth) {
    redirect("/login");
  }
  if (auth.mfaRequired) {
    redirect("/mfa-verify?next=%2Fadmin");
  }
  if (!isAdminUser(auth.user)) {
    redirect("/dashboard");
  }

  return (
    <DashboardShell profile={auth.profile} sutraPublicUrl={getSutraPublicUrl()}>
      {children}
    </DashboardShell>
  );
}

export default function AdminLayout({ children }: { children: ReactNode }) {
  return (
    <Suspense fallback={<AdminShellSkeleton />}>
      <OwnerAdminGate>{children}</OwnerAdminGate>
    </Suspense>
  );
}
