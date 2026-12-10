"use client";

import { useEffect, useState, type ReactNode } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import {
  Blocks,
  BookOpen,
  FlaskConical,
  KeyRound,
  Layers,
  LayoutDashboard,
  LogOut,
  Menu,
  Shield,
  X,
  Zap,
} from "lucide-react";
import { CopyButton } from "@/components/CopyButton";
import { DashboardProvider, useDashboard } from "@/components/DashboardContext";
import { SutraLogo } from "@/components/SutraLogo";
import { createClient } from "@/lib/supabase/client";
import type { Profile } from "@/lib/types";

const NAV_ITEMS = [
  { href: "/dashboard", label: "Overview", icon: LayoutDashboard },
  { href: "/dashboard/collections", label: "Collections", icon: Layers },
  { href: "/dashboard/playground", label: "Query Lab", icon: FlaskConical },
  { href: "/dashboard/keys", label: "API Keys", icon: KeyRound },
  { href: "/dashboard/integrations", label: "Integrations", icon: Blocks },
  { href: "/dashboard/upgrade", label: "Upgrade", icon: Zap },
] as const;

function EngineStatusCard() {
  const { usageData, usageLoading } = useDashboard();

  const initialLoading = usageLoading && !usageData;
  const isOnline = usageData?.engine_online ?? false;
  const isR2Synced = Boolean(isOnline && usageData?.r2_enabled);

  const engineLabel = initialLoading
    ? "Engine: Checking..."
    : isOnline
      ? "Engine: Online"
      : "Engine: Standby";
  const engineDot = initialLoading
    ? "bg-[#F59E0B] animate-pulse"
    : isOnline
      ? "bg-[#22C55E]"
      : "bg-[#F59E0B]";

  const r2Label = initialLoading
    ? "R2: Checking..."
    : isR2Synced
      ? "R2: Synced"
      : "R2: Pending";
  const r2Dot = initialLoading
    ? "bg-[#F59E0B] animate-pulse"
    : isR2Synced
      ? "bg-[#22C55E]"
      : "bg-[#F59E0B]";

  return (
    <div className="space-y-1.5 rounded-md border border-[#27272A] bg-[#09090B] px-3 py-2.5 font-mono text-[11px] leading-tight text-[#A1A1AA]">
      <div className="flex items-center gap-2">
        <span className={`h-2 w-2 shrink-0 rounded-full ${engineDot}`} aria-hidden="true" />
        <span className={isOnline ? "text-[#FAFAFA]" : "text-[#FDE68A]"}>
          {engineLabel}
        </span>
      </div>
      <div className="flex items-center gap-2">
        <span className={`h-2 w-2 shrink-0 rounded-full ${r2Dot}`} aria-hidden="true" />
        <span className={isR2Synced ? "text-[#FAFAFA]" : "text-[#A1A1AA]"}>
          {r2Label}
        </span>
      </div>
    </div>
  );
}

function ShellInner({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const { profile } = useDashboard();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [signingOut, setSigningOut] = useState(false);

  useEffect(() => {
    if (!mobileOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setMobileOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [mobileOpen]);

  const handleSignOut = async () => {
    setSigningOut(true);
    try {
      const supabase = createClient();
      await supabase.auth.signOut();
    } catch {
      // Redirect cleanly even if client signout errors
    } finally {
      router.push("/login");
      router.refresh();
    }
  };

  const displayName = profile.github_username || "developer";
  const initials = displayName.slice(0, 2).toUpperCase();
  const tierLabel = profile.tier.toUpperCase();
  const isOwnerAdmin = profile.github_username === "Sam-CodesAI";

  const navItems = isOwnerAdmin
    ? [...NAV_ITEMS, { href: "/admin", label: "Admin", icon: Shield } as const]
    : [...NAV_ITEMS];

  const sidebarContent = (
    <div className="flex h-full flex-col justify-between p-4">
      <div>
        <div className="flex items-center justify-between pb-6">
          <Link
            href="/dashboard"
            className="flex items-center gap-2.5 text-[#FAFAFA] hover:opacity-90"
          >
            <SutraLogo size={32} />
            <div className="leading-tight">
              <div className="text-sm font-semibold tracking-tight">SutraDB</div>
              <div className="font-mono text-[10px] uppercase tracking-wider text-[#F59E0B]">
                Cloud v6.2
              </div>
            </div>
          </Link>
          <button
            type="button"
            onClick={() => setMobileOpen(false)}
            aria-label="Close navigation menu"
            className="rounded-md p-1 text-[#A1A1AA] hover:bg-[#18181C] hover:text-[#FAFAFA] lg:hidden cursor-pointer"
          >
            <X className="h-5 w-5" aria-hidden="true" />
          </button>
        </div>

        <nav aria-label="Dashboard navigation" className="space-y-1">
          {navItems.map(({ href, label, icon: Icon }) => {
            const active =
              href === "/dashboard"
                ? pathname === "/dashboard"
                : pathname.startsWith(href);
            return (
              <Link
                key={href}
                href={href}
                onClick={() => setMobileOpen(false)}
                aria-current={active ? "page" : undefined}
                className={`flex items-center gap-3 rounded-md px-3 py-2 text-sm font-medium transition-colors ${
                  active
                    ? "border border-[#F59E0B]/40 bg-[#F59E0B]/10 text-[#F59E0B]"
                    : "border border-transparent text-[#A1A1AA] hover:bg-[#18181C] hover:text-[#FAFAFA]"
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span>{label}</span>
              </Link>
            );
          })}
        </nav>
      </div>

      <div className="space-y-2 pt-4 border-t border-[#27272A]">
        <EngineStatusCard />
        <Link
          href="/docs"
          onClick={() => setMobileOpen(false)}
          className="flex items-center gap-2 rounded-md px-3 py-1.5 text-xs text-[#A1A1AA] hover:text-[#F59E0B] transition-colors"
        >
          <BookOpen className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span>Documentation</span>
        </Link>
        <a
          href="https://sutradb-playground.onrender.com"
          target="_blank"
          rel="noopener noreferrer"
          className="block rounded-md px-3 py-1.5 text-xs text-[#A1A1AA] hover:text-[#F59E0B] transition-colors"
        >
          Public Render Playground ↗
        </a>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen bg-[#09090B] text-[#FAFAFA]">
      {/* Fixed 240px Desktop Sidebar */}
      <aside className="hidden lg:fixed lg:inset-y-0 lg:left-0 lg:flex lg:w-60 lg:flex-col border-r border-[#27272A] bg-[#111114]">
        {sidebarContent}
      </aside>

      {/* Mobile Slide-Over Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden" role="dialog" aria-modal="true">
          <div
            className="fixed inset-0 bg-black/75 backdrop-blur-xs"
            onClick={() => setMobileOpen(false)}
            aria-hidden="true"
          />
          <aside className="relative z-10 flex w-60 max-w-[80vw] flex-col border-r border-[#27272A] bg-[#111114]">
            {sidebarContent}
          </aside>
        </div>
      )}

      {/* Main Content Frame */}
      <div className="flex flex-1 flex-col lg:pl-60 min-w-0">
        <header className="sticky top-0 z-30 flex h-14 items-center justify-between gap-3 border-b border-[#27272A] bg-[#09090B]/90 px-4 backdrop-blur-md sm:px-6">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation menu"
              className="rounded-md border border-[#27272A] bg-[#111114] p-1.5 text-[#A1A1AA] hover:text-[#FAFAFA] lg:hidden cursor-pointer"
            >
              <Menu className="h-4 w-4" aria-hidden="true" />
            </button>

            <div className="flex items-center gap-2 rounded-md border border-[#27272A] bg-[#111114] pl-2.5 pr-1 py-1 min-w-0">
              <span className="hidden sm:inline text-[11px] uppercase tracking-wider text-[#A1A1AA]">
                Namespace
              </span>
              <code className="font-mono text-xs text-[#F59E0B] truncate">
                {profile.tenant_namespace}
              </code>
              <CopyButton
                value={profile.tenant_namespace}
                iconOnly
                ariaLabel="Copy tenant namespace"
                className="border-0 bg-transparent px-1.5 py-1 hover:bg-[#18181C]"
              />
            </div>

            <span
              className={`rounded border px-2 py-0.5 font-mono text-[11px] font-semibold tracking-wider ${
                tierLabel === "PRO" || tierLabel === "SCALE"
                  ? "border-[#F59E0B]/40 bg-[#F59E0B]/15 text-[#F59E0B]"
                  : "border-[#27272A] bg-[#111114] text-[#FAFAFA]"
              }`}
            >
              {tierLabel}
            </span>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            <div className="flex items-center gap-2">
              {profile.avatar_url ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={profile.avatar_url}
                  alt={displayName}
                  width={28}
                  height={28}
                  className="h-7 w-7 rounded-full border border-[#27272A] object-cover"
                />
              ) : (
                <div className="flex h-7 w-7 items-center justify-center rounded-full border border-[#27272A] bg-[#111114] font-mono text-[11px] font-semibold text-[#F59E0B]">
                  {initials}
                </div>
              )}
              <span className="hidden md:inline text-xs font-medium text-[#FAFAFA] max-w-[140px] truncate">
                @{displayName}
              </span>
            </div>

            <button
              type="button"
              onClick={handleSignOut}
              disabled={signingOut}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#27272A] bg-[#111114] px-2.5 py-1.5 text-xs font-medium text-[#A1A1AA] transition-colors hover:border-[#3F3F46] hover:bg-[#18181C] hover:text-[#FAFAFA] disabled:opacity-50 cursor-pointer"
            >
              <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
              <span className="hidden sm:inline">
                {signingOut ? "Signing out..." : "Sign out"}
              </span>
            </button>
          </div>
        </header>

        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-6xl w-full mx-auto">
          {children}
        </main>
      </div>
    </div>
  );
}

export function DashboardShell({
  profile,
  sutraPublicUrl,
  children,
}: {
  profile: Profile;
  sutraPublicUrl: string;
  children: ReactNode;
}) {
  return (
    <DashboardProvider profile={profile} sutraPublicUrl={sutraPublicUrl}>
      <ShellInner>{children}</ShellInner>
    </DashboardProvider>
  );
}
