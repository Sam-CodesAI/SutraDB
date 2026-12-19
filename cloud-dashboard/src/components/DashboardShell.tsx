"use client";

import {
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
  type ReactNode,
} from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import {
  Blocks,
  BookOpen,
  Building2,
  ChevronDown,
  FlaskConical,
  KeyRound,
  Layers,
  LayoutDashboard,
  LogOut,
  Menu,
  PanelLeftClose,
  PanelLeftOpen,
  Search,
  Shield,
  UserCog,
  X,
  Zap,
} from "lucide-react";
import { CommandPalette } from "@/components/CommandPalette";
import { CopyButton } from "@/components/CopyButton";
import { DashboardProvider, useDashboard } from "@/components/DashboardContext";
import { SutraLogo } from "@/components/SutraLogo";
import { createClient } from "@/lib/supabase/client";
import type { Profile } from "@/lib/types";

const SIDEBAR_STORAGE_KEY = "sutra-sidebar-collapsed";
const SIDEBAR_EVENT = "sutra-sidebar-change";

const NAV_ITEMS = [
  { href: "/dashboard", label: "Overview", icon: LayoutDashboard },
  { href: "/dashboard/collections", label: "Collections", icon: Layers },
  { href: "/dashboard/playground", label: "Query Lab", icon: FlaskConical },
  { href: "/dashboard/keys", label: "API Keys", icon: KeyRound },
  { href: "/dashboard/integrations", label: "Integrations", icon: Blocks },
  { href: "/docs", label: "Docs", icon: BookOpen },
  { href: "/dashboard/settings", label: "Workspace", icon: Building2 },
  { href: "/dashboard/account", label: "Account", icon: UserCog },
] as const;

function subscribeSidebarState(callback: () => void): () => void {
  if (typeof window === "undefined") return () => {};
  const onStorage = (e: StorageEvent) => {
    if (e.key === SIDEBAR_STORAGE_KEY) callback();
  };
  window.addEventListener("storage", onStorage);
  window.addEventListener(SIDEBAR_EVENT, callback);
  return () => {
    window.removeEventListener("storage", onStorage);
    window.removeEventListener(SIDEBAR_EVENT, callback);
  };
}

function readSidebarCollapsed(): boolean {
  if (typeof window === "undefined") return false;
  try {
    return window.localStorage.getItem(SIDEBAR_STORAGE_KEY) === "1";
  } catch {
    return false;
  }
}

function setSidebarCollapsedStorage(next: boolean) {
  try {
    window.localStorage.setItem(SIDEBAR_STORAGE_KEY, next ? "1" : "0");
    window.dispatchEvent(new Event(SIDEBAR_EVENT));
  } catch {
    // Ignore storage write error
  }
}

function useEngineStatusSummary() {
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

  return { isOnline, isR2Synced, engineLabel, engineDot, r2Label, r2Dot };
}

function EngineStatusCard({ collapsed }: { collapsed: boolean }) {
  const { isOnline, isR2Synced, engineLabel, engineDot, r2Label, r2Dot } =
    useEngineStatusSummary();

  if (collapsed) {
    return (
      <div className="group relative flex justify-center py-1">
        <div
          tabIndex={0}
          aria-label={`${engineLabel} · ${r2Label}`}
          className="flex h-9 w-9 items-center justify-center rounded-md border border-[#27272A] bg-[#09090B]"
        >
          <span className={`h-2.5 w-2.5 rounded-full ${engineDot}`} aria-hidden="true" />
        </div>
        <div className="pointer-events-none invisible opacity-0 group-hover:visible group-hover:opacity-100 group-focus-within:visible group-focus-within:opacity-100 absolute left-full top-1/2 z-50 ml-3 -translate-y-1/2 whitespace-nowrap rounded-md border border-[#27272A] bg-[#111114] px-3 py-1.5 font-mono text-[11px] text-[#FAFAFA] shadow-xl transition-opacity">
          <div>{engineLabel}</div>
          <div className="text-[#A1A1AA]">{r2Label}</div>
        </div>
      </div>
    );
  }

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

function resolveBreadcrumb(pathname: string): {
  parentLabel?: string;
  parentHref?: string;
  currentLabel: string;
  isCollectionDetail?: boolean;
} {
  if (pathname === "/dashboard") return { currentLabel: "Overview" };
  if (pathname === "/dashboard/collections") return { currentLabel: "Collections" };
  if (pathname.startsWith("/dashboard/collections/")) {
    const raw = pathname.slice("/dashboard/collections/".length);
    return {
      parentLabel: "Collections",
      parentHref: "/dashboard/collections",
      currentLabel: decodeURIComponent(raw),
      isCollectionDetail: true,
    };
  }
  if (pathname.startsWith("/dashboard/playground")) return { currentLabel: "Query Lab" };
  if (pathname.startsWith("/dashboard/keys")) return { currentLabel: "API Keys" };
  if (pathname.startsWith("/dashboard/integrations")) return { currentLabel: "Integrations" };
  if (pathname.startsWith("/dashboard/settings")) return { currentLabel: "Workspace" };
  if (pathname.startsWith("/dashboard/account")) return { currentLabel: "Account" };
  if (pathname.startsWith("/dashboard/upgrade")) return { currentLabel: "Upgrade" };
  if (pathname.startsWith("/admin")) return { currentLabel: "Admin" };
  return { currentLabel: "Dashboard" };
}

function ShellInner({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const { profile } = useDashboard();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [signingOut, setSigningOut] = useState(false);
  const [wsMenuOpen, setWsMenuOpen] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const wsMenuRef = useRef<HTMLDivElement | null>(null);

  const collapsed = useSyncExternalStore(
    subscribeSidebarState,
    readSidebarCollapsed,
    () => false,
  );

  // Global Cmd+K / Ctrl+K shortcut for Command Palette
  useEffect(() => {
    const onGlobalKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((prev) => !prev);
      } else if (e.key === "Escape") {
        setMobileOpen(false);
        setWsMenuOpen(false);
      }
    };
    window.addEventListener("keydown", onGlobalKey);
    return () => window.removeEventListener("keydown", onGlobalKey);
  }, []);

  // Close workspace dropdown on outside click
  useEffect(() => {
    if (!wsMenuOpen) return;
    const onPointerDown = (e: MouseEvent) => {
      if (wsMenuRef.current && !wsMenuRef.current.contains(e.target as Node)) {
        setWsMenuOpen(false);
      }
    };
    window.addEventListener("mousedown", onPointerDown);
    return () => window.removeEventListener("mousedown", onPointerDown);
  }, [wsMenuOpen]);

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

  const displayName = profile.github_username || profile.first_name || "developer";
  const initials = displayName.slice(0, 2).toUpperCase();
  const tierLabel = profile.tier.toUpperCase();
  const workspaceTitle =
    profile.workspace_name || `${displayName}'s Workspace`;
  const isOwnerAdmin = profile.github_username === "Sam-CodesAI";
  const breadcrumb = resolveBreadcrumb(pathname);

  const navItems = isOwnerAdmin
    ? [...NAV_ITEMS, { href: "/admin", label: "Admin", icon: Shield } as const]
    : [...NAV_ITEMS];

  const renderSidebar = (isMobileDrawer: boolean) => {
    const railMode = !isMobileDrawer && collapsed;

    return (
      <div className="flex h-full flex-col justify-between overflow-y-auto p-3 pb-5">
        <div>
          <div
            className={`flex items-center pb-5 ${
              railMode ? "justify-center" : "justify-between px-1"
            }`}
          >
            <Link
              href="/dashboard"
              className="flex items-center gap-2.5 text-[#FAFAFA] hover:opacity-90"
              title="SutraDB Cloud"
            >
              <SutraLogo size={32} />
              {!railMode && (
                <div className="leading-tight">
                  <div className="text-sm font-semibold tracking-tight">SutraDB</div>
                  <div className="font-mono text-[10px] uppercase tracking-wider text-[#F59E0B]">
                    Cloud v6.3
                  </div>
                </div>
              )}
            </Link>

            {isMobileDrawer ? (
              <button
                type="button"
                onClick={() => setMobileOpen(false)}
                aria-label="Close navigation menu"
                className="rounded-md p-1 text-[#A1A1AA] hover:bg-[#18181C] hover:text-[#FAFAFA] cursor-pointer"
              >
                <X className="h-5 w-5" aria-hidden="true" />
              </button>
            ) : !railMode ? (
              <button
                type="button"
                onClick={() => setSidebarCollapsedStorage(true)}
                aria-label="Collapse sidebar"
                title="Collapse sidebar"
                className="rounded-md p-1.5 text-[#A1A1AA] hover:bg-[#18181C] hover:text-[#FAFAFA] cursor-pointer"
              >
                <PanelLeftClose className="h-4 w-4" aria-hidden="true" />
              </button>
            ) : null}
          </div>

          {railMode && (
            <div className="mb-3 flex justify-center">
              <button
                type="button"
                onClick={() => setSidebarCollapsedStorage(false)}
                aria-label="Expand sidebar"
                title="Expand sidebar"
                className="rounded-md border border-[#27272A] bg-[#09090B] p-1.5 text-[#A1A1AA] hover:border-[#F59E0B]/40 hover:text-[#FAFAFA] cursor-pointer"
              >
                <PanelLeftOpen className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>
          )}

          <nav aria-label="Dashboard navigation" className="space-y-1">
            {navItems.map(({ href, label, icon: Icon }) => {
              const active =
                href === "/dashboard"
                  ? pathname === "/dashboard"
                  : pathname === href || pathname.startsWith(`${href}/`);
              return (
                <div key={href} className="group relative">
                  <Link
                    href={href}
                    onClick={() => setMobileOpen(false)}
                    aria-current={active ? "page" : undefined}
                    aria-label={railMode ? label : undefined}
                    className={`flex items-center rounded-md py-2 text-sm font-medium transition-colors ${
                      railMode ? "justify-center px-2" : "gap-3 px-3"
                    } ${
                      active
                        ? "border border-[#F59E0B]/40 bg-[#F59E0B]/10 text-[#F59E0B]"
                        : "border border-transparent text-[#A1A1AA] hover:bg-[#18181C] hover:text-[#FAFAFA]"
                    }`}
                  >
                    <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                    {!railMode && <span className="truncate">{label}</span>}
                  </Link>

                  {railMode && (
                    <span
                      role="tooltip"
                      className="pointer-events-none invisible opacity-0 group-hover:visible group-hover:opacity-100 group-focus-within:visible group-focus-within:opacity-100 absolute left-full top-1/2 z-50 ml-3 -translate-y-1/2 whitespace-nowrap rounded-md border border-[#27272A] bg-[#111114] px-2.5 py-1 text-xs font-medium text-[#FAFAFA] shadow-xl transition-opacity"
                    >
                      {label}
                    </span>
                  )}
                </div>
              );
            })}
          </nav>
        </div>

        <div className="space-y-2 pt-4 pb-4 border-t border-[#27272A]">
          <EngineStatusCard collapsed={railMode} />

          {!railMode && (
            <>
              <Link
                href="/dashboard/upgrade"
                onClick={() => setMobileOpen(false)}
                className="flex items-center justify-between rounded-md border border-[#27272A] bg-[#09090B] px-3 py-1.5 text-xs text-[#FAFAFA] hover:border-[#F59E0B]/40 hover:text-[#F59E0B] transition-colors"
              >
                <span className="inline-flex items-center gap-1.5">
                  <Zap className="h-3.5 w-3.5 text-[#F59E0B]" aria-hidden="true" />
                  <span>{tierLabel === "HOBBY" ? "Upgrade to Pro" : `Plan: ${tierLabel}`}</span>
                </span>
                <span className="font-mono text-[10px] text-[#A1A1AA]">→</span>
              </Link>
              <a
                href="https://sutradb-playground.onrender.com"
                target="_blank"
                rel="noopener noreferrer"
                className="block rounded-md px-3 py-1.5 text-[11px] text-[#A1A1AA] hover:text-[#F59E0B] transition-colors"
              >
                Public Render Playground ↗
              </a>
            </>
          )}
        </div>
      </div>
    );
  };

  return (
    <div className="flex min-h-screen bg-[#09090B] text-[#FAFAFA]">
      {/* Collapsible Desktop Sidebar */}
      <aside
        className={`hidden lg:fixed lg:inset-y-0 lg:left-0 lg:z-30 lg:flex lg:flex-col border-r border-[#27272A] bg-[#111114] transition-all duration-200 ${
          collapsed ? "lg:w-16" : "lg:w-60"
        }`}
      >
        {renderSidebar(false)}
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
            {renderSidebar(true)}
          </aside>
        </div>
      )}

      {/* Main Content Frame */}
      <div
        className={`flex flex-1 flex-col min-w-0 transition-all duration-200 ${
          collapsed ? "lg:pl-16" : "lg:pl-60"
        }`}
      >
        <header className="sticky top-0 z-30 flex h-14 items-center justify-between gap-3 border-b border-[#27272A] bg-[#09090B]/90 px-4 backdrop-blur-md sm:px-6">
          {/* Top Breadcrumb: [SutraLogo] / [Workspace Name ▾] / [Page or Collection] */}
          <div className="flex items-center gap-2 min-w-0">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation menu"
              className="rounded-md border border-[#27272A] bg-[#111114] p-1.5 text-[#A1A1AA] hover:text-[#FAFAFA] lg:hidden cursor-pointer"
            >
              <Menu className="h-4 w-4" aria-hidden="true" />
            </button>

            <Link
              href="/dashboard"
              aria-label="SutraDB Cloud Home"
              className="shrink-0 hover:opacity-90"
            >
              <SutraLogo size={24} />
            </Link>

            <span className="text-[#52525B] select-none" aria-hidden="true">
              /
            </span>

            {/* Clickable Workspace Selector Pill */}
            <div ref={wsMenuRef} className="relative min-w-0">
              <button
                type="button"
                onClick={() => setWsMenuOpen((prev) => !prev)}
                aria-expanded={wsMenuOpen}
                aria-haspopup="menu"
                className="inline-flex items-center gap-1.5 rounded-md border border-[#27272A] bg-[#111114] px-2.5 py-1 text-xs font-medium text-[#FAFAFA] hover:border-[#F59E0B]/40 transition-colors cursor-pointer max-w-[180px] sm:max-w-[220px]"
              >
                <span className="truncate">{workspaceTitle}</span>
                <ChevronDown
                  className={`h-3.5 w-3.5 shrink-0 text-[#A1A1AA] transition-transform ${
                    wsMenuOpen ? "rotate-180 text-[#F59E0B]" : ""
                  }`}
                  aria-hidden="true"
                />
              </button>

              {wsMenuOpen && (
                <div
                  role="menu"
                  className="absolute left-0 top-full z-50 mt-2 w-72 rounded-lg border border-[#27272A] bg-[#111114] p-3.5 shadow-2xl shadow-black/70 space-y-3"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-[#FAFAFA] truncate">
                      {workspaceTitle}
                    </span>
                    <span
                      className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase ${
                        tierLabel === "PRO" || tierLabel === "SCALE"
                          ? "border-[#F59E0B]/40 bg-[#F59E0B]/15 text-[#F59E0B]"
                          : "border-[#27272A] bg-[#09090B] text-[#FAFAFA]"
                      }`}
                    >
                      {tierLabel}
                    </span>
                  </div>

                  <div className="rounded-md border border-[#27272A] bg-[#09090B] p-2.5 space-y-1">
                    <div className="text-[10px] uppercase tracking-wider text-[#A1A1AA]">
                      Workspace ID
                    </div>
                    <div className="flex items-center justify-between gap-2">
                      <code className="truncate font-mono text-xs text-[#F59E0B]">
                        {profile.tenant_namespace}
                      </code>
                      <CopyButton
                        value={profile.tenant_namespace}
                        iconOnly
                        ariaLabel="Copy Workspace ID"
                        className="border-0 bg-transparent px-1.5 py-1 hover:bg-[#18181C]"
                      />
                    </div>
                  </div>

                  <div className="flex items-center justify-between border-t border-[#27272A] pt-2.5 text-xs">
                    <Link
                      href="/dashboard/settings"
                      onClick={() => setWsMenuOpen(false)}
                      className="font-medium text-[#F59E0B] hover:underline"
                    >
                      Workspace Settings →
                    </Link>
                    <Link
                      href="/dashboard/upgrade"
                      onClick={() => setWsMenuOpen(false)}
                      className="text-[#A1A1AA] hover:text-[#FAFAFA]"
                    >
                      Quotas
                    </Link>
                  </div>
                </div>
              )}
            </div>

            <span className="hidden sm:inline text-[#52525B] select-none" aria-hidden="true">
              /
            </span>

            {breadcrumb.parentLabel && breadcrumb.parentHref ? (
              <div className="hidden sm:flex items-center gap-2 min-w-0 text-xs">
                <Link
                  href={breadcrumb.parentHref}
                  className="text-[#A1A1AA] hover:text-[#FAFAFA] whitespace-nowrap"
                >
                  {breadcrumb.parentLabel}
                </Link>
                <span className="text-[#52525B]" aria-hidden="true">
                  /
                </span>
                <span className="truncate font-mono font-medium text-[#FAFAFA]">
                  {breadcrumb.currentLabel}
                </span>
              </div>
            ) : (
              <span className="hidden sm:inline truncate text-xs font-medium text-[#FAFAFA]">
                {breadcrumb.currentLabel}
              </span>
            )}
          </div>

          {/* Right Header Controls */}
          <div className="flex items-center gap-2.5 shrink-0">
            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              className="inline-flex items-center gap-2 rounded-md border border-[#27272A] bg-[#111114] px-2.5 py-1.5 text-xs text-[#A1A1AA] hover:border-[#F59E0B]/40 hover:text-[#FAFAFA] transition-colors cursor-pointer"
            >
              <Search className="h-3.5 w-3.5 text-[#F59E0B]" aria-hidden="true" />
              <span className="hidden md:inline">Search or jump...</span>
              <kbd className="hidden sm:inline rounded border border-[#27272A] bg-[#09090B] px-1.5 py-0.5 font-mono text-[10px] text-[#A1A1AA]">
                ⌘K
              </kbd>
            </button>

            <Link
              href="/dashboard/account"
              className="flex items-center gap-2 rounded-md px-1.5 py-1 hover:bg-[#111114] transition-colors"
              title="Account Settings"
            >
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
              <span className="hidden md:inline text-xs font-medium text-[#FAFAFA] max-w-[120px] truncate">
                @{displayName}
              </span>
            </Link>

            <button
              type="button"
              onClick={() => void handleSignOut()}
              disabled={signingOut}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#27272A] bg-[#111114] px-2.5 py-1.5 text-xs font-medium text-[#A1A1AA] transition-colors hover:border-[#3F3F46] hover:bg-[#18181C] hover:text-[#FAFAFA] disabled:opacity-50 cursor-pointer whitespace-nowrap"
            >
              <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
              <span className="hidden sm:inline">
                {signingOut ? "Signing out..." : "Sign out"}
              </span>
            </button>
          </div>
        </header>

        <main className="flex-1 min-w-0 p-4 sm:p-6 lg:p-8 max-w-6xl w-full mx-auto">
          {children}
        </main>
      </div>

      <CommandPalette open={paletteOpen} onClose={() => setPaletteOpen(false)} />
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
