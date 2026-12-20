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
import { StatusPill } from "@/components/ui";
import { createClient } from "@/lib/supabase/client";
import type { Profile } from "@/lib/types";

const SIDEBAR_STORAGE_KEY = "sutra-sidebar-collapsed";
const SIDEBAR_EVENT = "sutra-sidebar-change";

interface NavEntry {
  href: string;
  label: string;
  icon: typeof LayoutDashboard;
}

interface NavGroup {
  title: string;
  items: readonly NavEntry[];
}

const BASE_NAV_GROUPS: readonly NavGroup[] = [
  {
    title: "Workspace",
    items: [
      { href: "/dashboard", label: "Overview", icon: LayoutDashboard },
      { href: "/dashboard/collections", label: "Collections", icon: Layers },
      { href: "/dashboard/playground", label: "Query Lab", icon: FlaskConical },
    ],
  },
  {
    title: "Developer",
    items: [
      { href: "/dashboard/keys", label: "API Keys", icon: KeyRound },
      { href: "/dashboard/integrations", label: "Integrations", icon: Blocks },
      { href: "/docs", label: "Docs", icon: BookOpen },
    ],
  },
  {
    title: "Settings",
    items: [
      { href: "/dashboard/settings", label: "Workspace", icon: Building2 },
      { href: "/dashboard/account", label: "Account", icon: UserCog },
    ],
  },
];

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
    ? "Checking..."
    : isOnline
      ? "Online"
      : "Standby";
  const r2Label = initialLoading
    ? "Checking..."
    : isR2Synced
      ? "R2 Synced"
      : "R2 Pending";

  return { initialLoading, isOnline, isR2Synced, engineLabel, r2Label };
}

function EngineStatusCard({ collapsed }: { collapsed: boolean }) {
  const { initialLoading, isOnline, isR2Synced, engineLabel, r2Label } =
    useEngineStatusSummary();

  const dotClass = initialLoading
    ? "bg-[var(--brand)] animate-pulse"
    : isOnline
      ? "bg-[var(--success)]"
      : "bg-[var(--warning)]";

  if (collapsed) {
    return (
      <div className="group relative flex justify-center py-1">
        <div
          tabIndex={0}
          aria-label={`Engine: ${engineLabel} · ${r2Label}`}
          className="flex h-10 w-10 items-center justify-center rounded-xl border border-[var(--line)] bg-[var(--canvas)]"
        >
          <span className={`h-2.5 w-2.5 rounded-full ${dotClass}`} aria-hidden="true" />
        </div>
        <div className="pointer-events-none invisible opacity-0 group-hover:visible group-hover:opacity-100 group-focus-within:visible group-focus-within:opacity-100 absolute left-full top-1/2 z-50 ml-3 -translate-y-1/2 whitespace-nowrap rounded-lg border border-[var(--line-strong)] bg-[var(--surface-2)] px-3 py-1.5 font-mono text-[11px] text-[var(--text)] shadow-xl transition-opacity">
          <div>Engine: {engineLabel}</div>
          <div className="text-[var(--text-secondary)]">{r2Label}</div>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-1.5 rounded-xl border border-[var(--line)] bg-[var(--canvas)] px-3 py-2.5 font-mono text-[11px] leading-tight">
      <div className="flex items-center justify-between gap-2">
        <span className="inline-flex items-center gap-2 text-[var(--text-secondary)]">
          <span className={`h-2 w-2 shrink-0 rounded-full ${dotClass}`} aria-hidden="true" />
          <span className={isOnline ? "text-[var(--text)]" : "text-[var(--warning)]"}>
            Engine: {engineLabel}
          </span>
        </span>
      </div>
      <div className="flex items-center gap-2 text-[var(--text-secondary)]">
        <span
          className={`h-2 w-2 shrink-0 rounded-full ${
            initialLoading
              ? "bg-[var(--brand)] animate-pulse"
              : isR2Synced
                ? "bg-[var(--success)]"
                : "bg-[var(--warning)]"
          }`}
          aria-hidden="true"
        />
        <span className={isR2Synced ? "text-[var(--text)]" : "text-[var(--text-secondary)]"}>
          {r2Label}
        </span>
      </div>
    </div>
  );
}

function TopBarStatusPill() {
  const { initialLoading, isOnline, isR2Synced, engineLabel, r2Label } =
    useEngineStatusSummary();

  const tone = initialLoading
    ? "neutral"
    : isOnline && isR2Synced
      ? "success"
      : isOnline
        ? "brand"
        : "warning";

  return (
    <StatusPill tone={tone} dot className="hidden xl:inline-flex text-[10px] py-0.5">
      {initialLoading ? "Engine: Checking" : `${engineLabel} · ${r2Label}`}
    </StatusPill>
  );
}

function resolveBreadcrumb(pathname: string): {
  parentLabel?: string;
  parentHref?: string;
  currentLabel: string;
} {
  if (pathname === "/dashboard") return { currentLabel: "Overview" };
  if (pathname === "/dashboard/collections") return { currentLabel: "Collections" };
  if (pathname.startsWith("/dashboard/collections/")) {
    const raw = pathname.slice("/dashboard/collections/".length);
    return {
      parentLabel: "Collections",
      parentHref: "/dashboard/collections",
      currentLabel: decodeURIComponent(raw),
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
  const drawerRef = useRef<HTMLElement | null>(null);

  const collapsed = useSyncExternalStore(
    subscribeSidebarState,
    readSidebarCollapsed,
    () => false,
  );

  // Global Cmd+K / Ctrl+K shortcut for Command Palette + Escape close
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

  // Mobile drawer body lock + Tab focus trap
  useEffect(() => {
    if (!mobileOpen) return;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";

    const panel = drawerRef.current;
    const getFocusable = () =>
      panel
        ? Array.from(
            panel.querySelectorAll<HTMLElement>(
              'a[href], button:not([disabled]), [tabindex]:not([tabindex="-1"])',
            ),
          )
        : [];

    const first = getFocusable()[0];
    first?.focus();

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "Tab") return;
      const focusables = getFocusable();
      if (focusables.length === 0) return;
      const start = focusables[0];
      const end = focusables[focusables.length - 1];
      if (e.shiftKey && document.activeElement === start) {
        e.preventDefault();
        end.focus();
      } else if (!e.shiftKey && document.activeElement === end) {
        e.preventDefault();
        start.focus();
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [mobileOpen]);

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
  const workspaceTitle = profile.workspace_name || `${displayName}'s Workspace`;
  const isOwnerAdmin = profile.github_username === "Sam-CodesAI";
  const breadcrumb = resolveBreadcrumb(pathname);

  const navGroups: readonly NavGroup[] = isOwnerAdmin
    ? [
        ...BASE_NAV_GROUPS,
        {
          title: "Owner",
          items: [{ href: "/admin", label: "Admin", icon: Shield }],
        },
      ]
    : BASE_NAV_GROUPS;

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
              className="flex items-center gap-2.5 text-[var(--text)] hover:opacity-90"
              title="SutraDB Cloud"
            >
              <SutraLogo size={32} />
              {!railMode && (
                <div className="leading-tight">
                  <div className="text-sm font-semibold tracking-tight">SutraDB</div>
                  <div className="font-mono text-[10px] uppercase tracking-wider text-[var(--brand)]">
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
                className="rounded-lg p-1.5 text-[var(--text-secondary)] hover:bg-[var(--surface-2)] hover:text-[var(--text)] cursor-pointer"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            ) : !railMode ? (
              <button
                type="button"
                onClick={() => setSidebarCollapsedStorage(true)}
                aria-label="Collapse sidebar"
                title="Collapse sidebar"
                className="rounded-lg p-1.5 text-[var(--text-tertiary)] hover:bg-[var(--surface-2)] hover:text-[var(--text)] cursor-pointer"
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
                className="rounded-lg border border-[var(--line)] bg-[var(--canvas)] p-1.5 text-[var(--text-secondary)] hover:border-[var(--brand)]/40 hover:text-[var(--text)] cursor-pointer"
              >
                <PanelLeftOpen className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>
          )}

          <nav aria-label="Dashboard navigation" className="space-y-4">
            {navGroups.map((group) => (
              <div key={group.title} className="space-y-1">
                {!railMode && (
                  <p className="px-3 pb-1 font-mono text-[10px] font-semibold uppercase tracking-[0.12em] text-[var(--text-tertiary)]">
                    {group.title}
                  </p>
                )}
                {group.items.map(({ href, label, icon: Icon }) => {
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
                        className={`flex items-center rounded-[10px] py-2 text-[13px] font-medium transition-colors ${
                          railMode ? "justify-center px-2" : "gap-3 px-3"
                        } ${
                          active
                            ? "border border-[var(--brand)]/35 bg-[var(--brand)]/10 text-[var(--brand)]"
                            : "border border-transparent text-[var(--text-secondary)] hover:bg-[var(--surface-2)] hover:text-[var(--text)]"
                        }`}
                      >
                        <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                        {!railMode && <span className="truncate">{label}</span>}
                      </Link>

                      {railMode && (
                        <span
                          role="tooltip"
                          className="pointer-events-none invisible opacity-0 group-hover:visible group-hover:opacity-100 group-focus-within:visible group-focus-within:opacity-100 absolute left-full top-1/2 z-50 ml-3 -translate-y-1/2 whitespace-nowrap rounded-lg border border-[var(--line-strong)] bg-[var(--surface-2)] px-2.5 py-1 text-xs font-medium text-[var(--text)] shadow-xl transition-opacity"
                        >
                          {label}
                        </span>
                      )}
                    </div>
                  );
                })}
              </div>
            ))}
          </nav>
        </div>

        <div className="mt-6 space-y-2 pt-4 pb-2 border-t border-[var(--line)]">
          <EngineStatusCard collapsed={railMode} />

          {!railMode && (
            <>
              <Link
                href="/dashboard/upgrade"
                onClick={() => setMobileOpen(false)}
                className="flex items-center justify-between rounded-xl border border-[var(--line)] bg-[var(--canvas)] px-3 py-2 text-xs text-[var(--text)] hover:border-[var(--brand)]/40 hover:text-[var(--brand)] transition-colors"
              >
                <span className="inline-flex items-center gap-1.5">
                  <Zap className="h-3.5 w-3.5 text-[var(--brand)]" aria-hidden="true" />
                  <span>{tierLabel === "HOBBY" ? "Upgrade to Pro" : `Plan: ${tierLabel}`}</span>
                </span>
                <span className="font-mono text-[10px] text-[var(--text-tertiary)]">→</span>
              </Link>
              <a
                href="https://sutradb-playground.onrender.com"
                target="_blank"
                rel="noopener noreferrer"
                className="block rounded-lg px-3 py-1.5 text-[11px] text-[var(--text-tertiary)] hover:text-[var(--brand)] transition-colors"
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
    <div className="flex min-h-screen bg-[var(--canvas)] text-[var(--text)] overflow-x-clip">
      {/* Collapsible Desktop Sidebar: 248px expanded / 76px collapsed */}
      <aside
        className={`hidden lg:fixed lg:inset-y-0 lg:left-0 lg:z-30 lg:flex lg:flex-col border-r border-[var(--line)] bg-[var(--canvas-raised)] transition-all duration-200 ${
          collapsed ? "lg:w-[76px]" : "lg:w-[248px]"
        }`}
      >
        {renderSidebar(false)}
      </aside>

      {/* Accessible Mobile Slide-Over Drawer (always mounted with inert when closed) */}
      <div
        inert={!mobileOpen}
        aria-hidden={!mobileOpen}
        className={`fixed inset-0 z-50 flex lg:hidden transition-opacity duration-200 ${
          mobileOpen ? "opacity-100 pointer-events-auto" : "opacity-0 pointer-events-none"
        }`}
        role="dialog"
        aria-modal="true"
        aria-label="Console navigation drawer"
      >
        <div
          className="fixed inset-0 bg-[var(--dialog-backdrop)] backdrop-blur-xs"
          onClick={() => setMobileOpen(false)}
          aria-hidden="true"
        />
        <aside
          ref={drawerRef}
          className={`relative z-10 flex w-[248px] max-w-[82vw] flex-col border-r border-[var(--line-strong)] bg-[var(--canvas-raised)] transition-transform duration-200 ${
            mobileOpen ? "translate-x-0" : "-translate-x-full"
          }`}
        >
          {renderSidebar(true)}
        </aside>
      </div>

      {/* Main Content Frame */}
      <div
        className={`flex flex-1 flex-col min-w-0 transition-all duration-200 ${
          collapsed ? "lg:pl-[76px]" : "lg:pl-[248px]"
        }`}
      >
        <header className="sticky top-0 z-30 flex h-14 items-center justify-between gap-3 border-b border-[var(--line)] bg-[var(--canvas)]/88 px-4 backdrop-blur-xl sm:px-6">
          {/* Top Breadcrumb */}
          <div className="flex items-center gap-2 min-w-0">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation menu"
              aria-expanded={mobileOpen}
              className="rounded-lg border border-[var(--line)] bg-[var(--surface-1)] p-1.5 text-[var(--text-secondary)] hover:text-[var(--text)] lg:hidden cursor-pointer"
            >
              <Menu className="h-4 w-4" aria-hidden="true" />
            </button>

            <Link
              href="/dashboard"
              aria-label="SutraDB Cloud Home"
              className="shrink-0 hover:opacity-90 lg:hidden"
            >
              <SutraLogo size={24} />
            </Link>

            {/* Clickable Workspace Selector Pill */}
            <div ref={wsMenuRef} className="relative min-w-0">
              <button
                type="button"
                onClick={() => setWsMenuOpen((prev) => !prev)}
                aria-expanded={wsMenuOpen}
                aria-haspopup="menu"
                className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--line)] bg-[var(--surface-1)] px-2.5 py-1 text-xs font-medium text-[var(--text)] hover:border-[var(--brand)]/40 transition-colors cursor-pointer max-w-[155px] sm:max-w-[220px]"
              >
                <span className="truncate">{workspaceTitle}</span>
                <ChevronDown
                  className={`h-3.5 w-3.5 shrink-0 text-[var(--text-tertiary)] transition-transform ${
                    wsMenuOpen ? "rotate-180 text-[var(--brand)]" : ""
                  }`}
                  aria-hidden="true"
                />
              </button>

              {wsMenuOpen && (
                <div
                  role="menu"
                  className="absolute left-0 top-full z-50 mt-2 w-72 rounded-xl border border-[var(--line-strong)] bg-[var(--surface-1)] p-3.5 shadow-2xl shadow-black/50 space-y-3"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-[var(--text)] truncate">
                      {workspaceTitle}
                    </span>
                    <StatusPill tone={tierLabel === "HOBBY" ? "neutral" : "brand"}>
                      {tierLabel}
                    </StatusPill>
                  </div>

                  <div className="rounded-lg border border-[var(--line)] bg-[var(--canvas)] p-2.5 space-y-1">
                    <div className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-tertiary)]">
                      Workspace ID
                    </div>
                    <div className="flex items-center justify-between gap-2">
                      <code className="truncate font-mono text-xs text-[var(--brand)]">
                        {profile.tenant_namespace}
                      </code>
                      <CopyButton
                        value={profile.tenant_namespace}
                        iconOnly
                        ariaLabel="Copy Workspace ID"
                        className="!border-0 !bg-transparent !px-1.5 !py-1 hover:!bg-[var(--surface-2)]"
                      />
                    </div>
                  </div>

                  <div className="flex items-center justify-between border-t border-[var(--line)] pt-2.5 text-xs">
                    <Link
                      href="/dashboard/settings"
                      onClick={() => setWsMenuOpen(false)}
                      className="font-medium text-[var(--brand)] hover:underline"
                    >
                      Workspace Settings →
                    </Link>
                    <Link
                      href="/dashboard/upgrade"
                      onClick={() => setWsMenuOpen(false)}
                      className="text-[var(--text-secondary)] hover:text-[var(--text)]"
                    >
                      Quotas
                    </Link>
                  </div>
                </div>
              )}
            </div>

            <span className="hidden sm:inline text-[var(--text-tertiary)] select-none" aria-hidden="true">
              /
            </span>

            {breadcrumb.parentLabel && breadcrumb.parentHref ? (
              <div className="hidden sm:flex items-center gap-2 min-w-0 text-xs">
                <Link
                  href={breadcrumb.parentHref}
                  className="text-[var(--text-secondary)] hover:text-[var(--text)] whitespace-nowrap"
                >
                  {breadcrumb.parentLabel}
                </Link>
                <span className="text-[var(--text-tertiary)]" aria-hidden="true">
                  /
                </span>
                <span className="truncate font-mono font-medium text-[var(--text)]">
                  {breadcrumb.currentLabel}
                </span>
              </div>
            ) : (
              <span className="hidden sm:inline truncate text-xs font-medium text-[var(--text)]">
                {breadcrumb.currentLabel}
              </span>
            )}
          </div>

          {/* Right Header Controls */}
          <div className="flex items-center gap-2 shrink-0">
            <TopBarStatusPill />

            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              aria-label="Open command palette"
              className="inline-flex items-center gap-2 rounded-lg border border-[var(--line)] bg-[var(--surface-1)] px-2.5 py-1.5 text-xs text-[var(--text-secondary)] hover:border-[var(--brand)]/40 hover:text-[var(--text)] transition-colors cursor-pointer"
            >
              <Search className="h-3.5 w-3.5 text-[var(--brand)]" aria-hidden="true" />
              <span className="hidden md:inline">Jump...</span>
              <kbd className="hidden sm:inline rounded border border-[var(--line)] bg-[var(--canvas)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-tertiary)]">
                ⌘K
              </kbd>
            </button>

            <Link
              href="/dashboard/account"
              className="flex items-center gap-2 rounded-lg px-1.5 py-1 hover:bg-[var(--surface-1)] transition-colors"
              title="Account Settings"
            >
              {profile.avatar_url ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={profile.avatar_url}
                  alt={displayName}
                  width={28}
                  height={28}
                  className="h-7 w-7 rounded-full border border-[var(--line)] object-cover"
                />
              ) : (
                <div className="flex h-7 w-7 items-center justify-center rounded-full border border-[var(--line)] bg-[var(--surface-2)] font-mono text-[11px] font-semibold text-[var(--brand)]">
                  {initials}
                </div>
              )}
              <span className="hidden md:inline text-xs font-medium text-[var(--text)] max-w-[110px] truncate">
                @{displayName}
              </span>
            </Link>

            <button
              type="button"
              onClick={() => void handleSignOut()}
              disabled={signingOut}
              aria-label={signingOut ? "Signing out" : "Sign out"}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--line)] bg-[var(--surface-1)] px-2.5 py-1.5 text-xs font-medium text-[var(--text-secondary)] transition-colors hover:border-[var(--line-strong)] hover:bg-[var(--surface-2)] hover:text-[var(--text)] disabled:opacity-50 cursor-pointer whitespace-nowrap"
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
