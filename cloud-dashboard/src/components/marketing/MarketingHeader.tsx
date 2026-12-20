"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { ArrowRight, ExternalLink, Menu } from "lucide-react";
import { SutraLogo } from "@/components/SutraLogo";
import { MobileNavDrawer, type NavItem } from "@/components/marketing/MobileNavDrawer";
import { ScrollProgressBar } from "@/components/motion";
import { PrimaryButton, SecondaryButton } from "@/components/ui";

const NAV_ITEMS: readonly NavItem[] = [
  { label: "Product", href: "/#product" },
  { label: "Architecture", href: "/#architecture" },
  { label: "Benchmarks", href: "/#benchmarks" },
  { label: "Docs", href: "/docs" },
  { label: "Pricing", href: "/#pricing" },
];

const PLAYGROUND_URL = "https://sutradb-playground.onrender.com";

export function MarketingHeader() {
  const pathname = usePathname();
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const onScroll = () => {
      setScrolled(window.scrollY > 18);
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  return (
    <>
      <header
        className={`sticky top-0 z-40 transition-all duration-300 ${
          scrolled
            ? "px-3 pt-2.5 sm:px-4"
            : "border-b border-[var(--line)] bg-[var(--canvas)]/72 backdrop-blur-md"
        }`}
      >
        <div
          className={`relative mx-auto flex h-16 max-w-[1240px] items-center justify-between gap-4 px-4 transition-all duration-300 sm:px-6 ${
            scrolled
              ? "overflow-hidden rounded-2xl border border-[var(--line-strong)] bg-[var(--canvas)]/78 backdrop-blur-xl shadow-[inset_0_1px_0_rgba(255,255,255,0.08),0_16px_44px_-18px_rgba(0,0,0,0.62)]"
              : ""
          }`}
        >
          {/* Left: Brand Mark */}
          <Link
            href="/"
            className="flex items-center gap-2.5 shrink-0 hover:opacity-90 transition-opacity"
          >
            <SutraLogo size={30} />
            <span className="flex items-baseline gap-1.5">
              <span className="text-sm font-semibold tracking-tight text-[var(--text)]">
                SutraDB
              </span>
              <span className="hidden sm:inline font-mono text-[10px] font-medium uppercase tracking-wider text-[var(--brand)]">
                Cloud
              </span>
            </span>
          </Link>

          {/* Center: Desktop Nav */}
          <nav aria-label="Primary navigation" className="hidden md:flex items-center gap-1">
            {NAV_ITEMS.map((item) => {
              const isRouteActive =
                !item.href.startsWith("/#") &&
                (pathname === item.href || pathname.startsWith(`${item.href}/`));
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  aria-current={isRouteActive ? "page" : undefined}
                  className={`relative rounded-[9px] px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                    isRouteActive
                      ? "bg-[var(--brand)]/10 text-[var(--brand)]"
                      : "text-[var(--text-secondary)] hover:bg-[var(--surface-2)] hover:text-[var(--text)]"
                  }`}
                >
                  <span>{item.label}</span>
                  {isRouteActive && (
                    <span
                      aria-hidden="true"
                      className="pointer-events-none absolute inset-x-3 -bottom-[13px] h-[2px] rounded-full bg-[var(--brand)]"
                    />
                  )}
                </Link>
              );
            })}
          </nav>

          {/* Right: Actions + Mobile Drawer Trigger */}
          <div className="flex items-center gap-2 shrink-0">
            <a
              href={PLAYGROUND_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="hidden lg:inline-flex items-center gap-1 rounded-[9px] px-2.5 py-1.5 text-xs font-medium text-[var(--text-secondary)] transition-colors hover:text-[var(--brand)] whitespace-nowrap"
            >
              <span>Playground</span>
              <ExternalLink className="h-3 w-3" aria-hidden="true" />
            </a>

            <SecondaryButton
              href="/login"
              size="sm"
              tone="quiet"
              className="hidden sm:inline-flex"
            >
              Sign in
            </SecondaryButton>

            <PrimaryButton href="/login" size="sm" className="hidden sm:inline-flex">
              <span>Start free</span>
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </PrimaryButton>

            <button
              type="button"
              onClick={() => setDrawerOpen(true)}
              aria-label="Open navigation menu"
              aria-expanded={drawerOpen}
              className="inline-flex md:hidden items-center justify-center rounded-[9px] border border-[var(--line)] bg-[var(--surface-1)] p-2 text-[var(--text)] transition-colors hover:border-[var(--line-strong)] hover:bg-[var(--surface-2)] cursor-pointer"
            >
              <Menu className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>

          <ScrollProgressBar />
        </div>
      </header>

      <MobileNavDrawer
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        navItems={NAV_ITEMS}
        playgroundUrl={PLAYGROUND_URL}
      />
    </>
  );
}
