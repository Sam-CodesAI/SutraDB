"use client";

import { useEffect, useRef } from "react";
import Link from "next/link";
import { ArrowRight, ExternalLink, X } from "lucide-react";
import { SutraLogo } from "@/components/SutraLogo";
import { PrimaryButton, SecondaryButton } from "@/components/ui";

export interface NavItem {
  label: string;
  href: string;
}

export interface MobileNavDrawerProps {
  open: boolean;
  onClose: () => void;
  navItems: readonly NavItem[];
  playgroundUrl: string;
}

export function MobileNavDrawer({
  open,
  onClose,
  navItems,
  playgroundUrl,
}: MobileNavDrawerProps) {
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const panelRef = useRef<HTMLDivElement | null>(null);
  const lastFocusedRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!open) return;

    lastFocusedRef.current = document.activeElement as HTMLElement | null;
    closeBtnRef.current?.focus();

    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
        return;
      }
      if (e.key === "Tab" && panelRef.current) {
        const focusables = panelRef.current.querySelectorAll<HTMLElement>(
          'a[href], button:not([disabled]), [tabindex]:not([tabindex="-1"])',
        );
        if (focusables.length === 0) return;
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      document.body.style.overflow = prevOverflow;
      lastFocusedRef.current?.focus?.();
    };
  }, [open, onClose]);

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Site navigation"
      aria-hidden={!open}
      inert={!open}
      className={`fixed inset-0 z-50 md:hidden transition-opacity duration-300 ${
        open ? "pointer-events-auto opacity-100" : "pointer-events-none opacity-0"
      }`}
    >
      <div
        className="fixed inset-0 bg-[var(--dialog-backdrop)] backdrop-blur-sm"
        onClick={onClose}
        aria-hidden="true"
      />

      <div
        ref={panelRef}
        className={`fixed inset-y-0 right-0 flex w-full max-w-[320px] flex-col border-l border-[var(--line-strong)] bg-[var(--canvas-raised)] shadow-2xl shadow-black/50 transition-transform duration-300 ease-out motion-reduce:transition-none ${
          open ? "translate-x-0" : "translate-x-full"
        }`}
      >
        <div className="flex h-16 items-center justify-between border-b border-[var(--line)] px-5">
          <Link
            href="/"
            onClick={onClose}
            className="flex items-center gap-2.5 text-[var(--text)]"
          >
            <SutraLogo size={28} />
            <span className="text-sm font-semibold tracking-tight">SutraDB</span>
          </Link>

          <button
            ref={closeBtnRef}
            type="button"
            onClick={onClose}
            aria-label="Close navigation menu"
            className="rounded-[9px] border border-[var(--line)] bg-[var(--surface-1)] p-2 text-[var(--text-secondary)] transition-colors hover:border-[var(--line-strong)] hover:text-[var(--text)] cursor-pointer"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        <nav
          aria-label="Mobile navigation"
          className="flex-1 overflow-y-auto px-4 py-5 space-y-1"
        >
          {navItems.map((item) => (
            <Link
              key={item.href}
              href={item.href}
              onClick={onClose}
              className="flex items-center justify-between rounded-[10px] border border-transparent px-3.5 py-2.5 text-sm font-medium text-[var(--text-secondary)] transition-colors hover:border-[var(--line)] hover:bg-[var(--surface-1)] hover:text-[var(--text)]"
            >
              <span>{item.label}</span>
              <ArrowRight className="h-3.5 w-3.5 opacity-60" aria-hidden="true" />
            </Link>
          ))}

          <div className="pt-4 mt-4 border-t border-[var(--line)]">
            <a
              href={playgroundUrl}
              target="_blank"
              rel="noopener noreferrer"
              onClick={onClose}
              className="flex items-center justify-between rounded-[10px] border border-[var(--line)] bg-[var(--surface-1)] px-3.5 py-2.5 text-sm font-medium text-[var(--text)] transition-colors hover:border-[var(--brand)]/45 hover:text-[var(--brand)]"
            >
              <span>Open Playground</span>
              <ExternalLink className="h-3.5 w-3.5 text-[var(--text-tertiary)]" aria-hidden="true" />
            </a>
          </div>
        </nav>

        <div className="border-t border-[var(--line)] p-4 pb-6 space-y-2.5 bg-[var(--canvas)]">
          <PrimaryButton href="/login" onClick={onClose} className="w-full">
            <span>Start free</span>
            <ArrowRight className="h-4 w-4" aria-hidden="true" />
          </PrimaryButton>
          <SecondaryButton href="/login" onClick={onClose} className="w-full">
            Sign in
          </SecondaryButton>
        </div>
      </div>
    </div>
  );
}
