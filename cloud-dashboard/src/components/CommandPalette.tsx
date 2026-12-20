"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import {
  Blocks,
  BookOpen,
  Building2,
  Copy,
  FlaskConical,
  KeyRound,
  Layers,
  LayoutDashboard,
  Monitor,
  Moon,
  Plus,
  Search,
  Shield,
  Sun,
  UserCog,
  Zap,
} from "lucide-react";
import { useDashboard } from "@/components/DashboardContext";
import { useTheme } from "@/components/ThemeProvider";
import { useToast } from "@/components/ToastProvider";
import type { Profile, ThemePreference } from "@/lib/types";

interface PaletteCommand {
  id: string;
  label: string;
  group: "Navigate" | "Actions" | "Theme";
  keywords: string;
  hint?: string;
  icon: typeof Search;
  run: () => void;
}

export function CommandPalette({
  open,
  onClose,
}: {
  open: boolean;
  onClose: () => void;
}) {
  const router = useRouter();
  const { profile, updateProfileLocal } = useDashboard();
  const { setTheme } = useTheme();
  const { toast } = useToast();

  const [query, setQuery] = useState("");
  const [selectedIndex, setSelectedIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const isOwnerAdmin = profile.github_username === "Sam-CodesAI";

  const handleClose = useCallback(() => {
    setQuery("");
    setSelectedIndex(0);
    onClose();
  }, [onClose]);

  useEffect(() => {
    if (!open) return;
    const frame = requestAnimationFrame(() => {
      inputRef.current?.focus();
    });
    const onWindowKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        handleClose();
      }
    };
    window.addEventListener("keydown", onWindowKeyDown, true);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("keydown", onWindowKeyDown, true);
    };
  }, [open, handleClose]);

  const persistTheme = async (next: ThemePreference, label: string) => {
    setTheme(next);
    updateProfileLocal({ theme_preference: next });
    toast({
      variant: "info",
      title: `Theme switched to ${label}`,
    });
    onClose();
    try {
      await fetch("/api/profile", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ theme_preference: next }),
      });
    } catch {
      // Non-blocking persistence
    }
  };

  const commands = useMemo<PaletteCommand[]>(() => {
    const nav = (path: string) => {
      router.push(path);
      onClose();
    };

    const items: PaletteCommand[] = [
      {
        id: "act-create-key",
        label: "Create API Key",
        group: "Actions",
        keywords: "mint secret sk_sutra key",
        hint: "Modal",
        icon: Plus,
        run: () => nav("/dashboard/keys?create=1"),
      },
      {
        id: "act-create-collection",
        label: "Create Collection",
        group: "Actions",
        keywords: "new vector collection index",
        hint: "Modal",
        icon: Layers,
        run: () => nav("/dashboard/collections?create=1"),
      },
      {
        id: "act-copy-ws",
        label: `Copy Workspace ID (${profile.tenant_namespace})`,
        group: "Actions",
        keywords: "copy workspace id slug namespace prefix",
        hint: "Clipboard",
        icon: Copy,
        run: () => {
          void navigator.clipboard.writeText(profile.tenant_namespace).then(() => {
            toast({
              variant: "success",
              title: "Workspace ID copied",
              description: profile.tenant_namespace,
            });
          });
          onClose();
        },
      },
      {
        id: "nav-overview",
        label: "Go to Overview",
        group: "Navigate",
        keywords: "home dashboard metrics usage",
        icon: LayoutDashboard,
        run: () => nav("/dashboard"),
      },
      {
        id: "nav-collections",
        label: "Go to Collections",
        group: "Navigate",
        keywords: "indexes vectors buckets",
        icon: Layers,
        run: () => nav("/dashboard/collections"),
      },
      {
        id: "nav-playground",
        label: "Go to Query Lab",
        group: "Navigate",
        keywords: "search test hybrid rrf time decay",
        icon: FlaskConical,
        run: () => nav("/dashboard/playground"),
      },
      {
        id: "nav-keys",
        label: "Go to API Keys",
        group: "Navigate",
        keywords: "tokens secrets credentials",
        icon: KeyRound,
        run: () => nav("/dashboard/keys"),
      },
      {
        id: "nav-integrations",
        label: "Go to Integrations & Skills",
        group: "Navigate",
        keywords: "python node langchain ollama mcp skill",
        icon: Blocks,
        run: () => nav("/dashboard/integrations"),
      },
      {
        id: "nav-docs",
        label: "Open Documentation",
        group: "Navigate",
        keywords: "guide api reference filters skill.md",
        icon: BookOpen,
        run: () => nav("/docs"),
      },
      {
        id: "nav-workspace",
        label: "Go to Workspace Settings",
        group: "Navigate",
        keywords: "rename region quotas slug",
        icon: Building2,
        run: () => nav("/dashboard/settings"),
      },
      {
        id: "nav-account",
        label: "Go to Account & 2FA Settings",
        group: "Navigate",
        keywords: "profile password email totp mfa github google",
        icon: UserCog,
        run: () => nav("/dashboard/account"),
      },
      {
        id: "nav-upgrade",
        label: "View Plans & Upgrade",
        group: "Navigate",
        keywords: "billing hobby pro scale quota",
        icon: Zap,
        run: () => nav("/dashboard/upgrade"),
      },
      {
        id: "theme-dark",
        label: "Switch Theme: Slate Dark",
        group: "Theme",
        keywords: "dark mode slate cyan",
        icon: Moon,
        run: () => void persistTheme("dark", "Slate Dark"),
      },
      {
        id: "theme-light",
        label: "Switch Theme: Crisp Light",
        group: "Theme",
        keywords: "light mode bright day",
        icon: Sun,
        run: () => void persistTheme("light", "Crisp Light"),
      },
      {
        id: "theme-system",
        label: "Switch Theme: System Default",
        group: "Theme",
        keywords: "system os auto theme",
        icon: Monitor,
        run: () => void persistTheme("system", "System"),
      },
    ];

    if (isOwnerAdmin) {
      items.splice(10, 0, {
        id: "nav-admin",
        label: "Go to Owner Admin Console",
        group: "Navigate",
        keywords: "cluster tenants r2 kill switch",
        icon: Shield,
        run: () => nav("/admin"),
      });
    }

    return items;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isOwnerAdmin, profile.tenant_namespace, router]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return commands;
    return commands.filter(
      (c) =>
        c.label.toLowerCase().includes(q) ||
        c.group.toLowerCase().includes(q) ||
        c.keywords.toLowerCase().includes(q),
    );
  }, [commands, query]);

  const boundedIndex = filtered.length === 0 ? 0 : Math.min(selectedIndex, filtered.length - 1);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-[80] flex items-start justify-center bg-[var(--dialog-backdrop)] px-4 pt-[12vh] backdrop-blur-xs"
      role="dialog"
      aria-modal="true"
      aria-label="Command palette"
      onClick={(e) => {
        if (e.target === e.currentTarget) {
          handleClose();
        }
      }}
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="w-full max-w-lg overflow-hidden rounded-2xl border border-[var(--line-strong)] bg-[var(--surface-1)] shadow-2xl shadow-black/60"
      >
        <div className="flex items-center gap-3 border-b border-[var(--line)] px-4 py-3">
          <Search className="h-4 w-4 shrink-0 text-[var(--brand)]" aria-hidden="true" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setSelectedIndex(0);
            }}
            onKeyDown={(e) => {
              if (e.key === "Escape") {
                e.preventDefault();
                e.stopPropagation();
                handleClose();
                return;
              }
              if (e.key === "ArrowDown" && filtered.length > 0) {
                e.preventDefault();
                setSelectedIndex((prev) => (prev + 1) % filtered.length);
                return;
              }
              if (e.key === "ArrowUp" && filtered.length > 0) {
                e.preventDefault();
                setSelectedIndex((prev) => (prev - 1 + filtered.length) % filtered.length);
                return;
              }
              if (e.key === "Enter" && filtered[boundedIndex]) {
                e.preventDefault();
                setQuery("");
                filtered[boundedIndex].run();
              }
            }}
            placeholder="Jump to page, copy Workspace ID, switch theme..."
            className="w-full bg-transparent text-sm text-[var(--text)] placeholder:text-[var(--text-tertiary)] focus:outline-none"
          />
          <button
            type="button"
            onClick={handleClose}
            aria-label="Close command palette"
            className="rounded-md border border-[var(--line)] bg-[var(--canvas)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-tertiary)] hover:border-[var(--brand)]/40 hover:text-[var(--text)] transition-colors cursor-pointer shrink-0"
          >
            ESC
          </button>
        </div>

        <div className="max-h-80 overflow-y-auto p-2">
          {filtered.length === 0 ? (
            <div className="py-8 text-center text-xs text-[var(--text-secondary)]">
              No matching commands for &ldquo;{query}&rdquo;
            </div>
          ) : (
            filtered.map((cmd, idx) => {
              const Icon = cmd.icon;
              const isSelected = idx === boundedIndex;
              return (
                <button
                  key={cmd.id}
                  type="button"
                  onMouseEnter={() => setSelectedIndex(idx)}
                  onClick={() => {
                    setQuery("");
                    cmd.run();
                  }}
                  className={`flex w-full items-center justify-between gap-3 rounded-xl px-3 py-2 text-left text-xs transition-colors cursor-pointer ${
                    isSelected
                      ? "bg-[var(--brand)]/12 text-[var(--brand)]"
                      : "text-[var(--text)] hover:bg-[var(--surface-2)]"
                  }`}
                >
                  <span className="flex items-center gap-2.5 min-w-0">
                    <Icon
                      className={`h-4 w-4 shrink-0 ${
                        isSelected ? "text-[var(--brand)]" : "text-[var(--text-tertiary)]"
                      }`}
                      aria-hidden="true"
                    />
                    <span className="truncate font-medium">{cmd.label}</span>
                  </span>
                  <span className="font-mono text-[10px] text-[var(--text-tertiary)] shrink-0">
                    {cmd.hint || cmd.group}
                  </span>
                </button>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}

// Keep unused Profile type reference cleanly avoided if not imported elsewhere
export type { Profile };
