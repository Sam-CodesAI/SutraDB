"use client";

import { useState, type FormEvent } from "react";
import Link from "next/link";
import { Building2, CheckCircle2, Loader2, ShieldCheck, Zap } from "lucide-react";
import { CopyButton } from "@/components/CopyButton";
import { useDashboard } from "@/components/DashboardContext";
import { useToast } from "@/components/ToastProvider";
import { PageHeader, StatusPill, SurfaceCard } from "@/components/ui";
import type { Profile } from "@/lib/types";

const USE_CASES = [
  "AI Agent Memory",
  "Hybrid RAG",
  "E-commerce",
  "Personal",
] as const;

export function WorkspaceSettingsClient() {
  const { profile, updateProfileLocal } = useDashboard();
  const { toast } = useToast();

  const [workspaceName, setWorkspaceName] = useState(
    profile.workspace_name || "Personal Workspace",
  );
  const [useCase, setUseCase] = useState(profile.use_case || "AI Agent Memory");
  const [saving, setSaving] = useState(false);

  const handleSave = async (e: FormEvent) => {
    e.preventDefault();
    if (!workspaceName.trim()) {
      toast({ variant: "error", title: "Workspace name is required." });
      return;
    }

    setSaving(true);
    try {
      const res = await fetch("/api/profile", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          workspace_name: workspaceName.trim(),
          use_case: useCase,
        }),
      });
      const data = (await res.json()) as { profile?: Profile; error?: string };
      if (!res.ok || !data.profile) {
        toast({
          variant: "error",
          title: "Failed to update workspace",
          description: data.error || `HTTP ${res.status}`,
        });
        return;
      }
      updateProfileLocal(data.profile);
      toast({
        variant: "success",
        title: "Workspace updated",
        description: `Renamed to ${data.profile.workspace_name}`,
      });
    } catch (err) {
      toast({
        variant: "error",
        title: "Update failed",
        description: err instanceof Error ? err.message : "Network error",
      });
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="Workspace Settings"
        description="Configure your workspace display identity, inspect your immutable Workspace ID, and check regional capacity quotas."
      />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <form
          onSubmit={handleSave}
          className="lg:col-span-7 rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] p-6 space-y-5"
        >
          <div className="flex items-center gap-2 text-sm font-semibold text-[var(--text)]">
            <Building2 className="h-4 w-4 text-[var(--brand)]" aria-hidden="true" />
            <h2>General Workspace Details</h2>
          </div>

          <div>
            <label
              htmlFor="ws-name-input"
              className="block text-xs font-medium text-[var(--text-secondary)]"
            >
              Workspace Name
            </label>
            <input
              id="ws-name-input"
              type="text"
              required
              maxLength={64}
              value={workspaceName}
              onChange={(e) => setWorkspaceName(e.target.value)}
              className="mt-1.5 w-full rounded-[10px] border border-[var(--line)] bg-[var(--canvas)] px-3 py-2 text-sm text-[var(--text)] focus:border-[var(--brand)]"
            />
          </div>

          <div>
            <span className="block text-xs font-medium text-[var(--text-secondary)]">
              Primary Use Case
            </span>
            <div className="mt-1.5 grid grid-cols-2 gap-2">
              {USE_CASES.map((item) => (
                <button
                  key={item}
                  type="button"
                  onClick={() => setUseCase(item)}
                  className={`rounded-[10px] border px-3 py-2 text-xs font-medium transition-colors cursor-pointer ${
                    useCase === item
                      ? "border-[var(--brand)]/55 bg-[var(--brand)]/12 text-[var(--brand)]"
                      : "border-[var(--line)] bg-[var(--canvas)] text-[var(--text-secondary)] hover:text-[var(--text)]"
                  }`}
                >
                  {item}
                </button>
              ))}
            </div>
          </div>

          <div>
            <span className="block text-xs font-medium text-[var(--text-secondary)]">
              Workspace ID (Immutable Prefix)
            </span>
            <div className="mt-1.5 flex items-center justify-between gap-2 rounded-[10px] border border-[var(--line)] bg-[var(--canvas)] px-3 py-2">
              <code className="truncate font-mono text-xs text-[var(--brand)]">
                {profile.tenant_namespace}
              </code>
              <CopyButton value={profile.tenant_namespace} ariaLabel="Copy Workspace ID" />
            </div>
            <p className="mt-1.5 text-[11px] text-[var(--text-tertiary)]">
              All collections under this workspace begin with{" "}
              <code className="font-mono text-[var(--text)]">{profile.tenant_namespace}_</code>.
            </p>
          </div>

          <div className="flex justify-end border-t border-[var(--line)] pt-4">
            <button
              type="submit"
              disabled={saving}
              className="btn-primary-brand inline-flex items-center gap-2 rounded-[10px] px-4 py-2 text-xs font-semibold disabled:opacity-60 cursor-pointer"
            >
              {saving ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
              ) : (
                <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              <span>{saving ? "Saving..." : "Save Workspace"}</span>
            </button>
          </div>
        </form>

        <div className="lg:col-span-5 space-y-5">
          <SurfaceCard className="p-6 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-[var(--text)]">Plan &amp; Region</h2>
              <StatusPill tone="brand" className="uppercase">
                {profile.tier}
              </StatusPill>
            </div>

            <dl className="divide-y divide-[var(--line)] text-xs">
              <div className="flex items-center justify-between py-2.5">
                <dt className="text-[var(--text-secondary)]">Control-Plane Region</dt>
                <dd className="font-mono text-[var(--text)]">Mumbai · ap-south-1</dd>
              </div>
              <div className="flex items-center justify-between py-2.5">
                <dt className="text-[var(--text-secondary)]">Max Documents</dt>
                <dd className="font-mono-tabular text-[var(--text)]">
                  {profile.max_docs.toLocaleString()}
                </dd>
              </div>
              <div className="flex items-center justify-between py-2.5">
                <dt className="text-[var(--text-secondary)]">Max Collections</dt>
                <dd className="font-mono-tabular text-[var(--text)]">{profile.max_collections}</dd>
              </div>
              <div className="flex items-center justify-between py-2.5">
                <dt className="text-[var(--text-secondary)]">Rate Limit (per Key)</dt>
                <dd className="font-mono-tabular text-[var(--text)]">{profile.max_qps} QPS</dd>
              </div>
            </dl>

            <Link
              href="/dashboard/upgrade"
              className="inline-flex w-full items-center justify-center gap-1.5 rounded-[10px] border border-[var(--brand)]/40 bg-[var(--brand)]/10 px-4 py-2 text-xs font-semibold text-[var(--brand)] hover:bg-[var(--brand)] hover:text-[#041418] transition-colors"
            >
              <Zap className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Upgrade Tier Limits</span>
            </Link>
          </SurfaceCard>

          <SurfaceCard className="p-5 text-xs text-[var(--text-secondary)] space-y-2">
            <div className="flex items-center gap-2 font-medium text-[var(--text)]">
              <ShieldCheck className="h-4 w-4 text-[var(--success)]" aria-hidden="true" />
              <span>Prefix Isolation Guarantee</span>
            </div>
            <p className="leading-relaxed">
              Your Workspace ID cannot be mutated once onboarding finishes or API keys are minted,
              ensuring cross-tenant boundary isolation across SutraDB Server and Cloudflare R2.
            </p>
          </SurfaceCard>
        </div>
      </div>
    </div>
  );
}
