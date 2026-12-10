"use client";

import { useState, type FormEvent } from "react";
import Link from "next/link";
import { Building2, CheckCircle2, Loader2, ShieldCheck, Zap } from "lucide-react";
import { CopyButton } from "@/components/CopyButton";
import { useDashboard } from "@/components/DashboardContext";
import { useToast } from "@/components/ToastProvider";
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
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-[#FAFAFA]">
          Workspace Settings
        </h1>
        <p className="mt-1 text-sm text-[#A1A1AA]">
          Configure your workspace display identity, inspect your immutable Workspace ID, and check
          regional capacity quotas.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <form
          onSubmit={handleSave}
          className="lg:col-span-7 rounded-lg border border-[#27272A] bg-[#111114] p-6 space-y-5"
        >
          <div className="flex items-center gap-2 text-sm font-semibold text-[#FAFAFA]">
            <Building2 className="h-4 w-4 text-[#F59E0B]" aria-hidden="true" />
            <h2>General Workspace Details</h2>
          </div>

          <div>
            <label htmlFor="ws-name-input" className="block text-xs font-medium text-[#A1A1AA]">
              Workspace Name
            </label>
            <input
              id="ws-name-input"
              type="text"
              required
              maxLength={64}
              value={workspaceName}
              onChange={(e) => setWorkspaceName(e.target.value)}
              className="mt-1.5 w-full rounded-md border border-[#27272A] bg-[#09090B] px-3 py-2 text-sm text-[#FAFAFA]"
            />
          </div>

          <div>
            <span className="block text-xs font-medium text-[#A1A1AA]">Primary Use Case</span>
            <div className="mt-1.5 grid grid-cols-2 gap-2">
              {USE_CASES.map((item) => (
                <button
                  key={item}
                  type="button"
                  onClick={() => setUseCase(item)}
                  className={`rounded-md border px-3 py-2 text-xs font-medium transition-colors cursor-pointer ${
                    useCase === item
                      ? "border-[#F59E0B] bg-[#F59E0B]/15 text-[#F59E0B]"
                      : "border-[#27272A] bg-[#09090B] text-[#A1A1AA] hover:text-[#FAFAFA]"
                  }`}
                >
                  {item}
                </button>
              ))}
            </div>
          </div>

          <div>
            <span className="block text-xs font-medium text-[#A1A1AA]">
              Workspace ID (Immutable Prefix)
            </span>
            <div className="mt-1.5 flex items-center justify-between gap-2 rounded-md border border-[#27272A] bg-[#09090B] px-3 py-2">
              <code className="font-mono text-xs text-[#F59E0B]">
                {profile.tenant_namespace}
              </code>
              <CopyButton value={profile.tenant_namespace} ariaLabel="Copy Workspace ID" />
            </div>
            <p className="mt-1.5 text-[11px] text-[#A1A1AA]">
              All collections under this workspace begin with{" "}
              <code className="font-mono text-[#FAFAFA]">{profile.tenant_namespace}_</code>.
            </p>
          </div>

          <div className="flex justify-end border-t border-[#27272A] pt-4">
            <button
              type="submit"
              disabled={saving}
              className="inline-flex items-center gap-2 rounded-md bg-[#F59E0B] px-4 py-2 text-xs font-semibold text-[#09090B] hover:bg-[#D97706] disabled:opacity-60 cursor-pointer"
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
          <div className="rounded-lg border border-[#27272A] bg-[#111114] p-6 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-[#FAFAFA]">Plan & Region</h2>
              <span className="rounded border border-[#F59E0B]/40 bg-[#F59E0B]/15 px-2 py-0.5 font-mono text-[11px] font-semibold uppercase text-[#F59E0B]">
                {profile.tier}
              </span>
            </div>

            <dl className="divide-y divide-[#27272A] text-xs">
              <div className="flex items-center justify-between py-2.5">
                <dt className="text-[#A1A1AA]">Control-Plane Region</dt>
                <dd className="font-mono text-[#FAFAFA]">Mumbai · ap-south-1</dd>
              </div>
              <div className="flex items-center justify-between py-2.5">
                <dt className="text-[#A1A1AA]">Max Documents</dt>
                <dd className="font-mono-tabular text-[#FAFAFA]">
                  {profile.max_docs.toLocaleString()}
                </dd>
              </div>
              <div className="flex items-center justify-between py-2.5">
                <dt className="text-[#A1A1AA]">Max Collections</dt>
                <dd className="font-mono-tabular text-[#FAFAFA]">
                  {profile.max_collections}
                </dd>
              </div>
              <div className="flex items-center justify-between py-2.5">
                <dt className="text-[#A1A1AA]">Rate Limit (per Key)</dt>
                <dd className="font-mono-tabular text-[#FAFAFA]">{profile.max_qps} QPS</dd>
              </div>
            </dl>

            <Link
              href="/dashboard/upgrade"
              className="inline-flex w-full items-center justify-center gap-1.5 rounded-md border border-[#F59E0B]/40 bg-[#F59E0B]/10 px-4 py-2 text-xs font-semibold text-[#F59E0B] hover:bg-[#F59E0B] hover:text-[#09090B] transition-colors"
            >
              <Zap className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Upgrade Tier Limits</span>
            </Link>
          </div>

          <div className="rounded-lg border border-[#27272A] bg-[#111114] p-5 text-xs text-[#A1A1AA] space-y-2">
            <div className="flex items-center gap-2 font-medium text-[#FAFAFA]">
              <ShieldCheck className="h-4 w-4 text-[#22C55E]" aria-hidden="true" />
              <span>Prefix Isolation Guarantee</span>
            </div>
            <p className="leading-relaxed">
              Your Workspace ID cannot be mutated once onboarding finishes or API keys are
              minted, ensuring cross-tenant boundary isolation across SutraDB Server and Cloudflare
              R2.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
