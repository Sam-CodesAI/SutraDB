"use client";

import { useEffect, useState, type FormEvent } from "react";
import { AlertTriangle, Check, CheckCircle2, Loader2, Zap } from "lucide-react";
import { useDashboard } from "@/components/DashboardContext";
import type { UpgradeRequestRow } from "@/lib/types";

export function UpgradeClient() {
  const { profile } = useDashboard();
  const [useCase, setUseCase] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [submittedSuccess, setSubmittedSuccess] = useState(false);
  const [priorRequests, setPriorRequests] = useState<UpgradeRequestRow[]>([]);

  useEffect(() => {
    let active = true;
    const loadRequests = async () => {
      try {
        const res = await fetch("/api/upgrade", { method: "GET", cache: "no-store" });
        if (!res.ok) return;
        const data = (await res.json()) as { requests?: UpgradeRequestRow[] };
        if (active && Array.isArray(data.requests)) {
          setPriorRequests(data.requests);
        }
      } catch {
        // Non-critical list
      }
    };
    void loadRequests();
    return () => {
      active = false;
    };
  }, []);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setSubmitError(null);
    setSubmittedSuccess(false);

    try {
      const res = await fetch("/api/upgrade", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target_tier: "pro", use_case: useCase }),
      });
      const data = (await res.json()) as {
        request?: UpgradeRequestRow;
        error?: string;
      };
      if (!res.ok || !data.request) {
        setSubmitError(
          data.error || `Failed to submit Pro access request (HTTP ${res.status})`,
        );
        return;
      }
      setPriorRequests((prev) => [data.request!, ...prev]);
      setUseCase("");
      setSubmittedSuccess(true);
    } catch (err) {
      setSubmitError(
        err instanceof Error ? err.message : "Failed to submit Pro upgrade request.",
      );
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-[#FAFAFA]">
          Plans & Upgrade
        </h1>
        <p className="mt-1 text-sm text-[#A1A1AA]">
          Scale your <code className="font-mono text-[#F59E0B]">{profile.tenant_namespace}</code>{" "}
          workspace beyond Hobby limits.
        </p>
      </div>

      {/* Plan Comparison */}
      <section aria-label="Tier comparison" className="grid grid-cols-1 gap-5 md:grid-cols-2">
        {/* Hobby */}
        <article className="rounded-lg border border-[#27272A] bg-[#111114] p-6 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between">
              <h2 className="text-lg font-semibold text-[#FAFAFA]">Hobby</h2>
              {profile.tier === "hobby" && (
                <span className="rounded border border-[#22C55E]/40 bg-[#22C55E]/10 px-2 py-0.5 font-mono text-[11px] font-semibold text-[#22C55E]">
                  Current Plan
                </span>
              )}
            </div>
            <div className="mt-3 flex items-baseline gap-1">
              <span className="font-mono-tabular text-3xl font-bold text-[#FAFAFA]">
                $0
              </span>
              <span className="text-xs text-[#A1A1AA]">/ month</span>
            </div>
            <p className="mt-2 text-xs text-[#A1A1AA]">
              Built for prototypes, benchmarks, and personal AI agents.
            </p>

            <ul className="mt-6 space-y-2.5 text-xs text-[#FAFAFA]">
              <li className="flex items-center gap-2">
                <Check className="h-4 w-4 text-[#22C55E]" aria-hidden="true" />
                <span className="font-mono-tabular">50,000 documents</span>
              </li>
              <li className="flex items-center gap-2">
                <Check className="h-4 w-4 text-[#22C55E]" aria-hidden="true" />
                <span className="font-mono-tabular">3 prefixed collections</span>
              </li>
              <li className="flex items-center gap-2">
                <Check className="h-4 w-4 text-[#22C55E]" aria-hidden="true" />
                <span className="font-mono-tabular">10 QPS per API key (max 2 keys)</span>
              </li>
              <li className="flex items-center gap-2">
                <Check className="h-4 w-4 text-[#22C55E]" aria-hidden="true" />
                <span>BQ-HNSW, Time-Decay RRF & Cloudflare R2 durability</span>
              </li>
            </ul>
          </div>
        </article>

        {/* Pro */}
        <article className="rounded-lg border border-[#F59E0B]/50 bg-[#111114] p-6 flex flex-col justify-between relative overflow-hidden">
          <div>
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Zap className="h-4 w-4 text-[#F59E0B]" aria-hidden="true" />
                <h2 className="text-lg font-semibold text-[#FAFAFA]">Pro</h2>
              </div>
              <span className="rounded border border-[#F59E0B]/40 bg-[#F59E0B]/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-[#F59E0B]">
                {profile.tier === "pro" ? "Current Plan" : "20× Capacity"}
              </span>
            </div>
            <div className="mt-3 flex items-baseline gap-1">
              <span className="font-mono-tabular text-3xl font-bold text-[#F59E0B]">
                $19
              </span>
              <span className="text-xs text-[#A1A1AA]">/ month</span>
            </div>
            <p className="mt-2 text-xs text-[#A1A1AA]">
              Production capacity for multi-tenant RAG pipelines and live semantic apps.
            </p>

            <ul className="mt-6 space-y-2.5 text-xs text-[#FAFAFA]">
              <li className="flex items-center gap-2">
                <Check className="h-4 w-4 text-[#F59E0B]" aria-hidden="true" />
                <span className="font-mono-tabular">
                  <strong>1,000,000</strong> documents
                </span>
              </li>
              <li className="flex items-center gap-2">
                <Check className="h-4 w-4 text-[#F59E0B]" aria-hidden="true" />
                <span className="font-mono-tabular">
                  <strong>25</strong> prefixed collections
                </span>
              </li>
              <li className="flex items-center gap-2">
                <Check className="h-4 w-4 text-[#F59E0B]" aria-hidden="true" />
                <span className="font-mono-tabular">
                  <strong>50 QPS</strong> sustained throughput
                </span>
              </li>
              <li className="flex items-center gap-2">
                <Check className="h-4 w-4 text-[#F59E0B]" aria-hidden="true" />
                <span>Priority R2 snapshots & higher active key quota</span>
              </li>
            </ul>
          </div>
        </article>
      </section>

      {/* Request Pro Access Form */}
      <section className="rounded-lg border border-[#27272A] bg-[#111114] p-6">
        <h2 className="text-base font-semibold text-[#FAFAFA]">Request Pro Access</h2>
        <p className="mt-1 text-xs text-[#A1A1AA]">
          Share your workload dimensions and expected QPS; we will provision{" "}
          <code className="font-mono text-[#F59E0B]">{profile.tenant_namespace}</code>{" "}
          onto Pro limits.
        </p>

        <form onSubmit={handleSubmit} className="mt-4 space-y-4">
          <div>
            <label
              htmlFor="upgrade-use-case"
              className="block text-xs font-medium text-[#FAFAFA]"
            >
              Workload & Use Case
            </label>
            <textarea
              id="upgrade-use-case"
              rows={4}
              required
              minLength={10}
              maxLength={2000}
              value={useCase}
              onChange={(e) => setUseCase(e.target.value)}
              placeholder="e.g. Multi-tenant code search across ~400K chunks (384d embeddings + BM25), ~25 peak QPS."
              className="mt-1.5 w-full rounded-md border border-[#27272A] bg-[#09090B] px-3 py-2 text-xs text-[#FAFAFA] placeholder:text-[#52525B]"
            />
          </div>

          {submitError && (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-md border border-[#EF4444]/40 bg-[#EF4444]/10 p-3 text-xs text-[#FCA5A5]"
            >
              <AlertTriangle className="h-4 w-4 shrink-0 text-[#EF4444] mt-0.5" aria-hidden="true" />
              <span>{submitError}</span>
            </div>
          )}

          {submittedSuccess && (
            <div
              role="status"
              className="flex items-start gap-2 rounded-md border border-[#22C55E]/40 bg-[#22C55E]/10 p-3 text-xs text-[#86EFAC]"
            >
              <CheckCircle2 className="h-4 w-4 shrink-0 text-[#22C55E] mt-0.5" aria-hidden="true" />
              <span>
                Pro upgrade request submitted! Your request has been recorded for{" "}
                <code className="font-mono text-[#FAFAFA]">{profile.tenant_namespace}</code>.
              </span>
            </div>
          )}

          <button
            type="submit"
            disabled={submitting}
            className="inline-flex items-center gap-2 rounded-md bg-[#F59E0B] px-4 py-2.5 text-xs font-semibold text-[#09090B] transition-colors hover:bg-[#D97706] disabled:opacity-60 cursor-pointer"
          >
            {submitting && <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
            <span>{submitting ? "Submitting..." : "Request Pro Access"}</span>
          </button>
        </form>

        {priorRequests.length > 0 && (
          <div className="mt-6 border-t border-[#27272A] pt-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[#A1A1AA]">
              Recent Requests
            </h3>
            <ul className="mt-2.5 space-y-2">
              {priorRequests.map((req) => (
                <li
                  key={req.id}
                  className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between rounded border border-[#27272A] bg-[#09090B] px-3.5 py-2.5 text-xs"
                >
                  <span className="text-[#FAFAFA] truncate max-w-xl">{req.use_case}</span>
                  <div className="flex items-center gap-2 shrink-0 font-mono text-[11px]">
                    <span className="rounded border border-[#F59E0B]/40 bg-[#F59E0B]/10 px-1.5 py-0.5 text-[#F59E0B]">
                      {req.status}
                    </span>
                    <span className="text-[#A1A1AA]">
                      {new Date(req.created_at).toLocaleDateString()}
                    </span>
                  </div>
                </li>
              ))}
            </ul>
          </div>
        )}
      </section>
    </div>
  );
}
