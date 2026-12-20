"use client";

import { useEffect, useState, type FormEvent } from "react";
import { AlertTriangle, Check, CheckCircle2, Loader2, Zap } from "lucide-react";
import { useDashboard } from "@/components/DashboardContext";
import { PageHeader, StatusPill, SurfaceCard } from "@/components/ui";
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
      <PageHeader
        title="Plans & Upgrade"
        description={
          <>
            Scale your <code className="font-mono text-[var(--brand)]">{profile.tenant_namespace}</code>{" "}
            workspace beyond Hobby limits.
          </>
        }
      />

      {/* Plan Comparison */}
      <section aria-label="Tier comparison" className="grid grid-cols-1 gap-5 md:grid-cols-2">
        {/* Hobby */}
        <SurfaceCard className="p-6 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-lg font-semibold text-[var(--text)]">Hobby</h2>
              {profile.tier === "hobby" && <StatusPill tone="success">Current Plan</StatusPill>}
            </div>
            <div className="mt-3 flex items-baseline gap-1">
              <span className="font-mono-tabular text-3xl font-bold text-[var(--text)]">$0</span>
              <span className="text-xs text-[var(--text-tertiary)]">/ month</span>
            </div>
            <p className="mt-2 text-xs text-[var(--text-secondary)]">
              Built for prototypes, benchmarks, and personal AI agents.
            </p>

            <ul className="mt-6 space-y-2.5 text-xs text-[var(--text)]">
              <li className="flex items-center gap-2">
                <Check className="h-4 w-4 text-[var(--success)]" aria-hidden="true" />
                <span className="font-mono-tabular">50,000 documents</span>
              </li>
              <li className="flex items-center gap-2">
                <Check className="h-4 w-4 text-[var(--success)]" aria-hidden="true" />
                <span className="font-mono-tabular">3 prefixed collections</span>
              </li>
              <li className="flex items-center gap-2">
                <Check className="h-4 w-4 text-[var(--success)]" aria-hidden="true" />
                <span className="font-mono-tabular">10 QPS per API key (max 2 keys)</span>
              </li>
              <li className="flex items-center gap-2">
                <Check className="h-4 w-4 text-[var(--success)]" aria-hidden="true" />
                <span>BQ-HNSW, Time-Decay RRF &amp; Cloudflare R2 durability</span>
              </li>
            </ul>
          </div>
        </SurfaceCard>

        {/* Pro */}
        <article className="specular-top rounded-2xl border border-[var(--brand)]/45 bg-[var(--surface-1)] p-6 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Zap className="h-4 w-4 text-[var(--brand)]" aria-hidden="true" />
                <h2 className="text-lg font-semibold text-[var(--text)]">Pro</h2>
              </div>
              <StatusPill tone="brand">
                {profile.tier === "pro" ? "Current Plan" : "20× Capacity"}
              </StatusPill>
            </div>
            <div className="mt-3 flex items-baseline gap-1">
              <span className="font-mono-tabular text-3xl font-bold text-[var(--brand)]">$19</span>
              <span className="text-xs text-[var(--text-tertiary)]">/ month</span>
            </div>
            <p className="mt-2 text-xs text-[var(--text-secondary)]">
              Production capacity for multi-tenant RAG pipelines and live semantic apps.
            </p>

            <ul className="mt-6 space-y-2.5 text-xs text-[var(--text)]">
              <li className="flex items-center gap-2">
                <Check className="h-4 w-4 text-[var(--brand)]" aria-hidden="true" />
                <span className="font-mono-tabular">
                  <strong>1,000,000</strong> documents
                </span>
              </li>
              <li className="flex items-center gap-2">
                <Check className="h-4 w-4 text-[var(--brand)]" aria-hidden="true" />
                <span className="font-mono-tabular">
                  <strong>25</strong> prefixed collections
                </span>
              </li>
              <li className="flex items-center gap-2">
                <Check className="h-4 w-4 text-[var(--brand)]" aria-hidden="true" />
                <span className="font-mono-tabular">
                  <strong>50 QPS</strong> sustained throughput
                </span>
              </li>
              <li className="flex items-center gap-2">
                <Check className="h-4 w-4 text-[var(--brand)]" aria-hidden="true" />
                <span>Priority R2 snapshots &amp; higher active key quota</span>
              </li>
            </ul>
          </div>
        </article>
      </section>

      {/* Request Pro Access Form */}
      <SurfaceCard className="p-6">
        <h2 className="text-base font-semibold text-[var(--text)]">Request Pro Access</h2>
        <p className="mt-1 text-xs text-[var(--text-secondary)]">
          Share your workload dimensions and expected QPS; we will provision{" "}
          <code className="font-mono text-[var(--brand)]">{profile.tenant_namespace}</code> onto Pro
          limits.
        </p>

        <form onSubmit={handleSubmit} className="mt-4 space-y-4">
          <div>
            <label
              htmlFor="upgrade-use-case"
              className="block text-xs font-medium text-[var(--text)]"
            >
              Workload &amp; Use Case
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
              className="mt-1.5 w-full rounded-[10px] border border-[var(--line)] bg-[var(--canvas)] px-3 py-2 text-xs text-[var(--text)] placeholder:text-[var(--text-tertiary)] focus:border-[var(--brand)]"
            />
          </div>

          {submitError && (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-xl border border-[var(--danger)]/40 bg-[var(--danger)]/10 p-3 text-xs text-[var(--text)]"
            >
              <AlertTriangle
                className="h-4 w-4 shrink-0 text-[var(--danger)] mt-0.5"
                aria-hidden="true"
              />
              <span>{submitError}</span>
            </div>
          )}

          {submittedSuccess && (
            <div
              role="status"
              className="flex items-start gap-2 rounded-xl border border-[var(--success)]/40 bg-[var(--success)]/10 p-3 text-xs text-[var(--text)]"
            >
              <CheckCircle2
                className="h-4 w-4 shrink-0 text-[var(--success)] mt-0.5"
                aria-hidden="true"
              />
              <span>
                Pro upgrade request submitted! Your request has been recorded for{" "}
                <code className="font-mono text-[var(--brand)]">{profile.tenant_namespace}</code>.
              </span>
            </div>
          )}

          <button
            type="submit"
            disabled={submitting}
            className="btn-primary-brand inline-flex items-center gap-2 rounded-[10px] px-4 py-2.5 text-xs font-semibold transition-colors disabled:opacity-60 cursor-pointer"
          >
            {submitting && <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
            <span>{submitting ? "Submitting..." : "Request Pro Access"}</span>
          </button>
        </form>

        {priorRequests.length > 0 && (
          <div className="mt-6 border-t border-[var(--line)] pt-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-tertiary)]">
              Recent Requests
            </h3>
            <ul className="mt-2.5 space-y-2">
              {priorRequests.map((req) => (
                <li
                  key={req.id}
                  className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between rounded-xl border border-[var(--line)] bg-[var(--canvas)] px-3.5 py-2.5 text-xs"
                >
                  <span className="text-[var(--text)] truncate max-w-xl">{req.use_case}</span>
                  <div className="flex items-center gap-2 shrink-0 font-mono text-[11px]">
                    <StatusPill tone="brand" className="py-0 px-2 text-[10px]">
                      {req.status}
                    </StatusPill>
                    <span className="text-[var(--text-tertiary)]">
                      {new Date(req.created_at).toLocaleDateString()}
                    </span>
                  </div>
                </li>
              ))}
            </ul>
          </div>
        )}
      </SurfaceCard>
    </div>
  );
}
