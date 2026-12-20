"use client";

import { useCallback, useState, type KeyboardEvent } from "react";
import Link from "next/link";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Circle,
  Clock,
  Database,
  HardDrive,
  RefreshCw,
  Terminal,
} from "lucide-react";
import { CopyButton } from "@/components/CopyButton";
import { useDashboard } from "@/components/DashboardContext";
import { PageHeader, SkeletonMetricRow, SurfaceCard } from "@/components/ui";

type QuickstartTab = "python" | "node" | "curl";

function QuotaProgressBar({
  label,
  current,
  limit,
  unit,
}: {
  label: string;
  current: number;
  limit: number;
  unit: string;
}) {
  const safeLimit = Math.max(limit, 1);
  const pct = Math.min(100, Math.round((current / safeLimit) * 1000) / 10);
  const isDanger = pct >= 90;

  return (
    <SurfaceCard hover className="p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-sm font-medium text-[var(--text)]">{label}</span>
        <span
          className={`font-mono-tabular text-xs font-semibold ${
            isDanger ? "text-[var(--danger)]" : "text-[var(--text-secondary)]"
          }`}
        >
          {current.toLocaleString()} / {limit.toLocaleString()} {unit} ({pct}%)
        </span>
      </div>
      <div
        className="mt-3 h-2 w-full overflow-hidden rounded-full border border-[var(--line)] bg-[var(--canvas)]"
        role="progressbar"
        aria-label={label}
        aria-valuenow={current}
        aria-valuemin={0}
        aria-valuemax={safeLimit}
      >
        <div
          className={`h-full transition-all duration-300 ${
            isDanger ? "bg-[var(--danger)]" : "bg-[var(--brand)]"
          }`}
          style={{ width: `${Math.max(pct, current > 0 ? 2 : 0)}%` }}
        />
      </div>
      {isDanger && (
        <p className="mt-2 flex items-center gap-1.5 text-xs text-[var(--danger)]">
          <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
          <span>
            Approaching tier limit.{" "}
            <Link href="/dashboard/upgrade" className="underline hover:opacity-80">
              Upgrade to Pro
            </Link>
          </span>
        </p>
      )}
    </SurfaceCard>
  );
}

function OverviewSkeleton() {
  return (
    <div className="space-y-6" aria-label="Loading dashboard metrics">
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="h-24 rounded-2xl border border-[var(--line)] skeleton-shimmer" />
        <div className="h-24 rounded-2xl border border-[var(--line)] skeleton-shimmer" />
      </div>
      <SkeletonMetricRow count={3} />
      <div className="h-64 rounded-2xl border border-[var(--line)] skeleton-shimmer" />
    </div>
  );
}

export function OverviewClient() {
  const { profile, sutraPublicUrl, usageData, usageLoading, usageError, refreshUsage } =
    useDashboard();
  const [activeTab, setActiveTab] = useState<QuickstartTab>("python");

  const sampleCollection = `${profile.tenant_namespace}_docs`;

  const snippets: Record<QuickstartTab, string> = {
    python: `from sutradb import SutraClient

db = SutraClient("${sutraPublicUrl}", api_key="sk_sutra_your_key")
db.create_collection("${sampleCollection}", dimension=4, metric="cosine")
db.insert("${sampleCollection}", [
    {"id": "d1", "vector": [0.92, 0.08, 0.0, 0.0], "text": "Rust BQ-HNSW hybrid search"},
    {"id": "d2", "vector": [0.10, 0.90, 0.0, 0.0], "text": "Cloudflare R2 WAL snapshot sync"},
])
hits = db.query("${sampleCollection}", vector=[0.92, 0.08, 0.0, 0.0], text="hybrid search", top_k=5)`,

    node: `import { SutraClient } from "sutradb-core";

const db = new SutraClient({ baseUrl: "${sutraPublicUrl}", apiKey: "sk_sutra_your_key" });
await db.createCollection("${sampleCollection}", 4, { metric: "cosine" });
await db.insert("${sampleCollection}", [
  { id: "d1", vector: [0.92, 0.08, 0.0, 0.0], text: "Rust BQ-HNSW hybrid search" },
  { id: "d2", vector: [0.10, 0.90, 0.0, 0.0], text: "Cloudflare R2 WAL snapshot sync" },
]);
const hits = await db.query("${sampleCollection}", { vector: [0.92, 0.08, 0.0, 0.0], text: "hybrid search", topK: 5 });`,

    curl: `# 1. Create collection
curl -sS -X POST "${sutraPublicUrl}/collections" \\
  -H "Authorization: Bearer sk_sutra_your_key" -H "Content-Type: application/json" \\
  -d '{"name":"${sampleCollection}","dimension":4,"metric":"cosine","enable_wal":true}'

# 2. Insert 2 documents
curl -sS -X POST "${sutraPublicUrl}/collections/${sampleCollection}/insert" \\
  -H "Authorization: Bearer sk_sutra_your_key" -H "Content-Type: application/json" \\
  -d '{"documents":[{"id":"d1","vector":[0.92,0.08,0,0],"text":"Rust BQ-HNSW hybrid search"},{"id":"d2","vector":[0.1,0.9,0,0],"text":"Cloudflare R2 WAL snapshot sync"}]}'

# 3. Hybrid query
curl -sS -X POST "${sutraPublicUrl}/collections/${sampleCollection}/query" \\
  -H "Authorization: Bearer sk_sutra_your_key" -H "Content-Type: application/json" \\
  -d '{"vector":[0.92,0.08,0,0],"text":"hybrid search","top_k":5,"hybrid":true}'`,
  };

  const tabs: Array<{ id: QuickstartTab; label: string }> = [
    { id: "python", label: "Python" },
    { id: "node", label: "Node.js" },
    { id: "curl", label: "cURL" },
  ];

  const onTabKeyDown = useCallback(
    (e: KeyboardEvent<HTMLButtonElement>, currentIdx: number) => {
      if (e.key === "ArrowRight") {
        e.preventDefault();
        setActiveTab(tabs[(currentIdx + 1) % tabs.length].id);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        setActiveTab(tabs[(currentIdx - 1 + tabs.length) % tabs.length].id);
      }
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  );

  const docsCount = usageData?.usage.docs ?? 0;
  const colCount = usageData?.usage.collections ?? 0;
  const maxDocs = usageData?.profile.max_docs ?? profile.max_docs;
  const maxCols = usageData?.profile.max_collections ?? profile.max_collections;
  const maxQps = usageData?.profile.max_qps ?? profile.max_qps;
  const diskMb = ((usageData?.usage.disk_bytes ?? 0) / (1024 * 1024)).toFixed(2);
  const queriesTotal = usageData?.usage.queries_total ?? 0;
  const activeKeysCount = usageData?.active_keys_count ?? 0;
  const r2Collections = usageData?.r2_collections ?? [];
  const latestR2Lsn = r2Collections.reduce(
    (max, item) => Math.max(max, item.r2_synced_lsn),
    0,
  );

  const onboardingSteps = [
    {
      label: "Mint your first API key",
      done: activeKeysCount >= 1,
      href: "/dashboard/keys?create=1",
      cta: "Mint API Key",
    },
    {
      label: "Copy MCP JSON (Claude / Cursor)",
      done: activeKeysCount >= 1 && (colCount >= 1 || queriesTotal >= 1),
      href: "/dashboard/integrations",
      cta: "Copy MCP JSON",
    },
    {
      label: "Run your first hybrid query",
      done: queriesTotal >= 1,
      href: "/dashboard/playground",
      cta: "Open Query Lab",
    },
  ];
  const completedSteps = onboardingSteps.filter((s) => s.done).length;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Overview"
        description={
          <>
            Quota utilization, Cloudflare R2 durability, and SDK setup for{" "}
            <code className="font-mono text-[var(--brand)]">{profile.tenant_namespace}</code>.
          </>
        }
        actions={
          <>
            <button
              type="button"
              onClick={() => void refreshUsage()}
              disabled={usageLoading}
              className="inline-flex items-center gap-1.5 rounded-[10px] border border-[var(--line)] bg-[var(--surface-1)] px-3 py-1.5 text-xs font-medium text-[var(--text)] hover:border-[var(--line-strong)] hover:bg-[var(--surface-2)] disabled:opacity-50 whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${usageLoading ? "animate-spin text-[var(--brand)]" : "text-[var(--text-tertiary)]"}`}
                aria-hidden="true"
              />
              <span>Refresh</span>
            </button>
            <Link
              href="/dashboard/keys"
              className="btn-primary-brand inline-flex items-center rounded-[10px] px-3.5 py-1.5 text-xs font-semibold transition-colors whitespace-nowrap shrink-0"
            >
              Manage Keys
            </Link>
          </>
        }
      />

      {usageError && (
        <div
          role="status"
          className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[var(--warning)]/40 bg-[var(--warning)]/10 p-4 text-xs text-[var(--text)]"
        >
          <div className="flex items-start gap-2.5">
            <Clock className="h-4 w-4 shrink-0 text-[var(--warning)] mt-0.5" aria-hidden="true" />
            <span>{usageError}</span>
          </div>
          <button
            type="button"
            onClick={() => void refreshUsage()}
            className="shrink-0 rounded-lg border border-[var(--warning)]/45 px-2.5 py-1 font-medium text-[var(--warning)] hover:bg-[var(--warning)]/15 cursor-pointer"
          >
            Refresh
          </button>
        </div>
      )}

      {usageData && !usageData.engine_online && (
        <div
          role="status"
          className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[var(--warning)]/40 bg-[var(--warning)]/10 px-4 py-3 text-xs text-[var(--text)]"
        >
          <div className="flex items-start gap-2.5">
            <Clock className="h-4 w-4 shrink-0 text-[var(--warning)] mt-0.5" aria-hidden="true" />
            <span>
              <strong className="text-[var(--warning)]">Engine Standby:</strong>{" "}
              {usageData.engine_standby && !usageData.engine_error
                ? "Connect your SutraDB VPS (`SUTRADB_ADMIN_KEY`) in Vercel to unlock live tenant metrics and R2 sync telemetry."
                : `SutraDB engine is currently unreachable (${usageData.engine_error || "standby"}). Metrics will sync once connected.`}
            </span>
          </div>
          <button
            type="button"
            onClick={() => void refreshUsage()}
            disabled={usageLoading}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--warning)]/45 bg-[var(--canvas)]/60 px-2.5 py-1 text-xs font-medium text-[var(--warning)] hover:bg-[var(--warning)]/15 cursor-pointer"
          >
            <RefreshCw
              className={`h-3 w-3 ${usageLoading ? "animate-spin" : ""}`}
              aria-hidden="true"
            />
            <span>Refresh</span>
          </button>
        </div>
      )}

      {usageLoading && !usageData ? (
        <OverviewSkeleton />
      ) : (
        <>
          {/* Quota Progress Bars */}
          <section aria-label="Tenant quotas" className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <QuotaProgressBar
              label="Documents Quota"
              current={docsCount}
              limit={maxDocs}
              unit="docs"
            />
            <QuotaProgressBar
              label="Collections Quota"
              current={colCount}
              limit={maxCols}
              unit="collections"
            />
          </section>

          {/* KPI Cards */}
          <section aria-label="Usage KPIs" className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            <SurfaceCard hover className="p-5">
              <div className="flex items-center justify-between text-xs text-[var(--text-secondary)]">
                <span>Queries Executed</span>
                <Activity className="h-4 w-4 text-[var(--brand)]" aria-hidden="true" />
              </div>
              <div className="mt-2 font-mono-tabular text-2xl font-semibold text-[var(--text)]">
                {queriesTotal.toLocaleString()}
              </div>
              <p className="mt-1 font-mono-tabular text-xs text-[var(--text-tertiary)]">
                Rate cap: {maxQps} QPS / key
              </p>
            </SurfaceCard>

            <SurfaceCard hover className="p-5">
              <div className="flex items-center justify-between text-xs text-[var(--text-secondary)]">
                <span>Storage Used</span>
                <Database className="h-4 w-4 text-[var(--brand)]" aria-hidden="true" />
              </div>
              <div className="mt-2 font-mono-tabular text-2xl font-semibold text-[var(--text)]">
                {diskMb}{" "}
                <span className="text-sm font-normal text-[var(--text-tertiary)]">MB</span>
              </div>
              <p className="mt-1 font-mono-tabular text-xs text-[var(--text-tertiary)]">
                Resident in RAM: {usageData?.usage.resident_collections ?? 0} / {colCount}
              </p>
            </SurfaceCard>

            <SurfaceCard hover className="p-5">
              <div className="flex items-center justify-between text-xs text-[var(--text-secondary)]">
                <span>R2 Sync Status</span>
                <HardDrive
                  className={`h-4 w-4 ${
                    usageData?.engine_online && usageData.r2_enabled
                      ? "text-[var(--success)]"
                      : "text-[var(--warning)]"
                  }`}
                  aria-hidden="true"
                />
              </div>
              <div className="mt-2 flex items-center gap-2 font-mono-tabular text-lg font-semibold text-[var(--text)]">
                <span
                  className={`h-2.5 w-2.5 rounded-full ${
                    usageData?.engine_online && usageData.r2_enabled
                      ? "bg-[var(--success)]"
                      : "bg-[var(--warning)]"
                  }`}
                  aria-hidden="true"
                />
                <span>
                  {!usageData?.engine_online
                    ? "Pending"
                    : usageData.r2_enabled
                      ? "Synced"
                      : "Local Only"}
                </span>
              </div>
              <p className="mt-1 font-mono-tabular text-xs text-[var(--text-tertiary)]">
                {r2Collections.length > 0
                  ? `${r2Collections.length} col(s) · Max LSN ${latestR2Lsn}`
                  : "Awaiting first collection write"}
              </p>
            </SurfaceCard>
          </section>

          {/* Compact 3-Step Onboarding Checklist (shown when docs === 0) */}
          {docsCount === 0 && (
            <section
              aria-label="Getting started checklist"
              className="rounded-2xl border border-[var(--brand)]/35 bg-[var(--surface-1)] p-5"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-[var(--text)]">
                    Quickstart: Mint Key → Copy MCP JSON
                  </h2>
                  <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
                    Connect Claude Desktop, Cursor, or your app in under a minute.
                  </p>
                </div>
                <span className="rounded-full border border-[var(--brand)]/30 bg-[var(--brand)]/10 px-2.5 py-0.5 font-mono-tabular text-[11px] font-semibold text-[var(--brand)]">
                  {completedSteps} / 3 complete
                </span>
              </div>

              <ol className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-3">
                {onboardingSteps.map((step, idx) => (
                  <li
                    key={step.label}
                    className={`flex flex-col justify-between rounded-xl border p-3.5 ${
                      step.done
                        ? "border-[var(--success)]/30 bg-[var(--success)]/6"
                        : "border-[var(--line)] bg-[var(--canvas)]"
                    }`}
                  >
                    <div className="flex items-start gap-2.5">
                      {step.done ? (
                        <CheckCircle2
                          className="h-4 w-4 shrink-0 text-[var(--success)] mt-0.5"
                          aria-hidden="true"
                        />
                      ) : (
                        <Circle
                          className="h-4 w-4 shrink-0 text-[var(--brand)] mt-0.5"
                          aria-hidden="true"
                        />
                      )}
                      <div>
                        <span className="font-mono text-[10px] uppercase tracking-wider text-[var(--text-tertiary)]">
                          Step {idx + 1}
                        </span>
                        <div className="text-xs font-medium text-[var(--text)]">
                          {step.label}
                        </div>
                      </div>
                    </div>

                    {!step.done && (
                      <Link
                        href={step.href}
                        className="mt-3 inline-flex items-center gap-1 text-xs font-semibold text-[var(--brand)] hover:opacity-85"
                      >
                        <span>{step.cta}</span>
                        <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                      </Link>
                    )}
                  </li>
                ))}
              </ol>
            </section>
          )}

          {/* Full End-to-End Quickstart */}
          <section className="rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--line)] px-5 py-3.5">
              <div className="flex items-center gap-2 min-w-0">
                <Terminal className="h-4 w-4 shrink-0 text-[var(--brand)]" aria-hidden="true" />
                <h2 className="text-sm font-semibold text-[var(--text)] truncate">
                  End-to-End Quickstart (Create → Insert 2 Docs → Query)
                </h2>
                <span className="hidden xl:inline font-mono text-xs text-[var(--text-tertiary)]">
                  Collection: <code className="text-[var(--brand)]">{sampleCollection}</code>
                </span>
              </div>

              <div className="flex items-center gap-2">
                <div
                  role="tablist"
                  aria-label="SDK quickstart language"
                  className="inline-flex rounded-lg border border-[var(--line)] bg-[var(--canvas)] p-0.5"
                >
                  {tabs.map((tab, idx) => {
                    const selected = activeTab === tab.id;
                    return (
                      <button
                        key={tab.id}
                        type="button"
                        role="tab"
                        aria-selected={selected}
                        tabIndex={selected ? 0 : -1}
                        onClick={() => setActiveTab(tab.id)}
                        onKeyDown={(e) => onTabKeyDown(e, idx)}
                        className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors cursor-pointer ${
                          selected
                            ? "bg-[var(--brand)]/15 text-[var(--brand)] border border-[var(--brand)]/35 font-semibold"
                            : "border border-transparent text-[var(--text-secondary)] hover:text-[var(--text)]"
                        }`}
                      >
                        {tab.label}
                      </button>
                    );
                  })}
                </div>
                <CopyButton value={snippets[activeTab]} ariaLabel="Copy quickstart code" />
              </div>
            </div>

            <div role="tabpanel" className="p-5 bg-[var(--canvas)]">
              <pre className="overflow-x-auto font-mono text-xs leading-relaxed text-[var(--text)]">
                <code>{snippets[activeTab]}</code>
              </pre>
            </div>
          </section>

          {/* Per-Collection R2 Ledger */}
          {r2Collections.length > 0 && (
            <section className="rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] overflow-hidden">
              <div className="border-b border-[var(--line)] px-5 py-3.5">
                <h2 className="text-sm font-semibold text-[var(--text)]">
                  Tenant Collection R2 Durability
                </h2>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full min-w-[480px] text-left text-xs">
                  <thead className="border-b border-[var(--line)] bg-[var(--canvas-raised)] text-[var(--text-secondary)]">
                    <tr>
                      <th className="px-5 py-2.5 font-medium">Collection</th>
                      <th className="px-5 py-2.5 font-medium">Manifest Gen</th>
                      <th className="px-5 py-2.5 font-medium">R2 Synced LSN</th>
                      <th className="px-5 py-2.5 font-medium">Last Sync</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--line)] font-mono-tabular">
                    {r2Collections.map((item) => (
                      <tr key={item.collection} className="hover:bg-[var(--surface-2)]/50">
                        <td className="px-5 py-3 text-[var(--text)]">{item.collection}</td>
                        <td className="px-5 py-3 text-[var(--text-secondary)]">gen #{item.generation}</td>
                        <td className="px-5 py-3 text-[var(--success)]">{item.r2_synced_lsn}</td>
                        <td className="px-5 py-3 text-[var(--text-tertiary)]">
                          {item.r2_last_sync_ts > 0
                            ? new Date(item.r2_last_sync_ts * 1000).toISOString()
                            : "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
}
