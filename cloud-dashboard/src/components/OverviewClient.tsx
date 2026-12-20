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
import { SutraLoader } from "@/components/SutraLogo";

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
    <div className="rounded-lg border border-[#27272A] bg-[#111114] p-5 transition-colors hover:border-[#F59E0B]/30">
      <div className="flex items-center justify-between gap-2">
        <span className="text-sm font-medium text-[#FAFAFA]">{label}</span>
        <span
          className={`font-mono-tabular text-xs font-semibold ${
            isDanger ? "text-[#EF4444]" : "text-[#A1A1AA]"
          }`}
        >
          {current.toLocaleString()} / {limit.toLocaleString()} {unit} ({pct}%)
        </span>
      </div>
      <div
        className="mt-3 h-2 w-full overflow-hidden rounded-full bg-[#09090B] border border-[#27272A]"
        role="progressbar"
        aria-label={label}
        aria-valuenow={current}
        aria-valuemin={0}
        aria-valuemax={safeLimit}
      >
        <div
          className={`h-full transition-all duration-300 ${
            isDanger ? "bg-[#EF4444]" : "bg-[#F59E0B]"
          }`}
          style={{ width: `${Math.max(pct, current > 0 ? 2 : 0)}%` }}
        />
      </div>
      {isDanger && (
        <p className="mt-2 flex items-center gap-1.5 text-xs text-[#EF4444]">
          <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
          <span>
            Approaching tier limit.{" "}
            <Link href="/dashboard/upgrade" className="underline hover:text-[#FCA5A5]">
              Upgrade to Pro
            </Link>
          </span>
        </p>
      )}
    </div>
  );
}

function OverviewSkeleton() {
  return (
    <div className="space-y-6" aria-label="Loading dashboard metrics">
      <div className="flex items-center justify-center rounded-lg border border-[#27272A] bg-[#111114] py-8">
        <SutraLoader size="md" label="Loading workspace metrics..." />
      </div>
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 animate-pulse">
        <div className="h-24 rounded-lg border border-[#27272A] bg-[#111114]" />
        <div className="h-24 rounded-lg border border-[#27272A] bg-[#111114]" />
      </div>
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3 animate-pulse">
        <div className="h-28 rounded-lg border border-[#27272A] bg-[#111114]" />
        <div className="h-28 rounded-lg border border-[#27272A] bg-[#111114]" />
        <div className="h-28 rounded-lg border border-[#27272A] bg-[#111114]" />
      </div>
      <div className="h-64 rounded-lg border border-[#27272A] bg-[#111114] animate-pulse" />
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
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-[#FAFAFA]">
            Overview
          </h1>
          <p className="mt-1 text-sm text-[#A1A1AA]">
            Quota utilization, Cloudflare R2 durability, and SDK setup for{" "}
            <code className="font-mono text-[#F59E0B]">{profile.tenant_namespace}</code>.
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => void refreshUsage()}
            disabled={usageLoading}
            className="inline-flex items-center gap-1.5 rounded-md border border-[#27272A] bg-[#111114] px-3 py-1.5 text-xs font-medium text-[#FAFAFA] hover:border-[#3F3F46] hover:bg-[#18181C] disabled:opacity-50 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${usageLoading ? "animate-spin text-[#F59E0B]" : "text-[#A1A1AA]"}`}
              aria-hidden="true"
            />
            <span>Refresh</span>
          </button>
          <Link
            href="/dashboard/keys"
            className="inline-flex items-center rounded-md bg-[#F59E0B] px-3 py-1.5 text-xs font-semibold text-[#09090B] hover:bg-[#D97706] transition-colors whitespace-nowrap shrink-0"
          >
            Manage Keys
          </Link>
        </div>
      </div>

      {usageError && (
        <div
          role="status"
          className="flex items-center justify-between gap-3 rounded-lg border border-[#F59E0B]/40 bg-[#F59E0B]/10 p-4 text-xs text-[#FDE68A]"
        >
          <div className="flex items-start gap-2.5">
            <Clock className="h-4 w-4 shrink-0 text-[#F59E0B] mt-0.5" aria-hidden="true" />
            <span>{usageError}</span>
          </div>
          <button
            type="button"
            onClick={() => void refreshUsage()}
            className="shrink-0 rounded border border-[#F59E0B]/50 px-2.5 py-1 font-medium text-[#F59E0B] hover:bg-[#F59E0B]/15 cursor-pointer"
          >
            Refresh
          </button>
        </div>
      )}

      {usageData && !usageData.engine_online && (
        <div
          role="status"
          className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#F59E0B]/40 bg-[#F59E0B]/10 px-4 py-3 text-xs text-[#FDE68A]"
        >
          <div className="flex items-start gap-2.5">
            <Clock className="h-4 w-4 shrink-0 text-[#F59E0B] mt-0.5" aria-hidden="true" />
            <span>
              <strong>Engine Standby:</strong>{" "}
              {usageData.engine_standby && !usageData.engine_error
                ? "Connect your SutraDB VPS (`SUTRADB_ADMIN_KEY`) in Vercel to unlock live tenant metrics and R2 sync telemetry."
                : `SutraDB engine is currently unreachable (${usageData.engine_error || "standby"}). Metrics will sync once connected.`}
            </span>
          </div>
          <button
            type="button"
            onClick={() => void refreshUsage()}
            disabled={usageLoading}
            className="inline-flex items-center gap-1.5 rounded-md border border-[#F59E0B]/50 bg-[#09090B]/60 px-2.5 py-1 text-xs font-medium text-[#F59E0B] hover:bg-[#F59E0B]/15 cursor-pointer"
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
            <div className="rounded-lg border border-[#27272A] bg-[#111114] p-5 transition-colors hover:border-[#F59E0B]/30">
              <div className="flex items-center justify-between text-xs text-[#A1A1AA]">
                <span>Queries Executed</span>
                <Activity className="h-4 w-4 text-[#F59E0B]" aria-hidden="true" />
              </div>
              <div className="mt-2 font-mono-tabular text-2xl font-semibold text-[#FAFAFA]">
                {queriesTotal.toLocaleString()}
              </div>
              <p className="mt-1 font-mono-tabular text-xs text-[#A1A1AA]">
                Rate cap: {maxQps} QPS / key
              </p>
            </div>

            <div className="rounded-lg border border-[#27272A] bg-[#111114] p-5 transition-colors hover:border-[#F59E0B]/30">
              <div className="flex items-center justify-between text-xs text-[#A1A1AA]">
                <span>Storage Used</span>
                <Database className="h-4 w-4 text-[#F59E0B]" aria-hidden="true" />
              </div>
              <div className="mt-2 font-mono-tabular text-2xl font-semibold text-[#FAFAFA]">
                {diskMb} <span className="text-sm font-normal text-[#A1A1AA]">MB</span>
              </div>
              <p className="mt-1 font-mono-tabular text-xs text-[#A1A1AA]">
                Resident in RAM: {usageData?.usage.resident_collections ?? 0} / {colCount}
              </p>
            </div>

            <div className="rounded-lg border border-[#27272A] bg-[#111114] p-5 transition-colors hover:border-[#F59E0B]/30">
              <div className="flex items-center justify-between text-xs text-[#A1A1AA]">
                <span>R2 Sync Status</span>
                <HardDrive
                  className={`h-4 w-4 ${
                    usageData?.engine_online && usageData.r2_enabled
                      ? "text-[#22C55E]"
                      : "text-[#F59E0B]"
                  }`}
                  aria-hidden="true"
                />
              </div>
              <div className="mt-2 flex items-center gap-2 font-mono-tabular text-lg font-semibold text-[#FAFAFA]">
                <span
                  className={`h-2.5 w-2.5 rounded-full ${
                    usageData?.engine_online && usageData.r2_enabled
                      ? "bg-[#22C55E]"
                      : "bg-[#F59E0B]"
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
              <p className="mt-1 font-mono-tabular text-xs text-[#A1A1AA]">
                {r2Collections.length > 0
                  ? `${r2Collections.length} col(s) · Max LSN ${latestR2Lsn}`
                  : "Awaiting first collection write"}
              </p>
            </div>
          </section>

          {/* Compact 3-Step Onboarding Checklist (shown when docs === 0) */}
          {docsCount === 0 && (
            <section
              aria-label="Getting started checklist"
              className="rounded-lg border border-[#F59E0B]/40 bg-[#111114] p-5"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-[#FAFAFA]">
                    Quickstart: Mint Key → Copy MCP JSON
                  </h2>
                  <p className="mt-0.5 text-xs text-[#A1A1AA]">
                    Connect Claude Desktop, Cursor, or your app in under a minute.
                  </p>
                </div>
                <span className="rounded border border-[#F59E0B]/30 bg-[#F59E0B]/10 px-2 py-0.5 font-mono-tabular text-xs font-semibold text-[#F59E0B]">
                  {completedSteps} / 3 complete
                </span>
              </div>

              <ol className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-3">
                {onboardingSteps.map((step, idx) => (
                  <li
                    key={step.label}
                    className={`flex flex-col justify-between rounded-md border p-3.5 ${
                      step.done
                        ? "border-[#22C55E]/30 bg-[#22C55E]/5"
                        : "border-[#27272A] bg-[#09090B]"
                    }`}
                  >
                    <div className="flex items-start gap-2.5">
                      {step.done ? (
                        <CheckCircle2
                          className="h-4 w-4 shrink-0 text-[#22C55E] mt-0.5"
                          aria-hidden="true"
                        />
                      ) : (
                        <Circle
                          className="h-4 w-4 shrink-0 text-[#F59E0B] mt-0.5"
                          aria-hidden="true"
                        />
                      )}
                      <div>
                        <span className="font-mono text-[10px] uppercase tracking-wider text-[#A1A1AA]">
                          Step {idx + 1}
                        </span>
                        <div className="text-xs font-medium text-[#FAFAFA]">
                          {step.label}
                        </div>
                      </div>
                    </div>

                    {!step.done && (
                      <Link
                        href={step.href}
                        className="mt-3 inline-flex items-center gap-1 text-xs font-semibold text-[#F59E0B] hover:text-[#D97706]"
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
          <section className="rounded-lg border border-[#27272A] bg-[#111114] overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#27272A] px-5 py-3.5">
              <div className="flex items-center gap-2">
                <Terminal className="h-4 w-4 text-[#F59E0B]" aria-hidden="true" />
                <h2 className="text-sm font-semibold text-[#FAFAFA]">
                  End-to-End Quickstart (Create → Insert 2 Docs → Query)
                </h2>
                <span className="hidden sm:inline font-mono text-xs text-[#A1A1AA]">
                  Collection:{" "}
                  <code className="text-[#F59E0B]">{sampleCollection}</code>
                </span>
              </div>

              <div className="flex items-center gap-2">
                <div
                  role="tablist"
                  aria-label="SDK quickstart language"
                  className="inline-flex rounded-md border border-[#27272A] bg-[#09090B] p-0.5"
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
                        className={`rounded px-2.5 py-1 text-xs font-medium transition-colors cursor-pointer ${
                          selected
                            ? "bg-[#F59E0B] text-[#09090B] font-semibold"
                            : "text-[#A1A1AA] hover:text-[#FAFAFA]"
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

            <div role="tabpanel" className="p-5 bg-[#09090B]">
              <pre className="overflow-x-auto font-mono text-xs leading-relaxed text-[#FAFAFA]">
                <code>{snippets[activeTab]}</code>
              </pre>
            </div>
          </section>

          {/* Per-Collection R2 Ledger */}
          {r2Collections.length > 0 && (
            <section className="rounded-lg border border-[#27272A] bg-[#111114] overflow-hidden">
              <div className="border-b border-[#27272A] px-5 py-3.5">
                <h2 className="text-sm font-semibold text-[#FAFAFA]">
                  Tenant Collection R2 Durability
                </h2>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-[#27272A] bg-[#09090B] text-[#A1A1AA]">
                    <tr>
                      <th className="px-5 py-2.5 font-medium">Collection</th>
                      <th className="px-5 py-2.5 font-medium">Manifest Gen</th>
                      <th className="px-5 py-2.5 font-medium">R2 Synced LSN</th>
                      <th className="px-5 py-2.5 font-medium">Last Sync</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#27272A] font-mono-tabular">
                    {r2Collections.map((item) => (
                      <tr key={item.collection} className="hover:bg-[#18181C]/60">
                        <td className="px-5 py-3 text-[#FAFAFA]">{item.collection}</td>
                        <td className="px-5 py-3 text-[#A1A1AA]">gen #{item.generation}</td>
                        <td className="px-5 py-3 text-[#22C55E]">{item.r2_synced_lsn}</td>
                        <td className="px-5 py-3 text-[#A1A1AA]">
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
