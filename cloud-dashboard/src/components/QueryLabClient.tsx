"use client";

import { useState, useSyncExternalStore, type FormEvent } from "react";
import { useSearchParams } from "next/navigation";
import {
  AlertTriangle,
  Calendar,
  CheckCircle2,
  ChevronDown,
  Clock,
  Code2,
  Eye,
  EyeOff,
  FlaskConical,
  History,
  LayoutGrid,
  Loader2,
  Play,
  RotateCw,
  Sparkles,
  Trash2,
} from "lucide-react";
import { CopyButton } from "@/components/CopyButton";
import { useDashboard } from "@/components/DashboardContext";
import { useToast } from "@/components/ToastProvider";
import { PageHeader, StatusPill } from "@/components/ui";
import type {
  QueryHistoryEntry,
  QueryLabResultItem,
  QueryLabUpstreamBody,
  TimeDecayCurve,
} from "@/lib/types";

const HISTORY_EVENT = "sutra-query-history-change";
const EMPTY_HISTORY: QueryHistoryEntry[] = [];
let cachedHistoryKey = "";
let cachedHistoryRaw: string | null = null;
let cachedHistoryList: QueryHistoryEntry[] = EMPTY_HISTORY;

function getHistorySnapshot(storageKey: string): QueryHistoryEntry[] {
  if (typeof window === "undefined") return EMPTY_HISTORY;
  try {
    const raw = window.localStorage.getItem(storageKey);
    if (storageKey === cachedHistoryKey && raw === cachedHistoryRaw) {
      return cachedHistoryList;
    }
    cachedHistoryKey = storageKey;
    cachedHistoryRaw = raw;
    if (!raw) {
      cachedHistoryList = EMPTY_HISTORY;
      return EMPTY_HISTORY;
    }
    const parsed = JSON.parse(raw) as unknown;
    cachedHistoryList = Array.isArray(parsed)
      ? (parsed.slice(0, 15) as QueryHistoryEntry[])
      : EMPTY_HISTORY;
    return cachedHistoryList;
  } catch {
    return EMPTY_HISTORY;
  }
}

function subscribeHistory(callback: () => void): () => void {
  if (typeof window === "undefined") return () => {};
  const onStorage = (e: StorageEvent) => {
    if (e.key?.startsWith("sutra-query-history:")) callback();
  };
  window.addEventListener("storage", onStorage);
  window.addEventListener(HISTORY_EVENT, callback);
  return () => {
    window.removeEventListener("storage", onStorage);
    window.removeEventListener(HISTORY_EVENT, callback);
  };
}

function appendHistoryEntry(
  storageKey: string,
  partial: Omit<QueryHistoryEntry, "id" | "timestamp">,
) {
  try {
    const entry: QueryHistoryEntry = {
      ...partial,
      id: `q_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      timestamp: new Date().toISOString(),
    };
    const current = getHistorySnapshot(storageKey);
    const next = [entry, ...current].slice(0, 15);
    const serialized = JSON.stringify(next);
    window.localStorage.setItem(storageKey, serialized);
    cachedHistoryKey = storageKey;
    cachedHistoryRaw = serialized;
    cachedHistoryList = next;
    window.dispatchEvent(new Event(HISTORY_EVENT));
  } catch {
    // Ignore localStorage quota/write failures
  }
}

function clearHistoryEntries(storageKey: string) {
  try {
    window.localStorage.removeItem(storageKey);
    cachedHistoryKey = storageKey;
    cachedHistoryRaw = null;
    cachedHistoryList = EMPTY_HISTORY;
    window.dispatchEvent(new Event(HISTORY_EVENT));
  } catch {
    // Ignore localStorage write failures
  }
}

type DateOperator = "$gte" | "$gt" | "$lte" | "$lt";
type ResponseViewMode = "cards" | "json";

function normalizeModalityPct(val: number | null, maxVal: number): number {
  if (val === null || !Number.isFinite(val)) return 0;
  if (maxVal <= 0) return val > 0 ? 100 : 0;
  return Math.max(0, Math.min(100, (val / maxVal) * 100));
}

function ResultScoreCards({ results }: { results: QueryLabResultItem[] }) {
  if (results.length === 0) {
    return (
      <div className="flex h-full min-h-[260px] flex-col items-center justify-center text-center text-xs text-[var(--text-secondary)]">
        <p className="font-mono text-[var(--text)]">0 matching documents</p>
        <p className="mt-1 max-w-sm">
          Try relaxing your ISO-8601 date filter, adjusting your text query, or seeding the 7
          sample documents (6 active after 1 supersede) first.
        </p>
      </div>
    );
  }

  const maxDense = results.reduce(
    (m, r) => (typeof r.dense_score === "number" ? Math.max(m, r.dense_score) : m),
    0,
  );
  const maxBm25 = results.reduce(
    (m, r) => (typeof r.bm25_score === "number" ? Math.max(m, r.bm25_score) : m),
    0,
  );

  return (
    <div className="space-y-3">
      {results.map((hit, idx) => {
        const densePct = normalizeModalityPct(hit.dense_score, maxDense);
        const bm25Pct = normalizeModalityPct(hit.bm25_score, maxBm25);
        const metaEntries = Object.entries(hit.metadata ?? {});

        return (
          <article
            key={`${hit.id}-${idx}`}
            className={`rounded-xl border bg-[var(--surface-1)] p-4 space-y-3 ${
              idx === 0 ? "border-[var(--brand)]/40" : "border-[var(--line)]"
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <span className="inline-flex h-5 items-center rounded border border-[var(--brand)]/35 bg-[var(--brand)]/10 px-1.5 font-mono-tabular text-[11px] font-semibold text-[var(--brand)]">
                  #{idx + 1}
                </span>
                <code className="truncate font-mono text-xs font-semibold text-[var(--text)]">
                  {hit.id}
                </code>
              </div>

              <div className="flex items-center gap-1.5 rounded-md border border-[var(--line)] bg-[var(--canvas)] px-2 py-0.5 font-mono-tabular text-xs">
                <span className="text-[10px] uppercase tracking-wider text-[var(--text-tertiary)]">
                  RRF
                </span>
                <span className="font-semibold text-[var(--brand)]">
                  {Number(hit.score).toFixed(4)}
                </span>
              </div>
            </div>

            {hit.text && (
              <p className="text-xs leading-relaxed text-[var(--text)]">{hit.text}</p>
            )}

            {/* Dense vs BM25 Visual Score Bars */}
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 rounded-lg border border-[var(--line)] bg-[var(--canvas)] p-2.5">
              <div>
                <div className="flex items-center justify-between font-mono-tabular text-[11px]">
                  <span className="text-[var(--text-secondary)]">Dense Score</span>
                  <span className="text-[var(--text)]">
                    {typeof hit.dense_score === "number"
                      ? hit.dense_score.toFixed(4)
                      : "N/A"}
                  </span>
                </div>
                <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-[var(--surface-2)]">
                  <div
                    className="h-full bg-[var(--violet)]"
                    style={{ width: `${densePct}%` }}
                  />
                </div>
              </div>

              <div>
                <div className="flex items-center justify-between font-mono-tabular text-[11px]">
                  <span className="text-[var(--text-secondary)]">BM25 Score</span>
                  <span className="text-[var(--text)]">
                    {typeof hit.bm25_score === "number"
                      ? hit.bm25_score.toFixed(4)
                      : "N/A"}
                  </span>
                </div>
                <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-[var(--surface-2)]">
                  <div
                    className="h-full bg-[var(--brand)]"
                    style={{ width: `${bm25Pct}%` }}
                  />
                </div>
              </div>
            </div>

            {metaEntries.length > 0 && (
              <div className="flex flex-wrap gap-1.5">
                {metaEntries.map(([k, v]) => (
                  <span
                    key={k}
                    className="inline-flex items-center gap-1 rounded-md border border-[var(--line)] bg-[var(--canvas)] px-2 py-0.5 font-mono text-[10px] text-[var(--text-secondary)]"
                  >
                    <span className="text-[var(--brand)]">{k}:</span>
                    <span className="text-[var(--text)]">
                      {typeof v === "string" ? v : JSON.stringify(v)}
                    </span>
                  </span>
                ))}
              </div>
            )}
          </article>
        );
      })}
    </div>
  );
}

export function QueryLabClient() {
  const { profile, refreshUsage } = useDashboard();
  const { toast } = useToast();
  const searchParams = useSearchParams();
  const initialSuffix = searchParams.get("collection")?.trim() || "docs";
  const historyStorageKey = `sutra-query-history:${profile.tenant_namespace}`;
  const history = useSyncExternalStore(
    subscribeHistory,
    () => getHistorySnapshot(historyStorageKey),
    () => EMPTY_HISTORY,
  );
  const [historyOpen, setHistoryOpen] = useState(true);
  const [inspectedId, setInspectedId] = useState<string | null>(null);

  // Memory-only key state: never persisted to localStorage, cookies, or Supabase
  const [apiKey, setApiKey] = useState("");
  const [showKey, setShowKey] = useState(false);

  const [collectionSuffix, setCollectionSuffix] = useState(initialSuffix);
  const [queryText, setQueryText] = useState("hybrid time decay rrf quantization");
  const [vectorEnabled, setVectorEnabled] = useState(false);
  const [vectorJson, setVectorJson] = useState("[0.9, 0.1, 0.0, 0.0]");
  const [topK, setTopK] = useState(5);
  const [hybrid, setHybrid] = useState(true);

  const [timeDecayEnabled, setTimeDecayEnabled] = useState(true);
  const [decayField, setDecayField] = useState("created_at");
  const [decayScaleSeconds, setDecayScaleSeconds] = useState(86400);
  const [decayCurve, setDecayCurve] = useState<TimeDecayCurve>("exponential");
  const [decayWeight, setDecayWeight] = useState(0.65);

  const [dateFilterEnabled, setDateFilterEnabled] = useState(false);
  const [dateField, setDateField] = useState("created_at");
  const [dateOp, setDateOp] = useState<DateOperator>("$gte");
  const [dateIso, setDateIso] = useState("2026-01-01T00:00:00Z");

  const [seeding, setSeeding] = useState(false);
  const [seedMessage, setSeedMessage] = useState<string | null>(null);
  const [upsertOpen, setUpsertOpen] = useState(false);
  const [upsertId, setUpsertId] = useState("mem_custom_1");
  const [upsertText, setUpsertText] = useState(
    "User prefers Rust over Python for vector index pipelines",
  );
  const [upsertLogicalKey, setUpsertLogicalKey] = useState("memory_policy");
  const [upsertTtlSecs, setUpsertTtlSecs] = useState("300");
  const [upserting, setUpserting] = useState(false);
  const [upsertMessage, setUpsertMessage] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [clientError, setClientError] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<ResponseViewMode>("cards");

  const [responseState, setResponseState] = useState<{
    status: number;
    collection: string;
    requestId: string | null;
    body: QueryLabUpstreamBody;
  } | null>(null);

  const fullCollectionPreview = `${profile.tenant_namespace}_${collectionSuffix.trim() || "docs"}`;

  const handleSeedSamples = async () => {
    setClientError(null);
    setSeedMessage(null);
    if (!apiKey.trim()) {
      setClientError("Paste your sk_sutra_... key above first to seed sample docs.");
      return;
    }

    setSeeding(true);
    try {
      const res = await fetch("/api/query-lab/seed", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          apiKey: apiKey.trim(),
          collectionSuffix: collectionSuffix.trim() || "docs",
        }),
      });
      const data = (await res.json()) as {
        collection?: string;
        inserted?: number;
        total_count?: number;
        superseded_id?: string;
        superseded_logical_key?: string;
        ttl_doc_id?: string;
        ttl_secs?: number;
        query_vector?: number[];
        error?: string;
      };
      if (!res.ok) {
        setClientError(data.error || `Failed to seed docs (HTTP ${res.status})`);
        return;
      }
      if (Array.isArray(data.query_vector) && data.query_vector.length > 0) {
        setVectorJson(JSON.stringify(data.query_vector));
        setVectorEnabled(true);
      }
      setSeedMessage(
        `Seeded ${data.total_count ?? data.inserted ?? 6} active docs into ${
          data.collection ?? fullCollectionPreview
        } via /upsert — superseded '${
          data.superseded_id ?? "doc_policy_legacy"
        }' (logical_key: ${data.superseded_logical_key ?? "memory_policy"}) + added ${
          data.ttl_secs ?? 300
        }s TTL note (${data.ttl_doc_id ?? "doc_session_ttl_6"}).`,
      );
      void refreshUsage();
    } catch (err) {
      setClientError(
        err instanceof Error ? err.message : "Failed to seed sample documents.",
      );
    } finally {
      setSeeding(false);
    }
  };

  const handleQuickUpsert = async () => {
    setClientError(null);
    setUpsertMessage(null);
    if (!apiKey.trim()) {
      setClientError("Paste your sk_sutra_... key above first to run v6.3 upsert.");
      return;
    }
    if (!upsertText.trim()) {
      setClientError("Enter memory text before calling /upsert.");
      return;
    }

    setUpserting(true);
    try {
      const res = await fetch("/api/query-lab/upsert", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          apiKey: apiKey.trim(),
          collectionSuffix: collectionSuffix.trim() || "docs",
          id: upsertId.trim() || undefined,
          text: upsertText.trim(),
          logical_key: upsertLogicalKey.trim() || undefined,
          ttl_secs: upsertTtlSecs.trim() ? Number(upsertTtlSecs.trim()) : undefined,
        }),
      });
      const data = (await res.json()) as {
        id?: string;
        collection?: string;
        ttl_secs?: number | null;
        logical_key?: string | null;
        error?: string;
      };
      if (!res.ok) {
        setClientError(data.error || `Failed to upsert doc (HTTP ${res.status})`);
        return;
      }
      setUpsertMessage(
        `Upserted '${data.id}' into ${data.collection}${
          data.logical_key ? ` · logical_key=${data.logical_key} (supersedes prior)` : ""
        }${data.ttl_secs !== null && data.ttl_secs !== undefined ? ` · ttl_secs=${data.ttl_secs}` : ""}`,
      );
      void refreshUsage();
    } catch (err) {
      setClientError(err instanceof Error ? err.message : "Failed to upsert memory.");
    } finally {
      setUpserting(false);
    }
  };

  const executeQueryPayload = async (
    sanitizedPayload: Record<string, unknown>,
    suffixUsed: string,
    keySecret: string,
  ) => {
    setRunning(true);
    setClientError(null);
    const fullColName = `${profile.tenant_namespace}_${suffixUsed.trim() || "docs"}`;
    try {
      const res = await fetch("/api/query-lab", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...sanitizedPayload,
          apiKey: keySecret,
        }),
      });

      const requestId = res.headers.get("X-Request-Id");
      const collection = res.headers.get("X-Sutra-Collection") || fullColName;
      const body = (await res.json()) as QueryLabUpstreamBody;

      setResponseState({
        status: res.status,
        collection,
        requestId,
        body,
      });

      appendHistoryEntry(historyStorageKey, {
        method: "POST",
        collection,
        collectionSuffix: suffixUsed.trim() || "docs",
        status: res.status,
        latency_ms:
          typeof body.latency_micros === "number"
            ? Number((body.latency_micros / 1000).toFixed(2))
            : null,
        request_id: requestId,
        payload: sanitizedPayload,
        response: body,
      });

      if (res.ok) {
        void refreshUsage();
      }
    } catch (err) {
      setClientError(
        err instanceof Error ? err.message : "Failed to run Query Lab request.",
      );
    } finally {
      setRunning(false);
    }
  };

  const handleRerunHistory = async (entry: QueryHistoryEntry) => {
    setCollectionSuffix(entry.collectionSuffix);
    if (typeof entry.payload.text === "string") setQueryText(entry.payload.text);
    if (typeof entry.payload.top_k === "number") setTopK(entry.payload.top_k);
    if (typeof entry.payload.hybrid === "boolean") setHybrid(entry.payload.hybrid);
    if (Array.isArray(entry.payload.vector)) {
      setVectorEnabled(true);
      setVectorJson(JSON.stringify(entry.payload.vector));
    } else {
      setVectorEnabled(false);
    }

    if (!apiKey.trim()) {
      setClientError("Paste your sk_sutra_... session key above to re-run this request.");
      toast({
        variant: "warning",
        title: "Session key needed",
        description: "Loaded query parameters — paste your API key and click Run Query.",
      });
      return;
    }

    await executeQueryPayload(entry.payload, entry.collectionSuffix, apiKey.trim());
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setClientError(null);

    if (!apiKey.trim()) {
      setClientError("Paste one of your sk_sutra_... keys to execute a live query.");
      return;
    }

    let parsedVector: number[] | undefined;
    if (vectorEnabled) {
      try {
        const candidate: unknown = JSON.parse(vectorJson);
        if (
          !Array.isArray(candidate) ||
          candidate.length === 0 ||
          candidate.some((v) => typeof v !== "number" || !Number.isFinite(v))
        ) {
          setClientError("Dense vector must be a non-empty JSON array of numbers.");
          return;
        }
        parsedVector = candidate as number[];
      } catch {
        setClientError("Dense vector contains invalid JSON.");
        return;
      }
    }

    const sanitizedPayload: Record<string, unknown> = {
      collectionSuffix: collectionSuffix.trim(),
      text: queryText,
      top_k: topK,
      hybrid,
    };

    if (parsedVector) {
      sanitizedPayload.vector = parsedVector;
    }

    if (timeDecayEnabled) {
      sanitizedPayload.time_decay = {
        field: decayField.trim(),
        scale_seconds: Number(decayScaleSeconds),
        curve: decayCurve,
        weight: Number(decayWeight),
      };
    }

    if (dateFilterEnabled) {
      const f = dateField.trim();
      const v = dateIso.trim();
      if (!f || !v) {
        setClientError("Provide both ISO-8601 filter field name and timestamp value.");
        return;
      }
      sanitizedPayload.filter = {
        [f]: {
          [dateOp]: v,
        },
      };
    }

    await executeQueryPayload(sanitizedPayload, collectionSuffix, apiKey.trim());
  };

  const formattedJson = responseState
    ? JSON.stringify(responseState.body, null, 2)
    : "";
  const latencyMs =
    typeof responseState?.body.latency_micros === "number"
      ? (responseState.body.latency_micros / 1000).toFixed(2)
      : null;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Query Lab"
        description="Seed sample documents in one click and test Hybrid RRF, Time-Decay ranking, and ISO-8601 date filters live. Your pasted secret stays in browser memory only."
      />

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Request Builder */}
        <form
          onSubmit={handleSubmit}
          className="xl:col-span-6 space-y-5 rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] p-5"
        >
          {/* Ephemeral API Key + 1-Click Seed */}
          <div className="space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <label
                htmlFor="query-lab-api-key"
                className="text-xs font-medium text-[var(--text)]"
              >
                Secret API Key
              </label>
              <span className="font-mono text-[10px] uppercase tracking-wider text-[var(--success)]">
                Memory-only · Never saved
              </span>
            </div>
            <div className="flex items-center gap-2">
              <input
                id="query-lab-api-key"
                type={showKey ? "text" : "password"}
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder="sk_sutra_..."
                autoComplete="off"
                spellCheck={false}
                className="w-full rounded-[10px] border border-[var(--line)] bg-[var(--canvas)] px-3 py-2 font-mono text-xs text-[var(--brand)] placeholder:text-[var(--text-tertiary)] focus:border-[var(--brand)]"
              />
              <button
                type="button"
                onClick={() => setShowKey((prev) => !prev)}
                aria-label={showKey ? "Hide API key" : "Reveal API key"}
                className="rounded-[10px] border border-[var(--line)] bg-[var(--canvas)] p-2 text-[var(--text-secondary)] hover:text-[var(--text)] cursor-pointer"
              >
                {showKey ? (
                  <EyeOff className="h-4 w-4" aria-hidden="true" />
                ) : (
                  <Eye className="h-4 w-4" aria-hidden="true" />
                )}
              </button>
            </div>

            <button
              type="button"
              onClick={() => void handleSeedSamples()}
              disabled={seeding || running}
              className="w-full inline-flex items-center justify-center gap-2 rounded-[10px] border border-[var(--brand)]/40 bg-[var(--brand)]/10 px-3 py-2 text-xs font-semibold text-[var(--brand)] transition-colors hover:bg-[var(--brand)]/18 disabled:opacity-50 cursor-pointer"
            >
              {seeding ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
              ) : (
                <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              <span className="truncate">
                {seeding
                  ? `Creating & Seeding ${fullCollectionPreview}...`
                  : "Create & Seed v6.3 Sample Docs (TTL + Supersede)"}
              </span>
            </button>

            <div className="rounded-xl border border-[var(--line)] bg-[var(--canvas)]">
              <button
                type="button"
                onClick={() => setUpsertOpen((prev) => !prev)}
                className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text)] cursor-pointer"
              >
                <span className="truncate">
                  Write / Supersede Memory (v6.3 `ttl_secs` &amp; `logical_key`)
                </span>
                <ChevronDown
                  className={`h-3.5 w-3.5 shrink-0 transition-transform ${
                    upsertOpen ? "rotate-180 text-[var(--brand)]" : ""
                  }`}
                  aria-hidden="true"
                />
              </button>

              {upsertOpen && (
                <div className="border-t border-[var(--line)] p-3 space-y-2.5">
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                    <input
                      type="text"
                      value={upsertId}
                      onChange={(e) => setUpsertId(e.target.value)}
                      placeholder="Doc ID"
                      aria-label="Upsert document ID"
                      className="rounded-lg border border-[var(--line)] bg-[var(--surface-1)] px-2.5 py-1.5 font-mono text-xs text-[var(--text)]"
                    />
                    <input
                      type="text"
                      value={upsertLogicalKey}
                      onChange={(e) => setUpsertLogicalKey(e.target.value)}
                      placeholder="logical_key (optional)"
                      aria-label="Logical key to supersede"
                      className="rounded-lg border border-[var(--line)] bg-[var(--surface-1)] px-2.5 py-1.5 font-mono text-xs text-[var(--brand)]"
                    />
                    <input
                      type="number"
                      min={0}
                      value={upsertTtlSecs}
                      onChange={(e) => setUpsertTtlSecs(e.target.value)}
                      placeholder="ttl_secs (e.g. 300)"
                      aria-label="TTL seconds"
                      className="rounded-lg border border-[var(--line)] bg-[var(--surface-1)] px-2.5 py-1.5 font-mono-tabular text-xs text-[var(--text)]"
                    />
                  </div>
                  <div className="flex flex-col gap-2 sm:flex-row">
                    <input
                      type="text"
                      value={upsertText}
                      onChange={(e) => setUpsertText(e.target.value)}
                      placeholder="Updated agent memory text..."
                      aria-label="Upsert memory text"
                      className="flex-1 rounded-lg border border-[var(--line)] bg-[var(--surface-1)] px-2.5 py-1.5 text-xs text-[var(--text)]"
                    />
                    <button
                      type="button"
                      disabled={upserting || seeding}
                      onClick={() => void handleQuickUpsert()}
                      className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-[var(--brand)]/45 bg-[var(--brand)]/12 px-3 py-1.5 text-xs font-semibold text-[var(--brand)] hover:bg-[var(--brand)] hover:text-[#041418] disabled:opacity-50 cursor-pointer whitespace-nowrap"
                    >
                      {upserting && (
                        <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                      )}
                      <span>Upsert Doc</span>
                    </button>
                  </div>
                  {upsertMessage && (
                    <p className="font-mono text-[11px] text-[var(--success)]">{upsertMessage}</p>
                  )}
                </div>
              )}
            </div>

            {seedMessage && (
              <div
                role="status"
                className="flex items-start gap-2 rounded-xl border border-[var(--success)]/35 bg-[var(--success)]/10 p-2.5 text-xs text-[var(--text)]"
              >
                <CheckCircle2
                  className="h-4 w-4 shrink-0 text-[var(--success)] mt-0.5"
                  aria-hidden="true"
                />
                <span>{seedMessage}</span>
              </div>
            )}
          </div>

          {/* Prefixed Collection Input */}
          <div>
            <label
              htmlFor="query-lab-collection"
              className="block text-xs font-medium text-[var(--text)]"
            >
              Collection Name
            </label>
            <div className="mt-1.5 flex items-stretch overflow-hidden rounded-[10px] border border-[var(--line)] bg-[var(--canvas)]">
              <span className="flex items-center border-r border-[var(--line)] bg-[var(--surface-2)] px-3 font-mono text-xs text-[var(--brand)] select-none">
                {profile.tenant_namespace}_
              </span>
              <input
                id="query-lab-collection"
                type="text"
                value={collectionSuffix}
                onChange={(e) => setCollectionSuffix(e.target.value)}
                placeholder="docs"
                spellCheck={false}
                className="w-full bg-transparent px-3 py-2 font-mono text-xs text-[var(--text)] placeholder:text-[var(--text-tertiary)] focus:outline-none"
              />
            </div>
          </div>

          {/* Query Text & Controls */}
          <div>
            <label
              htmlFor="query-lab-text"
              className="block text-xs font-medium text-[var(--text)]"
            >
              Search Query Text
            </label>
            <textarea
              id="query-lab-text"
              rows={2}
              value={queryText}
              onChange={(e) => setQueryText(e.target.value)}
              placeholder="Enter text query for BM25 / hybrid search..."
              className="mt-1.5 w-full rounded-[10px] border border-[var(--line)] bg-[var(--canvas)] px-3 py-2 text-xs text-[var(--text)] placeholder:text-[var(--text-tertiary)] focus:border-[var(--brand)]"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label
                htmlFor="query-lab-topk"
                className="block text-xs font-medium text-[var(--text-secondary)]"
              >
                top_k
              </label>
              <input
                id="query-lab-topk"
                type="number"
                min={1}
                max={100}
                value={topK}
                onChange={(e) => setTopK(Math.max(1, Number(e.target.value) || 1))}
                className="mt-1 w-full rounded-lg border border-[var(--line)] bg-[var(--canvas)] px-3 py-1.5 font-mono-tabular text-xs text-[var(--text)]"
              />
            </div>

            <div className="flex flex-col justify-end gap-2 pb-1">
              <label className="inline-flex items-center gap-2 text-xs text-[var(--text)] cursor-pointer">
                <input
                  type="checkbox"
                  checked={hybrid}
                  onChange={(e) => setHybrid(e.target.checked)}
                  className="h-4 w-4 accent-[var(--brand)]"
                />
                <span>Hybrid RRF Fusion</span>
              </label>
              <label className="inline-flex items-center gap-2 text-xs text-[var(--text-secondary)] cursor-pointer">
                <input
                  type="checkbox"
                  checked={vectorEnabled}
                  onChange={(e) => setVectorEnabled(e.target.checked)}
                  className="h-4 w-4 accent-[var(--brand)]"
                />
                <span>Include Dense Vector</span>
              </label>
            </div>
          </div>

          {vectorEnabled && (
            <div>
              <label
                htmlFor="query-lab-vector"
                className="block text-xs font-medium text-[var(--text-secondary)]"
              >
                Dense Vector (JSON float array)
              </label>
              <input
                id="query-lab-vector"
                type="text"
                value={vectorJson}
                onChange={(e) => setVectorJson(e.target.value)}
                className="mt-1 w-full rounded-lg border border-[var(--line)] bg-[var(--canvas)] px-3 py-2 font-mono text-xs text-[var(--text)]"
              />
            </div>
          )}

          {/* Optional Time-Decay RRF */}
          <fieldset className="rounded-xl border border-[var(--line)] bg-[var(--canvas)] p-4 space-y-3">
            <legend className="px-1 text-xs font-medium text-[var(--text)]">
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={timeDecayEnabled}
                  onChange={(e) => setTimeDecayEnabled(e.target.checked)}
                  className="h-4 w-4 accent-[var(--brand)]"
                />
                <Clock className="h-3.5 w-3.5 text-[var(--amber)]" aria-hidden="true" />
                <span>Time-Decay RRF Boost</span>
              </label>
            </legend>

            {timeDecayEnabled && (
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label
                    htmlFor="decay-field"
                    className="block text-[11px] text-[var(--text-secondary)]"
                  >
                    Metadata Field
                  </label>
                  <input
                    id="decay-field"
                    type="text"
                    value={decayField}
                    onChange={(e) => setDecayField(e.target.value)}
                    className="mt-1 w-full rounded-lg border border-[var(--line)] bg-[var(--surface-1)] px-2.5 py-1.5 font-mono text-xs text-[var(--text)]"
                  />
                </div>
                <div>
                  <label
                    htmlFor="decay-scale"
                    className="block text-[11px] text-[var(--text-secondary)]"
                  >
                    scale_seconds
                  </label>
                  <input
                    id="decay-scale"
                    type="number"
                    min={1}
                    value={decayScaleSeconds}
                    onChange={(e) =>
                      setDecayScaleSeconds(Math.max(1, Number(e.target.value) || 86400))
                    }
                    className="mt-1 w-full rounded-lg border border-[var(--line)] bg-[var(--surface-1)] px-2.5 py-1.5 font-mono-tabular text-xs text-[var(--text)]"
                  />
                </div>
                <div>
                  <label
                    htmlFor="decay-curve"
                    className="block text-[11px] text-[var(--text-secondary)]"
                  >
                    Curve
                  </label>
                  <select
                    id="decay-curve"
                    value={decayCurve}
                    onChange={(e) => setDecayCurve(e.target.value as TimeDecayCurve)}
                    className="mt-1 w-full rounded-lg border border-[var(--line)] bg-[var(--surface-1)] px-2.5 py-1.5 font-mono text-xs text-[var(--text)]"
                  >
                    <option value="exponential">exponential</option>
                    <option value="linear">linear</option>
                    <option value="gaussian">gaussian</option>
                  </select>
                </div>
                <div>
                  <label
                    htmlFor="decay-weight"
                    className="block text-[11px] text-[var(--text-secondary)]"
                  >
                    Weight (0.0 – 1.0)
                  </label>
                  <input
                    id="decay-weight"
                    type="number"
                    min={0}
                    max={1}
                    step={0.05}
                    value={decayWeight}
                    onChange={(e) =>
                      setDecayWeight(
                        Math.min(1, Math.max(0, Number(e.target.value) || 0)),
                      )
                    }
                    className="mt-1 w-full rounded-lg border border-[var(--line)] bg-[var(--surface-1)] px-2.5 py-1.5 font-mono-tabular text-xs text-[var(--text)]"
                  />
                </div>
              </div>
            )}
          </fieldset>

          {/* Optional ISO-8601 Date Filter */}
          <fieldset className="rounded-xl border border-[var(--line)] bg-[var(--canvas)] p-4 space-y-3">
            <legend className="px-1 text-xs font-medium text-[var(--text)]">
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={dateFilterEnabled}
                  onChange={(e) => setDateFilterEnabled(e.target.checked)}
                  className="h-4 w-4 accent-[var(--brand)]"
                />
                <Calendar className="h-3.5 w-3.5 text-[var(--brand)]" aria-hidden="true" />
                <span>ISO-8601 Date Filter</span>
              </label>
            </legend>

            {dateFilterEnabled && (
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-5">
                <div className="sm:col-span-2">
                  <label
                    htmlFor="date-filter-field"
                    className="block text-[11px] text-[var(--text-secondary)]"
                  >
                    Field
                  </label>
                  <input
                    id="date-filter-field"
                    type="text"
                    value={dateField}
                    onChange={(e) => setDateField(e.target.value)}
                    className="mt-1 w-full rounded-lg border border-[var(--line)] bg-[var(--surface-1)] px-2.5 py-1.5 font-mono text-xs text-[var(--text)]"
                  />
                </div>
                <div>
                  <label
                    htmlFor="date-filter-op"
                    className="block text-[11px] text-[var(--text-secondary)]"
                  >
                    Op
                  </label>
                  <select
                    id="date-filter-op"
                    value={dateOp}
                    onChange={(e) => setDateOp(e.target.value as DateOperator)}
                    className="mt-1 w-full rounded-lg border border-[var(--line)] bg-[var(--surface-1)] px-2 py-1.5 font-mono text-xs text-[var(--text)]"
                  >
                    <option value="$gte">$gte</option>
                    <option value="$gt">$gt</option>
                    <option value="$lte">$lte</option>
                    <option value="$lt">$lt</option>
                  </select>
                </div>
                <div className="sm:col-span-2">
                  <label
                    htmlFor="date-filter-value"
                    className="block text-[11px] text-[var(--text-secondary)]"
                  >
                    RFC-3339 Timestamp
                  </label>
                  <input
                    id="date-filter-value"
                    type="text"
                    value={dateIso}
                    onChange={(e) => setDateIso(e.target.value)}
                    placeholder="2026-01-01T00:00:00Z"
                    className="mt-1 w-full rounded-lg border border-[var(--line)] bg-[var(--surface-1)] px-2.5 py-1.5 font-mono text-xs text-[var(--text)]"
                  />
                </div>
              </div>
            )}
          </fieldset>

          {clientError && (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-xl border border-[var(--danger)]/40 bg-[var(--danger)]/10 p-3 text-xs text-[var(--text)]"
            >
              <AlertTriangle
                className="h-4 w-4 shrink-0 text-[var(--danger)] mt-0.5"
                aria-hidden="true"
              />
              <span>{clientError}</span>
            </div>
          )}

          {/* Sticky Run action on mobile/tablet, standard inline on split desktop */}
          <div className="sticky bottom-3 z-20 xl:static">
            <button
              type="submit"
              disabled={running || seeding}
              className="btn-primary-brand w-full inline-flex items-center justify-center gap-2 rounded-[10px] px-4 py-2.5 text-sm font-semibold shadow-lg shadow-black/40 xl:shadow-none disabled:opacity-60 cursor-pointer"
            >
              {running ? (
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
              ) : (
                <Play className="h-4 w-4" aria-hidden="true" />
              )}
              <span className="truncate">
                {running
                  ? "Executing query..."
                  : `POST /collections/${fullCollectionPreview}/query`}
              </span>
            </button>
          </div>
        </form>

        {/* Response Inspector */}
        <section
          aria-label="Query response inspector"
          className="xl:col-span-6 flex flex-col rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] overflow-hidden"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--line)] px-5 py-3.5">
            <div className="flex items-center gap-2">
              <FlaskConical className="h-4 w-4 text-[var(--brand)]" aria-hidden="true" />
              <h2 className="text-sm font-semibold text-[var(--text)]">Engine Response</h2>
            </div>

            {responseState && (
              <div className="flex flex-wrap items-center gap-2">
                <div
                  role="tablist"
                  aria-label="Response view mode"
                  className="inline-flex rounded-lg border border-[var(--line)] bg-[var(--canvas)] p-0.5"
                >
                  <button
                    type="button"
                    role="tab"
                    aria-selected={viewMode === "cards"}
                    onClick={() => setViewMode("cards")}
                    className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium cursor-pointer ${
                      viewMode === "cards"
                        ? "bg-[var(--brand)]/15 text-[var(--brand)] font-semibold"
                        : "text-[var(--text-secondary)] hover:text-[var(--text)]"
                    }`}
                  >
                    <LayoutGrid className="h-3 w-3" aria-hidden="true" />
                    <span>Cards</span>
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={viewMode === "json"}
                    onClick={() => setViewMode("json")}
                    className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium cursor-pointer ${
                      viewMode === "json"
                        ? "bg-[var(--brand)]/15 text-[var(--brand)] font-semibold"
                        : "text-[var(--text-secondary)] hover:text-[var(--text)]"
                    }`}
                  >
                    <Code2 className="h-3 w-3" aria-hidden="true" />
                    <span>Raw JSON</span>
                  </button>
                </div>

                <StatusPill
                  tone={
                    responseState.status >= 200 && responseState.status < 300
                      ? "success"
                      : "danger"
                  }
                >
                  HTTP {responseState.status}
                </StatusPill>

                {latencyMs !== null && (
                  <span
                    className="rounded-md border border-[var(--line)] bg-[var(--canvas)] px-2 py-0.5 font-mono-tabular text-[11px] text-[var(--brand)]"
                    title={`${responseState.body.latency_micros} µs`}
                  >
                    {latencyMs} ms
                  </span>
                )}

                {responseState.requestId && (
                  <div className="inline-flex items-center gap-1 rounded-md border border-[var(--line)] bg-[var(--canvas)] pl-2 pr-0.5 py-0.5">
                    <span className="font-mono text-[10px] text-[var(--text-tertiary)]">
                      req:{responseState.requestId.slice(0, 8)}
                    </span>
                    <CopyButton
                      value={responseState.requestId}
                      iconOnly
                      ariaLabel="Copy X-Request-Id header"
                      className="!border-0 !bg-transparent !px-1 !py-0.5"
                    />
                  </div>
                )}

                <CopyButton value={formattedJson} ariaLabel="Copy JSON response" />
              </div>
            )}
          </div>

          <div className="flex-1 bg-[var(--canvas)] p-5 min-h-[420px] overflow-auto">
            {!responseState ? (
              <div className="flex h-full min-h-[360px] flex-col items-center justify-center text-center text-xs text-[var(--text-secondary)]">
                <FlaskConical className="h-7 w-7 text-[var(--line-strong)]" aria-hidden="true" />
                <p className="mt-3 font-mono text-[var(--text)]">Ready for live query execution</p>
                <p className="mt-1 max-w-sm">
                  Paste your <code className="text-[var(--brand)]">sk_sutra_...</code> key, click{" "}
                  <strong>Create &amp; Seed v6.3 Sample Docs (TTL + Supersede)</strong>, and execute
                  hybrid ranking.
                </p>
              </div>
            ) : viewMode === "cards" && Array.isArray(responseState.body.results) ? (
              <ResultScoreCards results={responseState.body.results} />
            ) : (
              <pre className="font-mono text-xs leading-relaxed text-[var(--text)]">
                <code>{formattedJson}</code>
              </pre>
            )}
          </div>
        </section>
      </div>

      {/* Recent Activity / Request Inspector */}
      <section className="rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--line)] px-5 py-3.5">
          <button
            type="button"
            onClick={() => setHistoryOpen((prev) => !prev)}
            className="inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[var(--text)] cursor-pointer"
          >
            <History className="h-4 w-4 text-[var(--brand)]" aria-hidden="true" />
            <span>Recent Activity ({history.length} / 15)</span>
            <ChevronDown
              className={`h-3.5 w-3.5 text-[var(--text-tertiary)] transition-transform ${
                historyOpen ? "rotate-180" : ""
              }`}
              aria-hidden="true"
            />
          </button>

          {history.length > 0 && (
            <button
              type="button"
              onClick={() => {
                clearHistoryEntries(historyStorageKey);
                setInspectedId(null);
              }}
              className="inline-flex items-center gap-1 rounded-lg border border-[var(--line)] px-2.5 py-1 text-[11px] text-[var(--text-secondary)] hover:border-[var(--danger)]/40 hover:text-[var(--danger)] cursor-pointer"
            >
              <Trash2 className="h-3 w-3" aria-hidden="true" />
              <span>Clear history</span>
            </button>
          )}
        </div>

        {historyOpen && (
          <div className="divide-y divide-[var(--line)]">
            {history.length === 0 ? (
              <div className="p-6 text-center text-xs text-[var(--text-secondary)]">
                Executed queries appear here for 1-click payload inspection and re-runs (secrets are
                never saved).
              </div>
            ) : (
              history.map((entry) => {
                const isInspected = inspectedId === entry.id;
                const ok = entry.status >= 200 && entry.status < 300;
                return (
                  <div key={entry.id} className="bg-[var(--canvas)]/50">
                    <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3 text-xs">
                      <div className="flex flex-wrap items-center gap-2.5 min-w-0">
                        <StatusPill tone={ok ? "success" : "danger"} className="text-[10px]">
                          {entry.method} {entry.status}
                        </StatusPill>
                        <code className="truncate font-mono text-[var(--text)]">
                          {entry.collection}
                        </code>
                        {entry.latency_ms !== null && (
                          <span className="font-mono-tabular text-[11px] text-[var(--brand)]">
                            {entry.latency_ms} ms
                          </span>
                        )}
                        {entry.request_id && (
                          <span className="hidden sm:inline font-mono text-[10px] text-[var(--text-tertiary)]">
                            req:{entry.request_id.slice(0, 8)}
                          </span>
                        )}
                        <span className="font-mono text-[10px] text-[var(--text-tertiary)]">
                          {new Date(entry.timestamp).toLocaleTimeString()}
                        </span>
                      </div>

                      <div className="flex items-center gap-2 shrink-0">
                        <button
                          type="button"
                          onClick={() => setInspectedId(isInspected ? null : entry.id)}
                          className="rounded-lg border border-[var(--line)] bg-[var(--surface-1)] px-2.5 py-1 text-[11px] font-medium text-[var(--text)] hover:border-[var(--brand)]/40 cursor-pointer"
                        >
                          {isInspected ? "Hide" : "Inspect"}
                        </button>
                        <button
                          type="button"
                          disabled={running}
                          onClick={() => void handleRerunHistory(entry)}
                          className="inline-flex items-center gap-1 rounded-lg border border-[var(--brand)]/40 bg-[var(--brand)]/10 px-2.5 py-1 text-[11px] font-semibold text-[var(--brand)] hover:bg-[var(--brand)] hover:text-[#041418] disabled:opacity-50 cursor-pointer"
                        >
                          <RotateCw className="h-3 w-3" aria-hidden="true" />
                          <span>Re-run</span>
                        </button>
                      </div>
                    </div>

                    {isInspected && (
                      <div className="grid grid-cols-1 gap-4 border-t border-[var(--line)] bg-[var(--canvas)] p-4 lg:grid-cols-2">
                        <div>
                          <div className="mb-1.5 font-mono text-[10px] uppercase tracking-wider text-[var(--text-tertiary)]">
                            Request Payload (sanitized)
                          </div>
                          <pre className="max-h-56 overflow-auto rounded-lg border border-[var(--line)] bg-[var(--surface-1)] p-3 font-mono text-[11px] text-[var(--text)]">
                            <code>{JSON.stringify(entry.payload, null, 2)}</code>
                          </pre>
                        </div>
                        <div>
                          <div className="mb-1.5 font-mono text-[10px] uppercase tracking-wider text-[var(--text-tertiary)]">
                            Response Body
                          </div>
                          <pre className="max-h-56 overflow-auto rounded-lg border border-[var(--line)] bg-[var(--surface-1)] p-3 font-mono text-[11px] text-[var(--text)]">
                            <code>{JSON.stringify(entry.response, null, 2)}</code>
                          </pre>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </div>
        )}
      </section>
    </div>
  );
}
