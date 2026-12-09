"use client";

import { useState, type FormEvent } from "react";
import {
  AlertTriangle,
  Calendar,
  Clock,
  Eye,
  EyeOff,
  FlaskConical,
  Loader2,
  Play,
} from "lucide-react";
import { CopyButton } from "@/components/CopyButton";
import { useDashboard } from "@/components/DashboardContext";
import type { QueryLabUpstreamBody, TimeDecayCurve } from "@/lib/types";

type DateOperator = "$gte" | "$gt" | "$lte" | "$lt";

export function QueryLabClient() {
  const { profile } = useDashboard();

  // Memory-only key state: never persisted to localStorage, cookies, or Supabase
  const [apiKey, setApiKey] = useState("");
  const [showKey, setShowKey] = useState(false);

  const [collectionSuffix, setCollectionSuffix] = useState("docs");
  const [queryText, setQueryText] = useState("hybrid vector search crash recovery");
  const [vectorEnabled, setVectorEnabled] = useState(false);
  const [vectorJson, setVectorJson] = useState("[0.9, 0.1, 0.0, 0.0]");
  const [topK, setTopK] = useState(5);
  const [hybrid, setHybrid] = useState(true);

  const [timeDecayEnabled, setTimeDecayEnabled] = useState(true);
  const [decayField, setDecayField] = useState("published_at");
  const [decayScaleSeconds, setDecayScaleSeconds] = useState(86400);
  const [decayCurve, setDecayCurve] = useState<TimeDecayCurve>("exponential");
  const [decayWeight, setDecayWeight] = useState(0.65);

  const [dateFilterEnabled, setDateFilterEnabled] = useState(false);
  const [dateField, setDateField] = useState("published_at");
  const [dateOp, setDateOp] = useState<DateOperator>("$gte");
  const [dateIso, setDateIso] = useState("2026-01-01T00:00:00Z");

  const [running, setRunning] = useState(false);
  const [clientError, setClientError] = useState<string | null>(null);
  const [responseState, setResponseState] = useState<{
    status: number;
    collection: string;
    requestId: string | null;
    body: QueryLabUpstreamBody;
  } | null>(null);

  const fullCollectionPreview = `${profile.tenant_namespace}_${collectionSuffix.trim() || "docs"}`;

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

    const payload: Record<string, unknown> = {
      apiKey: apiKey.trim(),
      collectionSuffix: collectionSuffix.trim(),
      text: queryText,
      top_k: topK,
      hybrid,
    };

    if (parsedVector) {
      payload.vector = parsedVector;
    }

    if (timeDecayEnabled) {
      payload.time_decay = {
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
      payload.filter = {
        [f]: {
          [dateOp]: v,
        },
      };
    }

    setRunning(true);
    try {
      const res = await fetch("/api/query-lab", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      const requestId = res.headers.get("X-Request-Id");
      const collection =
        res.headers.get("X-Sutra-Collection") || fullCollectionPreview;
      const body = (await res.json()) as QueryLabUpstreamBody;

      setResponseState({
        status: res.status,
        collection,
        requestId,
        body,
      });
    } catch (err) {
      setClientError(
        err instanceof Error ? err.message : "Failed to run Query Lab request.",
      );
    } finally {
      setRunning(false);
    }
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
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-[#FAFAFA]">
          Query Lab
        </h1>
        <p className="mt-1 text-sm text-[#A1A1AA]">
          Test Hybrid RRF, Time-Decay ranking, and ISO-8601 date filters live via server
          proxy. Your pasted secret stays in browser memory only.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Request Builder */}
        <form
          onSubmit={handleSubmit}
          className="xl:col-span-6 space-y-5 rounded-lg border border-[#27272A] bg-[#111114] p-5"
        >
          {/* Ephemeral API Key */}
          <div>
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor="query-lab-api-key"
                className="text-xs font-medium text-[#FAFAFA]"
              >
                Secret API Key
              </label>
              <span className="font-mono text-[10px] uppercase tracking-wider text-[#22C55E]">
                Memory-only · Never saved
              </span>
            </div>
            <div className="mt-1.5 flex items-center gap-2">
              <input
                id="query-lab-api-key"
                type={showKey ? "text" : "password"}
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder="sk_sutra_..."
                autoComplete="off"
                spellCheck={false}
                className="w-full rounded-md border border-[#27272A] bg-[#09090B] px-3 py-2 font-mono text-xs text-[#F59E0B] placeholder:text-[#52525B]"
              />
              <button
                type="button"
                onClick={() => setShowKey((prev) => !prev)}
                aria-label={showKey ? "Hide API key" : "Reveal API key"}
                className="rounded-md border border-[#27272A] bg-[#09090B] p-2 text-[#A1A1AA] hover:text-[#FAFAFA] cursor-pointer"
              >
                {showKey ? (
                  <EyeOff className="h-4 w-4" aria-hidden="true" />
                ) : (
                  <Eye className="h-4 w-4" aria-hidden="true" />
                )}
              </button>
            </div>
          </div>

          {/* Prefixed Collection Input */}
          <div>
            <label
              htmlFor="query-lab-collection"
              className="block text-xs font-medium text-[#FAFAFA]"
            >
              Collection Name
            </label>
            <div className="mt-1.5 flex items-stretch overflow-hidden rounded-md border border-[#27272A] bg-[#09090B]">
              <span className="flex items-center border-r border-[#27272A] bg-[#18181C] px-3 font-mono text-xs text-[#F59E0B] select-none">
                {profile.tenant_namespace}_
              </span>
              <input
                id="query-lab-collection"
                type="text"
                value={collectionSuffix}
                onChange={(e) => setCollectionSuffix(e.target.value)}
                placeholder="docs"
                spellCheck={false}
                className="w-full bg-transparent px-3 py-2 font-mono text-xs text-[#FAFAFA] placeholder:text-[#52525B] focus:outline-none"
              />
            </div>
          </div>

          {/* Query Text & Controls */}
          <div>
            <label
              htmlFor="query-lab-text"
              className="block text-xs font-medium text-[#FAFAFA]"
            >
              Search Query Text
            </label>
            <textarea
              id="query-lab-text"
              rows={2}
              value={queryText}
              onChange={(e) => setQueryText(e.target.value)}
              placeholder="Enter text query for BM25 / hybrid search..."
              className="mt-1.5 w-full rounded-md border border-[#27272A] bg-[#09090B] px-3 py-2 text-xs text-[#FAFAFA] placeholder:text-[#52525B]"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label
                htmlFor="query-lab-topk"
                className="block text-xs font-medium text-[#A1A1AA]"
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
                className="mt-1 w-full rounded-md border border-[#27272A] bg-[#09090B] px-3 py-1.5 font-mono-tabular text-xs text-[#FAFAFA]"
              />
            </div>

            <div className="flex flex-col justify-end gap-2 pb-1">
              <label className="inline-flex items-center gap-2 text-xs text-[#FAFAFA] cursor-pointer">
                <input
                  type="checkbox"
                  checked={hybrid}
                  onChange={(e) => setHybrid(e.target.checked)}
                  className="h-4 w-4 accent-[#F59E0B]"
                />
                <span>Hybrid RRF Fusion</span>
              </label>
              <label className="inline-flex items-center gap-2 text-xs text-[#A1A1AA] cursor-pointer">
                <input
                  type="checkbox"
                  checked={vectorEnabled}
                  onChange={(e) => setVectorEnabled(e.target.checked)}
                  className="h-4 w-4 accent-[#F59E0B]"
                />
                <span>Include Dense Vector</span>
              </label>
            </div>
          </div>

          {vectorEnabled && (
            <div>
              <label
                htmlFor="query-lab-vector"
                className="block text-xs font-medium text-[#A1A1AA]"
              >
                Dense Vector (JSON float array)
              </label>
              <input
                id="query-lab-vector"
                type="text"
                value={vectorJson}
                onChange={(e) => setVectorJson(e.target.value)}
                className="mt-1 w-full rounded-md border border-[#27272A] bg-[#09090B] px-3 py-2 font-mono text-xs text-[#FAFAFA]"
              />
            </div>
          )}

          {/* Optional Time-Decay RRF */}
          <fieldset className="rounded-md border border-[#27272A] bg-[#09090B] p-4 space-y-3">
            <legend className="px-1 text-xs font-medium text-[#FAFAFA]">
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={timeDecayEnabled}
                  onChange={(e) => setTimeDecayEnabled(e.target.checked)}
                  className="h-4 w-4 accent-[#F59E0B]"
                />
                <Clock className="h-3.5 w-3.5 text-[#F59E0B]" aria-hidden="true" />
                <span>Time-Decay RRF Boost</span>
              </label>
            </legend>

            {timeDecayEnabled && (
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label
                    htmlFor="decay-field"
                    className="block text-[11px] text-[#A1A1AA]"
                  >
                    Metadata Field
                  </label>
                  <input
                    id="decay-field"
                    type="text"
                    value={decayField}
                    onChange={(e) => setDecayField(e.target.value)}
                    className="mt-1 w-full rounded border border-[#27272A] bg-[#111114] px-2.5 py-1.5 font-mono text-xs text-[#FAFAFA]"
                  />
                </div>
                <div>
                  <label
                    htmlFor="decay-scale"
                    className="block text-[11px] text-[#A1A1AA]"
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
                    className="mt-1 w-full rounded border border-[#27272A] bg-[#111114] px-2.5 py-1.5 font-mono-tabular text-xs text-[#FAFAFA]"
                  />
                </div>
                <div>
                  <label
                    htmlFor="decay-curve"
                    className="block text-[11px] text-[#A1A1AA]"
                  >
                    Curve
                  </label>
                  <select
                    id="decay-curve"
                    value={decayCurve}
                    onChange={(e) => setDecayCurve(e.target.value as TimeDecayCurve)}
                    className="mt-1 w-full rounded border border-[#27272A] bg-[#111114] px-2.5 py-1.5 font-mono text-xs text-[#FAFAFA]"
                  >
                    <option value="exponential">exponential</option>
                    <option value="linear">linear</option>
                    <option value="gaussian">gaussian</option>
                  </select>
                </div>
                <div>
                  <label
                    htmlFor="decay-weight"
                    className="block text-[11px] text-[#A1A1AA]"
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
                    className="mt-1 w-full rounded border border-[#27272A] bg-[#111114] px-2.5 py-1.5 font-mono-tabular text-xs text-[#FAFAFA]"
                  />
                </div>
              </div>
            )}
          </fieldset>

          {/* Optional ISO-8601 Date Filter */}
          <fieldset className="rounded-md border border-[#27272A] bg-[#09090B] p-4 space-y-3">
            <legend className="px-1 text-xs font-medium text-[#FAFAFA]">
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={dateFilterEnabled}
                  onChange={(e) => setDateFilterEnabled(e.target.checked)}
                  className="h-4 w-4 accent-[#F59E0B]"
                />
                <Calendar className="h-3.5 w-3.5 text-[#F59E0B]" aria-hidden="true" />
                <span>ISO-8601 Date Filter</span>
              </label>
            </legend>

            {dateFilterEnabled && (
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-5">
                <div className="sm:col-span-2">
                  <label
                    htmlFor="date-filter-field"
                    className="block text-[11px] text-[#A1A1AA]"
                  >
                    Field
                  </label>
                  <input
                    id="date-filter-field"
                    type="text"
                    value={dateField}
                    onChange={(e) => setDateField(e.target.value)}
                    className="mt-1 w-full rounded border border-[#27272A] bg-[#111114] px-2.5 py-1.5 font-mono text-xs text-[#FAFAFA]"
                  />
                </div>
                <div>
                  <label
                    htmlFor="date-filter-op"
                    className="block text-[11px] text-[#A1A1AA]"
                  >
                    Op
                  </label>
                  <select
                    id="date-filter-op"
                    value={dateOp}
                    onChange={(e) => setDateOp(e.target.value as DateOperator)}
                    className="mt-1 w-full rounded border border-[#27272A] bg-[#111114] px-2 py-1.5 font-mono text-xs text-[#FAFAFA]"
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
                    className="block text-[11px] text-[#A1A1AA]"
                  >
                    RFC-3339 Timestamp
                  </label>
                  <input
                    id="date-filter-value"
                    type="text"
                    value={dateIso}
                    onChange={(e) => setDateIso(e.target.value)}
                    placeholder="2026-01-01T00:00:00Z"
                    className="mt-1 w-full rounded border border-[#27272A] bg-[#111114] px-2.5 py-1.5 font-mono text-xs text-[#FAFAFA]"
                  />
                </div>
              </div>
            )}
          </fieldset>

          {clientError && (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-md border border-[#EF4444]/40 bg-[#EF4444]/10 p-3 text-xs text-[#FCA5A5]"
            >
              <AlertTriangle className="h-4 w-4 shrink-0 text-[#EF4444] mt-0.5" aria-hidden="true" />
              <span>{clientError}</span>
            </div>
          )}

          <button
            type="submit"
            disabled={running}
            className="w-full inline-flex items-center justify-center gap-2 rounded-md bg-[#F59E0B] px-4 py-2.5 text-sm font-semibold text-[#09090B] transition-colors hover:bg-[#D97706] disabled:opacity-60 cursor-pointer"
          >
            {running ? (
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            ) : (
              <Play className="h-4 w-4" aria-hidden="true" />
            )}
            <span>
              {running
                ? "Executing query..."
                : `POST /collections/${fullCollectionPreview}/query`}
            </span>
          </button>
        </form>

        {/* Response Inspector */}
        <section
          aria-label="Query response inspector"
          className="xl:col-span-6 flex flex-col rounded-lg border border-[#27272A] bg-[#111114] overflow-hidden"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#27272A] px-5 py-3.5">
            <div className="flex items-center gap-2">
              <FlaskConical className="h-4 w-4 text-[#F59E0B]" aria-hidden="true" />
              <h2 className="text-sm font-semibold text-[#FAFAFA]">Engine Response</h2>
            </div>

            {responseState && (
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className={`rounded-full border px-2 py-0.5 font-mono-tabular text-[11px] font-semibold ${
                    responseState.status >= 200 && responseState.status < 300
                      ? "border-[#22C55E]/40 bg-[#22C55E]/10 text-[#22C55E]"
                      : "border-[#EF4444]/40 bg-[#EF4444]/10 text-[#EF4444]"
                  }`}
                >
                  HTTP {responseState.status}
                </span>

                {latencyMs !== null && (
                  <span
                    className="rounded border border-[#27272A] bg-[#09090B] px-2 py-0.5 font-mono-tabular text-[11px] text-[#F59E0B]"
                    title={`${responseState.body.latency_micros} µs`}
                  >
                    {latencyMs} ms
                  </span>
                )}

                {responseState.requestId && (
                  <div className="inline-flex items-center gap-1 rounded border border-[#27272A] bg-[#09090B] pl-2 pr-0.5 py-0.5">
                    <span className="font-mono text-[10px] text-[#A1A1AA]">
                      req:{responseState.requestId.slice(0, 8)}
                    </span>
                    <CopyButton
                      value={responseState.requestId}
                      iconOnly
                      ariaLabel="Copy X-Request-Id header"
                      className="border-0 bg-transparent px-1 py-0.5"
                    />
                  </div>
                )}

                <CopyButton
                  value={formattedJson}
                  ariaLabel="Copy JSON response"
                />
              </div>
            )}
          </div>

          <div className="flex-1 bg-[#09090B] p-5 min-h-[380px] overflow-auto">
            {!responseState ? (
              <div className="flex h-full min-h-[340px] flex-col items-center justify-center text-center text-xs text-[#A1A1AA]">
                <FlaskConical className="h-7 w-7 text-[#27272A]" aria-hidden="true" />
                <p className="mt-3 font-mono text-[#FAFAFA]">Ready for live query execution</p>
                <p className="mt-1 max-w-sm">
                  Requests forward via <code className="text-[#F59E0B]">/api/query-lab</code> to{" "}
                  <code className="text-[#F59E0B]">
                    /collections/{fullCollectionPreview}/query
                  </code>
                  .
                </p>
              </div>
            ) : (
              <pre className="font-mono text-xs leading-relaxed text-[#FAFAFA]">
                <code>{formattedJson}</code>
              </pre>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
