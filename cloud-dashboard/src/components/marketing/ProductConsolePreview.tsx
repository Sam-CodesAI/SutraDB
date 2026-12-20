"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { motion, useReducedMotion } from "motion/react";
import { Clock, Database, Search, Sparkles, Tag } from "lucide-react";
import { SlidingTabPill } from "@/components/motion";
import { StatusPill } from "@/components/ui/StatusPill";

type SignalMode = "dense" | "bm25" | "decay";
export type PresetId = "exact-id" | "deploy-region" | "expired-notes";

interface DemoRecord {
  id: string;
  text: string;
  meta: string;
  age: string;
  ttl?: string;
  status?: "active" | "superseded" | "expired";
  denseScore: number;
  bm25Score: number;
  decayFactor: number;
}

interface PresetQuery {
  id: PresetId;
  label: string;
  query: string;
  filter: string;
  latencyMs: string;
  records: DemoRecord[];
}

const PRESETS: readonly PresetQuery[] = [
  {
    id: "exact-id",
    label: "exact ID sk-stg-0041",
    query: "rotation status for sk-stg-0041",
    filter: "env = 'staging'",
    latencyMs: "0.34 ms",
    records: [
      {
        id: "mem_901",
        text: "Rotated staging token sk-stg-0041; valid until next Tuesday.",
        meta: "key: staging_token",
        age: "2h ago",
        ttl: "ttl 7d",
        status: "active",
        denseScore: 0.72,
        bm25Score: 0.99,
        decayFactor: 0.97,
      },
      {
        id: "mem_712",
        text: "Staging credential rotation runbook for CI deploy runners.",
        meta: "cat: runbook",
        age: "11d ago",
        status: "active",
        denseScore: 0.89,
        bm25Score: 0.34,
        decayFactor: 0.54,
      },
      {
        id: "mem_405",
        text: "Legacy token sk-stg-0019 retired after sandbox migration.",
        meta: "key: old_token",
        age: "28d ago",
        status: "superseded",
        denseScore: 0.68,
        bm25Score: 0.42,
        decayFactor: 0.28,
      },
    ],
  },
  {
    id: "deploy-region",
    label: "latest deploy region",
    query: "preferred staging deploy region",
    filter: "kind = 'preference'",
    latencyMs: "0.29 ms",
    records: [
      {
        id: "mem_944",
        text: "Move staging workloads to eu-west-1 for lower EU webhook latency.",
        meta: "key: deploy_region",
        age: "35m ago",
        ttl: "ttl 30d",
        status: "active",
        denseScore: 0.88,
        bm25Score: 0.92,
        decayFactor: 0.99,
      },
      {
        id: "mem_518",
        text: "Default staging deploys to us-east-1 while cluster stabilizes.",
        meta: "cat: infra_note",
        age: "19d ago",
        status: "active",
        denseScore: 0.94,
        bm25Score: 0.81,
        decayFactor: 0.38,
      },
      {
        id: "mem_389",
        text: "Edge TLS proxy terminates in Frankfurt before loopback :8765.",
        meta: "cat: networking",
        age: "6d ago",
        status: "active",
        denseScore: 0.71,
        bm25Score: 0.48,
        decayFactor: 0.74,
      },
    ],
  },
  {
    id: "expired-notes",
    label: "expired session notes",
    query: "user checkout debugging context",
    filter: "expires_at > now",
    latencyMs: "0.22 ms",
    records: [
      {
        id: "mem_982",
        text: "Verified retry header on Idempotency-Key; checkout timeout resolved.",
        meta: "key: checkout_bug",
        age: "18m ago",
        ttl: "ttl 24h",
        status: "active",
        denseScore: 0.91,
        bm25Score: 0.88,
        decayFactor: 0.99,
      },
      {
        id: "mem_930",
        text: "Temporary cart trace IDs saved during staging load test.",
        meta: "key: load_trace",
        age: "4h ago",
        ttl: "ttl 12h",
        status: "active",
        denseScore: 0.79,
        bm25Score: 0.61,
        decayFactor: 0.86,
      },
      {
        id: "mem_811",
        text: "Filtered out automatically at query time (expires_at elapsed).",
        meta: "ttl elapsed",
        age: "2d ago",
        status: "expired",
        denseScore: 0.95,
        bm25Score: 0.94,
        decayFactor: 0.15,
      },
    ],
  },
];

const SIGNALS: readonly { id: SignalMode; label: string; dotClass: string }[] = [
  { id: "dense", label: "Dense", dotClass: "bg-[var(--violet)]" },
  { id: "bm25", label: "BM25", dotClass: "bg-[var(--brand)]" },
  { id: "decay", label: "Time-Decay", dotClass: "bg-[var(--amber)]" },
];

function computeScore(record: DemoRecord, enabled: Record<SignalMode, boolean>): number {
  if (record.status === "expired") return 0;

  let base = 0;
  let weightSum = 0;

  if (enabled.dense) {
    base += record.denseScore * 0.48;
    weightSum += 0.48;
  }
  if (enabled.bm25) {
    base += record.bm25Score * 0.52;
    weightSum += 0.52;
  }

  const normalized = weightSum > 0 ? base / weightSum : record.denseScore * 0.5;
  if (!enabled.decay) return Math.min(0.99, Math.max(0.05, normalized));

  const w = 0.42;
  const decayed = normalized * (1 - w + w * record.decayFactor);
  return Math.min(0.99, Math.max(0.05, decayed));
}

export interface ProductConsolePreviewProps {
  onPresetSelect?: (presetId: PresetId) => void;
}

export function ProductConsolePreview({ onPresetSelect }: ProductConsolePreviewProps = {}) {
  const reduced = useReducedMotion();
  const [presetId, setPresetId] = useState<PresetId>("exact-id");
  const [signals, setSignals] = useState<Record<SignalMode, boolean>>({
    dense: true,
    bm25: true,
    decay: true,
  });

  // Brief live typing reveal on initial mount only; cancels if user switches presets
  const initialQuery = PRESETS[0].query;
  const [typedLength, setTypedLength] = useState<number>(initialQuery.length);
  const [hasTypedOnce, setHasTypedOnce] = useState(false);
  const typingCancelledRef = useRef(false);

  useEffect(() => {
    if (reduced || hasTypedOnce || typingCancelledRef.current) return;
    let cursor = 0;
    const step = window.setInterval(() => {
      if (typingCancelledRef.current) {
        window.clearInterval(step);
        return;
      }
      cursor += 1;
      setTypedLength(cursor);
      if (cursor >= initialQuery.length) {
        window.clearInterval(step);
        setHasTypedOnce(true);
      }
    }, 34);
    const kick = window.setTimeout(() => {
      if (!typingCancelledRef.current) setTypedLength(1);
    }, 120);
    return () => {
      window.clearInterval(step);
      window.clearTimeout(kick);
    };
  }, [reduced, hasTypedOnce, initialQuery.length]);

  const preset = PRESETS.find((p) => p.id === presetId) ?? PRESETS[0];
  const isTyping = !reduced && presetId === "exact-id" && !hasTypedOnce;
  const displayedQuery = isTyping ? preset.query.slice(0, typedLength) : preset.query;

  const ranked = useMemo(() => {
    return preset.records
      .map((record) => ({
        record,
        score: computeScore(record, signals),
      }))
      .sort((a, b) => {
        if (a.record.status === "expired" && b.record.status !== "expired") return 1;
        if (b.record.status === "expired" && a.record.status !== "expired") return -1;
        return b.score - a.score;
      });
  }, [preset, signals]);

  const handleSelectPreset = (nextId: PresetId) => {
    typingCancelledRef.current = true;
    setHasTypedOnce(true);
    setTypedLength(PRESETS[0].query.length);
    setPresetId(nextId);
    onPresetSelect?.(nextId);
  };

  const toggleSignal = (mode: SignalMode) => {
    setSignals((prev) => {
      const next = { ...prev, [mode]: !prev[mode] };
      if (!next.dense && !next.bm25) {
        return prev;
      }
      return next;
    });
    onPresetSelect?.(presetId);
  };

  return (
    <div className="border-beam specular-top rounded-2xl bg-[var(--canvas-raised)]/92 backdrop-blur-md">
      {/* Inner wrapper holds overflow-hidden so .border-beam::before is never clipped */}
      <div className="overflow-hidden rounded-[inherit]">
        {/* Window Chrome */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--line)] bg-[var(--surface-1)]/90 px-4 py-2.5">
          <div className="flex items-center gap-2 min-w-0">
            <div className="flex items-center gap-1.5 shrink-0" aria-hidden="true">
              <span className="h-2.5 w-2.5 rounded-full bg-[var(--line-strong)]" />
              <span className="h-2.5 w-2.5 rounded-full bg-[var(--line-strong)]" />
              <span className="h-2.5 w-2.5 rounded-full bg-[var(--line-strong)]" />
            </div>
            <div className="flex items-center gap-1.5 pl-2 font-mono text-[11px] text-[var(--text-secondary)] truncate">
              <Database className="h-3 w-3 shrink-0 text-[var(--brand)]" aria-hidden="true" />
              <span className="truncate">t_9f1a_memory</span>
            </div>
          </div>

          <StatusPill tone="neutral" mono={false} className="text-[10px] py-0.5 px-2">
            Interactive demo · illustrative sample data
          </StatusPill>
        </div>

        {/* Preset Query Tabs with shared layoutId glass pill */}
        <div
          role="tablist"
          aria-label="Demo query presets"
          className="flex items-center gap-1.5 overflow-x-auto border-b border-[var(--line)] bg-[var(--canvas)]/70 px-3 py-2"
        >
          {PRESETS.map((item) => {
            const active = item.id === presetId;
            return (
              <button
                key={item.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => handleSelectPreset(item.id)}
                className={`relative rounded-lg px-2.5 py-1 font-mono text-[11px] transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  active
                    ? "text-[var(--brand)]"
                    : "text-[var(--text-tertiary)] hover:text-[var(--text-secondary)]"
                }`}
              >
                {active && (
                  <SlidingTabPill
                    layoutId="console-preset-pill"
                    className="border border-[var(--brand)]/40 bg-[var(--brand)]/12"
                  />
                )}
                <span className="relative z-10">{item.label}</span>
              </button>
            );
          })}
        </div>

        {/* Query Bar + Signal Mode Pills */}
        <div className="space-y-3 border-b border-[var(--line)] bg-[var(--canvas)]/88 p-4">
          <div className="flex items-center justify-between gap-2 rounded-xl border border-[var(--line-strong)] bg-[var(--surface-1)] px-3 py-2.5">
            <div className="flex min-w-0 items-center gap-2">
              <Search className="h-3.5 w-3.5 shrink-0 text-[var(--brand)]" aria-hidden="true" />
              <span className="truncate font-mono text-xs text-[var(--text)]">
                {displayedQuery}
                {isTyping && (
                  <span
                    aria-hidden="true"
                    className="ml-0.5 inline-block h-3.5 w-[2px] align-middle bg-[var(--brand)] animate-pulse"
                  />
                )}
              </span>
            </div>
            <span className="shrink-0 rounded-md border border-[var(--success)]/30 bg-[var(--success)]/10 px-1.5 py-0.5 font-mono tabular-nums text-[10px] font-semibold text-[var(--success)]">
              {preset.latencyMs}
            </span>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Retrieval signals">
              {SIGNALS.map((sig) => {
                const active = signals[sig.id];
                return (
                  <button
                    key={sig.id}
                    type="button"
                    aria-pressed={active}
                    onClick={() => toggleSignal(sig.id)}
                    className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-mono text-[10px] font-medium transition-colors cursor-pointer ${
                      active
                        ? "border-[var(--line-strong)] bg-[var(--surface-2)] text-[var(--text)]"
                        : "border-[var(--line)] bg-transparent text-[var(--text-tertiary)] hover:text-[var(--text-secondary)]"
                    }`}
                  >
                    <span
                      className={`h-1.5 w-1.5 rounded-full transition-opacity ${sig.dotClass} ${
                        active ? "opacity-100" : "opacity-30"
                      }`}
                      aria-hidden="true"
                    />
                    <span>{sig.label}</span>
                  </button>
                );
              })}
            </div>
            <span className="font-mono text-[10px] text-[var(--text-tertiary)] truncate">
              filter: {preset.filter}
            </span>
          </div>
        </div>

        {/* Ranked Memory Results */}
        <div className="divide-y divide-[var(--line)] bg-[var(--canvas-raised)]/95">
          {ranked.map(({ record, score }, index) => {
            const isExpired = record.status === "expired";
            const ratio = isExpired ? 0 : Math.max(0.04, Math.min(1, score));
            const barColor =
              index === 0 && !isExpired
                ? "bg-[var(--brand)]"
                : record.status === "superseded"
                  ? "bg-[var(--text-tertiary)]"
                  : "bg-[var(--violet)]/85";

            return (
              <motion.div
                key={record.id}
                layout={!reduced}
                transition={{ type: "spring", stiffness: 360, damping: 32 }}
                className={`p-3.5 transition-opacity duration-200 ${
                  isExpired ? "opacity-55 bg-[var(--canvas)]/50" : ""
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-2 font-mono text-[10px]">
                    <span
                      className={`inline-flex h-4 w-4 shrink-0 items-center justify-center rounded font-semibold tabular-nums ${
                        isExpired
                          ? "bg-[var(--surface-2)] text-[var(--text-tertiary)]"
                          : index === 0
                            ? "bg-[var(--brand)]/18 text-[var(--brand)]"
                            : "bg-[var(--surface-2)] text-[var(--text-secondary)]"
                      }`}
                    >
                      {isExpired ? "—" : index + 1}
                    </span>
                    <span className="truncate text-[var(--text-secondary)]">{record.id}</span>
                    {isExpired && (
                      <span className="rounded border border-[var(--danger)]/35 bg-[var(--danger)]/10 px-1.5 py-0.2 text-[9px] uppercase tracking-wider text-[var(--danger)]">
                        TTL hidden
                      </span>
                    )}
                    {record.status === "superseded" && (
                      <span className="rounded border border-[var(--warning)]/35 bg-[var(--warning)]/10 px-1.5 py-0.2 text-[9px] uppercase tracking-wider text-[var(--warning)]">
                        superseded
                      </span>
                    )}
                  </div>

                  <span className="shrink-0 font-mono tabular-nums text-[11px] font-semibold text-[var(--text)]">
                    {isExpired ? "filtered" : score.toFixed(2)}
                  </span>
                </div>

                <p
                  className={`mt-1.5 text-xs leading-snug ${
                    isExpired
                      ? "line-through text-[var(--text-tertiary)]"
                      : "text-[var(--text)]"
                  }`}
                >
                  {record.text}
                </p>

                <div className="mt-2.5 flex items-center justify-between gap-3">
                  <div className="flex min-w-0 items-center gap-2.5 text-[10px] font-mono text-[var(--text-tertiary)]">
                    <span className="inline-flex items-center gap-1 truncate">
                      <Tag className="h-2.5 w-2.5 shrink-0" aria-hidden="true" />
                      <span className="truncate">{record.meta}</span>
                    </span>
                    <span className="inline-flex items-center gap-1 shrink-0">
                      <Clock className="h-2.5 w-2.5 shrink-0" aria-hidden="true" />
                      <span>{record.age}</span>
                    </span>
                    {record.ttl && (
                      <span className="hidden sm:inline shrink-0 text-[var(--success)]">
                        {record.ttl}
                      </span>
                    )}
                  </div>

                  <div
                    className="h-1.5 w-20 shrink-0 overflow-hidden rounded-full bg-[var(--surface-2)]"
                    aria-hidden="true"
                  >
                    <motion.div
                      initial={false}
                      animate={{ scaleX: ratio }}
                      transition={
                        reduced
                          ? { duration: 0 }
                          : { type: "spring", stiffness: 260, damping: 28 }
                      }
                      className={`h-full w-full origin-left rounded-full ${barColor}`}
                    />
                  </div>
                </div>
              </motion.div>
            );
          })}
        </div>

        {/* Footer Pipeline Mini-Indicator */}
        <div className="flex items-center justify-between gap-2 border-t border-[var(--line)] bg-[var(--surface-1)]/75 px-4 py-2 font-mono text-[10px] text-[var(--text-tertiary)]">
          <span className="inline-flex items-center gap-1.5 truncate">
            <Sparkles className="h-3 w-3 shrink-0 text-[var(--brand)]" aria-hidden="true" />
            <span className="truncate">
              RoaringBitmap → {signals.dense && signals.bm25 ? "RRF Fusion" : signals.bm25 ? "BM25" : "HNSW"}
              {signals.decay ? " → Time-Decay" : ""}
            </span>
          </span>
          <span className="shrink-0">top_k=3</span>
        </div>
      </div>
    </div>
  );
}
