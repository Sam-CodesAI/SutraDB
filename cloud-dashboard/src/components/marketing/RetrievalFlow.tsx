"use client";

import { useState } from "react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { ArrowDown, CheckCircle2, Clock, FileText, GitMerge, Sparkles } from "lucide-react";
import { SlidingTabPill } from "@/components/motion";
import { StatusPill } from "@/components/ui/StatusPill";

type PipelineMode = "vector" | "hybrid" | "decay";

interface ModeOutcome {
  id: PipelineMode;
  label: string;
  summary: string;
  topId: string;
  topBadge: string;
  topBadgeTone: "danger" | "warning" | "success";
  topText: string;
  reason: string;
  rows: { id: string; tag: string; age: string; score: string; active?: boolean }[];
}

const MODES: readonly ModeOutcome[] = [
  {
    id: "vector",
    label: "Vector Only",
    summary: "Semantic similarity alone blurs exact identifiers and treats stale preferences equally.",
    topId: "mem_518",
    topBadge: "Stale / wrong token",
    topBadgeTone: "danger",
    topText: "General staging checklist for us-east-1 deploy tokens.",
    reason: "High cosine similarity to 'staging deploy key', misses exact token sk-stg-0041 and ignores age.",
    rows: [
      { id: "mem_518", tag: "us-east-1", age: "19d ago", score: "0.91" },
      { id: "mem_712", tag: "runbook", age: "11d ago", score: "0.87" },
      { id: "mem_901", tag: "sk-stg-0041", age: "2h ago", score: "0.74" },
    ],
  },
  {
    id: "hybrid",
    label: "Hybrid RRF",
    summary: "Reciprocal Rank Fusion combines dense vectors and WAND-pruned BM25 in one query.",
    topId: "mem_405",
    topBadge: "Exact match, older fact",
    topBadgeTone: "warning",
    topText: "Previous eu-west-1 note mentioning staging key sk-stg-0041 before rotation.",
    reason: "BM25 locks onto sk-stg-0041 accurately, but without recency decay a superseded record ties the newest.",
    rows: [
      { id: "mem_405", tag: "sk-stg-0041", age: "14d ago", score: "0.88" },
      { id: "mem_901", tag: "sk-stg-0041", age: "2h ago", score: "0.86" },
      { id: "mem_712", tag: "runbook", age: "11d ago", score: "0.62" },
    ],
  },
  {
    id: "decay",
    label: "Hybrid + Time-Decay",
    summary: "Time-Decay RRF elevates the latest verified fact while keeping exact lexical precision.",
    topId: "mem_901",
    topBadge: "Best answer · #1",
    topBadgeTone: "success",
    topText: "Rotated staging key sk-stg-0041 for eu-west-1 deploys; valid 7 days.",
    reason: "Dense + BM25 lock on intent and token; exponential Time-Decay lifts the 2h-old record cleanly to #1.",
    rows: [
      { id: "mem_901", tag: "sk-stg-0041", age: "2h ago", score: "0.94", active: true },
      { id: "mem_405", tag: "sk-stg-0041", age: "14d ago", score: "0.52" },
      { id: "mem_712", tag: "runbook", age: "11d ago", score: "0.39" },
    ],
  },
];

export function RetrievalFlow() {
  const reduced = useReducedMotion();
  const [mode, setMode] = useState<PipelineMode>("decay");
  const outcome = MODES.find((m) => m.id === mode) ?? MODES[2];

  const denseActive = true;
  const bm25Active = mode === "hybrid" || mode === "decay";
  const rrfActive = mode === "hybrid" || mode === "decay";
  const decayActive = mode === "decay";

  return (
    <div className="space-y-6">
      {/* Mode Selector Bar */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div
          role="tablist"
          aria-label="Retrieval pipeline mode"
          className="inline-flex w-fit max-w-full flex-wrap items-center gap-1 rounded-xl border border-[var(--line)] bg-[var(--canvas-raised)] p-1"
        >
          {MODES.map((item) => {
            const active = item.id === mode;
            return (
              <button
                key={item.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setMode(item.id)}
                className={`relative rounded-lg px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                  active
                    ? "text-[var(--text)]"
                    : "text-[var(--text-secondary)] hover:text-[var(--text)]"
                }`}
              >
                {active && (
                  <SlidingTabPill
                    layoutId="retrieval-mode-pill"
                    className="border border-[var(--line-strong)] bg-[var(--surface-2)]"
                  />
                )}
                <span className="relative z-10">{item.label}</span>
              </button>
            );
          })}
        </div>

        <p className="text-xs text-[var(--text-tertiary)] font-mono">
          Illustrative ranking walkthrough · query: &ldquo;eu-west-1 key sk-stg-0041&rdquo;
        </p>
      </div>

      {/* Pipeline Canvas */}
      <div className="rounded-2xl border border-[var(--line)] bg-[var(--canvas-raised)] p-5 sm:p-7">
        {/* Desktop Horizontal 4-Stage Pipeline */}
        <div className="hidden md:grid grid-cols-[1fr_44px_1fr_44px_1fr_44px_1fr] items-center gap-1">
          {/* Stage 1: Dual Input Lanes */}
          <div className="space-y-3">
            <div
              className={`rounded-xl border p-3.5 transition-all duration-300 ${
                denseActive
                  ? "border-[var(--violet)]/40 bg-[var(--violet)]/8"
                  : "border-[var(--line)] bg-[var(--surface-1)] opacity-35 grayscale"
              }`}
            >
              <div className="flex items-center gap-2 font-mono text-[11px] font-semibold text-[var(--violet)]">
                <Sparkles className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>Dense Vector</span>
              </div>
              <p className="mt-1 text-[11px] text-[var(--text-secondary)]">
                HNSW / 32× BQ semantic recall
              </p>
            </div>

            <div
              className={`rounded-xl border p-3.5 transition-all duration-300 ${
                bm25Active
                  ? "border-[var(--brand)]/40 bg-[var(--brand)]/8"
                  : "border-[var(--line)] bg-[var(--surface-1)] opacity-35 grayscale"
              }`}
            >
              <div className="flex items-center gap-2 font-mono text-[11px] font-semibold text-[var(--brand)]">
                <FileText className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>BM25 Lexical</span>
              </div>
              <p className="mt-1 text-[11px] text-[var(--text-secondary)]">
                WAND exact IDs &amp; keywords
              </p>
            </div>
          </div>

          {/* Connector 1 -> 2 */}
          <svg viewBox="0 0 44 120" className="h-28 w-full overflow-visible" aria-hidden="true">
            <path
              d="M 0 28 C 22 28, 22 60, 44 60"
              fill="none"
              stroke="var(--violet)"
              strokeOpacity="0.32"
              strokeWidth="1.5"
            />
            <path
              d="M 0 28 C 22 28, 22 60, 44 60"
              fill="none"
              stroke="var(--violet)"
              strokeWidth="2"
              strokeLinecap="round"
              className="signal-flow motion-reduce:hidden"
            />
            <path
              d="M 0 92 C 22 92, 22 60, 44 60"
              fill="none"
              stroke="var(--brand)"
              strokeOpacity={bm25Active ? "0.35" : "0.1"}
              strokeWidth="1.5"
            />
            {bm25Active && (
              <path
                d="M 0 92 C 22 92, 22 60, 44 60"
                fill="none"
                stroke="var(--brand)"
                strokeWidth="2"
                strokeLinecap="round"
                className="signal-flow motion-reduce:hidden"
              />
            )}
          </svg>

          {/* Stage 2: RRF Fusion */}
          <div
            className={`rounded-xl border p-4 transition-all duration-300 ${
              rrfActive
                ? "border-[var(--line-strong)] bg-[var(--surface-1)]"
                : "border-[var(--line)] bg-[var(--surface-1)] opacity-35 grayscale"
            }`}
          >
            <div className="flex items-center gap-2 font-mono text-[11px] font-semibold text-[var(--text)]">
              <GitMerge className="h-3.5 w-3.5 shrink-0 text-[var(--brand)]" aria-hidden="true" />
              <span>RRF Fusion</span>
            </div>
            <p className="mt-1.5 text-[11px] leading-relaxed text-[var(--text-secondary)]">
              Rank-based blend (1 / (k + rank)) immune to raw score drift.
            </p>
          </div>

          {/* Connector 2 -> 3 */}
          <svg viewBox="0 0 44 40" className="h-10 w-full overflow-visible" aria-hidden="true">
            <path
              d="M 0 20 L 44 20"
              fill="none"
              stroke="var(--line-strong)"
              strokeWidth="1.5"
            />
            {decayActive && (
              <path
                d="M 0 20 L 44 20"
                fill="none"
                stroke="var(--amber)"
                strokeWidth="2"
                strokeLinecap="round"
                className="signal-flow motion-reduce:hidden"
              />
            )}
          </svg>

          {/* Stage 3: Time Decay */}
          <div
            className={`rounded-xl border p-4 transition-all duration-300 ${
              decayActive
                ? "border-[var(--amber)]/45 bg-[var(--amber)]/8"
                : "border-[var(--line)] bg-[var(--surface-1)] opacity-35 grayscale"
            }`}
          >
            <div className="flex items-center gap-2 font-mono text-[11px] font-semibold text-[var(--amber)]">
              <Clock className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>Time Decay</span>
            </div>
            <p className="mt-1.5 text-[11px] leading-relaxed text-[var(--text-secondary)]">
              Exponential, linear, or Gaussian recency boost on timestamps.
            </p>
          </div>

          {/* Connector 3 -> 4 */}
          <svg viewBox="0 0 44 40" className="h-10 w-full overflow-visible" aria-hidden="true">
            <path
              d="M 0 20 L 44 20"
              fill="none"
              stroke="var(--success)"
              strokeOpacity="0.38"
              strokeWidth="1.5"
            />
            <path
              d="M 0 20 L 44 20"
              fill="none"
              stroke="var(--success)"
              strokeWidth="2"
              strokeLinecap="round"
              className="signal-flow motion-reduce:hidden"
            />
          </svg>

          {/* Stage 4: Ranked Memory */}
          <div className="rounded-xl border border-[var(--success)]/40 bg-[var(--success)]/8 p-4">
            <div className="flex items-center gap-2 font-mono text-[11px] font-semibold text-[var(--success)]">
              <CheckCircle2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>Ranked Memory</span>
            </div>
            <p className="mt-1.5 text-[11px] leading-relaxed text-[var(--text-secondary)]">
              TTL-filtered, non-superseded context returned to your agent.
            </p>
          </div>
        </div>

        {/* Mobile Vertical Pipeline */}
        <div className="flex flex-col items-stretch gap-2 md:hidden">
          <div className="grid grid-cols-2 gap-2.5">
            <div className="rounded-xl border border-[var(--violet)]/40 bg-[var(--violet)]/8 p-3">
              <div className="font-mono text-[11px] font-semibold text-[var(--violet)]">
                Dense Vector
              </div>
              <p className="mt-0.5 text-[11px] text-[var(--text-secondary)]">HNSW / BQ recall</p>
            </div>
            <div
              className={`rounded-xl border p-3 transition-opacity ${
                bm25Active
                  ? "border-[var(--brand)]/40 bg-[var(--brand)]/8"
                  : "border-[var(--line)] bg-[var(--surface-1)] opacity-35 grayscale"
              }`}
            >
              <div className="font-mono text-[11px] font-semibold text-[var(--brand)]">
                BM25 Lexical
              </div>
              <p className="mt-0.5 text-[11px] text-[var(--text-secondary)]">Exact IDs &amp; terms</p>
            </div>
          </div>

          <div className="flex justify-center py-0.5 text-[var(--text-tertiary)]" aria-hidden="true">
            <ArrowDown className="h-4 w-4" />
          </div>

          <div
            className={`rounded-xl border p-3 transition-opacity ${
              rrfActive
                ? "border-[var(--line-strong)] bg-[var(--surface-1)]"
                : "border-[var(--line)] bg-[var(--surface-1)] opacity-35 grayscale"
            }`}
          >
            <div className="font-mono text-[11px] font-semibold text-[var(--text)]">
              RRF Fusion
            </div>
            <p className="mt-0.5 text-[11px] text-[var(--text-secondary)]">
              Merges semantic and lexical ranks consistently.
            </p>
          </div>

          <div className="flex justify-center py-0.5 text-[var(--text-tertiary)]" aria-hidden="true">
            <ArrowDown className="h-4 w-4" />
          </div>

          <div
            className={`rounded-xl border p-3 transition-opacity ${
              decayActive
                ? "border-[var(--amber)]/45 bg-[var(--amber)]/8"
                : "border-[var(--line)] bg-[var(--surface-1)] opacity-35 grayscale"
            }`}
          >
            <div className="font-mono text-[11px] font-semibold text-[var(--amber)]">
              Time Decay
            </div>
            <p className="mt-0.5 text-[11px] text-[var(--text-secondary)]">
              Recency weighting on ISO-8601 / epoch timestamps.
            </p>
          </div>

          <div className="flex justify-center py-0.5 text-[var(--success)]" aria-hidden="true">
            <ArrowDown className="h-4 w-4" />
          </div>

          <div className="rounded-xl border border-[var(--success)]/40 bg-[var(--success)]/8 p-3">
            <div className="font-mono text-[11px] font-semibold text-[var(--success)]">
              Ranked Memory
            </div>
            <p className="mt-0.5 text-[11px] text-[var(--text-secondary)]">
              Clean, current context passed straight into prompts.
            </p>
          </div>
        </div>

        {/* Concrete Flipped Outcome Card */}
        <AnimatePresence mode="wait">
          <motion.div
            key={outcome.id}
            initial={reduced ? false : { opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={reduced ? undefined : { opacity: 0, y: -6 }}
            transition={
              reduced
                ? { duration: 0 }
                : { duration: 0.24, ease: [0.22, 1, 0.36, 1] }
            }
            className="mt-6 grid grid-cols-1 gap-4 border-t border-[var(--line)] pt-5 lg:grid-cols-12 lg:items-center"
          >
            <div className="lg:col-span-6 space-y-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-xs font-semibold text-[var(--text)]">
                  Top Result: {outcome.topId}
                </span>
                <StatusPill tone={outcome.topBadgeTone} dot>
                  {outcome.topBadge}
                </StatusPill>
              </div>
              <p className="text-sm font-medium text-[var(--text)]">{outcome.topText}</p>
              <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
                {outcome.reason}
              </p>
            </div>

            <div className="lg:col-span-6 divide-y divide-[var(--line)] rounded-xl border border-[var(--line)] bg-[var(--surface-1)] overflow-hidden">
              {outcome.rows.map((row, idx) => (
                <div
                  key={row.id}
                  className={`flex items-center justify-between gap-3 px-3.5 py-2 font-mono text-[11px] ${
                    row.active ? "bg-[var(--success)]/8" : ""
                  }`}
                >
                  <div className="flex min-w-0 items-center gap-2.5">
                    <span className="tabular-nums text-[var(--text-tertiary)]">#{idx + 1}</span>
                    <span className="truncate font-medium text-[var(--text)]">{row.id}</span>
                    <span className="hidden sm:inline truncate text-[var(--text-tertiary)]">
                      {row.tag}
                    </span>
                  </div>
                  <div className="flex shrink-0 items-center gap-3 tabular-nums">
                    <span className="text-[var(--text-tertiary)]">{row.age}</span>
                    <span
                      className={`font-semibold ${
                        row.active ? "text-[var(--success)]" : "text-[var(--text-secondary)]"
                      }`}
                    >
                      {row.score}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </motion.div>
        </AnimatePresence>
      </div>
    </div>
  );
}
