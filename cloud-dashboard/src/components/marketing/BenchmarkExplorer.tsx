"use client";

import { useState } from "react";
import { motion, useReducedMotion } from "motion/react";
import { ExternalLink, Info } from "lucide-react";
import { AnimatedMetric, SlidingTabPill } from "@/components/motion";
import { StatusPill } from "@/components/ui/StatusPill";

type MetricTabId = "filter5" | "filter1" | "cold" | "hybrid";
type ScaleId = "full" | "quick";

interface BarEntry {
  engine: string;
  transport: "Embedded" | "Docker localhost gRPC";
  value: number;
  display: string;
  detail: string;
  highlight?: boolean;
  mutedBaseline?: boolean;
}

interface MetricDataset {
  label: string;
  subtitle: string;
  unitHint: string;
  higherIsBetter: boolean;
  maxValue: number;
  bars: BarEntry[];
}

const RESULTS_URL =
  "https://github.com/Sam-CodesAI/SutraDB/blob/main/benches/reproducible/RESULTS.md";

const DATA: Record<ScaleId, Record<MetricTabId, MetricDataset>> = {
  full: {
    filter5: {
      label: "5%-Filtered P50",
      subtitle: "50,000 × 768d Cosine · 2,500 matching docs",
      unitHint: "lower ms is faster",
      higherIsBetter: false,
      maxValue: 29.655,
      bars: [
        {
          engine: "SutraDB v6.3.0 (FP32 HNSW)",
          transport: "Embedded",
          value: 0.372,
          display: "0.372 ms",
          detail: "0.428 ms P99 · 100.00% R@10",
          highlight: true,
        },
        {
          engine: "SutraDB v6.3.0 (1-Bit BQ)",
          transport: "Embedded",
          value: 0.367,
          display: "0.367 ms",
          detail: "0.441 ms P99 · 92.90% R@10 · 4.6 MiB heap",
          highlight: true,
        },
        {
          engine: "Qdrant v1.20.4",
          transport: "Docker localhost gRPC",
          value: 1.469,
          display: "1.469 ms",
          detail: "100.00% R@10 (includes localhost RPC)",
        },
        {
          engine: "SutraDB v6.2.0 (Baseline)",
          transport: "Embedded",
          value: 23.496,
          display: "23.496 ms",
          detail: "25.820 ms P99 · 100.00% R@10",
          mutedBaseline: true,
        },
        {
          engine: "ChromaDB 1.5.9",
          transport: "Embedded",
          value: 29.655,
          display: "29.655 ms",
          detail: "99.80% R@10",
        },
      ],
    },
    filter1: {
      label: "1%-Filtered P50",
      subtitle: "50,000 × 768d Cosine · 500 matching docs",
      unitHint: "lower ms is faster",
      higherIsBetter: false,
      maxValue: 32.204,
      bars: [
        {
          engine: "SutraDB v6.3.0 (1-Bit BQ)",
          transport: "Embedded",
          value: 0.187,
          display: "0.187 ms",
          detail: "0.228 ms P99 · 100.00% R@10",
          highlight: true,
        },
        {
          engine: "SutraDB v6.3.0 (FP32 HNSW)",
          transport: "Embedded",
          value: 0.197,
          display: "0.197 ms",
          detail: "0.568 ms P99 · 100.00% R@10",
          highlight: true,
        },
        {
          engine: "Qdrant v1.20.4",
          transport: "Docker localhost gRPC",
          value: 1.221,
          display: "1.221 ms",
          detail: "100.00% R@10 (includes localhost RPC)",
        },
        {
          engine: "ChromaDB 1.5.9",
          transport: "Embedded",
          value: 32.204,
          display: "32.204 ms",
          detail: "99.60% R@10",
        },
      ],
    },
    cold: {
      label: "Cold Restart",
      subtitle: "50,000 × 768d · open + first query latency",
      unitHint: "lower ms is faster",
      higherIsBetter: false,
      maxValue: 914.2,
      bars: [
        {
          engine: "SutraDB v6.3.0 (1-Bit BQ)",
          transport: "Embedded",
          value: 49.4,
          display: "49.4 ms",
          detail: "142.4 MiB RSS (4.6 MiB heap BQ)",
          highlight: true,
        },
        {
          engine: "SutraDB v6.3.0 (FP32 HNSW)",
          transport: "Embedded",
          value: 55.5,
          display: "55.5 ms",
          detail: "194.5 MiB RSS · 171.2 MiB disk",
          highlight: true,
        },
        {
          engine: "ChromaDB 1.5.9",
          transport: "Embedded",
          value: 321.2,
          display: "321.2 ms",
          detail: "279.8 MiB RSS",
        },
        {
          engine: "Qdrant v1.20.4",
          transport: "Docker localhost gRPC",
          value: 914.2,
          display: "914.2 ms",
          detail: "255.9 MiB cold server RSS",
        },
      ],
    },
    hybrid: {
      label: "Agent Hybrid Hit@1",
      subtitle: "2,500 × 384d agent memories with exact IDs & rare nouns",
      unitHint: "higher % is better",
      higherIsBetter: true,
      maxValue: 100,
      bars: [
        {
          engine: "SutraDB Hybrid (alpha=0.25)",
          transport: "Embedded",
          value: 100.0,
          display: "100.0%",
          detail: "100.0% R@5 · 0.356 ms P50",
          highlight: true,
        },
        {
          engine: "SutraDB Hybrid (1.0 / 1.0)",
          transport: "Embedded",
          value: 98.0,
          display: "98.0%",
          detail: "100.0% R@5 · 0.327 ms P50",
          highlight: true,
        },
        {
          engine: "SutraDB Dense-Only",
          transport: "Embedded",
          value: 20.0,
          display: "20.0%",
          detail: "48.0% R@5 · 0.226 ms P50",
          mutedBaseline: true,
        },
        {
          engine: "Qdrant Dense-Only",
          transport: "Docker localhost gRPC",
          value: 20.0,
          display: "20.0%",
          detail: "48.0% R@5 · 0.973 ms P50",
        },
        {
          engine: "ChromaDB Dense-Only",
          transport: "Embedded",
          value: 20.0,
          display: "20.0%",
          detail: "48.0% R@5 · 1.650 ms P50",
        },
      ],
    },
  },
  quick: {
    filter5: {
      label: "5%-Filtered P50",
      subtitle: "10,000 × 384d Cosine · 500 matching docs",
      unitHint: "lower ms is faster",
      higherIsBetter: false,
      maxValue: 7.591,
      bars: [
        {
          engine: "SutraDB v6.3.0 (FP32 HNSW)",
          transport: "Embedded",
          value: 0.08,
          display: "0.080 ms",
          detail: "0.134 ms P99 · 100.00% R@10",
          highlight: true,
        },
        {
          engine: "SutraDB v6.3.0 (1-Bit BQ)",
          transport: "Embedded",
          value: 0.082,
          display: "0.082 ms",
          detail: "0.157 ms P99 · 100.00% R@10",
          highlight: true,
        },
        {
          engine: "Qdrant v1.20.4",
          transport: "Docker localhost gRPC",
          value: 0.991,
          display: "0.991 ms",
          detail: "100.00% R@10 (includes localhost RPC)",
        },
        {
          engine: "ChromaDB 1.5.9",
          transport: "Embedded",
          value: 7.591,
          display: "7.591 ms",
          detail: "100.00% R@10",
        },
      ],
    },
    filter1: {
      label: "1%-Filtered P50",
      subtitle: "10,000 × 384d Cosine · 100 matching docs",
      unitHint: "lower ms is faster",
      higherIsBetter: false,
      maxValue: 8.079,
      bars: [
        {
          engine: "SutraDB v6.3.0 (FP32 HNSW)",
          transport: "Embedded",
          value: 0.048,
          display: "0.048 ms",
          detail: "0.089 ms P99 · 100.00% R@10",
          highlight: true,
        },
        {
          engine: "SutraDB v6.3.0 (1-Bit BQ)",
          transport: "Embedded",
          value: 0.049,
          display: "0.049 ms",
          detail: "0.088 ms P99 · 100.00% R@10",
          highlight: true,
        },
        {
          engine: "Qdrant v1.20.4",
          transport: "Docker localhost gRPC",
          value: 0.931,
          display: "0.931 ms",
          detail: "100.00% R@10 (includes localhost RPC)",
        },
        {
          engine: "ChromaDB 1.5.9",
          transport: "Embedded",
          value: 8.079,
          display: "8.079 ms",
          detail: "100.00% R@10",
        },
      ],
    },
    cold: {
      label: "Cold Restart",
      subtitle: "10,000 × 384d · open + first query latency",
      unitHint: "lower ms is faster",
      higherIsBetter: false,
      maxValue: 740.8,
      bars: [
        {
          engine: "SutraDB v6.3.0 (1-Bit BQ)",
          transport: "Embedded",
          value: 11.3,
          display: "11.3 ms",
          detail: "77.2 MiB RSS · 18.8 MiB disk",
          highlight: true,
        },
        {
          engine: "SutraDB v6.3.0 (FP32 HNSW)",
          transport: "Embedded",
          value: 13.3,
          display: "13.3 ms",
          detail: "78.8 MiB RSS · 19.6 MiB disk",
          highlight: true,
        },
        {
          engine: "ChromaDB 1.5.9",
          transport: "Embedded",
          value: 145.8,
          display: "145.8 ms",
          detail: "129.8 MiB RSS",
        },
        {
          engine: "Qdrant v1.20.4",
          transport: "Docker localhost gRPC",
          value: 740.8,
          display: "740.8 ms",
          detail: "144.7 MiB cold server RSS",
        },
      ],
    },
    hybrid: {
      label: "Agent Hybrid Hit@1",
      subtitle: "1,000 × 384d agent memories with exact IDs & rare nouns",
      unitHint: "higher % is better",
      higherIsBetter: true,
      maxValue: 100,
      bars: [
        {
          engine: "SutraDB Hybrid (alpha=0.25)",
          transport: "Embedded",
          value: 100.0,
          display: "100.0%",
          detail: "100.0% R@5 · 0.212 ms P50",
          highlight: true,
        },
        {
          engine: "SutraDB Hybrid (1.0 / 1.0)",
          transport: "Embedded",
          value: 88.0,
          display: "88.0%",
          detail: "100.0% R@5 · 0.210 ms P50",
          highlight: true,
        },
        {
          engine: "SutraDB Dense-Only",
          transport: "Embedded",
          value: 4.0,
          display: "4.0%",
          detail: "58.0% R@5 · 0.133 ms P50",
          mutedBaseline: true,
        },
        {
          engine: "Qdrant Dense-Only",
          transport: "Docker localhost gRPC",
          value: 4.0,
          display: "4.0%",
          detail: "58.0% R@5 · 0.904 ms P50",
        },
        {
          engine: "ChromaDB Dense-Only",
          transport: "Embedded",
          value: 4.0,
          display: "4.0%",
          detail: "58.0% R@5 · 1.605 ms P50",
        },
      ],
    },
  },
};

const SUMMARY_TABLE: Record<
  ScaleId,
  { workload: string; sutra: string; qdrant: string; chroma: string }[]
> = {
  full: [
    {
      workload: "Unfiltered P50 (50K×768d)",
      sutra: "0.418 ms · 100.00% R@10",
      qdrant: "1.292 ms · 100.00% R@10",
      chroma: "2.046 ms · 100.00% R@10",
    },
    {
      workload: "1%-Filtered P50 (50K×768d)",
      sutra: "0.197 ms · 100.00% R@10",
      qdrant: "1.221 ms · 100.00% R@10",
      chroma: "32.204 ms · 99.60% R@10",
    },
    {
      workload: "5%-Filtered P50 (50K×768d)",
      sutra: "0.372 ms · 100.00% R@10",
      qdrant: "1.469 ms · 100.00% R@10",
      chroma: "29.655 ms · 99.80% R@10",
    },
    {
      workload: "Hybrid Hit@1 (2.5K×384d)",
      sutra: "100.0% · 0.356 ms",
      qdrant: "20.0% · 0.973 ms*",
      chroma: "20.0% · 1.650 ms*",
    },
    {
      workload: "Cold Open + 1st Query",
      sutra: "55.5 ms FP32 / 49.4 ms BQ",
      qdrant: "914.2 ms (255.9 MiB srv)",
      chroma: "321.2 ms (279.8 MiB)",
    },
  ],
  quick: [
    {
      workload: "Unfiltered P50 (10K×384d)",
      sutra: "0.282 ms · 100.00% R@10",
      qdrant: "1.299 ms · 100.00% R@10",
      chroma: "1.963 ms · 100.00% R@10",
    },
    {
      workload: "1%-Filtered P50 (10K×384d)",
      sutra: "0.048 ms · 100.00% R@10",
      qdrant: "0.931 ms · 100.00% R@10",
      chroma: "8.079 ms · 100.00% R@10",
    },
    {
      workload: "5%-Filtered P50 (10K×384d)",
      sutra: "0.080 ms · 100.00% R@10",
      qdrant: "0.991 ms · 100.00% R@10",
      chroma: "7.591 ms · 100.00% R@10",
    },
    {
      workload: "Hybrid Hit@1 (1K×384d)",
      sutra: "100.0% · 0.212 ms",
      qdrant: "4.0% · 0.904 ms*",
      chroma: "4.0% · 1.605 ms*",
    },
    {
      workload: "Cold Open + 1st Query",
      sutra: "13.3 ms FP32 / 11.3 ms BQ",
      qdrant: "740.8 ms (144.7 MiB srv)",
      chroma: "145.8 ms (129.8 MiB)",
    },
  ],
};

const METRIC_TABS: readonly { id: MetricTabId; label: string }[] = [
  { id: "filter5", label: "5%-Filtered P50" },
  { id: "filter1", label: "1%-Filtered P50" },
  { id: "cold", label: "Cold Restart" },
  { id: "hybrid", label: "Agent Hybrid Hit@1" },
];

export function BenchmarkExplorer() {
  const reduced = useReducedMotion();
  const [scale, setScale] = useState<ScaleId>("full");
  const [metric, setMetric] = useState<MetricTabId>("filter5");

  const active = DATA[scale][metric];

  return (
    <div className="space-y-6">
      {/* Living Benchmarks Highlight Strip (verified 2026-12-20 v6.3.0 / 6d6577e) */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] p-4 sm:p-5">
          <div className="font-mono text-2xl sm:text-3xl font-semibold text-[var(--brand)]">
            <AnimatedMetric value={0.372} decimals={3} suffix=" ms" />
          </div>
          <div className="mt-1 text-xs font-medium text-[var(--text)]">
            5%-Filtered FP32 P50
          </div>
          <p className="mt-0.5 font-mono text-[10px] text-[var(--text-tertiary)]">
            50K × 768d · 100.00% R@10
          </p>
        </div>

        <div className="rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] p-4 sm:p-5">
          <div className="font-mono text-2xl sm:text-3xl font-semibold text-[var(--amber)]">
            <AnimatedMetric value={63.2} decimals={1} suffix="×" />
          </div>
          <div className="mt-1 text-xs font-medium text-[var(--text)]">
            Faster vs. v6.2.0
          </div>
          <p className="mt-0.5 font-mono text-[10px] text-[var(--text-tertiary)]">
            23.496 ms → 0.372 ms P50
          </p>
        </div>

        <div className="rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] p-4 sm:p-5">
          <div className="font-mono text-2xl sm:text-3xl font-semibold text-[var(--success)]">
            <AnimatedMetric value={100.0} decimals={1} suffix="%" />
          </div>
          <div className="mt-1 text-xs font-medium text-[var(--text)]">
            Hybrid Agent Hit@1
          </div>
          <p className="mt-0.5 font-mono text-[10px] text-[var(--text-tertiary)]">
            2.5K × 384d · 0.356 ms P50
          </p>
        </div>

        <div className="rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] p-4 sm:p-5">
          <div className="font-mono text-2xl sm:text-3xl font-semibold text-[var(--text)]">
            <AnimatedMetric value={49.4} decimals={1} suffix=" ms" />
          </div>
          <div className="mt-1 text-xs font-medium text-[var(--text)]">
            Cold BQ Restart
          </div>
          <p className="mt-0.5 font-mono text-[10px] text-[var(--text-tertiary)]">
            FP32: 55.5 ms · 142.4 MiB RSS
          </p>
        </div>
      </div>

      {/* Controls Row */}
      <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
        <div
          role="tablist"
          aria-label="Benchmark workload"
          className="flex flex-wrap items-center gap-1 rounded-xl border border-[var(--line)] bg-[var(--canvas-raised)] p-1 w-fit max-w-full"
        >
          {METRIC_TABS.map((tab) => {
            const isSelected = tab.id === metric;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={isSelected}
                onClick={() => setMetric(tab.id)}
                className={`relative rounded-lg px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                  isSelected
                    ? "text-[var(--brand)]"
                    : "text-[var(--text-secondary)] hover:text-[var(--text)]"
                }`}
              >
                {isSelected && (
                  <SlidingTabPill
                    layoutId="bench-metric-pill"
                    className="border border-[var(--brand)]/35 bg-[var(--brand)]/12"
                  />
                )}
                <span className="relative z-10">{tab.label}</span>
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div
            role="group"
            aria-label="Dataset scale"
            className="inline-flex items-center gap-1 rounded-xl border border-[var(--line)] bg-[var(--canvas-raised)] p-1 font-mono text-[11px]"
          >
            <button
              type="button"
              aria-pressed={scale === "full"}
              onClick={() => setScale("full")}
              className={`relative rounded-lg px-2.5 py-1 transition-colors cursor-pointer ${
                scale === "full"
                  ? "text-[var(--text)]"
                  : "text-[var(--text-tertiary)] hover:text-[var(--text-secondary)]"
              }`}
            >
              {scale === "full" && (
                <SlidingTabPill
                  layoutId="bench-scale-pill"
                  className="border border-[var(--line-strong)] bg-[var(--surface-2)]"
                />
              )}
              <span className="relative z-10">full (50K×768d)</span>
            </button>
            <button
              type="button"
              aria-pressed={scale === "quick"}
              onClick={() => setScale("quick")}
              className={`relative rounded-lg px-2.5 py-1 transition-colors cursor-pointer ${
                scale === "quick"
                  ? "text-[var(--text)]"
                  : "text-[var(--text-tertiary)] hover:text-[var(--text-secondary)]"
              }`}
            >
              {scale === "quick" && (
                <SlidingTabPill
                  layoutId="bench-scale-pill"
                  className="border border-[var(--line-strong)] bg-[var(--surface-2)]"
                />
              )}
              <span className="relative z-10">quick (10K×384d)</span>
            </button>
          </div>
        </div>
      </div>

      {/* Interactive Bars + Side Summary Table */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Left: GPU-composited scaleX bars */}
        <div className="lg:col-span-5 rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] p-5 space-y-4">
          <div className="space-y-1">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-[var(--text)]">{active.label}</h3>
              <span className="font-mono text-[10px] uppercase tracking-wider text-[var(--text-tertiary)]">
                {active.unitHint}
              </span>
            </div>
            <p className="text-xs text-[var(--text-secondary)]">{active.subtitle}</p>
          </div>

          <div className="space-y-4">
            {active.bars.map((row) => {
              const ratio = Math.max(0.025, Math.min(1, row.value / active.maxValue));
              const barColor = row.highlight
                ? "bg-[var(--brand)]"
                : row.mutedBaseline
                  ? "bg-[var(--text-tertiary)]/55"
                  : "bg-[var(--line-strong)]";

              return (
                <div key={row.engine} className="space-y-1.5">
                  <div className="flex items-baseline justify-between gap-2 text-xs">
                    <span className="truncate font-medium text-[var(--text)]">{row.engine}</span>
                    <span
                      className={`shrink-0 font-mono tabular-nums font-semibold ${
                        row.highlight ? "text-[var(--brand)]" : "text-[var(--text-secondary)]"
                      }`}
                    >
                      {row.display}
                    </span>
                  </div>

                  <div className="h-2 w-full overflow-hidden rounded-full border border-[var(--line)] bg-[var(--canvas)]">
                    <motion.div
                      initial={reduced ? false : { scaleX: 0 }}
                      animate={{ scaleX: ratio }}
                      transition={
                        reduced
                          ? { duration: 0 }
                          : { type: "spring", stiffness: 210, damping: 28, mass: 0.7 }
                      }
                      className={`h-full w-full origin-left rounded-full ${barColor}`}
                    />
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <StatusPill
                      tone={row.transport === "Embedded" ? "neutral" : "violet"}
                      className="text-[10px] py-0 px-2"
                    >
                      {row.transport}
                    </StatusPill>
                    <span className="font-mono text-[10px] text-[var(--text-tertiary)]">
                      {row.detail}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Right: Responsive Comparison Table with sticky Workload column */}
        <div className="lg:col-span-7 min-w-0 rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] overflow-hidden flex flex-col">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--line)] bg-[var(--canvas-raised)] px-5 py-3.5">
            <h3 className="text-sm font-semibold text-[var(--text)]">
              Same-Host Verified Matrix ({scale === "full" ? "50K × 768d" : "10K × 384d"})
            </h3>
            <a
              href={RESULTS_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 font-mono text-[11px] text-[var(--brand)] hover:underline whitespace-nowrap"
            >
              <span>RESULTS.md</span>
              <ExternalLink className="h-3 w-3" aria-hidden="true" />
            </a>
          </div>

          <div className="w-full overflow-x-auto flex-1">
            <table className="w-full min-w-[580px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--line)] bg-[var(--canvas)]/70 text-[var(--text-secondary)]">
                  <th className="sticky left-0 z-10 bg-[var(--canvas-raised)] px-4 py-2.5 font-medium border-r border-[var(--line)]">
                    Workload
                  </th>
                  <th className="px-4 py-2.5 font-semibold text-[var(--brand)]">
                    SutraDB v6.3.0
                    <span className="ml-1.5 font-mono text-[10px] font-normal text-[var(--text-tertiary)]">
                      Embedded
                    </span>
                  </th>
                  <th className="px-4 py-2.5 font-medium">
                    Qdrant v1.20.4
                    <span className="ml-1.5 font-mono text-[10px] font-normal text-[var(--violet)]">
                      gRPC
                    </span>
                  </th>
                  <th className="px-4 py-2.5 font-medium">
                    ChromaDB 1.5.9
                    <span className="ml-1.5 font-mono text-[10px] font-normal text-[var(--text-tertiary)]">
                      Embedded
                    </span>
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--line)]">
                {SUMMARY_TABLE[scale].map((row) => (
                  <tr key={row.workload} className="hover:bg-[var(--surface-2)]/40 transition-colors">
                    <td className="sticky left-0 z-10 bg-[var(--surface-1)] px-4 py-3 font-medium text-[var(--text)] whitespace-nowrap border-r border-[var(--line)]">
                      {row.workload}
                    </td>
                    <td className="px-4 py-3 font-mono tabular-nums font-medium text-[var(--text)] whitespace-nowrap">
                      {row.sutra}
                    </td>
                    <td className="px-4 py-3 font-mono tabular-nums text-[var(--text-secondary)] whitespace-nowrap">
                      {row.qdrant}
                    </td>
                    <td className="px-4 py-3 font-mono tabular-nums text-[var(--text-secondary)] whitespace-nowrap">
                      {row.chroma}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Methodology Disclosure Footer */}
          <div className="flex items-start gap-2 border-t border-[var(--line)] bg-[var(--canvas-raised)] px-4 py-3 text-[11px] leading-relaxed text-[var(--text-tertiary)]">
            <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--brand)]" aria-hidden="true" />
            <p>
              Measured <span className="font-mono text-[var(--text-secondary)]">2026-12-20</span>{" "}
              (commit <span className="font-mono text-[var(--text-secondary)]">6d6577e</span>) on
              2-vCPU AMD EPYC 7763, 7.76 GiB RAM, seed 42, Cosine, M=16, ef_construction=100,
              ef_search=128. SutraDB &amp; ChromaDB run in-process (Embedded); Qdrant runs in Docker
              over localhost gRPC (client-server RPC included). *Dense-only baselines without native
              BM25 RRF fusion.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
