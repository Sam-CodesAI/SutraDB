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
      maxValue: 29.04,
      bars: [
        {
          engine: "SutraDB v6.3.0 (FP32 HNSW)",
          transport: "Embedded",
          value: 0.377,
          display: "0.377 ms",
          detail: "0.545 ms P99 · 100.00% R@10",
          highlight: true,
        },
        {
          engine: "SutraDB v6.3.0 (1-Bit BQ)",
          transport: "Embedded",
          value: 0.353,
          display: "0.353 ms",
          detail: "1.679 ms P99 · 92.90% R@10 · 4.6 MiB heap",
          highlight: true,
        },
        {
          engine: "Qdrant v1.20.4",
          transport: "Docker localhost gRPC",
          value: 1.266,
          display: "1.266 ms",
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
          value: 29.04,
          display: "29.040 ms",
          detail: "99.80% R@10",
        },
      ],
    },
    filter1: {
      label: "1%-Filtered P50",
      subtitle: "50,000 × 768d Cosine · 500 matching docs",
      unitHint: "lower ms is faster",
      higherIsBetter: false,
      maxValue: 31.295,
      bars: [
        {
          engine: "SutraDB v6.3.0 (1-Bit BQ)",
          transport: "Embedded",
          value: 0.175,
          display: "0.175 ms",
          detail: "0.198 ms P99 · 100.00% R@10",
          highlight: true,
        },
        {
          engine: "SutraDB v6.3.0 (FP32 HNSW)",
          transport: "Embedded",
          value: 0.181,
          display: "0.181 ms",
          detail: "0.227 ms P99 · 100.00% R@10",
          highlight: true,
        },
        {
          engine: "Qdrant v1.20.4",
          transport: "Docker localhost gRPC",
          value: 0.968,
          display: "0.968 ms",
          detail: "100.00% R@10 (includes localhost RPC)",
        },
        {
          engine: "ChromaDB 1.5.9",
          transport: "Embedded",
          value: 31.295,
          display: "31.295 ms",
          detail: "99.60% R@10",
        },
      ],
    },
    cold: {
      label: "Cold Restart",
      subtitle: "50,000 × 768d · open + first query latency",
      unitHint: "lower ms is faster",
      higherIsBetter: false,
      maxValue: 881.8,
      bars: [
        {
          engine: "SutraDB v6.3.0 (1-Bit BQ)",
          transport: "Embedded",
          value: 42.7,
          display: "42.7 ms",
          detail: "142.2 MiB RSS (4.6 MiB heap BQ)",
          highlight: true,
        },
        {
          engine: "SutraDB v6.3.0 (FP32 HNSW)",
          transport: "Embedded",
          value: 53.3,
          display: "53.3 ms",
          detail: "194.2 MiB RSS · 171.2 MiB disk",
          highlight: true,
        },
        {
          engine: "ChromaDB 1.5.9",
          transport: "Embedded",
          value: 312.6,
          display: "312.6 ms",
          detail: "278.2 MiB RSS",
        },
        {
          engine: "Qdrant v1.20.4",
          transport: "Docker localhost gRPC",
          value: 881.8,
          display: "881.8 ms",
          detail: "244.9 MiB cold server RSS",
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
          detail: "100.0% R@5 · 0.339 ms P50",
          highlight: true,
        },
        {
          engine: "SutraDB Hybrid (1.0 / 1.0)",
          transport: "Embedded",
          value: 98.0,
          display: "98.0%",
          detail: "100.0% R@5 · 0.315 ms P50",
          highlight: true,
        },
        {
          engine: "SutraDB Dense-Only",
          transport: "Embedded",
          value: 20.0,
          display: "20.0%",
          detail: "48.0% R@5 · 0.218 ms P50",
          mutedBaseline: true,
        },
        {
          engine: "Qdrant Dense-Only",
          transport: "Docker localhost gRPC",
          value: 20.0,
          display: "20.0%",
          detail: "48.0% R@5 · 0.947 ms P50",
        },
        {
          engine: "ChromaDB Dense-Only",
          transport: "Embedded",
          value: 20.0,
          display: "20.0%",
          detail: "48.0% R@5 · 1.611 ms P50",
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
      maxValue: 7.439,
      bars: [
        {
          engine: "SutraDB v6.3.0 (FP32 HNSW)",
          transport: "Embedded",
          value: 0.079,
          display: "0.079 ms",
          detail: "0.118 ms P99 · 100.00% R@10",
          highlight: true,
        },
        {
          engine: "SutraDB v6.3.0 (1-Bit BQ)",
          transport: "Embedded",
          value: 0.081,
          display: "0.081 ms",
          detail: "0.106 ms P99 · 100.00% R@10",
          highlight: true,
        },
        {
          engine: "Qdrant v1.20.4",
          transport: "Docker localhost gRPC",
          value: 0.921,
          display: "0.921 ms",
          detail: "100.00% R@10 (includes localhost RPC)",
        },
        {
          engine: "ChromaDB 1.5.9",
          transport: "Embedded",
          value: 7.439,
          display: "7.439 ms",
          detail: "100.00% R@10",
        },
      ],
    },
    filter1: {
      label: "1%-Filtered P50",
      subtitle: "10,000 × 384d Cosine · 100 matching docs",
      unitHint: "lower ms is faster",
      higherIsBetter: false,
      maxValue: 6.761,
      bars: [
        {
          engine: "SutraDB v6.3.0 (FP32 HNSW)",
          transport: "Embedded",
          value: 0.046,
          display: "0.046 ms",
          detail: "0.067 ms P99 · 100.00% R@10",
          highlight: true,
        },
        {
          engine: "SutraDB v6.3.0 (1-Bit BQ)",
          transport: "Embedded",
          value: 0.046,
          display: "0.046 ms",
          detail: "0.068 ms P99 · 100.00% R@10",
          highlight: true,
        },
        {
          engine: "Qdrant v1.20.4",
          transport: "Docker localhost gRPC",
          value: 0.86,
          display: "0.860 ms",
          detail: "100.00% R@10 (includes localhost RPC)",
        },
        {
          engine: "ChromaDB 1.5.9",
          transport: "Embedded",
          value: 6.761,
          display: "6.761 ms",
          detail: "100.00% R@10",
        },
      ],
    },
    cold: {
      label: "Cold Restart",
      subtitle: "10,000 × 384d · open + first query latency",
      unitHint: "lower ms is faster",
      higherIsBetter: false,
      maxValue: 691.4,
      bars: [
        {
          engine: "SutraDB v6.3.0 (1-Bit BQ)",
          transport: "Embedded",
          value: 10.1,
          display: "10.1 ms",
          detail: "77.1 MiB RSS · 18.8 MiB disk",
          highlight: true,
        },
        {
          engine: "SutraDB v6.3.0 (FP32 HNSW)",
          transport: "Embedded",
          value: 18.2,
          display: "18.2 ms",
          detail: "78.8 MiB RSS · 19.6 MiB disk",
          highlight: true,
        },
        {
          engine: "ChromaDB 1.5.9",
          transport: "Embedded",
          value: 131.6,
          display: "131.6 ms",
          detail: "128.4 MiB RSS",
        },
        {
          engine: "Qdrant v1.20.4",
          transport: "Docker localhost gRPC",
          value: 691.4,
          display: "691.4 ms",
          detail: "142.2 MiB cold server RSS",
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
          detail: "100.0% R@5 · 0.205 ms P50",
          highlight: true,
        },
        {
          engine: "SutraDB Hybrid (1.0 / 1.0)",
          transport: "Embedded",
          value: 88.0,
          display: "88.0%",
          detail: "100.0% R@5 · 0.208 ms P50",
          highlight: true,
        },
        {
          engine: "SutraDB Dense-Only",
          transport: "Embedded",
          value: 4.0,
          display: "4.0%",
          detail: "58.0% R@5 · 0.130 ms P50",
          mutedBaseline: true,
        },
        {
          engine: "Qdrant Dense-Only",
          transport: "Docker localhost gRPC",
          value: 4.0,
          display: "4.0%",
          detail: "58.0% R@5 · 0.844 ms P50",
        },
        {
          engine: "ChromaDB Dense-Only",
          transport: "Embedded",
          value: 4.0,
          display: "4.0%",
          detail: "58.0% R@5 · 1.504 ms P50",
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
      sutra: "0.379 ms · 100.00% R@10",
      qdrant: "1.195 ms · 100.00% R@10",
      chroma: "1.935 ms · 100.00% R@10",
    },
    {
      workload: "1%-Filtered P50 (50K×768d)",
      sutra: "0.181 ms · 100.00% R@10",
      qdrant: "0.968 ms · 100.00% R@10",
      chroma: "31.295 ms · 99.60% R@10",
    },
    {
      workload: "5%-Filtered P50 (50K×768d)",
      sutra: "0.377 ms · 100.00% R@10",
      qdrant: "1.266 ms · 100.00% R@10",
      chroma: "29.040 ms · 99.80% R@10",
    },
    {
      workload: "Hybrid Hit@1 (2.5K×384d)",
      sutra: "100.0% · 0.339 ms",
      qdrant: "20.0% · 0.947 ms*",
      chroma: "20.0% · 1.611 ms*",
    },
    {
      workload: "Cold Open + 1st Query",
      sutra: "53.3 ms FP32 / 42.7 ms BQ",
      qdrant: "881.8 ms (244.9 MiB srv)",
      chroma: "312.6 ms (278.2 MiB)",
    },
  ],
  quick: [
    {
      workload: "Unfiltered P50 (10K×384d)",
      sutra: "0.221 ms · 100.00% R@10",
      qdrant: "1.547 ms · 100.00% R@10",
      chroma: "1.807 ms · 100.00% R@10",
    },
    {
      workload: "1%-Filtered P50 (10K×384d)",
      sutra: "0.046 ms · 100.00% R@10",
      qdrant: "0.860 ms · 100.00% R@10",
      chroma: "6.761 ms · 100.00% R@10",
    },
    {
      workload: "5%-Filtered P50 (10K×384d)",
      sutra: "0.079 ms · 100.00% R@10",
      qdrant: "0.921 ms · 100.00% R@10",
      chroma: "7.439 ms · 100.00% R@10",
    },
    {
      workload: "Hybrid Hit@1 (1K×384d)",
      sutra: "100.0% · 0.205 ms",
      qdrant: "4.0% · 0.844 ms*",
      chroma: "4.0% · 1.504 ms*",
    },
    {
      workload: "Cold Open + 1st Query",
      sutra: "18.2 ms FP32 / 10.1 ms BQ",
      qdrant: "691.4 ms (142.2 MiB srv)",
      chroma: "131.6 ms (128.4 MiB)",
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
      {/* Living Benchmarks Highlight Strip (verified 2026-12-20 v6.3.0 / 1c3ce55) */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] p-4 sm:p-5">
          <div className="font-mono text-2xl sm:text-3xl font-semibold text-[var(--brand)]">
            <AnimatedMetric value={0.377} decimals={3} suffix=" ms" />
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
            <AnimatedMetric value={62.3} decimals={1} suffix="×" />
          </div>
          <div className="mt-1 text-xs font-medium text-[var(--text)]">
            Faster vs. v6.2.0
          </div>
          <p className="mt-0.5 font-mono text-[10px] text-[var(--text-tertiary)]">
            23.496 ms → 0.377 ms P50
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
            2.5K × 384d · 0.339 ms P50
          </p>
        </div>

        <div className="rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] p-4 sm:p-5">
          <div className="font-mono text-2xl sm:text-3xl font-semibold text-[var(--text)]">
            <AnimatedMetric value={42.7} decimals={1} suffix=" ms" />
          </div>
          <div className="mt-1 text-xs font-medium text-[var(--text)]">
            Cold BQ Restart
          </div>
          <p className="mt-0.5 font-mono text-[10px] text-[var(--text-tertiary)]">
            FP32: 53.3 ms · 142.2 MiB RSS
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
              (commit <span className="font-mono text-[var(--text-secondary)]">1c3ce55</span>) on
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
