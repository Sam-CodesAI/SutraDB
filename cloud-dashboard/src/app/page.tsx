import Link from "next/link";
import {
  ArrowRight,
  Award,
  Check,
  Clock,
  Cloud,
  ExternalLink,
  Filter,
  GitMerge,
  KeyRound,
  Layers,
  ShieldCheck,
  Sparkles,
  Zap,
} from "lucide-react";
import { LandingFaq } from "@/components/LandingFaq";
import { LandingQuickstart } from "@/components/LandingQuickstart";
import { SutraLogo } from "@/components/SutraLogo";

export const metadata = {
  openGraph: {
    url: "https://sutradb-cloud.vercel.app",
    images: ["/opengraph-image"],
  },
};

const BENCHMARK_HIGHLIGHTS = [
  {
    metric: "0.372 ms",
    label: "5%-Filtered FP32 HNSW",
    detail: "0.428 ms P99 · 100.00% R@10 · 63.2× faster than v6.2.0",
    accent: "text-[#F59E0B]",
  },
  {
    metric: "0.197 ms",
    label: "1%-Filtered FP32 HNSW",
    detail: "100.00% R@10 · vs. 32.204 ms ChromaDB & 1.221 ms Qdrant",
    accent: "text-[#F59E0B]",
  },
  {
    metric: "100.0%",
    label: "Hybrid Agent Memory Hit@1",
    detail: "100.0% R@5 at 0.356 ms · vs. 20.0% / 48.0% dense-only",
    accent: "text-[#22C55E]",
  },
  {
    metric: "49.4 ms",
    label: "Cold Open + 1st Query (BQ)",
    detail: "142.4 MiB RSS (4.6 MiB heap) · FP32: 55.5 ms / 194.5 MiB",
    accent: "text-[#FAFAFA]",
  },
];

interface LatencyBarRow {
  label: string;
  tag: string;
  valueMs: number;
  display: string;
  secondary: string;
  barPct: number;
  tone: "amber" | "green" | "muted" | "danger";
}

const FILTER_5PCT_BARS: LatencyBarRow[] = [
  {
    label: "SutraDB v6.3.0 (FP32 HNSW)",
    tag: "Embedded",
    valueMs: 0.372,
    display: "0.372 ms",
    secondary: "0.428 ms P99 · 100.00% Recall@10",
    barPct: 2,
    tone: "amber",
  },
  {
    label: "Qdrant v1.20.4 (Docker gRPC)",
    tag: "Client-Server",
    valueMs: 1.469,
    display: "1.469 ms",
    secondary: "3.131 ms P99 · 100.00% Recall@10",
    barPct: 5,
    tone: "muted",
  },
  {
    label: "SutraDB v6.2.0 (Previous Baseline)",
    tag: "Embedded",
    valueMs: 23.496,
    display: "23.496 ms",
    secondary: "25.820 ms P99 · 100.00% Recall@10",
    barPct: 79,
    tone: "muted",
  },
  {
    label: "ChromaDB 1.5.9 (PersistentClient)",
    tag: "Embedded",
    valueMs: 29.655,
    display: "29.655 ms",
    secondary: "34.376 ms P99 · 99.80% Recall@10",
    barPct: 100,
    tone: "muted",
  },
];

const BENCHMARK_TABLE = [
  {
    workload: "5%-Filtered HNSW (50K × 768d)",
    sutra: "0.372 ms · 100.00% R@10",
    qdrant: "1.469 ms · 100.00% R@10",
    chroma: "29.655 ms · 99.80% R@10",
  },
  {
    workload: "1%-Filtered HNSW (50K × 768d)",
    sutra: "0.197 ms · 100.00% R@10",
    qdrant: "1.221 ms · 100.00% R@10",
    chroma: "32.204 ms · 99.60% R@10",
  },
  {
    workload: "Hybrid Agent Memory (2.5K × 384d)",
    sutra: "100.0% Hit@1 · 0.356 ms",
    qdrant: "20.0% Hit@1 · 0.973 ms*",
    chroma: "20.0% Hit@1 · 1.650 ms*",
  },
  {
    workload: "Cold Open + 1st Query (50K × 768d)",
    sutra: "55.5 ms FP32 / 49.4 ms BQ",
    qdrant: "914.2 ms (Docker)",
    chroma: "321.2 ms (SQLite)",
  },
];

const PIPELINE_STEPS = [
  {
    step: "01",
    title: "Auth & Isolation",
    detail:
      "Validate SHA-256 Bearer key, expiration (expires_in_secs), tenant_namespace prefix ACL, and token-bucket 429 limits.",
  },
  {
    step: "02",
    title: "RoaringBitmap + BQ-HNSW + BM25",
    detail:
      "Filter out expired TTL docs and apply 64-bit i64 / ISO-8601 range masks before probing HNSW and WAND-pruned BM25.",
  },
  {
    step: "03",
    title: "RRF + Time-Decay",
    detail:
      "Fuse dense and lexical ranks with Reciprocal Rank Fusion and optional exponential, linear, or Gaussian recency weights.",
  },
  {
    step: "04",
    title: "LSM + R2 / B2 Durability",
    detail:
      "Persist rotated SWB2 binary WAL frames, CRC32 tombstones, and object-storage backups behind edge TLS termination.",
  },
];

const PRICING_TIERS = [
  {
    name: "Hobby",
    price: "$0",
    period: "/forever",
    highlight: false,
    badge: "Free Tier",
    description: "Built for side projects, RAG prototypes, and agent memory experiments.",
    features: [
      "Up to 50,000 documents",
      "3 isolated collections",
      "10 QPS per API key (max 2 keys)",
      "Hybrid RRF + TTL + superseding + MCP",
      "Object-storage snapshot durability",
    ],
    ctaLabel: "Start Free on Cloud",
    ctaHref: "/login",
  },
  {
    name: "Pro",
    price: "$19",
    period: "/month",
    highlight: true,
    badge: "Recommended",
    description: "For production AI apps requiring higher throughput and collection headroom.",
    features: [
      "Up to 1,000,000 documents",
      "25 isolated collections",
      "50 QPS burst capacity",
      "32× BQ-HNSW & ColBERT MaxSim reranking",
      "Priority email & engineering support",
    ],
    ctaLabel: "Start with Hobby, Request Pro",
    ctaHref: "/login",
  },
  {
    name: "Scale",
    price: "$79",
    period: "/month",
    highlight: false,
    badge: "High Throughput",
    description: "Multi-million vector workloads with predictable low-latency SLAs.",
    features: [
      "Up to 5,000,000 documents",
      "Unlimited collections",
      "Custom QPS & burst quotas",
      "Dedicated R2/B2 backup prefix",
      "Direct migration onboarding",
    ],
    ctaLabel: "Talk to Us via Cloud",
    ctaHref: "/login",
  },
];

const RESULTS_URL =
  "https://github.com/Sam-CodesAI/SutraDB/blob/main/benches/reproducible/RESULTS.md";
const GLAMA_URL = "https://glama.ai/mcp/servers/Sam-CodesAI/SutraDB";

export default function LandingPage() {
  return (
    <div className="min-h-screen bg-[#09090B] text-[#FAFAFA] flex flex-col overflow-x-clip">
      {/* Sticky Top Navbar */}
      <header className="sticky top-0 z-40 border-b border-white/[0.08] bg-[#09090B]/85 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6">
          <div className="flex items-center gap-7 min-w-0">
            <Link href="/" className="flex items-center gap-2.5 shrink-0 hover:opacity-95">
              <SutraLogo size={32} />
              <span className="text-sm font-semibold tracking-tight text-[#FAFAFA]">
                SutraDB Cloud
              </span>
            </Link>

            <nav aria-label="Primary navigation" className="hidden md:flex items-center gap-6">
              <a
                href="#features"
                className="text-xs font-medium text-[#A1A1AA] hover:text-[#FAFAFA] transition-colors"
              >
                Architecture
              </a>
              <a
                href="#benchmarks"
                className="text-xs font-medium text-[#A1A1AA] hover:text-[#FAFAFA] transition-colors"
              >
                Benchmarks
              </a>
              <Link
                href="/docs"
                className="text-xs font-medium text-[#A1A1AA] hover:text-[#FAFAFA] transition-colors"
              >
                Docs
              </Link>
              <a
                href="#pricing"
                className="text-xs font-medium text-[#A1A1AA] hover:text-[#FAFAFA] transition-colors"
              >
                Pricing
              </a>
            </nav>
          </div>

          <div className="flex items-center gap-2.5 sm:gap-3 shrink-0">
            <a
              href="https://sutradb-playground.onrender.com"
              target="_blank"
              rel="noopener noreferrer"
              className="hidden sm:inline-flex items-center gap-1 rounded-md px-2.5 py-1.5 text-xs font-medium text-[#A1A1AA] transition-colors hover:text-[#F59E0B] whitespace-nowrap"
            >
              <span>Live Playground</span>
              <ExternalLink className="h-3 w-3" aria-hidden="true" />
            </a>
            <Link
              href="/login"
              className="inline-flex items-center rounded-md border border-white/[0.08] bg-[#111114] px-3 py-1.5 text-xs font-medium text-[#FAFAFA] transition-colors hover:border-white/[0.16] hover:bg-[#18181C] whitespace-nowrap shrink-0"
            >
              Sign In
            </Link>
            <Link
              href="/login"
              className="inline-flex items-center gap-1.5 rounded-md bg-[#F59E0B] px-3.5 py-1.5 text-xs font-semibold text-[#09090B] transition-colors hover:bg-[#D97706] whitespace-nowrap shrink-0"
            >
              <span>Start Free</span>
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </Link>
          </div>
        </div>
      </header>

      <main className="flex-1">
        {/* Hero Section with Subtle Saffron Radial Glow */}
        <section className="relative overflow-hidden border-b border-white/[0.08]">
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-0 top-0 h-[440px] bg-[radial-gradient(ellipse_65%_55%_at_50%_-12%,rgba(245,158,11,0.14),transparent_70%)]"
          />

          <div className="relative mx-auto max-w-6xl px-4 pt-12 pb-14 sm:px-6 lg:pt-20 lg:pb-18">
            <div className="grid grid-cols-1 gap-10 lg:grid-cols-12 lg:items-center">
              <div className="lg:col-span-6 space-y-6 min-w-0">
                <div className="inline-flex items-center gap-2 rounded-full border border-[#F59E0B]/30 bg-[#F59E0B]/10 px-3 py-1 text-xs font-medium text-[#FDE68A]">
                  <span className="h-1.5 w-1.5 rounded-full bg-[#22C55E]" aria-hidden="true" />
                  <span className="font-mono">v6.3.0 · Free 50K-Doc Hobby Tier</span>
                </div>

                <h1 className="text-3xl font-semibold tracking-tight text-[#FAFAFA] sm:text-5xl sm:leading-[1.06]">
                  The Context & Memory Engine for{" "}
                  <span className="text-[#F59E0B]">AI Agents</span>
                </h1>

                <p className="text-base leading-relaxed text-[#A1A1AA] max-w-xl">
                  Rust hybrid vector + BM25 + Time-Decay RRF search with native TTL, atomic
                  superseding, and short-lived per-agent keys. Run{" "}
                  <strong className="font-medium text-[#FAFAFA]">$0 locally</strong> via{" "}
                  <code className="font-mono text-[#F59E0B]">npx -y sutradb-mcp</code> or sync to
                  SutraDB Cloud.
                </p>

                <div className="flex flex-wrap items-center gap-3">
                  <Link
                    href="/login"
                    className="inline-flex items-center gap-2 rounded-md bg-[#F59E0B] px-5 py-2.5 text-sm font-semibold text-[#09090B] transition-colors hover:bg-[#D97706] whitespace-nowrap shrink-0"
                  >
                    <span>Start Free on Cloud</span>
                    <ArrowRight className="h-4 w-4" aria-hidden="true" />
                  </Link>
                  <a
                    href="https://sutradb-playground.onrender.com"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-2 rounded-md border border-white/[0.1] bg-[#111114] px-4 py-2.5 text-sm font-medium text-[#FAFAFA] transition-colors hover:border-[#F59E0B]/45 hover:bg-[#18181C] whitespace-nowrap shrink-0"
                  >
                    <Sparkles className="h-4 w-4 text-[#F59E0B]" aria-hidden="true" />
                    <span>Live Playground</span>
                    <ExternalLink className="h-3.5 w-3.5 text-[#A1A1AA]" aria-hidden="true" />
                  </a>
                </div>

                {/* Clean Wrapping Trust Strip */}
                <div
                  aria-label="Release and ecosystem links"
                  className="flex flex-wrap items-center gap-2 pt-1 text-[11px] font-mono"
                >
                  <a
                    href="https://github.com/Sam-CodesAI/SutraDB/releases/tag/v6.3.0"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] bg-[#111114] px-2.5 py-1 text-[#FAFAFA] hover:border-[#F59E0B]/40 transition-colors whitespace-nowrap"
                  >
                    <span>v6.3.0 (MIT)</span>
                  </a>
                  <a
                    href={GLAMA_URL}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1.5 rounded-full border border-[#22C55E]/30 bg-[#22C55E]/10 px-2.5 py-1 text-[#22C55E] hover:border-[#22C55E]/60 transition-colors whitespace-nowrap"
                  >
                    <Award className="h-3 w-3 shrink-0" aria-hidden="true" />
                    <span>Glama Rated A</span>
                  </a>
                  <a
                    href="https://github.com/Sam-CodesAI/SutraDB/tree/main/packages/sutradb-mcp"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] bg-[#111114] px-2.5 py-1 text-[#A1A1AA] hover:border-[#F59E0B]/40 hover:text-[#FAFAFA] transition-colors whitespace-nowrap"
                  >
                    <span>Official MCP Registry · v0.2.1</span>
                  </a>
                  <span className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] bg-[#111114] px-2.5 py-1 text-[#A1A1AA] whitespace-nowrap">
                    <a
                      href="https://pypi.org/project/sutradb-core/"
                      target="_blank"
                      rel="noopener noreferrer"
                      className="hover:text-[#F59E0B] transition-colors"
                    >
                      PyPI
                    </a>
                    <span className="text-[#52525B]" aria-hidden="true">
                      /
                    </span>
                    <a
                      href="https://www.npmjs.com/package/sutradb-core"
                      target="_blank"
                      rel="noopener noreferrer"
                      className="hover:text-[#F59E0B] transition-colors"
                    >
                      npm
                    </a>
                    <span className="text-[#52525B]" aria-hidden="true">
                      /
                    </span>
                    <a
                      href="https://crates.io/crates/sutradb-core"
                      target="_blank"
                      rel="noopener noreferrer"
                      className="hover:text-[#F59E0B] transition-colors"
                    >
                      crates.io
                    </a>
                  </span>
                </div>
              </div>

              {/* Interactive Quickstart Switcher */}
              <div className="lg:col-span-6 min-w-0">
                <LandingQuickstart />
              </div>
            </div>
          </div>
        </section>

        {/* Verified v6.3.0 Reproducible Benchmarks */}
        <section id="benchmarks" className="border-b border-white/[0.08] bg-[#0B0B0E] py-16 scroll-mt-16">
          <div className="mx-auto max-w-6xl px-4 sm:px-6 space-y-10">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
              <div className="max-w-2xl">
                <p className="font-mono text-xs uppercase tracking-wider text-[#F59E0B]">
                  Reproducible Benchmarks · v6.3.0
                </p>
                <h2 className="mt-2 text-2xl font-semibold tracking-tight text-[#FAFAFA] sm:text-3xl">
                  Sub-millisecond filtered & hybrid recall
                </h2>
              </div>
              <a
                href={RESULTS_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 font-mono text-xs text-[#F59E0B] hover:underline whitespace-nowrap shrink-0"
              >
                <span>View full RESULTS.md</span>
                <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
              </a>
            </div>

            {/* 4 Highlight Cards */}
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
              {BENCHMARK_HIGHLIGHTS.map((item) => (
                <div
                  key={item.label}
                  className="rounded-xl border border-white/[0.08] bg-[#111114] p-5 transition-colors hover:border-[#F59E0B]/35"
                >
                  <div className={`font-mono tabular-nums text-2xl font-semibold ${item.accent}`}>
                    {item.metric}
                  </div>
                  <div className="mt-1.5 text-sm font-medium text-[#FAFAFA]">{item.label}</div>
                  <div className="mt-1 text-xs leading-relaxed text-[#A1A1AA]">{item.detail}</div>
                </div>
              ))}
            </div>

            {/* Proportional CSS Latency Bars + Summary Table */}
            <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
              <div className="lg:col-span-5 rounded-xl border border-white/[0.08] bg-[#111114] p-5 space-y-4">
                <div>
                  <h3 className="text-sm font-semibold text-[#FAFAFA]">
                    5%-Filtered FP32 HNSW Latency (P50)
                  </h3>
                  <p className="mt-0.5 text-xs text-[#A1A1AA]">
                    50,000 × 768d Cosine · lower is faster
                  </p>
                </div>

                <div className="space-y-3.5">
                  {FILTER_5PCT_BARS.map((row) => (
                    <div key={row.label} className="space-y-1.5">
                      <div className="flex items-baseline justify-between gap-2 text-xs">
                        <span className="truncate font-medium text-[#FAFAFA]">{row.label}</span>
                        <span
                          className={`font-mono tabular-nums font-semibold shrink-0 ${
                            row.tone === "amber" ? "text-[#F59E0B]" : "text-[#A1A1AA]"
                          }`}
                        >
                          {row.display}
                        </span>
                      </div>
                      <div className="h-2 w-full overflow-hidden rounded-full bg-[#09090B] border border-white/[0.06]">
                        <div
                          className={`h-full rounded-full ${
                            row.tone === "amber" ? "bg-[#F59E0B]" : "bg-[#3F3F46]"
                          }`}
                          style={{ width: `${row.barPct}%` }}
                        />
                      </div>
                      <div className="flex items-center justify-between gap-2 text-[11px] font-mono text-[#71717A]">
                        <span>{row.tag}</span>
                        <span className="truncate">{row.secondary}</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="lg:col-span-7 min-w-0 rounded-xl border border-white/[0.08] bg-[#111114] overflow-hidden">
                <div className="border-b border-white/[0.08] bg-[#0D0D10] px-5 py-3.5">
                  <h3 className="text-sm font-semibold text-[#FAFAFA]">
                    Same-Host Engine Comparison (v6.3.0 Suite)
                  </h3>
                </div>
                <div className="w-full overflow-x-auto">
                  <table className="w-full min-w-[540px] border-collapse text-left text-xs">
                    <thead>
                      <tr className="border-b border-white/[0.08] bg-[#09090B]/60 text-[#A1A1AA]">
                        <th className="px-4 py-2.5 font-medium">Workload</th>
                        <th className="px-4 py-2.5 font-semibold text-[#F59E0B]">SutraDB v6.3.0</th>
                        <th className="px-4 py-2.5 font-medium">Qdrant v1.20.4</th>
                        <th className="px-4 py-2.5 font-medium">ChromaDB 1.5.9</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-white/[0.06]">
                      {BENCHMARK_TABLE.map((row) => (
                        <tr key={row.workload} className="hover:bg-[#18181C]/60">
                          <td className="px-4 py-3 font-medium text-[#FAFAFA]">{row.workload}</td>
                          <td className="px-4 py-3 font-mono tabular-nums text-[#FAFAFA]">
                            {row.sutra}
                          </td>
                          <td className="px-4 py-3 font-mono tabular-nums text-[#A1A1AA]">
                            {row.qdrant}
                          </td>
                          <td className="px-4 py-3 font-mono tabular-nums text-[#A1A1AA]">
                            {row.chroma}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>

            <p className="text-xs leading-relaxed text-[#71717A]">
              *Methodology: 2-vCPU AMD EPYC 7763, 7.76 GiB RAM, seed 42, 2026-12-20; SutraDB and
              ChromaDB run in-process (embedded), while Qdrant runs over localhost Docker gRPC
              (~0.3–1.0 ms loopback RPC overhead). Dense-only baselines lack built-in BM25 RRF fusion.{" "}
              <a
                href={RESULTS_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="text-[#F59E0B] hover:underline"
              >
                Reproduce via benches/reproducible/RESULTS.md →
              </a>
            </p>
          </div>
        </section>

        {/* Bento Architecture Grid */}
        <section id="features" className="border-b border-white/[0.08] py-16 scroll-mt-16">
          <div className="mx-auto max-w-6xl px-4 sm:px-6 space-y-12">
            <div className="max-w-2xl">
              <p className="font-mono text-xs uppercase tracking-wider text-[#F59E0B]">
                Bento Architecture
              </p>
              <h2 className="mt-2 text-2xl font-semibold tracking-tight text-[#FAFAFA] sm:text-3xl">
                Purpose-built primitives for durable agent memory
              </h2>
            </div>

            <div className="grid grid-cols-1 gap-4 md:grid-cols-6">
              {/* Tile 1: Wide 4-col Hybrid RRF + Time-Decay */}
              <div className="md:col-span-4 rounded-xl border border-[#F59E0B]/30 bg-[#111114] p-6 transition-colors hover:border-[#F59E0B]/50">
                <div className="flex h-9 w-9 items-center justify-center rounded-md border border-[#F59E0B]/30 bg-[#F59E0B]/10 text-[#F59E0B]">
                  <GitMerge className="h-4 w-4" aria-hidden="true" />
                </div>
                <h3 className="mt-4 text-base font-semibold text-[#FAFAFA]">
                  Hybrid Vector + BM25 + Time-Decay RRF
                </h3>
                <p className="mt-2 text-xs leading-relaxed text-[#A1A1AA] max-w-xl">
                  Fuse dense cosine/dot similarity with BM25 WAND lexical ranking via Reciprocal
                  Rank Fusion so exact API tokens, error codes, and rare proper nouns hit #1 while
                  exponential, linear, or Gaussian time-decay elevates newer preferences cleanly.
                </p>
                <div className="mt-4 flex flex-wrap gap-2 font-mono text-[11px]">
                  <span className="rounded border border-white/[0.08] bg-[#09090B] px-2 py-1 text-[#FAFAFA]">
                    alpha + rrf_constant
                  </span>
                  <span className="rounded border border-white/[0.08] bg-[#09090B] px-2 py-1 text-[#F59E0B]">
                    time_decay.curve
                  </span>
                  <span className="rounded border border-white/[0.08] bg-[#09090B] px-2 py-1 text-[#22C55E]">
                    100.0% Hit@1 (2.5K × 384d)
                  </span>
                </div>
              </div>

              {/* Tile 2: 2-col Native TTL */}
              <div className="md:col-span-2 rounded-xl border border-white/[0.08] bg-[#111114] p-6 transition-colors hover:border-[#F59E0B]/35">
                <div className="flex h-9 w-9 items-center justify-center rounded-md border border-white/[0.08] bg-[#09090B] text-[#F59E0B]">
                  <Clock className="h-4 w-4" aria-hidden="true" />
                </div>
                <h3 className="mt-4 text-sm font-semibold text-[#FAFAFA]">Native TTL</h3>
                <p className="mt-2 text-xs leading-relaxed text-[#A1A1AA]">
                  Pass <code className="font-mono text-[#F59E0B]">ttl_secs</code> or{" "}
                  <code className="font-mono text-[#F59E0B]">expires_at</code> on upsert. Expired
                  session memories vanish at query time and reclaim automatically on compaction.
                </p>
              </div>

              {/* Tile 3: 2-col Atomic Superseding */}
              <div className="md:col-span-2 rounded-xl border border-white/[0.08] bg-[#111114] p-6 transition-colors hover:border-[#F59E0B]/35">
                <div className="flex h-9 w-9 items-center justify-center rounded-md border border-white/[0.08] bg-[#09090B] text-[#F59E0B]">
                  <Layers className="h-4 w-4" aria-hidden="true" />
                </div>
                <h3 className="mt-4 text-sm font-semibold text-[#FAFAFA]">Atomic Superseding</h3>
                <p className="mt-2 text-xs leading-relaxed text-[#A1A1AA]">
                  Retire stale facts atomically with{" "}
                  <code className="font-mono text-[#F59E0B]">supersedes_id</code> or{" "}
                  <code className="font-mono text-[#F59E0B]">logical_key</code> (and MCP{" "}
                  <code className="font-mono">correct</code>) so updated preferences never conflict.
                </p>
              </div>

              {/* Tile 4: 2-col Short-Lived Per-Agent Keys */}
              <div className="md:col-span-2 rounded-xl border border-white/[0.08] bg-[#111114] p-6 transition-colors hover:border-[#F59E0B]/35">
                <div className="flex h-9 w-9 items-center justify-center rounded-md border border-white/[0.08] bg-[#09090B] text-[#F59E0B]">
                  <KeyRound className="h-4 w-4" aria-hidden="true" />
                </div>
                <h3 className="mt-4 text-sm font-semibold text-[#FAFAFA]">
                  Short-Lived Per-Agent Keys
                </h3>
                <p className="mt-2 text-xs leading-relaxed text-[#A1A1AA]">
                  Mint SHA-256 hashed keys labeled with{" "}
                  <code className="font-mono text-[#F59E0B]">agent_id</code> and{" "}
                  <code className="font-mono text-[#F59E0B]">expires_in_secs</code>, prefix-locked
                  with fail-closed 401/403 and 429 QPS caps.
                </p>
              </div>

              {/* Tile 5: 2-col Local <-> Cloud Parity */}
              <div className="md:col-span-2 rounded-xl border border-white/[0.08] bg-[#111114] p-6 transition-colors hover:border-[#F59E0B]/35">
                <div className="flex h-9 w-9 items-center justify-center rounded-md border border-white/[0.08] bg-[#09090B] text-[#F59E0B]">
                  <ShieldCheck className="h-4 w-4" aria-hidden="true" />
                </div>
                <h3 className="mt-4 text-sm font-semibold text-[#FAFAFA]">
                  $0 Local ↔ Cloud Parity
                </h3>
                <p className="mt-2 text-xs leading-relaxed text-[#A1A1AA]">
                  Identical API across embedded Rust/Python/Node{" "}
                  <code className="font-mono">sutradb-core</code>,{" "}
                  <code className="font-mono">sutradb-mcp@0.2.1</code>, and SutraDB Cloud with
                  1-env-var switching.
                </p>
              </div>

              {/* Tile 6: 3-col RoaringBitmap + ISO-8601 */}
              <div className="md:col-span-3 rounded-xl border border-white/[0.08] bg-[#111114] p-6 transition-colors hover:border-[#F59E0B]/35">
                <div className="flex h-9 w-9 items-center justify-center rounded-md border border-white/[0.08] bg-[#09090B] text-[#F59E0B]">
                  <Filter className="h-4 w-4" aria-hidden="true" />
                </div>
                <h3 className="mt-4 text-sm font-semibold text-[#FAFAFA]">
                  Sub-ms RoaringBitmap + ISO-8601 B-Trees
                </h3>
                <p className="mt-2 text-xs leading-relaxed text-[#A1A1AA]">
                  Full 64-bit <code className="font-mono">i64</code> precision above 2<sup>53</sup>{" "}
                  and native RFC 3339 date ranges across <code className="font-mono">$gt/$gte/$lt/$lte</code>.
                  Unknown <code className="font-mono">$</code> operators reject with HTTP 400.
                </p>
              </div>

              {/* Tile 7: 3-col R2 / B2 Durability + TLS */}
              <div className="md:col-span-3 rounded-xl border border-white/[0.08] bg-[#111114] p-6 transition-colors hover:border-[#F59E0B]/35">
                <div className="flex h-9 w-9 items-center justify-center rounded-md border border-white/[0.08] bg-[#09090B] text-[#F59E0B]">
                  <Cloud className="h-4 w-4" aria-hidden="true" />
                </div>
                <h3 className="mt-4 text-sm font-semibold text-[#FAFAFA]">
                  R2 / Backblaze B2 Durability & Edge TLS
                </h3>
                <p className="mt-2 text-xs leading-relaxed text-[#A1A1AA]">
                  Rotated <code className="font-mono">SWB2</code> WALs, CRC32 tombstones, and{" "}
                  <code className="font-mono">__meta/keys.json</code> auto-restore sync to S3/R2/B2
                  behind lightweight Caddy, Cloudflare, or Render HTTPS termination.
                </p>
              </div>
            </div>

            {/* 4-Step Execution Pipeline */}
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4 pt-2">
              {PIPELINE_STEPS.map((item) => (
                <div
                  key={item.step}
                  className="rounded-xl border border-white/[0.08] bg-[#111114] p-5"
                >
                  <span className="font-mono tabular-nums text-[11px] font-semibold text-[#F59E0B]">
                    STEP {item.step}
                  </span>
                  <h3 className="mt-2 text-sm font-semibold text-[#FAFAFA]">{item.title}</h3>
                  <p className="mt-1.5 text-xs leading-relaxed text-[#A1A1AA]">{item.detail}</p>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* Pricing + FAQ Accordion */}
        <section id="pricing" className="bg-[#0B0B0E] py-16 scroll-mt-16">
          <div className="mx-auto max-w-6xl px-4 sm:px-6 space-y-16">
            <div>
              <div className="max-w-xl">
                <p className="font-mono text-xs uppercase tracking-wider text-[#F59E0B]">
                  Simple Tenant Quotas
                </p>
                <h2 className="mt-2 text-2xl font-semibold tracking-tight text-[#FAFAFA] sm:text-3xl">
                  Start free, scale predictably
                </h2>
                <p className="mt-2 text-sm text-[#A1A1AA]">
                  Every plan runs on the same compiled Rust v6.3.0 core with forced workspace
                  isolation and object-storage durability.
                </p>
              </div>

              <div className="mt-8 grid grid-cols-1 gap-5 md:grid-cols-3">
                {PRICING_TIERS.map((tier) => (
                  <div
                    key={tier.name}
                    className={`flex flex-col justify-between rounded-xl p-6 ${
                      tier.highlight
                        ? "border border-[#F59E0B]/55 bg-[#111114] shadow-lg shadow-[#F59E0B]/5"
                        : "border border-white/[0.08] bg-[#111114]"
                    }`}
                  >
                    <div>
                      <div className="flex items-center justify-between gap-2">
                        <h3 className="text-base font-semibold text-[#FAFAFA]">{tier.name}</h3>
                        <span
                          className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium whitespace-nowrap ${
                            tier.highlight
                              ? "border border-[#F59E0B]/40 bg-[#F59E0B]/15 text-[#F59E0B]"
                              : "border border-white/[0.08] bg-[#09090B] text-[#A1A1AA]"
                          }`}
                        >
                          {tier.badge}
                        </span>
                      </div>

                      <div className="mt-4 flex items-baseline gap-1 font-mono tabular-nums">
                        <span className="text-3xl font-semibold text-[#FAFAFA]">{tier.price}</span>
                        <span className="text-xs text-[#A1A1AA]">{tier.period}</span>
                      </div>

                      <p className="mt-2 text-xs text-[#A1A1AA]">{tier.description}</p>

                      <ul className="mt-5 space-y-2.5 text-xs text-[#FAFAFA]">
                        {tier.features.map((feat) => (
                          <li key={feat} className="flex items-start gap-2">
                            <Check
                              className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#F59E0B]"
                              aria-hidden="true"
                            />
                            <span>{feat}</span>
                          </li>
                        ))}
                      </ul>
                    </div>

                    <Link
                      href={tier.ctaHref}
                      className={`mt-6 inline-flex w-full items-center justify-center gap-1.5 rounded-md px-4 py-2 text-xs font-semibold transition-colors whitespace-nowrap ${
                        tier.highlight
                          ? "bg-[#F59E0B] text-[#09090B] hover:bg-[#D97706]"
                          : "border border-white/[0.08] bg-[#09090B] text-[#FAFAFA] hover:border-[#F59E0B]/40 hover:bg-[#18181C]"
                      }`}
                    >
                      {tier.highlight && <Zap className="h-3.5 w-3.5" aria-hidden="true" />}
                      <span>{tier.ctaLabel}</span>
                    </Link>
                  </div>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-1 gap-8 lg:grid-cols-12">
              <div className="lg:col-span-4 space-y-2">
                <p className="font-mono text-xs uppercase tracking-wider text-[#F59E0B]">FAQ</p>
                <h2 className="text-xl font-semibold text-[#FAFAFA]">Frequently asked questions</h2>
                <p className="text-xs leading-relaxed text-[#A1A1AA]">
                  Answers on quotas, backup recovery, self-hosting packages, and migrating existing
                  workloads.
                </p>
              </div>
              <div className="lg:col-span-8">
                <LandingFaq />
              </div>
            </div>
          </div>
        </section>
      </main>

      {/* Multi-Column Footer */}
      <footer className="border-t border-white/[0.08] bg-[#09090B]">
        <div className="mx-auto max-w-6xl px-4 py-12 sm:px-6">
          <div className="grid grid-cols-1 gap-8 sm:grid-cols-2 lg:grid-cols-12">
            <div className="lg:col-span-5 space-y-3">
              <Link href="/" className="inline-flex items-center gap-2.5">
                <SutraLogo size={28} />
                <span className="text-sm font-semibold text-[#FAFAFA]">SutraDB Cloud</span>
              </Link>
              <p className="text-xs leading-relaxed text-[#A1A1AA] max-w-xs">
                The context & memory engine for AI agents — written in Rust with 32× BQ-HNSW
                compression, TTL/superseding, and object-storage durability.
              </p>
              <p className="font-mono text-[11px] text-[#71717A]">© 2026 SutraDB</p>
            </div>

            <div className="lg:col-span-2 space-y-2.5">
              <div className="font-mono text-[11px] uppercase tracking-wider text-[#FAFAFA]">
                Product
              </div>
              <ul className="space-y-2 text-xs text-[#A1A1AA]">
                <li>
                  <Link href="/dashboard" className="hover:text-[#F59E0B] transition-colors">
                    Cloud Console
                  </Link>
                </li>
                <li>
                  <a
                    href="https://sutradb-playground.onrender.com"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 hover:text-[#F59E0B] transition-colors"
                  >
                    <span>Live Playground</span>
                    <ExternalLink className="h-3 w-3" aria-hidden="true" />
                  </a>
                </li>
                <li>
                  <a href="#pricing" className="hover:text-[#F59E0B] transition-colors">
                    Pricing
                  </a>
                </li>
              </ul>
            </div>

            <div className="lg:col-span-3 space-y-2.5">
              <div className="font-mono text-[11px] uppercase tracking-wider text-[#FAFAFA]">
                Developers
              </div>
              <ul className="space-y-2 text-xs text-[#A1A1AA]">
                <li>
                  <Link href="/docs" className="hover:text-[#F59E0B] transition-colors">
                    Documentation
                  </Link>
                </li>
                <li>
                  <a
                    href={GLAMA_URL}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="hover:text-[#F59E0B] transition-colors"
                  >
                    Glama (Rated A)
                  </a>
                </li>
                <li>
                  <a
                    href="https://pypi.org/project/sutradb-core/"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="hover:text-[#F59E0B] transition-colors"
                  >
                    PyPI (sutradb-core)
                  </a>
                </li>
                <li>
                  <a
                    href="https://www.npmjs.com/package/sutradb-core"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="hover:text-[#F59E0B] transition-colors"
                  >
                    npm (sutradb-core)
                  </a>
                </li>
                <li>
                  <a
                    href="https://crates.io/crates/sutradb-core"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="hover:text-[#F59E0B] transition-colors"
                  >
                    crates.io (sutradb-core)
                  </a>
                </li>
                <li>
                  <a
                    href="https://github.com/Sam-CodesAI/SutraDB"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="hover:text-[#F59E0B] transition-colors"
                  >
                    GitHub
                  </a>
                </li>
              </ul>
            </div>

            <div className="lg:col-span-2 space-y-2.5">
              <div className="font-mono text-[11px] uppercase tracking-wider text-[#FAFAFA]">
                Legal
              </div>
              <ul className="space-y-2 text-xs text-[#A1A1AA]">
                <li>
                  <Link href="/privacy" className="hover:text-[#F59E0B] transition-colors">
                    Privacy Policy
                  </Link>
                </li>
                <li>
                  <Link href="/terms" className="hover:text-[#F59E0B] transition-colors">
                    Terms of Service
                  </Link>
                </li>
              </ul>
            </div>
          </div>
        </div>
      </footer>
    </div>
  );
}
