import Link from "next/link";
import {
  ArrowRight,
  Check,
  Clock,
  Cloud,
  Cpu,
  ExternalLink,
  Filter,
  GitMerge,
  ShieldCheck,
  Sparkles,
  Terminal,
  Zap,
} from "lucide-react";
import { CopyButton } from "@/components/CopyButton";
import { LandingFaq } from "@/components/LandingFaq";
import { SutraLogo } from "@/components/SutraLogo";

export const metadata = {
  openGraph: {
    url: "https://sutradb-cloud.vercel.app",
    images: ["/opengraph-image"],
  },
};

const HERO_QUICKSTART = `from sutradb import SutraClient

db = SutraClient(
    "https://api.sutradb.dev", api_key="sk_..."
)
db.create_collection("t_9f1a_docs", dimension=1536)

db.insert("t_9f1a_docs", [{
    "id": "mem_1",
    "text": "32x BQ-HNSW hybrid search",
    "vector": [0.12, -0.44, ...],
}])

hits = db.query(
    "t_9f1a_docs", text="BQ-HNSW", hybrid=True
)`;

const BENCHMARKS = [
  {
    metric: "0.18 ms",
    label: "1%-Filtered Hybrid",
    detail: "Pre-filtered RoaringBitmap + WAND",
  },
  {
    metric: "32×",
    label: "BQ-HNSW Compression",
    detail: "1-bit quantized HNSW with FP32 rescore",
  },
  {
    metric: "193 ms",
    label: "Cold LSM Restart",
    detail: "Mmap segments + SWB2 binary WAL",
  },
  {
    metric: "262×",
    label: "Faster Filtered vs. ChromaDB 1.5.9",
    detail: "Selectivity-aware hybrid planner",
  },
];

const FEATURES = [
  {
    icon: GitMerge,
    title: "Native Hybrid RRF (Dense + BM25 + WAND)",
    description:
      "Combine dense cosine/dot similarity with BM25 lexical pruning using Reciprocal Rank Fusion in a single sub-millisecond pass—no external search cluster required.",
  },
  {
    icon: Filter,
    title: "Sub-ms RoaringBitmap + ISO-8601 Date Ranges",
    description:
      "64-bit order-preserving B-tree indexes preserve full i64 Snowflake ID precision and native RFC 3339 / ISO-8601 date comparisons across $gt, $gte, $lt, $lte, and $regex.",
  },
  {
    icon: Clock,
    title: "Time-Decay RRF for AI Agent Memory",
    description:
      "Weight fresh conversational memory and live incidents above stale chunks with configurable Exponential, Linear, or Gaussian decay curves directly inside POST /query.",
  },
  {
    icon: Cpu,
    title: "32× BQ-HNSW Memory Compression",
    description:
      "Binary Quantized HNSW compresses dense vectors 32× in resident RAM while preserving high recall via exact FP32 top-k reranking on mmap-backed LSM segments.",
  },
  {
    icon: ShieldCheck,
    title: "Forced Workspace Isolation & 429 Quotas",
    description:
      "Every API key is SHA-256 hashed, scoped to an immutable tenant_namespace prefix, guarded against cross-tenant reads (403), and protected with token-bucket 429 limits.",
  },
  {
    icon: Cloud,
    title: "Cloudflare R2 Wipe-and-Restore",
    description:
      "Rotated SWB2 binary WAL frames, CRC32-verified segments, and versioned tombstones sync to Cloudflare R2 with optimistic manifest CAS fencing for instant cold recovery.",
  },
];

const PIPELINE_STEPS = [
  {
    step: "01",
    title: "Query & Filter",
    detail:
      "Validate request schema, depth-32 AST filters, and tenant namespace isolation at the HTTP/gRPC boundary.",
  },
  {
    step: "02",
    title: "RoaringBitmap + BQ-HNSW + BM25",
    detail:
      "Evaluate roaring bitmasks and 64-bit ranges upfront, then probe 32× BQ-HNSW and WAND-pruned BM25 candidates.",
  },
  {
    step: "03",
    title: "RRF + Time-Decay",
    detail:
      "Fuse ranked candidate streams, compute exact FP32 rescore if requested, and apply recency decay weights.",
  },
  {
    step: "04",
    title: "Cloudflare R2",
    detail:
      "Stream binary SWB2 WAL rotations, CRC32 tombstones, and atomic MANIFEST.json CAS snapshots off-host.",
  },
];

const COMPARISON_ROWS = [
  {
    capability: "Filtered Hybrid Search Latency",
    sutra: "0.18 ms native RRF + WAND",
    chroma: "Post-filter HNSW scan (~47 ms)",
    elastic: "Network hop + Lucene JVM GC",
  },
  {
    capability: "RAM Footprint (1M 1536D Vectors)",
    sutra: "~192 MB with 32× BQ-HNSW",
    chroma: "~6.1 GB raw FP32 vectors",
    elastic: "~8+ GB heap + HNSW graph",
  },
  {
    capability: "Built-in Time-Decay & Date B-Tree",
    sutra: "Native ISO-8601 + Exp/Linear/Gauss",
    chroma: "Manual string workarounds",
    elastic: "Custom Painless / function_score",
  },
  {
    capability: "Multi-Tenant Isolation & Rate Limits",
    sutra: "Prefix ACL + 429 QPS + doc quotas",
    chroma: "Single-tenant oriented",
    elastic: "Complex index-per-tenant setup",
  },
  {
    capability: "Cold Durability & Backup",
    sutra: "CRC32 LSM + R2 CAS Auto-Restore",
    chroma: "Local SQLite + HNSW dir",
    elastic: "Heavy cluster snapshot repo",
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
      "Hybrid RRF + Time-Decay + ISO-8601 filters",
      "Cloudflare R2 snapshot durability",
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
      "Dedicated Cloudflare R2 prefix backup",
      "Direct migration onboarding",
    ],
    ctaLabel: "Talk to Us via Cloud",
    ctaHref: "/login",
  },
];

export default function LandingPage() {
  return (
    <div className="min-h-screen bg-[#09090B] text-[#FAFAFA] flex flex-col">
      {/* Sticky Top Navbar */}
      <header className="sticky top-0 z-40 border-b border-[#27272A] bg-[#09090B]/90 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6">
          <div className="flex items-center gap-7">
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
                Features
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
              className="inline-flex items-center rounded-md border border-[#27272A] bg-[#111114] px-3 py-1.5 text-xs font-medium text-[#FAFAFA] transition-colors hover:border-[#3F3F46] hover:bg-[#18181C] whitespace-nowrap shrink-0"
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
        {/* Hero Section */}
        <section className="mx-auto max-w-6xl px-4 pt-12 pb-14 sm:px-6 lg:pt-20 lg:pb-20">
          <div className="grid grid-cols-1 gap-10 lg:grid-cols-12 lg:items-center">
            <div className="lg:col-span-6 space-y-6">
              <div className="inline-flex items-center gap-2 rounded-full border border-[#F59E0B]/30 bg-[#F59E0B]/10 px-3 py-1 text-xs font-medium text-[#FDE68A]">
                <span className="h-1.5 w-1.5 rounded-full bg-[#22C55E]" aria-hidden="true" />
                <span>Engine v6.2 · Free 50K-Doc Hobby Tier</span>
              </div>

              <h1 className="text-3xl font-semibold tracking-tight text-[#FAFAFA] sm:text-5xl sm:leading-[1.08]">
                Hybrid Vector + BM25 Search at{" "}
                <span className="text-[#F59E0B]">32× Less RAM</span>
              </h1>

              <p className="text-base leading-relaxed text-[#A1A1AA] max-w-xl">
                Built in Rust on mmap-backed LSM segments and Cloudflare R2 durability. Run
                pre-filtered BQ-HNSW, BM25 WAND, ISO-8601 date ranges, and Time-Decay RRF in a
                single query with zero JVM or cluster bloat.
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
                  className="inline-flex items-center gap-2 rounded-md border border-[#27272A] bg-[#111114] px-4 py-2.5 text-sm font-medium text-[#FAFAFA] transition-colors hover:border-[#F59E0B]/50 hover:bg-[#18181C] whitespace-nowrap shrink-0"
                >
                  <Sparkles className="h-4 w-4 text-[#F59E0B]" aria-hidden="true" />
                  <span>Try Live Playground</span>
                  <ExternalLink className="h-3.5 w-3.5 text-[#A1A1AA]" aria-hidden="true" />
                </a>
              </div>

              <p className="text-xs text-[#A1A1AA]">
                No credit card required · GitHub OAuth instant sandbox · Open-source core on{" "}
                <Link href="/docs" className="text-[#F59E0B] hover:underline">
                  PyPI, npm & crates.io
                </Link>
              </p>
            </div>

            {/* Hero Code Card (non-scrolling on desktop) */}
            <div className="lg:col-span-6">
              <div className="rounded-lg border border-[#F59E0B]/35 bg-[#111114] shadow-2xl shadow-black/60 overflow-hidden">
                <div className="flex items-center justify-between border-b border-[#27272A] bg-[#0D0D10] px-4 py-2.5">
                  <div className="flex items-center gap-2">
                    <span className="h-2.5 w-2.5 rounded-full bg-[#27272A]" aria-hidden="true" />
                    <span className="h-2.5 w-2.5 rounded-full bg-[#27272A]" aria-hidden="true" />
                    <span className="h-2.5 w-2.5 rounded-full bg-[#27272A]" aria-hidden="true" />
                    <Terminal className="ml-1.5 h-3.5 w-3.5 text-[#F59E0B]" aria-hidden="true" />
                    <span className="font-mono text-xs text-[#A1A1AA]">quickstart.py</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="hidden sm:inline font-mono text-[11px] text-[#A1A1AA]">
                      pip install sutradb-core==6.2.0
                    </span>
                    <CopyButton
                      value={HERO_QUICKSTART}
                      label="Copy"
                      ariaLabel="Copy quickstart Python snippet"
                      className="py-1 px-2 text-[11px]"
                    />
                  </div>
                </div>
                <pre className="overflow-x-auto lg:overflow-x-hidden p-4 sm:p-5 font-mono text-xs leading-relaxed text-[#FAFAFA]">
                  <code>{HERO_QUICKSTART}</code>
                </pre>
              </div>
            </div>
          </div>

          {/* Verified Benchmark Proof Strip */}
          <div id="benchmarks" className="mt-12 scroll-mt-24">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
              {BENCHMARKS.map((item) => (
                <div
                  key={item.label}
                  className="rounded-lg border border-[#27272A] bg-[#111114] p-4 transition-colors hover:border-[#F59E0B]/35"
                >
                  <div className="font-mono tabular-nums text-2xl font-semibold text-[#F59E0B]">
                    {item.metric}
                  </div>
                  <div className="mt-1 text-sm font-medium text-[#FAFAFA]">{item.label}</div>
                  <div className="mt-0.5 text-xs text-[#A1A1AA]">{item.detail}</div>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* 6-Card Feature Grid */}
        <section id="features" className="border-t border-[#27272A] bg-[#0B0B0E] py-16 scroll-mt-16">
          <div className="mx-auto max-w-6xl px-4 sm:px-6">
            <div className="max-w-2xl">
              <p className="font-mono text-xs uppercase tracking-wider text-[#F59E0B]">
                Engine Architecture
              </p>
              <h2 className="mt-2 text-2xl font-semibold tracking-tight text-[#FAFAFA] sm:text-3xl">
                Everything needed for production RAG & AI agent memory
              </h2>
              <p className="mt-2 text-sm text-[#A1A1AA]">
                No glue services or bolt-on search plugins. Filtering, lexical ranking, binary
                quantization, and cloud backups execute inside one cohesive Rust storage core.
              </p>
            </div>

            <div className="mt-10 grid grid-cols-1 gap-5 md:grid-cols-2 lg:grid-cols-3">
              {FEATURES.map(({ icon: Icon, title, description }) => (
                <div
                  key={title}
                  className="rounded-lg border border-[#27272A] bg-[#111114] p-5 transition-colors hover:border-[#F59E0B]/40"
                >
                  <div className="flex h-9 w-9 items-center justify-center rounded-md border border-[#F59E0B]/30 bg-[#F59E0B]/10 text-[#F59E0B]">
                    <Icon className="h-4 w-4" aria-hidden="true" />
                  </div>
                  <h3 className="mt-4 text-sm font-semibold text-[#FAFAFA]">{title}</h3>
                  <p className="mt-2 text-xs leading-relaxed text-[#A1A1AA]">{description}</p>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* How It Works Pipeline & Comparison Table */}
        <section className="border-t border-[#27272A] py-16">
          <div className="mx-auto max-w-6xl px-4 sm:px-6 space-y-16">
            <div>
              <p className="font-mono text-xs uppercase tracking-wider text-[#F59E0B]">
                Execution Path
              </p>
              <h2 className="mt-2 text-2xl font-semibold tracking-tight text-[#FAFAFA] sm:text-3xl">
                From isolated API request to durable R2 snapshot
              </h2>

              <div className="mt-8 grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
                {PIPELINE_STEPS.map((item) => (
                  <div
                    key={item.step}
                    className="relative rounded-lg border border-[#27272A] bg-[#111114] p-5"
                  >
                    <span className="font-mono tabular-nums text-xs font-semibold text-[#F59E0B]">
                      STEP {item.step}
                    </span>
                    <h3 className="mt-2 text-sm font-semibold text-[#FAFAFA]">{item.title}</h3>
                    <p className="mt-1.5 text-xs leading-relaxed text-[#A1A1AA]">{item.detail}</p>
                  </div>
                ))}
              </div>
            </div>

            <div>
              <div className="max-w-2xl">
                <p className="font-mono text-xs uppercase tracking-wider text-[#F59E0B]">
                  Engine Comparison
                </p>
                <h2 className="mt-2 text-2xl font-semibold tracking-tight text-[#FAFAFA]">
                  Why teams move from ChromaDB & multi-cluster stacks
                </h2>
              </div>

              <div className="mt-6 overflow-x-auto rounded-lg border border-[#27272A] bg-[#111114]">
                <table className="w-full min-w-[640px] border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#27272A] bg-[#0D0D10] text-[#A1A1AA]">
                      <th className="px-4 py-3 font-medium">Capability</th>
                      <th className="px-4 py-3 font-semibold text-[#F59E0B]">SutraDB Cloud</th>
                      <th className="px-4 py-3 font-medium">ChromaDB</th>
                      <th className="px-4 py-3 font-medium">Elasticsearch + Vector</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#27272A]">
                    {COMPARISON_ROWS.map((row) => (
                      <tr key={row.capability} className="hover:bg-[#18181C]/60">
                        <td className="px-4 py-3 font-medium text-[#FAFAFA]">{row.capability}</td>
                        <td className="px-4 py-3 font-mono tabular-nums text-[#FAFAFA]">
                          <span className="inline-flex items-center gap-1.5">
                            <Check className="h-3.5 w-3.5 text-[#22C55E] shrink-0" aria-hidden="true" />
                            <span>{row.sutra}</span>
                          </span>
                        </td>
                        <td className="px-4 py-3 text-[#A1A1AA]">{row.chroma}</td>
                        <td className="px-4 py-3 text-[#A1A1AA]">{row.elastic}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </section>

        {/* Pricing + FAQ Accordion */}
        <section id="pricing" className="border-t border-[#27272A] bg-[#0B0B0E] py-16 scroll-mt-16">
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
                  Every plan runs on the same compiled Rust v6.2 core with forced namespace isolation
                  and Cloudflare R2 durability.
                </p>
              </div>

              <div className="mt-8 grid grid-cols-1 gap-5 md:grid-cols-3">
                {PRICING_TIERS.map((tier) => (
                  <div
                    key={tier.name}
                    className={`flex flex-col justify-between rounded-lg p-6 ${
                      tier.highlight
                        ? "border border-[#F59E0B]/60 bg-[#111114] shadow-lg shadow-[#F59E0B]/5"
                        : "border border-[#27272A] bg-[#111114]"
                    }`}
                  >
                    <div>
                      <div className="flex items-center justify-between gap-2">
                        <h3 className="text-base font-semibold text-[#FAFAFA]">{tier.name}</h3>
                        <span
                          className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium whitespace-nowrap ${
                            tier.highlight
                              ? "border border-[#F59E0B]/40 bg-[#F59E0B]/15 text-[#F59E0B]"
                              : "border border-[#27272A] bg-[#09090B] text-[#A1A1AA]"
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
                          : "border border-[#27272A] bg-[#09090B] text-[#FAFAFA] hover:border-[#F59E0B]/40 hover:bg-[#18181C]"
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
                  Answers on quotas, Cloudflare R2 recovery, self-hosting packages, and migrating
                  existing workloads.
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
      <footer className="border-t border-[#27272A] bg-[#09090B]">
        <div className="mx-auto max-w-6xl px-4 py-12 sm:px-6">
          <div className="grid grid-cols-1 gap-8 sm:grid-cols-2 lg:grid-cols-12">
            <div className="lg:col-span-5 space-y-3">
              <Link href="/" className="inline-flex items-center gap-2.5">
                <SutraLogo size={28} />
                <span className="text-sm font-semibold text-[#FAFAFA]">SutraDB Cloud</span>
              </Link>
              <p className="text-xs leading-relaxed text-[#A1A1AA] max-w-xs">
                Sub-millisecond hybrid vector + BM25 search engine written in Rust with 32× BQ-HNSW
                compression and Cloudflare R2 durability.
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
                    Cloud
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
