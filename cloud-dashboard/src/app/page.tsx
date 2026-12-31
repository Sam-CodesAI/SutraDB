import Link from "next/link";
import {
  ArrowRight,
  Award,
  Check,
  ChevronRight,
  Cloud,
  Code2,
  Cpu,
  Database,
  ExternalLink,
  Filter,
  GitMerge,
  HardDrive,
  KeyRound,
  Plug,
  Terminal,
} from "lucide-react";
import { LandingFaq } from "@/components/LandingFaq";
import { LandingQuickstart } from "@/components/LandingQuickstart";
import { FAQ_ITEMS } from "@/data/faq";
import {
  BenchmarkExplorer,
  HeroSpatialStage,
  MarketingFooter,
  MarketingHeader,
  RetrievalFlow,
} from "@/components/marketing";
import {
  SpringItem,
  SpringStagger,
  TiltSpotlightCard,
} from "@/components/motion";
import {
  Eyebrow,
  PrimaryButton,
  Reveal,
  SecondaryButton,
  SectionHeading,
  StatusPill,
  SurfaceCard,
} from "@/components/ui";

export const metadata = {
  title: {
    absolute: "SutraDB — AI Agent Memory, Embedded Rust Hybrid Vector + BM25 DB & MCP Server",
  },
  description:
    "Persistent AI agent memory powered by an embedded Rust hybrid vector + BM25 + time-decay engine (v6.3.0) and MCP server (sutradb-mcp@0.2.3). 0.377 ms 5%-filtered at 100% R@10 on 50K × 768d.",
  alternates: {
    canonical: "https://sutradb-cloud.vercel.app",
  },
  openGraph: {
    title: "SutraDB — AI Agent Memory, Embedded Rust Hybrid Vector + BM25 DB & MCP Server",
    description:
      "Run npx -y sutradb-mcp locally at $0 or on SutraDB Cloud with isolated tenant namespaces, TTL, logical-key correct(), and R2/B2 durability.",
    url: "https://sutradb-cloud.vercel.app",
    siteName: "SutraDB Cloud",
    type: "website",
    images: ["/opengraph-image"],
  },
  twitter: {
    card: "summary_large_image",
    title: "SutraDB — AI Agent Memory & Rust Hybrid Vector + BM25 MCP Server",
    description:
      "0.377 ms 5%-filtered (100% R@10), 100% Hybrid Hit@1, native TTL/superseding, and sutradb-mcp@0.2.3.",
    images: ["/opengraph-image"],
  },
};

const SOFTWARE_APP_JSON_LD = {
  "@context": "https://schema.org",
  "@type": "SoftwareApplication",
  name: "SutraDB",
  applicationCategory: "DeveloperApplication",
  operatingSystem: "Linux, macOS, Windows",
  softwareVersion: "6.3.0",
  license: "https://opensource.org/licenses/MIT",
  url: "https://sutradb-cloud.vercel.app",
  downloadUrl: "https://pypi.org/project/sutradb-core/",
  description:
    "Open-source embedded Rust hybrid vector + BM25 + time-decay memory engine and MCP server for AI agents (Python, Node.js, Rust).",
  sameAs: [
    "https://github.com/Sam-CodesAI/SutraDB",
    "https://glama.ai/mcp/servers/Sam-CodesAI/SutraDB",
    "https://www.npmjs.com/package/sutradb-mcp",
    "https://pypi.org/project/sutradb-core/",
    "https://crates.io/crates/sutradb-core",
  ],
};

const FAQ_JSON_LD = {
  "@context": "https://schema.org",
  "@type": "FAQPage",
  mainEntity: FAQ_ITEMS.map((item) => ({
    "@type": "Question",
    name: item.question,
    acceptedAnswer: {
      "@type": "Answer",
      text: item.answer,
    },
  })),
};

const PLAYGROUND_URL = "https://sutradb-playground.onrender.com";
const GLAMA_URL = "https://glama.ai/mcp/servers/Sam-CodesAI/SutraDB";
const MCP_URL = "https://github.com/Sam-CodesAI/SutraDB/tree/main/packages/sutradb-mcp";
const RELEASE_URL = "https://github.com/Sam-CodesAI/SutraDB/releases/tag/v6.3.0";

const WAYS_TO_BUILD = [
  {
    icon: Cpu,
    eyebrow: "Embedded Core",
    tone: "text-[var(--violet)]",
    title: "Zero-network in-process speed",
    description:
      "Import sutradb-core directly in Python, Node.js, or Rust with zero containers, zero background daemons, and mmap LSM persistence.",
    meta: "PyPI · npm · crates.io · MIT",
  },
  {
    icon: Cloud,
    eyebrow: "SutraDB Cloud",
    tone: "text-[var(--brand)]",
    title: "Managed multi-tenant namespaces",
    description:
      "Provision SHA-256 Bearer API keys with tenant prefix ACLs, per-key QPS token buckets, short-lived agent credentials, and object-storage durability.",
    meta: "Free Hobby: 50K docs · 3 collections",
  },
  {
    icon: Plug,
    eyebrow: "MCP Server",
    tone: "text-[var(--success)]",
    title: "Drop-in memory for coding agents",
    description:
      "Connect Claude Desktop, Cursor, or Windsurf via npx -y sutradb-mcp for remember, recall, correct, and forget tools locally or on Cloud.",
    meta: "sutradb-mcp@0.2.3 · Glama Rated A",
  },
];

const CORE_VALUES = [
  {
    title: "Hybrid retrieval",
    description: "Combine semantic similarity and lexical BM25 relevance in a single query.",
  },
  {
    title: "Persistent agent memory",
    description: "Store, recall, correct, and expire memories with explicit TTL and superseding controls.",
  },
  {
    title: "Time-aware ranking",
    description: "Bring recent and relevant context forward with exponential, linear, or Gaussian decay.",
  },
  {
    title: "Built for developers",
    description: "Native SDKs for Python, Node.js, Rust, REST HTTP, and the official MCP server.",
  },
];

const ARCHITECTURE_STAGES = [
  {
    step: "01",
    icon: KeyRound,
    title: "Authenticate & isolate",
    summary: "SHA-256 Bearer key verification, optional expiry, and strict tenant prefix ACLs.",
    details:
      "Keys are hashed with SHA-256 in memory and persisted with metadata only. Optional agent_id and expires_in_secs bound short-lived credentials. Every collection path is enforced under ${tenant_namespace}_ with HTTP 403 on cross-tenant access and token-bucket HTTP 429 rate limiting.",
  },
  {
    step: "02",
    icon: Filter,
    title: "Filter & retrieve",
    summary: "RoaringBitmap masks, TTL pruning, HNSW / 32× BQ-HNSW, and WAND-pruned BM25.",
    details:
      "Expired documents (expires_at <= now) are excluded before scoring and tombstoned during compaction. Metadata supports 64-bit i64 and RFC 3339 / ISO-8601 range B-trees without f64 precision loss. Unknown $ operators fail closed with HTTP 400 Bad Request.",
  },
  {
    step: "03",
    icon: GitMerge,
    title: "Fuse & rank",
    summary: "Reciprocal Rank Fusion blends dense and lexical ranks plus optional Time-Decay.",
    details:
      "RRF merges ranked dense and BM25 lists using configurable rrf_constant and alpha weights (respecting explicit 0.0 modality weights). Optional time_decay multiplies fused scores via exponential, linear, or Gaussian curves; missing timestamps receive a neutral 0.5 factor.",
  },
  {
    step: "04",
    icon: HardDrive,
    title: "Persist & recover",
    summary: "Immutable LSM segments, binary SWB2 WALs, CRC32 tombstones, and R2/B2 sync.",
    details:
      "Writes append to CRC32-framed SWB2 WAL files and flush into immutable LSM segments with versioned tombstones. When configured via --features cloud-r2, rotated WALs, segments, and __meta/keys.json sync asynchronously to Cloudflare R2 or Backblaze B2 behind edge TLS termination.",
  },
];

const WORKFLOW_STEPS = [
  { step: "01", title: "Install", detail: "npx -y sutradb-mcp, pip, npm, or cargo" },
  { step: "02", title: "Create collection", detail: "Choose dimension, cosine metric & WAL" },
  { step: "03", title: "Upsert memories", detail: "Attach text, metadata, ttl_secs & logical_key" },
  { step: "04", title: "Query hybrid", detail: "Filter + RRF + Time-Decay in one call" },
];

const INTEGRATIONS = [
  {
    name: "Python",
    pkg: "sutradb-core==6.3.0",
    detail: "Embedded PyO3 engine, SutraClient, and zero-dependency Embedder.",
    href: "https://pypi.org/project/sutradb-core/",
  },
  {
    name: "Node.js / TS",
    pkg: "sutradb-core@6.3.0",
    detail: "Native N-API bindings (glibc / node:22-slim), SutraClient, and createEmbedder.",
    href: "https://www.npmjs.com/package/sutradb-core",
  },
  {
    name: "Rust",
    pkg: 'sutradb-core = "6.3.0"',
    detail: "Core LSM, SIMD cosine, HNSW/BQ, and Tonic gRPC + HTTP bridge server.",
    href: "https://crates.io/crates/sutradb-core",
  },
  {
    name: "MCP Server",
    pkg: "sutradb-mcp@0.2.3",
    detail: "5 stdio tools for Claude Desktop, Cursor, and Windsurf. Glama Rated A.",
    href: MCP_URL,
  },
  {
    name: "REST HTTP",
    pkg: "Bearer sk_sutra_...",
    detail: "Simple JSON endpoints for /collections, /upsert, /query, and /admin/keys.",
    href: "/docs#rest-api",
    internal: true,
  },
];

const PRICING_TIERS = [
  {
    name: "Hobby",
    price: "$0",
    period: "/ forever",
    bestFor: "Side projects, prototypes, and local-to-cloud agent memory",
    featured: false,
    badge: "Free Tier",
    groups: [
      { label: "Documents", value: "Up to 50,000" },
      { label: "Collections", value: "3 isolated" },
      { label: "Throughput", value: "10 QPS / key (max 2 keys)" },
      { label: "Durability", value: "WAL + object-storage snapshots" },
    ],
    ctaLabel: "Start free",
    ctaHref: "/login?next=/onboarding",
  },
  {
    name: "Pro",
    price: "$19",
    period: "/ month",
    bestFor: "Production AI apps needing higher headroom and burst capacity",
    featured: true,
    badge: "Recommended",
    groups: [
      { label: "Documents", value: "Up to 1,000,000" },
      { label: "Collections", value: "25 isolated" },
      { label: "Throughput", value: "50 QPS burst capacity" },
      { label: "Durability & Support", value: "32× BQ-HNSW, ColBERT & priority email" },
    ],
    ctaLabel: "Start free, request Pro",
    ctaHref: "/login?next=/dashboard/upgrade",
  },
  {
    name: "Scale",
    price: "$79",
    period: "/ month",
    bestFor: "Multi-million vector workloads with dedicated backup prefixes",
    featured: false,
    badge: "High Throughput",
    groups: [
      { label: "Documents", value: "Up to 5,000,000" },
      { label: "Collections", value: "Unlimited" },
      { label: "Throughput", value: "Custom QPS & burst quotas" },
      { label: "Durability & Support", value: "Dedicated R2/B2 prefix & onboarding" },
    ],
    ctaLabel: "Request Scale access",
    ctaHref: "/login?next=/dashboard/upgrade",
  },
];

export default function LandingPage() {
  return (
    <div className="min-h-screen bg-[var(--canvas)] text-[var(--text)] flex flex-col overflow-x-clip">
      <MarketingHeader />

      <main className="flex-1">
        {/* 1. Cinematic Spatial Hero (Client Stage preserves page.tsx as a Server Component) */}
        <HeroSpatialStage playgroundUrl={PLAYGROUND_URL} />

        {/* 2. Quiet Trust Strip */}
        <section
          aria-label="Verified releases and registries"
          className="border-b border-[var(--line)] bg-[var(--canvas-raised)]"
        >
          <div className="mx-auto flex max-w-[1240px] flex-wrap items-center justify-between gap-3 px-4 py-4 sm:px-6 text-xs font-mono">
            <span className="text-[var(--text-tertiary)]">Verified open-source ecosystem</span>
            <div className="flex flex-wrap items-center gap-2">
              <a
                href={RELEASE_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 rounded-full border border-[var(--line)] bg-[var(--surface-1)] px-3 py-1 text-[var(--text-secondary)] hover:border-[var(--line-strong)] hover:text-[var(--text)] transition-colors whitespace-nowrap"
              >
                <span>v6.3.0 (MIT)</span>
              </a>
              <a
                href={GLAMA_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 rounded-full border border-[var(--success)]/35 bg-[var(--success)]/10 px-3 py-1 text-[var(--success)] hover:border-[var(--success)]/60 transition-colors whitespace-nowrap"
              >
                <Award className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>Glama Rated A</span>
              </a>
              <a
                href={MCP_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 rounded-full border border-[var(--line)] bg-[var(--surface-1)] px-3 py-1 text-[var(--text-secondary)] hover:border-[var(--brand)]/40 hover:text-[var(--brand)] transition-colors whitespace-nowrap"
              >
                <span>Official MCP Registry · v0.2.3</span>
              </a>
              <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--line)] bg-[var(--surface-1)] px-3 py-1 text-[var(--text-secondary)] whitespace-nowrap">
                <a
                  href="https://pypi.org/project/sutradb-core/"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="hover:text-[var(--brand)] transition-colors"
                >
                  PyPI
                </a>
                <span className="text-[var(--text-tertiary)]" aria-hidden="true">
                  /
                </span>
                <a
                  href="https://www.npmjs.com/package/sutradb-core"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="hover:text-[var(--brand)] transition-colors"
                >
                  npm
                </a>
                <span className="text-[var(--text-tertiary)]" aria-hidden="true">
                  /
                </span>
                <a
                  href="https://crates.io/crates/sutradb-core"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="hover:text-[var(--brand)] transition-colors"
                >
                  crates.io
                </a>
              </span>
            </div>
          </div>
        </section>

        {/* 3. One engine, three ways to build */}
        <section id="product" className="border-b border-[var(--line)] py-20 lg:py-24 scroll-mt-16">
          <div className="mx-auto max-w-[1240px] px-4 sm:px-6 space-y-12">
            <SectionHeading
              eyebrow="Product Surface"
              title="One engine, three ways to build"
              description="Start locally inside your process with zero infrastructure, wire persistent tools into AI IDEs, or isolate multi-tenant namespaces in SutraDB Cloud."
            />

            <SpringStagger className="grid grid-cols-1 gap-5 md:grid-cols-3">
              {WAYS_TO_BUILD.map((card) => {
                const Icon = card.icon;
                return (
                  <SpringItem key={card.eyebrow} className="h-full">
                    <TiltSpotlightCard className="flex h-full flex-col justify-between p-6">
                      <div className="space-y-4">
                        <div className="flex items-center justify-between gap-2">
                          <span
                            className={`inline-flex h-10 w-10 items-center justify-center rounded-xl border border-[var(--line)] bg-[var(--surface-2)] ${card.tone}`}
                          >
                            <Icon className="h-5 w-5" aria-hidden="true" />
                          </span>
                          <span className="font-mono text-[11px] uppercase tracking-[0.12em] text-[var(--text-tertiary)]">
                            {card.eyebrow}
                          </span>
                        </div>
                        <div className="space-y-2">
                          <h3 className="text-lg font-semibold tracking-tight text-[var(--text)]">
                            {card.title}
                          </h3>
                          <p className="text-sm leading-relaxed text-[var(--text-secondary)]">
                            {card.description}
                          </p>
                        </div>
                      </div>

                      <div className="mt-6 border-t border-[var(--line)] pt-3 font-mono text-[11px] text-[var(--text-tertiary)]">
                        {card.meta}
                      </div>
                    </TiltSpotlightCard>
                  </SpringItem>
                );
              })}
            </SpringStagger>

            {/* Concise 4-item core value row */}
            <Reveal delayMs={120}>
              <div className="grid grid-cols-1 gap-6 border-t border-[var(--line)] pt-10 sm:grid-cols-2 lg:grid-cols-4">
                {CORE_VALUES.map((val) => (
                  <div key={val.title} className="space-y-1.5">
                    <h3 className="text-sm font-semibold text-[var(--text)]">{val.title}</h3>
                    <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
                      {val.description}
                    </p>
                  </div>
                ))}
              </div>
            </Reveal>
          </div>
        </section>

        {/* 4. Interactive Retrieval Pipeline */}
        <section className="border-b border-[var(--line)] bg-[var(--canvas-raised)]/45 py-20 lg:py-24">
          <div className="mx-auto max-w-[1240px] px-4 sm:px-6 space-y-10">
            <SectionHeading
              eyebrow="Retrieval Mechanics"
              eyebrowTone="violet"
              title="Why dense vectors alone miss agent context"
              description="Toggle each stage to see how SutraDB pairs semantic recall with exact BM25 tokens and recency decay in a single request."
            />

            <Reveal>
              <RetrievalFlow />
            </Reveal>
          </div>
        </section>

        {/* 5. Reproducible Benchmarks */}
        <section id="benchmarks" className="border-b border-[var(--line)] py-20 lg:py-24 scroll-mt-16">
          <div className="mx-auto max-w-[1240px] px-4 sm:px-6 space-y-10">
            <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
              <SectionHeading
                eyebrow="Reproducible Benchmarks · v6.3.0"
                title="Measured latency, honest transport labels"
                description="Every value comes directly from our open reproducible suite running on identical 2-vCPU hardware with fixed seed 42."
              />
              <SecondaryButton
                href="https://github.com/Sam-CodesAI/SutraDB/blob/main/benches/reproducible/RESULTS.md"
                external
                size="sm"
                className="w-fit shrink-0"
              >
                <span>How to reproduce</span>
                <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
              </SecondaryButton>
            </div>

            <Reveal>
              <BenchmarkExplorer />
            </Reveal>
          </div>
        </section>

        {/* 6. 4-Stage Architecture Diagram */}
        <section
          id="architecture"
          className="border-b border-[var(--line)] bg-[var(--canvas-raised)]/45 py-20 lg:py-24 scroll-mt-16"
        >
          <div className="mx-auto max-w-[1240px] px-4 sm:px-6 space-y-10">
            <SectionHeading
              eyebrow="System Architecture"
              title="Engineered for predictable latency and safe recovery"
              description="Four tightly scoped stages take every request from SHA-256 auth to durable object-storage snapshots."
            />

            <SpringStagger className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
              {ARCHITECTURE_STAGES.map((stage) => {
                const Icon = stage.icon;
                return (
                  <SpringItem key={stage.step} className="h-full">
                    <TiltSpotlightCard className="flex h-full flex-col p-5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono text-[11px] font-semibold text-[var(--brand)]">
                          STAGE {stage.step}
                        </span>
                        <Icon className="h-4 w-4 text-[var(--text-tertiary)]" aria-hidden="true" />
                      </div>
                      <h3 className="mt-3 text-base font-semibold text-[var(--text)]">
                        {stage.title}
                      </h3>
                      <p className="mt-1.5 text-xs leading-relaxed text-[var(--text-secondary)]">
                        {stage.summary}
                      </p>

                      <details className="group mt-4 border-t border-[var(--line)] pt-3">
                        <summary className="flex cursor-pointer list-none items-center justify-between text-[11px] font-mono text-[var(--brand)] hover:opacity-85">
                          <span>Technical details</span>
                          <ChevronRight
                            className="h-3.5 w-3.5 transition-transform group-open:rotate-90"
                            aria-hidden="true"
                          />
                        </summary>
                        <p className="mt-2.5 text-xs leading-relaxed text-[var(--text-secondary)]">
                          {stage.details}
                        </p>
                      </details>
                    </TiltSpotlightCard>
                  </SpringItem>
                );
              })}
            </SpringStagger>
          </div>
        </section>

        {/* 7. Developer Workflow + Quickstart */}
        <section className="border-b border-[var(--line)] py-20 lg:py-24">
          <div className="mx-auto max-w-[1240px] px-4 sm:px-6 space-y-10">
            <div className="grid grid-cols-1 gap-10 lg:grid-cols-12 lg:items-start">
              <div className="lg:col-span-5 space-y-6">
                <SectionHeading
                  eyebrow="Developer Workflow"
                  title="From install to hybrid recall in minutes"
                  description="Use the exact same semantics locally in development and against SutraDB Cloud in production."
                />

                <div className="space-y-3">
                  {WORKFLOW_STEPS.map((item) => (
                    <div
                      key={item.step}
                      className="flex items-start gap-3.5 rounded-xl border border-[var(--line)] bg-[var(--surface-1)] p-3.5"
                    >
                      <span className="font-mono text-xs font-semibold text-[var(--brand)] tabular-nums pt-0.5">
                        {item.step}
                      </span>
                      <div className="min-w-0">
                        <div className="text-sm font-medium text-[var(--text)]">{item.title}</div>
                        <div className="text-xs text-[var(--text-secondary)]">{item.detail}</div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="lg:col-span-7 min-w-0">
                <Reveal>
                  <LandingQuickstart />
                </Reveal>
              </div>
            </div>
          </div>
        </section>

        {/* 8. Integrations & SDKs */}
        <section className="border-b border-[var(--line)] bg-[var(--canvas-raised)]/45 py-20 lg:py-24">
          <div className="mx-auto max-w-[1240px] px-4 sm:px-6 space-y-10">
            <SectionHeading
              eyebrow="SDKs & Transports"
              title="Use the stack you already ship"
              description="First-class packages maintained together at v6.3.0 parity across embedded, HTTP, and MCP transports."
            />

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
              {INTEGRATIONS.map((item, idx) => {
                const content = (
                  <SurfaceCard
                    hover
                    className="flex h-full flex-col justify-between p-4 group-hover:border-[var(--brand)]/40"
                  >
                    <div className="space-y-2">
                      <div className="flex items-center justify-between gap-2">
                        <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-[var(--line)] bg-[var(--surface-2)] text-[var(--brand)]">
                          {item.name === "MCP Server" ? (
                            <Plug className="h-4 w-4" aria-hidden="true" />
                          ) : item.name === "REST HTTP" ? (
                            <Terminal className="h-4 w-4" aria-hidden="true" />
                          ) : item.name === "Rust" ? (
                            <Database className="h-4 w-4" aria-hidden="true" />
                          ) : (
                            <Code2 className="h-4 w-4" aria-hidden="true" />
                          )}
                        </span>
                        <ExternalLink
                          className="h-3.5 w-3.5 text-[var(--text-tertiary)] group-hover:text-[var(--brand)] transition-colors"
                          aria-hidden="true"
                        />
                      </div>
                      <div className="text-sm font-semibold text-[var(--text)]">{item.name}</div>
                      <div className="font-mono text-[11px] text-[var(--brand)]">{item.pkg}</div>
                      <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
                        {item.detail}
                      </p>
                    </div>
                  </SurfaceCard>
                );

                return (
                  <Reveal key={item.name} delayMs={idx * 45}>
                    {item.internal ? (
                      <Link href={item.href} className="group block h-full">
                        {content}
                      </Link>
                    ) : (
                      <a
                        href={item.href}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="group block h-full"
                      >
                        {content}
                      </a>
                    )}
                  </Reveal>
                );
              })}
            </div>
          </div>
        </section>

        {/* 9. Pricing */}
        <section id="pricing" className="border-b border-[var(--line)] py-20 lg:py-24 scroll-mt-16">
          <div className="mx-auto max-w-[1240px] px-4 sm:px-6 space-y-12">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
              <SectionHeading
                eyebrow="Pricing"
                title="Start free, scale when your workload grows"
                description="Predictable quotas without surprise egress bills. Upgrade requests are reviewed directly from your Cloud console."
              />
              <Link
                href="/#faq"
                className="font-mono text-xs text-[var(--brand)] hover:underline whitespace-nowrap shrink-0"
              >
                Quota &amp; backup FAQ →
              </Link>
            </div>

            <SpringStagger className="grid grid-cols-1 gap-5 lg:grid-cols-3">
              {PRICING_TIERS.map((tier) => (
                <SpringItem key={tier.name} className="h-full">
                  <TiltSpotlightCard
                    featured={tier.featured}
                    className={`flex h-full flex-col justify-between p-6 ${
                      tier.featured ? "" : "bg-[var(--canvas-raised)]"
                    }`}
                  >
                    <div className="space-y-5">
                      <div className="flex items-center justify-between gap-2">
                        <h3 className="text-lg font-semibold text-[var(--text)]">{tier.name}</h3>
                        <StatusPill tone={tier.featured ? "brand" : "neutral"}>
                          {tier.badge}
                        </StatusPill>
                      </div>

                      <div>
                        <div className="flex items-baseline gap-1.5">
                          <span className="font-mono tabular-nums text-4xl font-semibold tracking-tight text-[var(--text)]">
                            {tier.price}
                          </span>
                          <span className="text-xs font-mono text-[var(--text-tertiary)]">
                            {tier.period}
                          </span>
                        </div>
                        <p className="mt-2 text-xs leading-relaxed text-[var(--text-secondary)]">
                          {tier.bestFor}
                        </p>
                      </div>

                      <dl className="divide-y divide-[var(--line)] border-t border-[var(--line)] text-xs">
                        {tier.groups.map((item) => (
                          <div
                            key={item.label}
                            className="flex items-start justify-between gap-3 py-2.5"
                          >
                            <dt className="text-[var(--text-tertiary)]">{item.label}</dt>
                            <dd className="flex items-center gap-1.5 text-right font-mono font-medium text-[var(--text)]">
                              <Check
                                className="h-3 w-3 shrink-0 text-[var(--success)]"
                                aria-hidden="true"
                              />
                              <span>{item.value}</span>
                            </dd>
                          </div>
                        ))}
                      </dl>
                    </div>

                    <div className="mt-7">
                      {tier.featured ? (
                        <PrimaryButton href={tier.ctaHref} className="w-full">
                          <span>{tier.ctaLabel}</span>
                          <ArrowRight className="h-4 w-4" aria-hidden="true" />
                        </PrimaryButton>
                      ) : (
                        <SecondaryButton href={tier.ctaHref} className="w-full">
                          <span>{tier.ctaLabel}</span>
                        </SecondaryButton>
                      )}
                    </div>
                  </TiltSpotlightCard>
                </SpringItem>
              ))}
            </SpringStagger>
          </div>
        </section>

        {/* 10. FAQ */}
        <section id="faq" className="border-b border-[var(--line)] py-20 lg:py-24 scroll-mt-16">
          <div className="mx-auto max-w-3xl px-4 sm:px-6 space-y-8">
            <SectionHeading
              eyebrow="FAQ"
              title="Common engineering questions"
              align="center"
            />
            <Reveal>
              <LandingFaq />
            </Reveal>
          </div>
        </section>

        {/* 11. Final CTA */}
        <section className="py-20 lg:py-24">
          <div className="mx-auto max-w-[1240px] px-4 sm:px-6">
            <Reveal>
              <div className="specular-top rounded-2xl border border-[var(--line-strong)] bg-[var(--surface-1)] px-6 py-12 text-center sm:px-12">
                <Eyebrow>Ready to ship</Eyebrow>
                <h2 className="mt-3 text-[clamp(1.8rem,3vw,2.6rem)] font-semibold tracking-[-0.025em] text-[var(--text)]">
                  Provision your isolated namespace in under a minute.
                </h2>
                <p className="mx-auto mt-3 max-w-xl text-sm leading-relaxed text-[var(--text-secondary)]">
                  Start free on the 50,000-document Hobby tier—or run locally at $0 with{" "}
                  <code className="font-mono text-[var(--brand)]">npx -y sutradb-mcp</code>.
                </p>
                <div className="mt-7 flex flex-wrap items-center justify-center gap-3">
                  <PrimaryButton href="/login" size="lg">
                    <span>Start building</span>
                    <ArrowRight className="h-4 w-4" aria-hidden="true" />
                  </PrimaryButton>
                  <SecondaryButton href="/docs" size="lg">
                    <span>Read documentation</span>
                  </SecondaryButton>
                </div>
              </div>
            </Reveal>
          </div>
        </section>
      </main>

      <MarketingFooter />
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{
          __html: JSON.stringify(SOFTWARE_APP_JSON_LD).replace(/</g, "\\u003c"),
        }}
      />
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{
          __html: JSON.stringify(FAQ_JSON_LD).replace(/</g, "\\u003c"),
        }}
      />
    </div>
  );
}
