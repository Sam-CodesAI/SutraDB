import Link from "next/link";
import {
  ArrowUpRight,
  Clock,
  Cpu,
  Database,
  HardDrive,
  ShieldCheck,
  Terminal,
} from "lucide-react";
import { GitHubSignInButton } from "@/components/GitHubSignInButton";

const SAMPLE_CURL = `curl -sS -X POST https://api.sutradb.dev/collections/t_9f4a21c8e1_docs/query \\
  -H "Authorization: Bearer sk_sutra_your_key" \\
  -H "Content-Type: application/json" \\
  -d '{
    "text": "distributed crash recovery",
    "top_k": 5,
    "hybrid": true,
    "filter": { "published_at": { "$gte": "2026-01-01T00:00:00Z" } },
    "time_decay": { "field": "published_at", "scale_seconds": 86400, "curve": "exponential", "weight": 0.65 }
  }'`;

export default function LandingPage() {
  return (
    <div className="min-h-screen bg-[#09090B] text-[#FAFAFA] flex flex-col">
      {/* Header */}
      <header className="sticky top-0 z-30 border-b border-[#27272A] bg-[#09090B]/90 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-4 sm:px-6">
          <Link href="/" className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-md border border-[#F59E0B]/40 bg-[#F59E0B]/10 text-[#F59E0B]">
              <Database className="h-4 w-4" aria-hidden="true" />
            </div>
            <span className="text-base font-semibold tracking-tight">
              SutraDB Cloud
            </span>
            <span className="hidden sm:inline-block rounded border border-[#27272A] bg-[#111114] px-1.5 py-0.5 font-mono text-[10px] text-[#A1A1AA]">
              v6.2.0
            </span>
          </Link>

          <nav aria-label="Primary navigation" className="flex items-center gap-3 sm:gap-5">
            <a
              href="https://sutradb-playground.onrender.com"
              target="_blank"
              rel="noopener noreferrer"
              className="hidden sm:inline-flex items-center gap-1 text-sm text-[#A1A1AA] hover:text-[#FAFAFA] transition-colors"
            >
              <span>Live Playground</span>
              <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
            </a>
            <Link
              href="/login"
              className="rounded-md border border-[#27272A] bg-[#111114] px-3 py-1.5 text-sm font-medium text-[#FAFAFA] hover:border-[#3F3F46] hover:bg-[#18181C] transition-colors"
            >
              Dashboard
            </Link>
          </nav>
        </div>
      </header>

      <main className="flex-1">
        {/* Hero */}
        <section className="relative overflow-hidden border-b border-[#27272A]">
          <div
            className="pointer-events-none absolute inset-x-0 -top-40 h-80 bg-[radial-gradient(ellipse_at_top,rgba(245,158,11,0.12),transparent_65%)]"
            aria-hidden="true"
          />
          <div className="mx-auto max-w-6xl px-4 py-16 sm:px-6 sm:py-24">
            <div className="inline-flex items-center gap-2 rounded-full border border-[#27272A] bg-[#111114] px-3 py-1 text-xs text-[#A1A1AA]">
              <span className="h-2 w-2 rounded-full bg-[#22C55E]" aria-hidden="true" />
              <span className="font-mono">
                Multi-Tenant Cloud Engine · Cloudflare R2 Sync Active
              </span>
            </div>

            <h1 className="mt-6 max-w-3xl text-4xl font-bold tracking-tight text-[#FAFAFA] sm:text-5xl lg:text-6xl leading-[1.08]">
              Hybrid vector search at{" "}
              <span className="text-[#F59E0B]">sub-millisecond</span> scale.
            </h1>

            <p className="mt-5 max-w-2xl text-base text-[#A1A1AA] sm:text-lg leading-relaxed">
              Provision an isolated tenant namespace in one click. Run BQ-HNSW dense search,
              BM25, Time-Decay RRF, and ISO-8601 Roaring filters backed by Rust SIMD and
              atomic Cloudflare R2 WAL durability.
            </p>

            <div className="mt-8 flex flex-wrap items-center gap-3">
              <GitHubSignInButton label="Sign in with GitHub" nextPath="/dashboard" />
              <a
                href="https://sutradb-playground.onrender.com"
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-2 rounded-md border border-[#27272A] bg-[#111114] px-4 py-2.5 text-sm font-medium text-[#FAFAFA] transition-colors hover:border-[#3F3F46] hover:bg-[#18181C]"
              >
                <span>Open Live Render Playground</span>
                <ArrowUpRight className="h-4 w-4 text-[#A1A1AA]" aria-hidden="true" />
              </a>
            </div>

            {/* Technical Proof Strip */}
            <dl className="mt-12 grid grid-cols-2 gap-4 border-t border-[#27272A] pt-8 sm:grid-cols-4">
              <div>
                <dt className="text-xs uppercase tracking-wider text-[#A1A1AA]">
                  Memory Compression
                </dt>
                <dd className="mt-1 font-mono-tabular text-2xl font-semibold text-[#FAFAFA]">
                  32× <span className="text-xs font-normal text-[#A1A1AA]">BQ-HNSW</span>
                </dd>
              </div>
              <div>
                <dt className="text-xs uppercase tracking-wider text-[#A1A1AA]">
                  Filtered Hybrid Search
                </dt>
                <dd className="mt-1 font-mono-tabular text-2xl font-semibold text-[#F59E0B]">
                  0.18ms
                </dd>
              </div>
              <div>
                <dt className="text-xs uppercase tracking-wider text-[#A1A1AA]">
                  Free Hobby Tier
                </dt>
                <dd className="mt-1 font-mono-tabular text-2xl font-semibold text-[#FAFAFA]">
                  50,000 <span className="text-xs font-normal text-[#A1A1AA]">docs</span>
                </dd>
              </div>
              <div>
                <dt className="text-xs uppercase tracking-wider text-[#A1A1AA]">
                  Durability Backend
                </dt>
                <dd className="mt-1 font-mono-tabular text-2xl font-semibold text-[#FAFAFA]">
                  R2 CAS
                </dd>
              </div>
            </dl>
          </div>
        </section>

        {/* Bento Feature Grid */}
        <section className="mx-auto max-w-6xl px-4 py-14 sm:px-6 sm:py-20">
          <div className="mb-8 flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
            <div>
              <h2 className="text-2xl font-semibold tracking-tight text-[#FAFAFA]">
                Built for production multi-tenancy
              </h2>
              <p className="mt-1 text-sm text-[#A1A1AA]">
                Every API key is cryptographically hashed and isolated to your{" "}
                <code className="font-mono text-[#F59E0B]">tenant_namespace</code>.
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            {/* 2-col large card */}
            <article className="md:col-span-2 rounded-lg border border-[#27272A] bg-[#111114] p-6">
              <div className="flex items-center gap-2 text-xs font-mono uppercase tracking-wider text-[#F59E0B]">
                <Terminal className="h-4 w-4" aria-hidden="true" />
                <span>Time-Decay RRF & ISO-8601 Date Indexing</span>
              </div>
              <h3 className="mt-2 text-lg font-semibold text-[#FAFAFA]">
                Single-call hybrid retrieval with recency ranking
              </h3>
              <p className="mt-1.5 text-sm text-[#A1A1AA]">
                Combine dense ANN, BM25 lexical scoring, exact{" "}
                <code className="font-mono text-[#FAFAFA]">i64</code> / RFC-3339 date filters,
                and exponential, linear, or gaussian time-decay in one HTTP request.
              </p>
              <pre className="mt-4 overflow-x-auto rounded-md border border-[#27272A] bg-[#09090B] p-4 font-mono text-xs leading-relaxed text-[#FAFAFA]">
                <code>{SAMPLE_CURL}</code>
              </pre>
            </article>

            {/* 1-col tall card */}
            <article className="rounded-lg border border-[#27272A] bg-[#111114] p-6 flex flex-col justify-between">
              <div>
                <div className="flex items-center gap-2 text-xs font-mono uppercase tracking-wider text-[#F59E0B]">
                  <Cpu className="h-4 w-4" aria-hidden="true" />
                  <span>BQ-HNSW Engine</span>
                </div>
                <h3 className="mt-2 text-lg font-semibold text-[#FAFAFA]">
                  32× smaller RAM footprint
                </h3>
                <p className="mt-2 text-sm text-[#A1A1AA] leading-relaxed">
                  1-bit binary quantization paired with SIMD Hamming scoring and RoaringBitmap
                  secondary indexes keeps 50K+ document tenants fast even on modest nodes, with
                  automatic LRU cold hibernation.
                </p>
              </div>
              <div className="mt-6 space-y-2 border-t border-[#27272A] pt-4 font-mono text-xs text-[#A1A1AA]">
                <div className="flex items-center justify-between">
                  <span>Hobby Quota</span>
                  <span className="text-[#FAFAFA]">50,000 docs / 3 cols</span>
                </div>
                <div className="flex items-center justify-between">
                  <span>Burst Rate</span>
                  <span className="text-[#FAFAFA]">10 QPS / key</span>
                </div>
              </div>
            </article>

            {/* 1-col standard card */}
            <article className="rounded-lg border border-[#27272A] bg-[#111114] p-6">
              <div className="flex items-center gap-2 text-xs font-mono uppercase tracking-wider text-[#22C55E]">
                <HardDrive className="h-4 w-4" aria-hidden="true" />
                <span>Cloudflare R2 Durability</span>
              </div>
              <h3 className="mt-2 text-lg font-semibold text-[#FAFAFA]">
                Zero-phantom recovery
              </h3>
              <p className="mt-2 text-sm text-[#A1A1AA] leading-relaxed">
                Versioned CRC32-protected tombstones, rotated{" "}
                <code className="font-mono text-[#FAFAFA]">SWB2</code> WAL segments, and
                conditional manifest CAS guard against silent data loss or deleted doc
                resurrection.
              </p>
            </article>

            {/* 2-col wide card */}
            <article className="md:col-span-2 rounded-lg border border-[#27272A] bg-[#111114] p-6 flex flex-col justify-between sm:flex-row sm:items-center gap-6">
              <div className="space-y-2">
                <div className="flex items-center gap-2 text-xs font-mono uppercase tracking-wider text-[#F59E0B]">
                  <ShieldCheck className="h-4 w-4" aria-hidden="true" />
                  <span>Zero-Friction Hobby Tier · $0/mo</span>
                </div>
                <h3 className="text-lg font-semibold text-[#FAFAFA]">
                  Provision your tenant namespace with GitHub
                </h3>
                <p className="text-sm text-[#A1A1AA]">
                  Get instant prefixed collections, scoped{" "}
                  <code className="font-mono text-[#FAFAFA]">sk_sutra_</code> API keys, and
                  interactive Query Lab verification in seconds.
                </p>
              </div>
              <div className="shrink-0">
                <Link
                  href="/login"
                  className="inline-flex items-center gap-2 rounded-md border border-[#F59E0B] bg-[#F59E0B]/10 px-4 py-2.5 text-sm font-semibold text-[#F59E0B] hover:bg-[#F59E0B] hover:text-[#09090B] transition-colors"
                >
                  <Clock className="h-4 w-4" aria-hidden="true" />
                  <span>Start Free Now</span>
                </Link>
              </div>
            </article>
          </div>
        </section>
      </main>

      <footer className="border-t border-[#27272A] py-6">
        <div className="mx-auto flex max-w-6xl flex-col items-center justify-between gap-3 px-4 text-xs text-[#A1A1AA] sm:flex-row sm:px-6">
          <span className="font-mono">SutraDB Cloud Control Plane · Rust + Next.js + R2</span>
          <div className="flex items-center gap-4">
            <a
              href="https://sutradb-playground.onrender.com"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-[#FAFAFA] transition-colors"
            >
              Render Playground
            </a>
            <a
              href="https://github.com/Sam-CodesAI/SutraDB"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-[#FAFAFA] transition-colors"
            >
              GitHub
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}
