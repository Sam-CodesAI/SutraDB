import Link from "next/link";
import {
  ArrowRight,
  ArrowUpRight,
  Check,
  Database,
  HardDrive,
  ShieldCheck,
  Terminal,
  Zap,
} from "lucide-react";

const HERO_SNIPPET = `from sutradb import SutraClient

db = SutraClient("https://api.sutradb.dev", api_key="sk_sutra_your_key")
db.create_collection("t_9f4a21c8e1_docs", dimension=128)
db.insert("t_9f4a21c8e1_docs", [{"id": "d1", "vector": vec, "text": "Hybrid R2 store"}])
hits = db.query("t_9f4a21c8e1_docs", vector=vec, text="R2", top_k=5)`;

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
              className="rounded-md bg-[#F59E0B] px-3.5 py-1.5 text-sm font-semibold text-[#09090B] hover:bg-[#D97706] transition-colors"
            >
              Start Free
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
          <div className="mx-auto max-w-6xl px-4 py-14 sm:px-6 sm:py-20">
            <div className="grid grid-cols-1 gap-10 lg:grid-cols-12 lg:items-center">
              <div className="lg:col-span-7">
                <div className="inline-flex items-center gap-2 rounded-full border border-[#27272A] bg-[#111114] px-3 py-1 text-xs text-[#A1A1AA]">
                  <span className="h-2 w-2 rounded-full bg-[#22C55E]" aria-hidden="true" />
                  <span className="font-mono">
                    Multi-Tenant Rust Engine · Cloudflare R2 Durability
                  </span>
                </div>

                <h1 className="mt-6 text-4xl font-bold tracking-tight text-[#FAFAFA] sm:text-5xl leading-[1.08]">
                  Sub-millisecond{" "}
                  <span className="text-[#F59E0B]">hybrid vectors</span> with cloud WAL durability.
                </h1>

                <p className="mt-5 max-w-2xl text-base text-[#A1A1AA] sm:text-lg leading-relaxed">
                  Provision an isolated namespace with GitHub OAuth. Query dense BQ-HNSW,
                  BM25, Time-Decay RRF, and ISO-8601 Roaring filters without managing clusters.
                </p>

                <div className="mt-8 flex flex-wrap items-center gap-3">
                  <Link
                    href="/login"
                    className="inline-flex items-center gap-2 rounded-md bg-[#F59E0B] px-5 py-2.5 text-sm font-semibold text-[#09090B] transition-colors hover:bg-[#D97706]"
                  >
                    <span>Start Free on Cloud</span>
                    <ArrowRight className="h-4 w-4" aria-hidden="true" />
                  </Link>
                  <a
                    href="https://sutradb-playground.onrender.com"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-2 rounded-md border border-[#27272A] bg-[#111114] px-5 py-2.5 text-sm font-medium text-[#FAFAFA] transition-colors hover:border-[#F59E0B]/40 hover:bg-[#18181C]"
                  >
                    <span>Try Live Playground</span>
                    <ArrowUpRight className="h-4 w-4 text-[#A1A1AA]" aria-hidden="true" />
                  </a>
                </div>
              </div>

              {/* 5-Line SutraClient Code Preview */}
              <div className="lg:col-span-5">
                <div className="rounded-lg border border-[#F59E0B]/40 bg-[#111114] overflow-hidden">
                  <div className="flex items-center justify-between border-b border-[#27272A] px-4 py-2.5">
                    <div className="flex items-center gap-2 font-mono text-xs text-[#A1A1AA]">
                      <Terminal className="h-3.5 w-3.5 text-[#F59E0B]" aria-hidden="true" />
                      <span>quickstart.py</span>
                    </div>
                    <span className="font-mono text-[10px] text-[#22C55E]">
                      sutradb-core==6.2.0
                    </span>
                  </div>
                  <pre className="overflow-x-auto bg-[#09090B] p-4 font-mono text-xs leading-relaxed text-[#FAFAFA]">
                    <code>{HERO_SNIPPET}</code>
                  </pre>
                </div>
              </div>
            </div>

            {/* Verified Benchmark Proof Strip */}
            <dl className="mt-14 grid grid-cols-1 gap-4 border-t border-[#27272A] pt-8 sm:grid-cols-3">
              <div className="rounded-lg border border-[#27272A] bg-[#111114] px-5 py-4">
                <dt className="text-xs uppercase tracking-wider text-[#A1A1AA]">
                  1%-Filtered Hybrid Search
                </dt>
                <dd className="mt-1 font-mono-tabular text-3xl font-semibold text-[#F59E0B]">
                  0.18 ms
                </dd>
              </div>
              <div className="rounded-lg border border-[#27272A] bg-[#111114] px-5 py-4">
                <dt className="text-xs uppercase tracking-wider text-[#A1A1AA]">
                  BQ-HNSW RAM Compression
                </dt>
                <dd className="mt-1 font-mono-tabular text-3xl font-semibold text-[#FAFAFA]">
                  32×
                </dd>
              </div>
              <div className="rounded-lg border border-[#27272A] bg-[#111114] px-5 py-4">
                <dt className="text-xs uppercase tracking-wider text-[#A1A1AA]">
                  Cold LSM Restart
                </dt>
                <dd className="mt-1 font-mono-tabular text-3xl font-semibold text-[#22C55E]">
                  193 ms
                </dd>
              </div>
            </dl>
          </div>
        </section>

        {/* Architecture Bento Highlights */}
        <section className="mx-auto max-w-6xl px-4 py-14 sm:px-6 border-b border-[#27272A]">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <article className="rounded-lg border border-[#27272A] bg-[#111114] p-6">
              <div className="flex items-center gap-2 font-mono text-xs uppercase tracking-wider text-[#F59E0B]">
                <ShieldCheck className="h-4 w-4" aria-hidden="true" />
                <span>Prefix & Tenant Isolation</span>
              </div>
              <h2 className="mt-2 text-lg font-semibold text-[#FAFAFA]">
                Hashed RBAC keys scoped to your namespace
              </h2>
              <p className="mt-2 text-sm text-[#A1A1AA] leading-relaxed">
                Keys are SHA-256 hashed at rest, rate-limited per QPS token bucket, and
                pinned to <code className="font-mono text-[#FAFAFA]">tenant_namespace</code>{" "}
                + collection prefix ACLs cleanly without cold startup wakeups.
              </p>
            </article>

            <article className="rounded-lg border border-[#27272A] bg-[#111114] p-6">
              <div className="flex items-center gap-2 font-mono text-xs uppercase tracking-wider text-[#22C55E]">
                <HardDrive className="h-4 w-4" aria-hidden="true" />
                <span>Cloudflare R2 + Manifest CAS</span>
              </div>
              <h2 className="mt-2 text-lg font-semibold text-[#FAFAFA]">
                CRC32 tombstones and rotated SWB2 WALs
              </h2>
              <p className="mt-2 text-sm text-[#A1A1AA] leading-relaxed">
                Every flush and delete persists immutable versioned tombstones and
                conditional R2 manifest generations—preventing deleted document
                resurrection across full disk wipes.
              </p>
            </article>
          </div>
        </section>

        {/* 3-Tier Pricing Preview */}
        <section className="mx-auto max-w-6xl px-4 py-14 sm:px-6 sm:py-20">
          <div className="mb-8">
            <h2 className="text-2xl font-semibold tracking-tight text-[#FAFAFA]">
              Predictable developer pricing
            </h2>
            <p className="mt-1 text-sm text-[#A1A1AA]">
              Start free on Hobby and scale cleanly as document volume grows.
            </p>
          </div>

          <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
            {/* Hobby */}
            <article className="rounded-lg border border-[#27272A] bg-[#111114] p-6 flex flex-col justify-between">
              <div>
                <h3 className="text-base font-semibold text-[#FAFAFA]">Hobby</h3>
                <div className="mt-3 flex items-baseline gap-1">
                  <span className="font-mono-tabular text-3xl font-bold text-[#FAFAFA]">
                    $0
                  </span>
                  <span className="text-xs text-[#A1A1AA]">/ month</span>
                </div>
                <p className="mt-2 text-xs text-[#A1A1AA]">
                  Prototypes, evaluation suites, and personal AI assistants.
                </p>
                <ul className="mt-5 space-y-2 text-xs text-[#FAFAFA] font-mono-tabular">
                  <li className="flex items-center gap-2">
                    <Check className="h-3.5 w-3.5 text-[#22C55E]" aria-hidden="true" />
                    <span>50,000 docs</span>
                  </li>
                  <li className="flex items-center gap-2">
                    <Check className="h-3.5 w-3.5 text-[#22C55E]" aria-hidden="true" />
                    <span>3 collections</span>
                  </li>
                  <li className="flex items-center gap-2">
                    <Check className="h-3.5 w-3.5 text-[#22C55E]" aria-hidden="true" />
                    <span>10 QPS / key · 2 keys max</span>
                  </li>
                </ul>
              </div>
              <Link
                href="/login"
                className="mt-6 inline-flex items-center justify-center rounded-md border border-[#27272A] bg-[#09090B] px-4 py-2 text-xs font-semibold text-[#FAFAFA] hover:border-[#F59E0B]/40 transition-colors"
              >
                Start Free
              </Link>
            </article>

            {/* Pro (Highlighted) */}
            <article className="rounded-lg border border-[#F59E0B]/50 bg-[#111114] p-6 flex flex-col justify-between">
              <div>
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-1.5">
                    <Zap className="h-4 w-4 text-[#F59E0B]" aria-hidden="true" />
                    <h3 className="text-base font-semibold text-[#FAFAFA]">Pro</h3>
                  </div>
                  <span className="rounded border border-[#F59E0B]/40 bg-[#F59E0B]/15 px-2 py-0.5 font-mono text-[10px] font-semibold uppercase text-[#F59E0B]">
                    Popular
                  </span>
                </div>
                <div className="mt-3 flex items-baseline gap-1">
                  <span className="font-mono-tabular text-3xl font-bold text-[#F59E0B]">
                    $19
                  </span>
                  <span className="text-xs text-[#A1A1AA]">/ month</span>
                </div>
                <p className="mt-2 text-xs text-[#A1A1AA]">
                  Production RAG applications and multi-tenant workloads.
                </p>
                <ul className="mt-5 space-y-2 text-xs text-[#FAFAFA] font-mono-tabular">
                  <li className="flex items-center gap-2">
                    <Check className="h-3.5 w-3.5 text-[#F59E0B]" aria-hidden="true" />
                    <span>1,000,000 docs</span>
                  </li>
                  <li className="flex items-center gap-2">
                    <Check className="h-3.5 w-3.5 text-[#F59E0B]" aria-hidden="true" />
                    <span>25 collections</span>
                  </li>
                  <li className="flex items-center gap-2">
                    <Check className="h-3.5 w-3.5 text-[#F59E0B]" aria-hidden="true" />
                    <span>50 QPS sustained</span>
                  </li>
                </ul>
              </div>
              <Link
                href="/login"
                className="mt-6 inline-flex items-center justify-center rounded-md bg-[#F59E0B] px-4 py-2 text-xs font-semibold text-[#09090B] hover:bg-[#D97706] transition-colors"
              >
                Request Pro Access
              </Link>
            </article>

            {/* Scale */}
            <article className="rounded-lg border border-[#27272A] bg-[#111114] p-6 flex flex-col justify-between">
              <div>
                <h3 className="text-base font-semibold text-[#FAFAFA]">Scale</h3>
                <div className="mt-3 flex items-baseline gap-1">
                  <span className="font-mono-tabular text-3xl font-bold text-[#FAFAFA]">
                    $79
                  </span>
                  <span className="text-xs text-[#A1A1AA]">/ month</span>
                </div>
                <p className="mt-2 text-xs text-[#A1A1AA]">
                  High-throughput dedicated tenancy & custom retention.
                </p>
                <ul className="mt-5 space-y-2 text-xs text-[#FAFAFA] font-mono-tabular">
                  <li className="flex items-center gap-2">
                    <Check className="h-3.5 w-3.5 text-[#22C55E]" aria-hidden="true" />
                    <span>5,000,000 docs</span>
                  </li>
                  <li className="flex items-center gap-2">
                    <Check className="h-3.5 w-3.5 text-[#22C55E]" aria-hidden="true" />
                    <span>Unlimited collections</span>
                  </li>
                  <li className="flex items-center gap-2">
                    <Check className="h-3.5 w-3.5 text-[#22C55E]" aria-hidden="true" />
                    <span>Priority R2 & dedicated SLA</span>
                  </li>
                </ul>
              </div>
              <Link
                href="/login"
                className="mt-6 inline-flex items-center justify-center rounded-md border border-[#27272A] bg-[#09090B] px-4 py-2 text-xs font-semibold text-[#FAFAFA] hover:border-[#F59E0B]/40 transition-colors"
              >
                Contact / Request Scale
              </Link>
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
