import Link from "next/link";
import { ArrowRight, BookOpen, ExternalLink, Terminal } from "lucide-react";
import { CopyButton } from "@/components/CopyButton";
import { SutraLogo } from "@/components/SutraLogo";

export const metadata = {
  title: "Documentation",
  description:
    "SutraDB Cloud v6.3 developer documentation: Python, Node.js, sutradb-mcp, 1-line Embedder, Time-Decay RRF, TTL/superseding, and AI Agent SKILL.md template.",
};

const INSTALL_CMD = `# Python SDK (PyPI)
pip install sutradb-core==6.3.0

# Node.js / TypeScript SDK (npm)
npm install sutradb-core@6.3.0

# Official MCP Memory Server (Claude Desktop / Cursor / Windsurf)
npx -y sutradb-mcp

# Rust Core (crates.io)
cargo add sutradb-core`;

const EMBEDDER_PYTHON_NODE = `# Python (zero extra dependencies — Gemini -> OpenAI -> $0 local fallback)
from sutradb import Embedder
vec = Embedder().embed("SutraDB agent memory")

# Node.js / TypeScript (Node 18+ built-in fetch, zero extra npm deps)
import { createEmbedder } from "sutradb-core"; // or "sutradb-core/embeddings"
const vec = await createEmbedder().embed("SutraDB agent memory");`;

const MCP_CLOUD_CONFIG = `{
  "mcpServers": {
    "sutradb": {
      "command": "npx",
      "args": ["-y", "sutradb-mcp"],
      "env": {
        "SUTRA_URL": "https://sutradb.onrender.com",
        "SUTRA_API_KEY": "sk_sutra_your_key",
        "SUTRA_NAMESPACE": "t_9f1a",
        "SUTRA_COLLECTION": "agent_memory"
      }
    }
  }
}`;

const QUICKSTART_PYTHON = `from sutradb import Embedder, SutraClient

embedder = Embedder()  # auto: GEMINI_API_KEY -> OPENAI_API_KEY -> $0 local
db = SutraClient("https://api.sutradb.dev", api_key="sk_sutra_your_key")

db.create_collection("t_9f1a_docs", dimension=embedder.dimension, metric="cosine", enable_wal=True)

db.insert("t_9f1a_docs", [
    {
        "id": "doc_1",
        "vector": embedder.embed("32x BQ-HNSW vector compression in Rust"),
        "text": "32x BQ-HNSW vector compression in Rust",
        "metadata": {"category": "storage", "published_at": "2026-04-01T10:00:00Z"},
    },
    {
        "id": "doc_2",
        "vector": embedder.embed("Cloudflare R2 WAL snapshot durability"),
        "text": "Cloudflare R2 WAL snapshot durability",
        "metadata": {"category": "durability", "published_at": "2026-03-15T08:30:00Z"},
    },
])

hits = db.query(
    "t_9f1a_docs",
    vector=embedder.embed("BQ-HNSW durability"),
    text="BQ-HNSW durability",
    top_k=5,
    hybrid=True,
)`;

const QUICKSTART_NODE = `import { SutraClient, createEmbedder } from "sutradb-core";

const embedder = createEmbedder();
const db = new SutraClient({
  baseUrl: "https://api.sutradb.dev",
  apiKey: "sk_sutra_your_key",
});

await db.createCollection("t_9f1a_docs", embedder.dimension, { metric: "cosine", enableWal: true });

await db.insert("t_9f1a_docs", [
  {
    id: "doc_1",
    vector: await embedder.embed("32x BQ-HNSW vector compression in Rust"),
    text: "32x BQ-HNSW vector compression in Rust",
    metadata: { category: "storage", published_at: "2026-04-01T10:00:00Z" },
  },
]);

const hits = await db.query("t_9f1a_docs", {
  vector: await embedder.embed("BQ-HNSW compression"),
  text: "BQ-HNSW compression",
  topK: 5,
  hybrid: true,
});`;

const TIME_DECAY_PYTHON = `hits = db.query(
    "t_9f1a_docs",
    vector=[0.90, 0.10, 0.0, 0.0],
    text="agent memory retrieval",
    top_k=10,
    hybrid=True,
    alpha=0.65,
    rrf_constant=60,
    time_decay={
        "field": "published_at",
        "scale_seconds": 86400,
        "curve": "exponential",  # "exponential" | "linear" | "gaussian"
        "weight": 0.35,
    },
)`;

const FILTER_JSON = `{
  "$and": [
    { "category": { "$in": ["storage", "search"] } },
    { "published_at": { "$gte": "2026-03-01T00:00:00Z", "$lt": "2026-05-01T00:00:00Z" } },
    { "snowflake_id": { "$gt": 9007199254740995 } },
    { "tag": { "$ne": "deprecated" } }
  ]
}`;

const REST_CURL = `# Always authenticate with Authorization: Bearer <sk_sutra_...>

# 1. Create a WAL-backed collection under your tenant_namespace prefix
curl -sS -X POST "https://api.sutradb.dev/collections" \\
  -H "Authorization: Bearer sk_sutra_your_key" \\
  -H "Content-Type: application/json" \\
  -d '{
    "name": "t_9f1a_docs",
    "dimension": 4,
    "metric": "cosine",
    "enable_wal": true
  }'

# 2. Upsert documents with optional v6.3 ttl_secs & logical_key superseding
curl -sS -X POST "https://api.sutradb.dev/collections/t_9f1a_docs/upsert" \\
  -H "Authorization: Bearer sk_sutra_your_key" \\
  -H "Content-Type: application/json" \\
  -d '{
    "documents": [
      {
        "id": "doc_1",
        "vector": [0.92, 0.08, 0.0, 0.0],
        "text": "Pre-filtered hybrid search in Rust",
        "logical_key": "search_policy",
        "ttl_secs": 2592000,
        "metadata": {"published_at": "2026-04-01T10:00:00Z", "env": "prod"}
      }
    ]
  }'

# 3. Run Hybrid Query with ISO-8601 filter & Time-Decay RRF
curl -sS -X POST "https://api.sutradb.dev/collections/t_9f1a_docs/query" \\
  -H "Authorization: Bearer sk_sutra_your_key" \\
  -H "Content-Type: application/json" \\
  -d '{
    "vector": [0.92, 0.08, 0.0, 0.0],
    "text": "hybrid search",
    "top_k": 5,
    "hybrid": true,
    "filter": {"published_at": {"$gte": "2026-03-01T00:00:00Z"}},
    "time_decay": {
      "field": "published_at",
      "scale_seconds": 86400,
      "curve": "exponential",
      "weight": 0.35
    }
  }'`;

const SKILL_MD_TEMPLATE = `---
name: sutradb-cloud
description: Integrate and query SutraDB Cloud (v6.3) collections via Python, Node.js, sutradb-mcp, or REST HTTP.
---

# SutraDB Cloud Usage Rules

1. **Authentication Header:**
   - Send \`Authorization: Bearer $SUTRADB_API_KEY\` on all HTTP requests.
   - Never send both \`Authorization\` and \`X-API-Key\` headers on the same call.
2. **Tenant Collection Prefixing:**
   - Every collection created or queried with a tenant API key must use the tenant prefix: \`<tenant_namespace>_<collection_name>\`.
   - Cross-namespace writes or reads return HTTP \`403 Forbidden\`.
3. **Agent Memory Lifecycle (v6.3):**
   - Pass \`ttl_secs\` on \`POST /collections/{name}/upsert\` for ephemeral session notes (\`expires_at\` auto-enforced on queries and reclaimed on compaction).
   - Pass \`logical_key\` or \`supersedes_id\` on \`/upsert\` to atomically tombstone superseded facts.
   - Connect Claude Desktop, Cursor, or Windsurf via \`npx -y sutradb-mcp\` (\`SUTRA_URL\`, \`SUTRA_API_KEY\`, \`SUTRA_NAMESPACE\`).
4. **Hybrid Search & Time-Decay:**
   - Default \`POST /collections/{name}/query\` omits \`use_ann\` (or sets \`None\`) so SutraDB auto-routes to HNSW when indexed.
   - Pass \`time_decay: { "field": "created_at", "scale_seconds": 86400, "curve": "exponential", "weight": 0.35 }\` for recency-aware agent memory.
5. **Metadata Filters (Strict Validation):**
   - Supported operators: \`$eq\`, \`$ne\`, \`$gt\`, \`$gte\`, \`$lt\`, \`$lte\`, \`$in\`, \`$nin\`, \`$contains\`, \`$all\`, \`$size\`, \`$exists\`, \`$regex\`, \`$geo_within\`, \`$geo_box\`, \`$and\`, \`$or\`, \`$not\` (max nesting depth 32).
   - ISO-8601 dates and 64-bit integers are indexed in range B-trees without f64 precision loss.
   - Any unknown \`$\`-prefixed operator returns HTTP \`400 Bad Request\`.
6. **Quota Handling:**
   - On HTTP \`429 Too Many Requests\`, honor the \`Retry-After\` header with exponential backoff.`;

const CADDYFILE_EXAMPLE = `api.example.com {
    reverse_proxy 127.0.0.1:8765
    header -Server
}`;

const BENCHMARK_ROWS = [
  {
    workload: "5%-Filtered FP32 HNSW (50K × 768d)",
    sutra: "0.372 ms P50 (0.428 ms P99, 100.00% R@10)",
    note: "63.2× faster than v6.2.0 (23.496 ms) · vs. ChromaDB 29.655 ms, Qdrant 1.469 ms",
  },
  {
    workload: "1%-Filtered FP32 HNSW (50K × 768d)",
    sutra: "0.197 ms P50 (100.00% R@10)",
    note: "vs. ChromaDB 32.204 ms (99.60%) & Qdrant Docker 1.221 ms (100.00%)",
  },
  {
    workload: "Hybrid Agent Memory (2.5K × 384d)",
    sutra: "100.0% Hit@1 / 100.0% R@5 (0.356 ms)",
    note: "alpha=0.25 · vs. 20.0% Hit@1 / 48.0% R@5 dense-only baselines",
  },
  {
    workload: "Cold Open + 1st Query (50K × 768d)",
    sutra: "55.5 ms FP32 / 49.4 ms 1-Bit BQ",
    note: "194.5 MiB FP32 / 142.4 MiB BQ (4.6 MiB heap) · vs. ChromaDB 321.2 ms, Qdrant 914.2 ms",
  },
];

const SECTIONS = [
  { id: "quickstart", label: "Quickstart & 1-Line Embedder" },
  { id: "mcp-server", label: "MCP Memory Server (Glama A)" },
  { id: "benchmarks", label: "Verified Benchmarks (v6.3.0)" },
  { id: "hybrid-time-decay", label: "Hybrid Search & Time-Decay RRF" },
  { id: "filters", label: "Metadata & ISO-8601 Date Filters" },
  { id: "rest-api", label: "REST API & v6.3 Upsert Reference" },
  { id: "self-hosting-tls", label: "Self-Hosting & TLS (Caddy)" },
  { id: "agent-skill", label: "AI Agent Skill (SKILL.md)" },
] as const;

const FILTER_OPERATORS = [
  { op: "$eq / $ne", desc: "Exact match or inequality across strings, booleans, ints, floats, dates" },
  { op: "$gt / $gte / $lt / $lte", desc: "64-bit i64 & RFC 3339 / ISO-8601 date range comparisons via B-Tree" },
  { op: "$in / $nin", desc: "Set membership against scalar or array metadata fields" },
  { op: "$contains / $all / $size", desc: "Array containment, subset matching, and exact array length checks" },
  { op: "$exists / $regex", desc: "Field presence check and bounded-length regex pattern matching" },
  { op: "$geo_within / $geo_box", desc: "Radius haversine & bounding-box geospatial predicates" },
  { op: "$and / $or / $not", desc: "Boolean AST combinators up to max nesting depth 32" },
];

function CodeCard({
  title,
  code,
  ariaLabel,
}: {
  title: string;
  code: string;
  ariaLabel: string;
}) {
  return (
    <div className="w-full max-w-full min-w-0 rounded-lg border border-[#27272A] bg-[#111114] overflow-hidden">
      <div className="flex items-center justify-between gap-2 border-b border-[#27272A] bg-[#0D0D10] px-4 py-2">
        <div className="flex items-center gap-2 font-mono text-xs text-[#A1A1AA] min-w-0 truncate">
          <Terminal className="h-3.5 w-3.5 shrink-0 text-[#F59E0B]" aria-hidden="true" />
          <span className="truncate">{title}</span>
        </div>
        <CopyButton value={code} label="Copy" ariaLabel={ariaLabel} className="py-1 px-2 text-[11px] shrink-0" />
      </div>
      <pre className="w-full max-w-full overflow-x-auto p-4 font-mono text-xs leading-relaxed text-[#FAFAFA]">
        <code>{code}</code>
      </pre>
    </div>
  );
}

export default function DocsPage() {
  return (
    <div className="min-h-screen bg-[#09090B] text-[#FAFAFA] flex flex-col">
      {/* Sticky Top Navbar */}
      <header className="sticky top-0 z-40 border-b border-[#27272A] bg-[#09090B]/90 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6">
          <div className="flex items-center gap-6">
            <Link href="/" className="flex items-center gap-2.5 shrink-0 hover:opacity-95">
              <SutraLogo size={32} />
              <span className="text-sm font-semibold tracking-tight text-[#FAFAFA]">
                SutraDB Cloud
              </span>
            </Link>
            <span className="hidden sm:inline-flex items-center gap-1.5 rounded border border-[#27272A] bg-[#111114] px-2 py-0.5 font-mono text-[11px] text-[#F59E0B]">
              <BookOpen className="h-3 w-3" aria-hidden="true" />
              <span>Docs v6.3</span>
            </span>
          </div>

          <div className="flex items-center gap-2.5 shrink-0">
            <a
              href="https://sutradb-playground.onrender.com"
              target="_blank"
              rel="noopener noreferrer"
              className="hidden sm:inline-flex items-center gap-1 rounded-md px-2.5 py-1.5 text-xs font-medium text-[#A1A1AA] hover:text-[#F59E0B] whitespace-nowrap"
            >
              <span>Live Playground</span>
              <ExternalLink className="h-3 w-3" aria-hidden="true" />
            </a>
            <Link
              href="/dashboard"
              className="inline-flex items-center rounded-md border border-[#27272A] bg-[#111114] px-3 py-1.5 text-xs font-medium text-[#FAFAFA] hover:border-[#3F3F46] hover:bg-[#18181C] whitespace-nowrap shrink-0"
            >
              Dashboard
            </Link>
            <Link
              href="/login"
              className="inline-flex items-center gap-1.5 rounded-md bg-[#F59E0B] px-3.5 py-1.5 text-xs font-semibold text-[#09090B] hover:bg-[#D97706] whitespace-nowrap shrink-0"
            >
              <span>Start Free</span>
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </Link>
          </div>
        </div>
      </header>

      <div className="mx-auto w-full max-w-6xl flex-1 px-4 py-10 sm:px-6 lg:py-12">
        <div className="grid grid-cols-1 gap-10 lg:grid-cols-12">
          {/* Sticky Left Section Navigation */}
          <aside className="lg:col-span-3 min-w-0">
            <div className="lg:sticky lg:top-24 space-y-6">
              <div>
                <p className="font-mono text-[11px] uppercase tracking-wider text-[#F59E0B]">
                  Documentation
                </p>
                <nav aria-label="Documentation sections" className="mt-3 space-y-1">
                  {SECTIONS.map((sec) => (
                    <a
                      key={sec.id}
                      href={`#${sec.id}`}
                      className="block rounded-md border border-transparent px-3 py-2 text-xs font-medium text-[#A1A1AA] transition-colors hover:border-[#27272A] hover:bg-[#111114] hover:text-[#FAFAFA]"
                    >
                      {sec.label}
                    </a>
                  ))}
                </nav>
              </div>

              <div className="rounded-lg border border-[#27272A] bg-[#111114] p-4 space-y-2 overflow-hidden">
                <div className="font-mono text-[11px] uppercase tracking-wider text-[#FAFAFA]">
                  Engine Endpoint
                </div>
                <div className="w-full max-w-full overflow-hidden rounded border border-[#27272A] bg-[#09090B] px-2.5 py-1.5">
                  <code
                    title="Authorization: Bearer sk_sutra_..."
                    className="block w-full truncate font-mono text-[11px] text-[#F59E0B]"
                  >
                    Authorization: Bearer sk_sutra_...
                  </code>
                </div>
                <p className="text-[11px] leading-relaxed text-[#A1A1AA]">
                  All tenant keys enforce prefix isolation and token-bucket rate limits (HTTP 429).
                </p>
              </div>
            </div>
          </aside>

          {/* Main Documentation Body */}
          <main className="lg:col-span-9 space-y-14 min-w-0 max-w-full">
            <div className="border-b border-[#27272A] pb-6">
              <p className="font-mono text-xs uppercase tracking-wider text-[#F59E0B]">
                SutraDB Cloud v6.3 Developer Guide
              </p>
              <h1 className="mt-2 text-3xl font-semibold tracking-tight text-[#FAFAFA]">
                Build with SutraDB Cloud
              </h1>
              <p className="mt-2 text-sm text-[#A1A1AA] max-w-2xl">
                Connect in minutes using Python, Node.js, <code className="font-mono text-[#F59E0B]">sutradb-mcp</code>, or REST HTTP. Built on mmap LSM storage, BQ-HNSW compression, native TTL/superseding, and Cloudflare R2 backups.
              </p>
            </div>

            {/* 1. Quickstart */}
            <section id="quickstart" className="scroll-mt-24 space-y-5">
              <div>
                <span className="font-mono text-xs text-[#F59E0B]">01 / QUICKSTART & EMBEDDER</span>
                <h2 className="mt-1 text-xl font-semibold text-[#FAFAFA]">
                  Quickstart & 1-Line Embedder
                </h2>
                <p className="mt-1.5 text-sm text-[#A1A1AA]">
                  Install the official v6.3 SDKs from PyPI, npm, or crates.io, generate vectors
                  with the zero-dependency <code className="font-mono text-[#F59E0B]">Embedder</code>{" "}
                  / <code className="font-mono text-[#F59E0B]">createEmbedder</code> helper (Gemini → OpenAI → $0 local deterministic fallback), and query under your{" "}
                  <code className="font-mono text-[#F59E0B]">tenant_namespace</code> prefix.
                </p>
              </div>

              <CodeCard
                title="Install SDKs & MCP Server"
                code={INSTALL_CMD}
                ariaLabel="Copy SDK installation commands"
              />
              <CodeCard
                title="1-Line Zero-Dependency Embedder (Python & Node)"
                code={EMBEDDER_PYTHON_NODE}
                ariaLabel="Copy 1-line Embedder snippet"
              />
              <CodeCard
                title="Python (sutradb-core==6.3.0)"
                code={QUICKSTART_PYTHON}
                ariaLabel="Copy Python quickstart snippet"
              />
              <CodeCard
                title="Node.js / TypeScript (sutradb-core@6.3.0)"
                code={QUICKSTART_NODE}
                ariaLabel="Copy Node.js quickstart snippet"
              />
            </section>

            {/* 2. Official MCP Memory Server */}
            <section id="mcp-server" className="scroll-mt-24 space-y-5 border-t border-white/[0.08] pt-10">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-mono text-xs text-[#F59E0B]">02 / MCP SERVER</span>
                  <a
                    href="https://glama.ai/mcp/servers/Sam-CodesAI/SutraDB"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 rounded-full border border-[#22C55E]/35 bg-[#22C55E]/10 px-2 py-0.5 font-mono text-[10px] font-semibold text-[#22C55E] hover:border-[#22C55E]/60 transition-colors"
                  >
                    <span>Glama Rated A</span>
                    <ExternalLink className="h-2.5 w-2.5" aria-hidden="true" />
                  </a>
                </div>
                <h2 className="mt-1 text-xl font-semibold text-[#FAFAFA]">
                  Official MCP Server (<code className="font-mono text-[#F59E0B]">sutradb-mcp@0.2.1</code>)
                </h2>
                <p className="mt-1.5 text-sm text-[#A1A1AA]">
                  Run <code className="font-mono">npx -y sutradb-mcp</code> in Claude Desktop,
                  Cursor, or Windsurf for persistent <code className="font-mono">remember</code>,{" "}
                  <code className="font-mono">recall</code>, <code className="font-mono">correct</code>,
                  and <code className="font-mono">forget</code> tools with <code className="font-mono">ttl_secs</code>,{" "}
                  <code className="font-mono">supersedes_id</code>, and <code className="font-mono">logical_key</code>.
                  Omit env vars for $0 local embedded storage, or set <code className="font-mono">SUTRA_URL</code>{" "}
                  + <code className="font-mono">SUTRA_API_KEY</code> + <code className="font-mono">SUTRA_NAMESPACE</code>{" "}
                  for SutraDB Cloud.
                </p>
              </div>

              <CodeCard
                title="claude_desktop_config.json / ~/.cursor/mcp.json"
                code={MCP_CLOUD_CONFIG}
                ariaLabel="Copy sutradb-mcp Cloud configuration"
              />
            </section>

            {/* 3. Verified v6.3.0 Benchmarks */}
            <section id="benchmarks" className="scroll-mt-24 space-y-5 border-t border-white/[0.08] pt-10">
              <div>
                <span className="font-mono text-xs text-[#F59E0B]">03 / VERIFIED BENCHMARKS</span>
                <h2 className="mt-1 text-xl font-semibold text-[#FAFAFA]">
                  Reproducible <code className="font-mono text-[#F59E0B]">v6.3.0</code> Benchmark Summary
                </h2>
                <p className="mt-1.5 text-sm text-[#A1A1AA]">
                  Measured on <code className="font-mono">2026-12-20</code> (2-vCPU AMD EPYC 7763,
                  7.76 GiB RAM, seed <code className="font-mono">42</code>, Cosine,{" "}
                  <code className="font-mono">M=16</code>, <code className="font-mono">ef_construction=100</code>,{" "}
                  <code className="font-mono">ef_search=128</code>). SutraDB and ChromaDB run
                  in-process; Qdrant runs over localhost Docker gRPC.{" "}
                  <a
                    href="https://github.com/Sam-CodesAI/SutraDB/blob/main/benches/reproducible/RESULTS.md"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-[#F59E0B] hover:underline"
                  >
                    Full RESULTS.md ↗
                  </a>
                </p>
              </div>

              <div className="overflow-x-auto rounded-lg border border-white/[0.08] bg-[#111114]">
                <table className="w-full min-w-[540px] border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-white/[0.08] bg-[#0D0D10] text-[#A1A1AA]">
                      <th className="px-4 py-2.5 font-medium">Workload</th>
                      <th className="px-4 py-2.5 font-semibold text-[#F59E0B]">SutraDB v6.3.0</th>
                      <th className="px-4 py-2.5 font-medium">Comparison Context</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.06]">
                    {BENCHMARK_ROWS.map((row) => (
                      <tr key={row.workload}>
                        <td className="px-4 py-2.5 font-medium text-[#FAFAFA] whitespace-nowrap">
                          {row.workload}
                        </td>
                        <td className="px-4 py-2.5 font-mono tabular-nums text-[#FAFAFA] whitespace-nowrap">
                          {row.sutra}
                        </td>
                        <td className="px-4 py-2.5 text-[#A1A1AA]">{row.note}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            {/* 2. Hybrid Search & Time-Decay RRF */}
            <section id="hybrid-time-decay" className="scroll-mt-24 space-y-5 border-t border-[#27272A] pt-10">
              <div>
                <span className="font-mono text-xs text-[#F59E0B]">04 / RANKING</span>
                <h2 className="mt-1 text-xl font-semibold text-[#FAFAFA]">
                  Hybrid Search & Time-Decay RRF
                </h2>
                <p className="mt-1.5 text-sm text-[#A1A1AA]">
                  Combine dense similarity (<code className="font-mono">vector</code>) and BM25
                  lexical matching (<code className="font-mono">text</code>) using Reciprocal Rank
                  Fusion (<code className="font-mono">rrf_constant</code>,{" "}
                  <code className="font-mono">alpha</code>). Add optional{" "}
                  <code className="font-mono text-[#F59E0B]">time_decay</code> to boost fresh
                  records using <code className="font-mono">exponential</code>,{" "}
                  <code className="font-mono">linear</code>, or{" "}
                  <code className="font-mono">gaussian</code> curves.
                </p>
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 text-xs">
                <div className="rounded-lg border border-[#27272A] bg-[#111114] p-4">
                  <div className="font-mono font-semibold text-[#F59E0B]">scale_seconds</div>
                  <p className="mt-1 text-[#A1A1AA]">
                    Half-life / characteristic window in seconds (e.g.{" "}
                    <code className="font-mono text-[#FAFAFA]">86400</code> for 24h decay).
                  </p>
                </div>
                <div className="rounded-lg border border-[#27272A] bg-[#111114] p-4">
                  <div className="font-mono font-semibold text-[#F59E0B]">weight</div>
                  <p className="mt-1 text-[#A1A1AA]">
                    Blends score via{" "}
                    <code className="font-mono text-[#FAFAFA]">
                      fused * (1 - w + w * decay)
                    </code>
                    .
                  </p>
                </div>
                <div className="rounded-lg border border-[#27272A] bg-[#111114] p-4">
                  <div className="font-mono font-semibold text-[#F59E0B]">missing field</div>
                  <p className="mt-1 text-[#A1A1AA]">
                    Documents missing or unparseable on <code className="font-mono">field</code>{" "}
                    receive a neutral <code className="font-mono text-[#FAFAFA]">0.5</code> factor.
                  </p>
                </div>
              </div>

              <CodeCard
                title="Hybrid + Time-Decay Query (Python)"
                code={TIME_DECAY_PYTHON}
                ariaLabel="Copy Time-Decay RRF Python example"
              />
            </section>

            {/* 3. Metadata & ISO-8601 Date Filters */}
            <section id="filters" className="scroll-mt-24 space-y-5 border-t border-[#27272A] pt-10">
              <div>
                <span className="font-mono text-xs text-[#F59E0B]">05 / FILTERING</span>
                <h2 className="mt-1 text-xl font-semibold text-[#FAFAFA]">
                  Metadata & ISO-8601 Date Filters
                </h2>
                <p className="mt-1.5 text-sm text-[#A1A1AA]">
                  SutraDB indexes metadata into RoaringBitmaps and 64-bit sortable B-trees—preserving
                  full <code className="font-mono">i64</code> precision above 2<sup>53</sup> and natively
                  comparing RFC 3339 / ISO-8601 date strings (<code className="font-mono">YYYY-MM-DD</code>,{" "}
                  <code className="font-mono">...Z</code>, or <code className="font-mono">±HH:MM</code>).
                  Unrecognized <code className="font-mono">$</code> operators reject immediately
                  with HTTP <code className="font-mono text-[#FAFAFA]">400 Bad Request</code>.
                </p>
              </div>

              <div className="overflow-x-auto rounded-lg border border-[#27272A] bg-[#111114]">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#27272A] bg-[#0D0D10] text-[#A1A1AA]">
                      <th className="px-4 py-2.5 font-medium">Operators</th>
                      <th className="px-4 py-2.5 font-medium">Behavior</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#27272A]">
                    {FILTER_OPERATORS.map((row) => (
                      <tr key={row.op}>
                        <td className="px-4 py-2.5 font-mono text-[#F59E0B] whitespace-nowrap">
                          {row.op}
                        </td>
                        <td className="px-4 py-2.5 text-[#A1A1AA]">{row.desc}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <CodeCard
                title="Compound ISO-8601 + i64 Filter AST"
                code={FILTER_JSON}
                ariaLabel="Copy compound filter JSON example"
              />
            </section>

            {/* 4. REST API Reference */}
            <section id="rest-api" className="scroll-mt-24 space-y-5 border-t border-[#27272A] pt-10">
              <div>
                <span className="font-mono text-xs text-[#F59E0B]">06 / HTTP API</span>
                <h2 className="mt-1 text-xl font-semibold text-[#FAFAFA]">
                  REST API & v6.3 Upsert Reference
                </h2>
                <p className="mt-1.5 text-sm text-[#A1A1AA]">
                  Send <code className="font-mono text-[#F59E0B]">Authorization: Bearer &lt;key&gt;</code>{" "}
                  on every call. In v6.3, <code className="font-mono">POST /collections/{"{name}"}/upsert</code>{" "}
                  supports <code className="font-mono text-[#F59E0B]">ttl_secs</code>,{" "}
                  <code className="font-mono text-[#F59E0B]">logical_key</code>, and{" "}
                  <code className="font-mono text-[#F59E0B]">supersedes_id</code>, while{" "}
                  <code className="font-mono">POST /admin/keys</code> accepts{" "}
                  <code className="font-mono">agent_id</code> and <code className="font-mono">expires_in_secs</code>.
                </p>
              </div>

              <CodeCard
                title="cURL End-to-End Flow (/collections, /upsert, /query)"
                code={REST_CURL}
                ariaLabel="Copy REST cURL workflow"
              />
            </section>

            {/* 6. Self-Hosting & TLS */}
            <section id="self-hosting-tls" className="scroll-mt-24 space-y-5 border-t border-white/[0.08] pt-10">
              <div>
                <span className="font-mono text-xs text-[#F59E0B]">07 / SELF-HOSTING & TLS</span>
                <h2 className="mt-1 text-xl font-semibold text-[#FAFAFA]">
                  Self-Hosting & TLS Termination
                </h2>
                <p className="mt-1.5 text-sm text-[#A1A1AA]">
                  <code className="font-mono">sutradb-server</code> serves plain HTTP/gRPC by design
                  (zero native TLS bloat), matching SutraDB Cloud on Render where HTTPS terminates
                  at the edge and gRPC stays bound to loopback{" "}
                  <code className="font-mono text-[#FAFAFA]">127.0.0.1:50051</code>. Run the HTTP
                  bridge on port <code className="font-mono text-[#FAFAFA]">8765</code> (
                  <code className="font-mono">--http-bridge-addr 127.0.0.1:8765</code>) behind Caddy,
                  Nginx, Cloudflare, or Render so Bearer API keys are never sent in plaintext.
                </p>
              </div>

              <CodeCard
                title="Caddyfile (minimal HTTPS reverse proxy to :8765)"
                code={CADDYFILE_EXAMPLE}
                ariaLabel="Copy Caddyfile TLS proxy configuration"
              />

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 text-xs">
                <div className="rounded-lg border border-white/[0.08] bg-[#111114] p-4">
                  <div className="font-mono font-semibold text-[#F59E0B]">
                    SUTRA_BEHIND_TLS_PROXY=1
                  </div>
                  <p className="mt-1 text-[#A1A1AA]">
                    Set this env var when binding a container listener to{" "}
                    <code className="font-mono text-[#FAFAFA]">0.0.0.0</code> behind a TLS proxy
                    (already enabled in <code className="font-mono">Dockerfile.cloud</code>) to
                    silence the non-loopback plaintext startup warning.
                  </p>
                </div>
                <div className="rounded-lg border border-white/[0.08] bg-[#111114] p-4">
                  <div className="font-mono font-semibold text-[#F59E0B]">
                    sutradb-mcp container base: node:22-slim
                  </div>
                  <p className="mt-1 text-[#A1A1AA]">
                    <code className="font-mono text-[#FAFAFA]">sutradb-core</code> Node N-API
                    prebuilds target glibc (<code className="font-mono">linux-*-gnu</code>). Always
                    use <code className="font-mono text-[#FAFAFA]">node:22-slim</code> — never{" "}
                    <code className="font-mono text-[#EF4444]">node:22-alpine</code> (musl).
                  </p>
                </div>
              </div>
            </section>

            {/* 7. AI Agent Skill (SKILL.md) */}
            <section id="agent-skill" className="scroll-mt-24 space-y-5 border-t border-white/[0.08] pt-10">
              <div>
                <span className="font-mono text-xs text-[#F59E0B]">08 / AI CODING AGENTS</span>
                <h2 className="mt-1 text-xl font-semibold text-[#FAFAFA]">
                  AI Agent Skill (<code className="font-mono text-[#F59E0B]">SKILL.md</code>)
                </h2>
                <p className="mt-1.5 text-sm text-[#A1A1AA]">
                  Drop this Markdown skill into Cursor rules, Claude Code, or Antigravity so your
                  coding assistant always generates accurate SutraDB v6.3 payloads and headers.
                </p>
              </div>

              <CodeCard
                title="SKILL.md (Cursor / Claude Code / Antigravity)"
                code={SKILL_MD_TEMPLATE}
                ariaLabel="Copy AI agent SKILL.md template"
              />
            </section>
          </main>
        </div>
      </div>

      <footer className="border-t border-[#27272A] py-6 text-center text-xs text-[#71717A]">
        <span>© 2026 SutraDB · </span>
        <Link href="/privacy" className="hover:text-[#F59E0B]">
          Privacy Policy
        </Link>
        <span> · </span>
        <Link href="/terms" className="hover:text-[#F59E0B]">
          Terms of Service
        </Link>
        <span> · </span>
        <Link href="/" className="hover:text-[#F59E0B]">
          Home
        </Link>
      </footer>
    </div>
  );
}
