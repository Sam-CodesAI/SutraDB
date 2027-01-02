import { Award, ExternalLink, Info, ShieldAlert } from "lucide-react";
import { DocsLayout } from "@/components/docs";
import { MarketingFooter, MarketingHeader } from "@/components/marketing";
import { CodeBlock, Eyebrow, StatusPill } from "@/components/ui";

export const metadata = {
  title: "Documentation — Embedded Rust Hybrid Vector DB & MCP Server",
  description:
    "SutraDB v6.3.0 & sutradb-mcp@0.2.3 documentation: Python, Node.js, Rust, MCP Server setup, 1-line Embedder, Time-Decay RRF, TTL/superseding, SUTRA_ALLOW_CORRECT, and self-hosting TLS.",
  alternates: {
    canonical: "https://sutradb-cloud.vercel.app/docs",
  },
  openGraph: {
    title: "SutraDB Documentation — Hybrid Vector + BM25 DB & MCP Server",
    description:
      "Install guides, API reference, MCP safety guardrails (SUTRA_ALLOW_CORRECT), and self-hosting TLS setup for SutraDB v6.3.0.",
    url: "https://sutradb-cloud.vercel.app/docs",
    siteName: "SutraDB Cloud",
    type: "website",
    images: ["/opengraph-image"],
  },
  twitter: {
    card: "summary_large_image",
    title: "SutraDB Documentation — Hybrid Vector + BM25 DB & MCP Server",
    description:
      "Quickstarts for Python, Node.js, Rust, and sutradb-mcp@0.2.3 (Glama Rated A) with zero Docker.",
    images: ["/opengraph-image"],
  },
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
    metadata: { category: "storage", published_at": "2026-04-01T10:00:00Z" },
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
    sutra: "0.377 ms P50 (0.545 ms P99, 100.00% R@10)",
    note: "62.3× faster than v6.2.0 (23.496 ms) · vs. ChromaDB 29.040 ms, Qdrant 1.266 ms",
  },
  {
    workload: "1%-Filtered FP32 HNSW (50K × 768d)",
    sutra: "0.181 ms P50 (100.00% R@10)",
    note: "vs. ChromaDB 31.295 ms (99.60%) & Qdrant Docker 0.968 ms (100.00%)",
  },
  {
    workload: "Hybrid Agent Memory (2.5K × 384d)",
    sutra: "100.0% Hit@1 / 100.0% R@5 (0.339 ms)",
    note: "alpha=0.25 · vs. 20.0% Hit@1 / 48.0% R@5 dense-only baselines",
  },
  {
    workload: "Cold Open + 1st Query (50K × 768d)",
    sutra: "53.3 ms FP32 / 42.7 ms 1-Bit BQ",
    note: "194.2 MiB FP32 / 142.2 MiB BQ (4.6 MiB heap) · vs. ChromaDB 312.6 ms, Qdrant 881.8 ms",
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

export default function DocsPage() {
  return (
    <div className="min-h-screen bg-[var(--canvas)] text-[var(--text)] flex flex-col overflow-x-clip">
      <MarketingHeader />

      <DocsLayout sections={SECTIONS}>
        {/* Intro Header */}
        <header className="border-b border-[var(--line)] pb-7 space-y-3">
          <div className="flex flex-wrap items-center gap-2.5">
            <Eyebrow>SutraDB Cloud v6.3 Developer Guide</Eyebrow>
            <StatusPill tone="brand">Docs v6.3</StatusPill>
          </div>
          <h1 className="text-[clamp(2rem,3.6vw,2.8rem)] font-semibold leading-[1.08] tracking-[-0.03em] text-[var(--text)]">
            Build with SutraDB Cloud
          </h1>
          <p className="text-[15px] leading-relaxed text-[var(--text-secondary)] max-w-2xl">
            Connect in minutes using Python, Node.js,{" "}
            <code className="font-mono text-[var(--brand)]">sutradb-mcp</code>, or REST HTTP.
            Built on mmap LSM storage, BQ-HNSW compression, native TTL/superseding, and Cloudflare
            R2 backups.
          </p>
        </header>

        {/* 1. Quickstart */}
        <section id="quickstart" className="scroll-mt-24 space-y-5">
          <div>
            <span className="font-mono text-[11px] font-semibold uppercase tracking-[0.12em] text-[var(--brand)]">
              01 / Quickstart &amp; Embedder
            </span>
            <h2 className="mt-1.5 text-xl font-semibold tracking-tight text-[var(--text)]">
              Quickstart &amp; 1-Line Embedder
            </h2>
            <p className="mt-1.5 text-sm leading-relaxed text-[var(--text-secondary)]">
              Install the official v6.3 SDKs from PyPI, npm, or crates.io, generate vectors with
              the zero-dependency <code className="font-mono text-[var(--brand)]">Embedder</code> /{" "}
              <code className="font-mono text-[var(--brand)]">createEmbedder</code> helper (Gemini →
              OpenAI → $0 local deterministic fallback), and query under your{" "}
              <code className="font-mono text-[var(--brand)]">tenant_namespace</code> prefix.
            </p>
          </div>

          <CodeBlock
            title="Install SDKs & MCP Server"
            language="bash"
            code={INSTALL_CMD}
            ariaLabel="Copy SDK installation commands"
          />
          <CodeBlock
            title="1-Line Zero-Dependency Embedder (Python & Node)"
            language="python / ts"
            code={EMBEDDER_PYTHON_NODE}
            ariaLabel="Copy 1-line Embedder snippet"
          />
          <CodeBlock
            title="Python (sutradb-core==6.3.0)"
            language="python"
            code={QUICKSTART_PYTHON}
            ariaLabel="Copy Python quickstart snippet"
          />
          <CodeBlock
            title="Node.js / TypeScript (sutradb-core@6.3.0)"
            language="typescript"
            code={QUICKSTART_NODE}
            ariaLabel="Copy Node.js quickstart snippet"
          />
        </section>

        {/* 2. Official MCP Memory Server */}
        <section id="mcp-server" className="scroll-mt-24 space-y-5 border-t border-[var(--line)] pt-10">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-mono text-[11px] font-semibold uppercase tracking-[0.12em] text-[var(--brand)]">
                02 / MCP Server
              </span>
              <a
                href="https://glama.ai/mcp/servers/Sam-CodesAI/SutraDB"
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 rounded-full border border-[var(--success)]/35 bg-[var(--success)]/10 px-2 py-0.5 font-mono text-[10px] font-semibold text-[var(--success)] hover:border-[var(--success)]/60 transition-colors"
              >
                <Award className="h-3 w-3 shrink-0" aria-hidden="true" />
                <span>Glama Rated A</span>
                <ExternalLink className="h-2.5 w-2.5" aria-hidden="true" />
              </a>
            </div>
            <h2 className="mt-1.5 text-xl font-semibold tracking-tight text-[var(--text)]">
              Official MCP Server (<code className="font-mono text-[var(--brand)]">sutradb-mcp@0.2.3</code>)
            </h2>
            <p className="mt-1.5 text-sm leading-relaxed text-[var(--text-secondary)]">
              Run <code className="font-mono text-[var(--text)]">npx -y sutradb-mcp</code> in Claude
              Desktop, Cursor, or Windsurf for persistent{" "}
              <code className="font-mono text-[var(--text)]">remember</code>,{" "}
              <code className="font-mono text-[var(--text)]">recall</code>,{" "}
              <code className="font-mono text-[var(--text)]">list_memories</code>,{" "}
              <code className="font-mono text-[var(--text)]">get_memory</code>,{" "}
              <code className="font-mono text-[var(--text)]">correct</code>, and{" "}
              <code className="font-mono text-[var(--text)]">forget</code> tools with{" "}
              <code className="font-mono text-[var(--text)]">ttl_secs</code>,{" "}
              <code className="font-mono text-[var(--text)]">supersedes_id</code>, and{" "}
              <code className="font-mono text-[var(--text)]">logical_key</code> (
              <code className="font-mono text-[var(--text)]">list_memories</code> &amp;{" "}
              <code className="font-mono text-[var(--text)]">get_memory</code> ship in{" "}
              <code className="font-mono text-[var(--text)]">0.3.0</code>). Set{" "}
              <code className="font-mono text-[var(--text)]">SUTRA_ALLOW_CORRECT=0</code> to make
              memories append-only by disabling{" "}
              <code className="font-mono text-[var(--text)]">correct</code> and overwrite/supersede
              paths in <code className="font-mono text-[var(--text)]">remember</code>. Omit cloud
              env vars for $0 local embedded storage, or set{" "}
              <code className="font-mono text-[var(--text)]">SUTRA_URL</code> +{" "}
              <code className="font-mono text-[var(--text)]">SUTRA_API_KEY</code> +{" "}
              <code className="font-mono text-[var(--text)]">SUTRA_NAMESPACE</code> for SutraDB
              Cloud.
            </p>
          </div>

          <CodeBlock
            title="claude_desktop_config.json / ~/.cursor/mcp.json"
            language="json"
            code={MCP_CLOUD_CONFIG}
            ariaLabel="Copy sutradb-mcp Cloud configuration"
          />
        </section>

        {/* 3. Verified v6.3.0 Benchmarks */}
        <section id="benchmarks" className="scroll-mt-24 space-y-5 border-t border-[var(--line)] pt-10">
          <div>
            <span className="font-mono text-[11px] font-semibold uppercase tracking-[0.12em] text-[var(--brand)]">
              03 / Verified Benchmarks
            </span>
            <h2 className="mt-1.5 text-xl font-semibold tracking-tight text-[var(--text)]">
              Reproducible <code className="font-mono text-[var(--brand)]">v6.3.0</code> Benchmark Summary
            </h2>
            <p className="mt-1.5 text-sm leading-relaxed text-[var(--text-secondary)]">
              Measured on <code className="font-mono text-[var(--text)]">2026-12-20</code> (2-vCPU
              AMD EPYC 7763, 7.76 GiB RAM, seed <code className="font-mono text-[var(--text)]">42</code>,
              Cosine, <code className="font-mono text-[var(--text)]">M=16</code>,{" "}
              <code className="font-mono text-[var(--text)]">ef_construction=100</code>,{" "}
              <code className="font-mono text-[var(--text)]">ef_search=128</code>). SutraDB and
              ChromaDB run in-process; Qdrant runs over localhost Docker gRPC.{" "}
              <a
                href="https://github.com/Sam-CodesAI/SutraDB/blob/main/benches/reproducible/RESULTS.md"
                target="_blank"
                rel="noopener noreferrer"
                className="text-[var(--brand)] hover:underline"
              >
                Full RESULTS.md ↗
              </a>
            </p>
          </div>

          <div className="overflow-x-auto rounded-2xl border border-[var(--line)] bg-[var(--surface-1)]">
            <table className="w-full min-w-[540px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--line)] bg-[var(--canvas-raised)] text-[var(--text-secondary)]">
                  <th className="px-4 py-2.5 font-medium">Workload</th>
                  <th className="px-4 py-2.5 font-semibold text-[var(--brand)]">SutraDB v6.3.0</th>
                  <th className="px-4 py-2.5 font-medium">Comparison Context</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--line)]">
                {BENCHMARK_ROWS.map((row) => (
                  <tr key={row.workload}>
                    <td className="px-4 py-3 font-medium text-[var(--text)] whitespace-nowrap">
                      {row.workload}
                    </td>
                    <td className="px-4 py-3 font-mono tabular-nums text-[var(--text)] whitespace-nowrap">
                      {row.sutra}
                    </td>
                    <td className="px-4 py-3 text-[var(--text-secondary)]">{row.note}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* 4. Hybrid Search & Time-Decay RRF */}
        <section id="hybrid-time-decay" className="scroll-mt-24 space-y-5 border-t border-[var(--line)] pt-10">
          <div>
            <span className="font-mono text-[11px] font-semibold uppercase tracking-[0.12em] text-[var(--brand)]">
              04 / Ranking
            </span>
            <h2 className="mt-1.5 text-xl font-semibold tracking-tight text-[var(--text)]">
              Hybrid Search &amp; Time-Decay RRF
            </h2>
            <p className="mt-1.5 text-sm leading-relaxed text-[var(--text-secondary)]">
              Combine dense similarity (<code className="font-mono text-[var(--text)]">vector</code>)
              and BM25 lexical matching (<code className="font-mono text-[var(--text)]">text</code>)
              using Reciprocal Rank Fusion (
              <code className="font-mono text-[var(--text)]">rrf_constant</code>,{" "}
              <code className="font-mono text-[var(--text)]">alpha</code>). Add optional{" "}
              <code className="font-mono text-[var(--brand)]">time_decay</code> to boost fresh
              records using <code className="font-mono text-[var(--text)]">exponential</code>,{" "}
              <code className="font-mono text-[var(--text)]">linear</code>, or{" "}
              <code className="font-mono text-[var(--text)]">gaussian</code> curves.
            </p>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 text-xs">
            <div className="rounded-xl border border-[var(--line)] bg-[var(--surface-1)] p-4">
              <div className="font-mono font-semibold text-[var(--brand)]">scale_seconds</div>
              <p className="mt-1 text-[var(--text-secondary)]">
                Half-life / characteristic window in seconds (e.g.{" "}
                <code className="font-mono text-[var(--text)]">86400</code> for 24h decay).
              </p>
            </div>
            <div className="rounded-xl border border-[var(--line)] bg-[var(--surface-1)] p-4">
              <div className="font-mono font-semibold text-[var(--brand)]">weight</div>
              <p className="mt-1 text-[var(--text-secondary)]">
                Blends score via{" "}
                <code className="font-mono text-[var(--text)]">
                  fused * (1 - w + w * decay)
                </code>
                .
              </p>
            </div>
            <div className="rounded-xl border border-[var(--line)] bg-[var(--surface-1)] p-4">
              <div className="font-mono font-semibold text-[var(--brand)]">missing field</div>
              <p className="mt-1 text-[var(--text-secondary)]">
                Documents missing or unparseable on{" "}
                <code className="font-mono text-[var(--text)]">field</code> receive a neutral{" "}
                <code className="font-mono text-[var(--text)]">0.5</code> factor.
              </p>
            </div>
          </div>

          <CodeBlock
            title="Hybrid + Time-Decay Query (Python)"
            language="python"
            code={TIME_DECAY_PYTHON}
            ariaLabel="Copy Time-Decay RRF Python example"
          />
        </section>

        {/* 5. Metadata & ISO-8601 Date Filters */}
        <section id="filters" className="scroll-mt-24 space-y-5 border-t border-[var(--line)] pt-10">
          <div>
            <span className="font-mono text-[11px] font-semibold uppercase tracking-[0.12em] text-[var(--brand)]">
              05 / Filtering
            </span>
            <h2 className="mt-1.5 text-xl font-semibold tracking-tight text-[var(--text)]">
              Metadata &amp; ISO-8601 Date Filters
            </h2>
            <p className="mt-1.5 text-sm leading-relaxed text-[var(--text-secondary)]">
              SutraDB indexes metadata into RoaringBitmaps and 64-bit sortable B-trees—preserving
              full <code className="font-mono text-[var(--text)]">i64</code> precision above 2
              <sup>53</sup> and natively comparing RFC 3339 / ISO-8601 date strings (
              <code className="font-mono text-[var(--text)]">YYYY-MM-DD</code>,{" "}
              <code className="font-mono text-[var(--text)]">...Z</code>, or{" "}
              <code className="font-mono text-[var(--text)]">±HH:MM</code>). Unrecognized{" "}
              <code className="font-mono text-[var(--text)]">$</code> operators reject immediately
              with HTTP <code className="font-mono text-[var(--text)]">400 Bad Request</code>.
            </p>
          </div>

          <div className="overflow-x-auto rounded-2xl border border-[var(--line)] bg-[var(--surface-1)]">
            <table className="w-full min-w-[480px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--line)] bg-[var(--canvas-raised)] text-[var(--text-secondary)]">
                  <th className="px-4 py-2.5 font-medium">Operators</th>
                  <th className="px-4 py-2.5 font-medium">Behavior</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--line)]">
                {FILTER_OPERATORS.map((row) => (
                  <tr key={row.op}>
                    <td className="px-4 py-2.5 font-mono text-[var(--brand)] whitespace-nowrap">
                      {row.op}
                    </td>
                    <td className="px-4 py-2.5 text-[var(--text-secondary)]">{row.desc}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <CodeBlock
            title="Compound ISO-8601 + i64 Filter AST"
            language="json"
            code={FILTER_JSON}
            ariaLabel="Copy compound filter JSON example"
          />
        </section>

        {/* 6. REST API Reference */}
        <section id="rest-api" className="scroll-mt-24 space-y-5 border-t border-[var(--line)] pt-10">
          <div>
            <span className="font-mono text-[11px] font-semibold uppercase tracking-[0.12em] text-[var(--brand)]">
              06 / HTTP API
            </span>
            <h2 className="mt-1.5 text-xl font-semibold tracking-tight text-[var(--text)]">
              REST API &amp; v6.3 Upsert Reference
            </h2>
            <p className="mt-1.5 text-sm leading-relaxed text-[var(--text-secondary)]">
              Send <code className="font-mono text-[var(--brand)]">Authorization: Bearer &lt;key&gt;</code>{" "}
              on every call. In v6.3,{" "}
              <code className="font-mono text-[var(--text)]">POST /collections/{"{name}"}/upsert</code>{" "}
              supports <code className="font-mono text-[var(--brand)]">ttl_secs</code>,{" "}
              <code className="font-mono text-[var(--brand)]">logical_key</code>, and{" "}
              <code className="font-mono text-[var(--brand)]">supersedes_id</code>, while{" "}
              <code className="font-mono text-[var(--text)]">POST /admin/keys</code> accepts{" "}
              <code className="font-mono text-[var(--text)]">agent_id</code> and{" "}
              <code className="font-mono text-[var(--text)]">expires_in_secs</code>.
            </p>
          </div>

          <CodeBlock
            title="cURL End-to-End Flow (/collections, /upsert, /query)"
            language="bash"
            code={REST_CURL}
            ariaLabel="Copy REST cURL workflow"
          />
        </section>

        {/* 7. Self-Hosting & TLS */}
        <section id="self-hosting-tls" className="scroll-mt-24 space-y-5 border-t border-[var(--line)] pt-10">
          <div>
            <span className="font-mono text-[11px] font-semibold uppercase tracking-[0.12em] text-[var(--brand)]">
              07 / Self-Hosting &amp; TLS
            </span>
            <h2 className="mt-1.5 text-xl font-semibold tracking-tight text-[var(--text)]">
              Self-Hosting &amp; TLS Termination
            </h2>
            <p className="mt-1.5 text-sm leading-relaxed text-[var(--text-secondary)]">
              <code className="font-mono text-[var(--text)]">sutradb-server</code> serves plain
              HTTP/gRPC by design (zero native TLS bloat), matching SutraDB Cloud on Render where
              HTTPS terminates at the edge and gRPC stays bound to loopback{" "}
              <code className="font-mono text-[var(--text)]">127.0.0.1:50051</code>. Run the HTTP
              bridge on port <code className="font-mono text-[var(--text)]">8765</code> (
              <code className="font-mono text-[var(--text)]">--http-bridge-addr 127.0.0.1:8765</code>)
              behind Caddy, Nginx, Cloudflare, or Render so Bearer API keys are never sent in
              plaintext.
            </p>
          </div>

          <CodeBlock
            title="Caddyfile (minimal HTTPS reverse proxy to :8765)"
            language="caddyfile"
            code={CADDYFILE_EXAMPLE}
            ariaLabel="Copy Caddyfile TLS proxy configuration"
          />

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 text-xs">
            <div className="rounded-xl border border-[var(--brand)]/30 bg-[var(--brand)]/6 p-4 flex items-start gap-2.5">
              <Info className="mt-0.5 h-4 w-4 shrink-0 text-[var(--brand)]" aria-hidden="true" />
              <div>
                <div className="font-mono font-semibold text-[var(--text)]">
                  SUTRA_BEHIND_TLS_PROXY=1
                </div>
                <p className="mt-1 text-[var(--text-secondary)]">
                  Set this env var when binding a container listener to{" "}
                  <code className="font-mono text-[var(--text)]">0.0.0.0</code> behind a TLS proxy
                  (already enabled in <code className="font-mono text-[var(--text)]">Dockerfile.cloud</code>)
                  to silence the non-loopback plaintext startup warning.
                </p>
              </div>
            </div>

            <div className="rounded-xl border border-[var(--warning)]/35 bg-[var(--warning)]/6 p-4 flex items-start gap-2.5">
              <ShieldAlert
                className="mt-0.5 h-4 w-4 shrink-0 text-[var(--warning)]"
                aria-hidden="true"
              />
              <div>
                <div className="font-mono font-semibold text-[var(--text)]">
                  sutradb-mcp container base: node:22-slim
                </div>
                <p className="mt-1 text-[var(--text-secondary)]">
                  <code className="font-mono text-[var(--text)]">sutradb-core</code> Node N-API
                  prebuilds target glibc (<code className="font-mono text-[var(--text)]">linux-*-gnu</code>).
                  Always use <code className="font-mono text-[var(--text)]">node:22-slim</code> —
                  never <code className="font-mono text-[var(--danger)]">node:22-alpine</code> (musl).
                </p>
              </div>
            </div>
          </div>
        </section>

        {/* 8. AI Agent Skill (SKILL.md) */}
        <section id="agent-skill" className="scroll-mt-24 space-y-5 border-t border-[var(--line)] pt-10">
          <div>
            <span className="font-mono text-[11px] font-semibold uppercase tracking-[0.12em] text-[var(--brand)]">
              08 / AI Coding Agents
            </span>
            <h2 className="mt-1.5 text-xl font-semibold tracking-tight text-[var(--text)]">
              AI Agent Skill (<code className="font-mono text-[var(--brand)]">SKILL.md</code>)
            </h2>
            <p className="mt-1.5 text-sm leading-relaxed text-[var(--text-secondary)]">
              Drop this Markdown skill into Cursor rules, Claude Code, or Antigravity so your coding
              assistant always generates accurate SutraDB v6.3 payloads and headers.
            </p>
          </div>

          <CodeBlock
            title="SKILL.md (Cursor / Claude Code / Antigravity)"
            language="markdown"
            code={SKILL_MD_TEMPLATE}
            ariaLabel="Copy AI agent SKILL.md template"
          />
        </section>
      </DocsLayout>

      <MarketingFooter />
    </div>
  );
}
