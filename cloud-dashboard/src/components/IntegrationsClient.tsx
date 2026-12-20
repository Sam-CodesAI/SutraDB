"use client";

import Link from "next/link";
import { Award, Blocks, Bot, Code2, Cpu, ExternalLink, Sparkles, Terminal } from "lucide-react";
import { CopyButton } from "@/components/CopyButton";
import { useDashboard } from "@/components/DashboardContext";
import { buildAgentSkillMarkdown, buildMcpConfigJson } from "@/lib/agentSkill";

interface RecipeCard {
  id: string;
  title: string;
  subtitle: string;
  badge?: string;
  badgeTone?: "amber" | "green";
  code: string;
  icon: typeof Terminal;
}

export function IntegrationsClient() {
  const { profile, sutraPublicUrl } = useDashboard();
  const colName = `${profile.tenant_namespace}_docs`;

  const recipes: RecipeCard[] = [
    {
      id: "agent-skill-md",
      title: "AI Agent Skill (SKILL.md — Cursor / Claude Code / Windsurf / Antigravity)",
      subtitle:
        "Drop this markdown file into your coding agent so it uses exact SutraDB v6.3 headers, Workspace ID prefixes, and filter operators.",
      badge: "Copy AI Agent Skill",
      badgeTone: "amber",
      icon: Bot,
      code: buildAgentSkillMarkdown({
        publicUrl: sutraPublicUrl,
        tenantNamespace: profile.tenant_namespace,
        collectionSuffix: "docs",
      }),
    },
    {
      id: "python-sdk",
      title: "Python SDK (sutradb-core==6.3.0)",
      subtitle: "Hybrid dense + BM25 search with Time-Decay RRF, 1-line Embedder, & ISO-8601 date filtering.",
      badge: "Recommended",
      badgeTone: "green",
      icon: Terminal,
      code: `# pip install sutradb-core==6.3.0
from sutradb import Embedder, SutraClient

vec = Embedder().embed("distributed vector compaction")  # Gemini -> OpenAI -> $0 local
db = SutraClient("${sutraPublicUrl}", api_key="sk_sutra_your_key")
hits = db.query(
    "${colName}",
    vector=vec,
    text="distributed vector compaction",
    filter={"created_at": {"$gte": "2026-01-01T00:00:00Z"}},
    time_decay={
        "field": "created_at",
        "scale_seconds": 86400,
        "curve": "exponential",
        "weight": 0.65,
    },
    top_k=5,
)`,
    },
    {
      id: "node-sdk",
      title: "Node.js / TypeScript (sutradb-core@6.3.0)",
      subtitle: "Typed zero-dependency HTTP client + createEmbedder for Next.js Route Handlers and Edge APIs.",
      icon: Code2,
      code: `// npm install sutradb-core@6.3.0
import { SutraClient, createEmbedder } from "sutradb-core";

const vec = await createEmbedder().embed("distributed vector compaction");
const db = new SutraClient({
  baseUrl: "${sutraPublicUrl}",
  apiKey: process.env.SUTRADB_API_KEY!,
});

const hits = await db.query("${colName}", {
  vector: vec,
  text: "distributed vector compaction",
  topK: 5,
  timeDecay: { field: "created_at", scaleSeconds: 86400, curve: "exponential", weight: 0.65 },
});`,
    },
    {
      id: "mcp-agents",
      title: "AI Agents (MCP Server — sutradb-mcp@0.2.1)",
      subtitle: "Connect Claude Desktop, Cursor, or Windsurf via npx -y sutradb-mcp (local $0 or SutraDB Cloud with TTL & superseding).",
      badge: "Live on npm",
      badgeTone: "green",
      icon: Bot,
      code: `// claude_desktop_config.json, ~/.cursor/mcp.json, or Windsurf mcp_config.json
${buildMcpConfigJson({
  publicUrl: sutraPublicUrl,
  tenantNamespace: profile.tenant_namespace,
  defaultCollection: "agent_memory",
})}`,
    },
    {
      id: "langchain-llamaindex",
      title: "LangChain & LlamaIndex",
      subtitle: "Drop-in retriever adapters backed by SutraDB Hybrid RRF.",
      icon: Blocks,
      code: `# Drop-in LangChain & LlamaIndex Hybrid Retriever wrapper
from sutradb import SutraClient
from langchain_core.documents import Document

client = SutraClient("${sutraPublicUrl}", api_key="sk_sutra_your_key")

def retrieve_for_rag(query: str, embedding: list[float], k: int = 5) -> list[Document]:
    hits = client.query("${colName}", vector=embedding, text=query, top_k=k, hybrid=True)
    return [
        Document(page_content=h["text"], metadata={**h["metadata"], "score": h["score"]})
        for h in hits
    ]`,
    },
    {
      id: "openai-ollama",
      title: "OpenAI & Ollama Embeddings",
      subtitle: "Generate embeddings locally (Ollama) or hosted (OpenAI) and upsert to SutraDB.",
      icon: Sparkles,
      code: `# OpenAI (1536d) or Ollama nomic-embed-text (768d) -> SutraDB Upsert
import httpx
from openai import OpenAI
from sutradb import SutraClient

# Option A: OpenAI | Option B: local Ollama (http://localhost:11434/api/embeddings)
emb = OpenAI().embeddings.create(model="text-embedding-3-small", input="SutraDB R2 snapshot").data[0].embedding
# ollama_emb = httpx.post("http://localhost:11434/api/embeddings", json={"model": "nomic-embed-text", "prompt": "..."}).json()["embedding"]

db = SutraClient("${sutraPublicUrl}", api_key="sk_sutra_your_key")
db.upsert("${colName}", [{
    "id": "doc_openai_1",
    "vector": emb,
    "text": "SutraDB R2 snapshot durability architecture",
    "metadata": {"source": "openai", "created_at": "2026-12-09T12:00:00Z"},
}])`,
    },
  ];

  return (
    <div className="space-y-6 min-w-0 max-w-full">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between min-w-0">
        <div className="min-w-0">
          <h1 className="text-2xl font-semibold tracking-tight text-[#FAFAFA]">
            Integrations & AI Agents
          </h1>
          <p className="mt-1 text-sm text-[#A1A1AA]">
            Copy-paste recipes pre-filled with{" "}
            <code className="font-mono text-[#F59E0B]">{sutraPublicUrl}</code> and{" "}
            <code className="font-mono text-[#F59E0B]">{colName}</code>.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0 max-w-full">
          <a
            href="https://glama.ai/mcp/servers/Sam-CodesAI/SutraDB"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex shrink-0 items-center gap-1.5 rounded-md border border-[#22C55E]/35 bg-[#22C55E]/10 px-2.5 py-1.5 font-mono text-xs text-[#22C55E] hover:border-[#22C55E]/60 transition-colors whitespace-nowrap"
          >
            <Award className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>Glama Rated A</span>
            <ExternalLink className="h-3 w-3 shrink-0" aria-hidden="true" />
          </a>
          <div className="inline-flex shrink-0 max-w-full items-center gap-2 rounded-md border border-white/[0.08] bg-[#111114] px-3 py-1.5 font-mono text-xs text-[#A1A1AA] overflow-hidden">
            <Cpu className="h-3.5 w-3.5 shrink-0 text-[#F59E0B]" aria-hidden="true" />
            <span
              title="Auth: Authorization: Bearer sk_sutra_..."
              className="whitespace-nowrap truncate max-w-full"
            >
              Auth: Authorization: Bearer sk_sutra_...
            </span>
          </div>
        </div>
      </div>

      {/* Clear 2-Step Onboarding Banner */}
      <div className="flex flex-col gap-3 rounded-xl border border-[#F59E0B]/30 bg-[#111114] px-4 py-3.5 sm:flex-row sm:items-center sm:justify-between">
        <div className="text-xs text-[#A1A1AA]">
          <span className="font-mono font-semibold text-[#F59E0B]">2-Step Setup:</span>{" "}
          <span className="text-[#FAFAFA]">1. Mint an API key</span> →{" "}
          <span className="text-[#FAFAFA]">2. 1-click copy pre-filled MCP JSON</span> right in the
          post-mint dialog (or copy the template below).
        </div>
        <Link
          href="/dashboard/keys?create=1"
          className="inline-flex shrink-0 items-center justify-center rounded-md bg-[#F59E0B] px-3 py-1.5 text-xs font-semibold text-[#09090B] hover:bg-[#D97706] transition-colors whitespace-nowrap"
        >
          Mint API Key →
        </Link>
      </div>

      <div className="grid grid-cols-1 gap-5 min-w-0">
        {recipes.map((recipe) => {
          const Icon = recipe.icon;
          const highlighted = recipe.badgeTone === "amber";
          return (
            <article
              key={recipe.id}
              className={`min-w-0 max-w-full rounded-xl border bg-[#111114] overflow-hidden ${
                highlighted ? "border-[#F59E0B]/40" : "border-white/[0.08]"
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] px-5 py-3.5">
                <div className="flex min-w-0 items-start gap-3">
                  <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-md border border-white/[0.08] bg-[#09090B] text-[#F59E0B]">
                    <Icon className="h-4 w-4" aria-hidden="true" />
                  </div>
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <h2 className="text-sm font-semibold text-[#FAFAFA]">
                        {recipe.title}
                      </h2>
                      {recipe.badge && (
                        <span
                          className={`rounded-full border px-2 py-0.5 font-mono text-[10px] font-semibold ${
                            recipe.badgeTone === "green"
                              ? "border-[#22C55E]/40 bg-[#22C55E]/10 text-[#22C55E]"
                              : "border-[#F59E0B]/40 bg-[#F59E0B]/10 text-[#F59E0B]"
                          }`}
                        >
                          {recipe.badge}
                        </span>
                      )}
                      {recipe.id === "mcp-agents" && (
                        <a
                          href="https://glama.ai/mcp/servers/Sam-CodesAI/SutraDB"
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1 rounded-full border border-[#22C55E]/35 bg-[#22C55E]/10 px-2 py-0.5 font-mono text-[10px] font-semibold text-[#22C55E] hover:border-[#22C55E]/60 transition-colors"
                        >
                          <span>Glama A</span>
                          <ExternalLink className="h-2.5 w-2.5" aria-hidden="true" />
                        </a>
                      )}
                    </div>
                    <p className="mt-0.5 text-xs text-[#A1A1AA]">{recipe.subtitle}</p>
                  </div>
                </div>

                <CopyButton
                  value={recipe.code}
                  ariaLabel={`Copy ${recipe.title} snippet`}
                />
              </div>

              <div className="w-full max-w-full overflow-x-auto bg-[#09090B]">
                <pre className="w-max min-w-full p-5 font-mono text-xs leading-relaxed text-[#FAFAFA]">
                  <code>{recipe.code}</code>
                </pre>
              </div>
            </article>
          );
        })}
      </div>
    </div>
  );
}
