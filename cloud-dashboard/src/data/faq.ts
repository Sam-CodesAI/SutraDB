export interface FaqItem {
  question: string;
  answer: string;
}

export const FAQ_ITEMS: FaqItem[] = [
  {
    question: "What is SutraDB?",
    answer:
      "SutraDB is an open-source (MIT) embedded Rust hybrid vector and BM25 database built for AI agent memory and MCP workflows—unrelated to enterprise SQL databases. It ships native Python, Node.js, and Rust SDKs (sutradb-core v6.3.0), an official MCP server (sutradb-mcp@0.2.2, Glama Rated A), and a managed multi-tenant control plane at SutraDB Cloud.",
  },
  {
    question: "How fast is SutraDB v6.3.0 filtered vector search vs. ChromaDB and Qdrant?",
    answer:
      "In isolated subprocess benchmarks on 50,000 × 768d Cosine vectors (commit 1c3ce55, seed=42, M=16, ef_construction=100, ef_search=128, 2-vCPU AMD EPYC 7763), SutraDB v6.3.0 FP32 HNSW hits 0.377 ms P50 on 5%-filtered search at 100.00% Recall@10 (0.181 ms 1%-filtered, 0.379 ms unfiltered), compared to ChromaDB 1.5.9 at 29.040 ms (99.80% R@10, in-process) and Qdrant v1.20.4 at 1.266 ms (100.00% R@10, Docker localhost gRPC, which adds ~0.3–1.0 ms loopback RPC overhead).",
  },
  {
    question: "Why does SutraDB outperform dense-only search on AI agent memory?",
    answer:
      "Cosine similarity alone misses exact identifiers like API key prefixes, error codes, and file paths. SutraDB fuses dense HNSW vectors with native BM25 lexical scoring and exponential time-decay RRF inside Rust. On the 2,500 × 384d hybrid agent memory workload, SutraDB hits 100.0% Hit@1 and 100.0% Recall@5 at 0.339 ms P50 (alpha=0.25), versus 20.0% Hit@1 and 48.0% Recall@5 for dense-only baselines.",
  },
  {
    question: "How do I run SutraDB locally with zero Docker?",
    answer:
      "Run npx -y sutradb-mcp to connect Claude Desktop, Cursor, or Windsurf over stdio with zero API keys or Docker required, or install embedded libraries directly with pip install sutradb-core==6.3.0, npm install sutradb-core@6.3.0, or cargo add sutradb-core --no-default-features. Switch to SutraDB Cloud later with SUTRA_URL and SUTRA_API_KEY using identical semantics.",
  },
  {
    question: "How does correct() prevent coding agents from overwriting true memories?",
    answer:
      "In sutradb-mcp@0.2.2, the correct tool instructs agents to overwrite an existing memory only when the user explicitly states a fact, rule, or preference has changed—never on a guess. It also records optional reason and source ('user_explicit' or 'agent_inferred') audit metadata, and setting SUTRA_ALLOW_CORRECT=0 disables agent-initiated overwrites completely while reporting allow_correct: false in memory_status.",
  },
];
