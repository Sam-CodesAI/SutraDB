/**
 * Minimal 2026-2027 AI Agent Memory starter for SutraDB v6.2+.
 *
 * Works out of the box at $0 with zero external LLM keys (embedded sutradb-core
 * + BM25/hybrid fallback vectors), or switches automatically to SutraDB Cloud
 * when SUTRA_URL and SUTRA_API_KEY are set. Optional GEMINI_API_KEY or
 * OPENAI_API_KEY enables neural dense embeddings with zero code changes.
 */

let SutraDB, SutraClient, createEmbedder;
try {
  ({ SutraDB, SutraClient, createEmbedder } = await import("sutradb-core"));
} catch (err) {
  if (err?.code === "ERR_MODULE_NOT_FOUND") {
    const localSdk = new URL("../../../bindings/node/index.mjs", import.meta.url).href;
    ({ SutraDB, SutraClient, createEmbedder } = await import(localSdk));
  } else {
    throw err;
  }
}

const EMBEDDING_DIM = 384;
const COLLECTION_BASE = "agent_memory";
const RECENCY_HALF_LIFE_DAYS = 7;

function getEmbedder() {
  const embedder = createEmbedder({ provider: "auto", dimension: EMBEDDING_DIM });
  const providerName =
    embedder.provider === "local"
      ? "local-fallback ($0, zero external API keys)"
      : embedder.model;
  return {
    providerName,
    embed: (text) => embedder.embed(text),
  };
}

function buildSampleMemories(nowS) {
  const day = 86_400;
  return [
    {
      id: "mem-staging-token",
      text: "Staging gateway API token rotated to sk-stg-0041 for eu-west canary verification.",
      metadata: { kind: "incident", env: "staging", created_at: nowS - 3 * day },
    },
    {
      id: "mem-vendor-kestrel",
      text: "Signed failover SLA with Kestrel-9x telemetry partner TalosGrid in Zurich.",
      metadata: { kind: "architecture", vendor: "TalosGrid", created_at: nowS - 10 * day },
    },
    {
      id: "mem-pref-stale",
      text: "User formatting preference: always send daily standup summaries in verbose Markdown tables.",
      metadata: { kind: "preference", created_at: nowS - 45 * day },
    },
    {
      id: "mem-pref-latest",
      text: "User formatting preference update: send daily standup summaries as 3 concise bullet points in Slack.",
      metadata: { kind: "preference", created_at: nowS - 3600 },
    },
    {
      id: "mem-db-policy",
      text: "Production PostgreSQL migrations must use CREATE INDEX CONCURRENTLY with zero blocking DDL.",
      metadata: { kind: "policy", created_at: nowS - 2 * day },
    },
  ];
}

async function openMemoryBackend() {
  const sutraUrl = (process.env.SUTRA_URL || "").trim().replace(/\/+$/, "");
  const sutraKey = (process.env.SUTRA_API_KEY || "").trim();
  const namespace = (process.env.SUTRA_NAMESPACE || "").trim().replace(/_+$/, "");
  const collectionName = namespace ? `${namespace}_${COLLECTION_BASE}` : COLLECTION_BASE;

  if (sutraUrl && sutraKey) {
    if (!/^https?:\/\//.test(sutraUrl)) {
      throw new Error("SUTRA_URL must start with https:// or http://");
    }
    const client = new SutraClient({ baseUrl: sutraUrl, apiKey: sutraKey });
    try {
      await client.stats(collectionName);
    } catch (err) {
      if (err?.status === 404) {
        await client.createCollection(collectionName, EMBEDDING_DIM, {
          metric: "cosine",
          enableWal: true,
        });
      } else {
        throw err;
      }
    }

    return {
      modeLabel: `cloud (${sutraUrl})`,
      collectionName,
      upsert: (records) => client.upsert(collectionName, records),
      query: (opts) => client.query(collectionName, opts),
      close: async () => {},
    };
  }

  const dataDir = process.env.SUTRA_DATA_DIR || "./sutra_agent_memory";
  const db = new SutraDB(dataDir);
  const col = db.getOrCreateCollection(collectionName, EMBEDDING_DIM, {
    metric: "cosine",
    enableWal: true,
  });

  return {
    modeLabel: `local (${dataDir})`,
    collectionName,
    upsert: async (records) => {
      col.upsert(records);
      col.flushWal();
    },
    query: async (opts) => col.query(opts),
    close: async () => {
      db.close();
    },
  };
}

function printHits(title, hits, nowS) {
  console.log(`\n=== ${title} ===`);
  hits.forEach((hit, idx) => {
    const createdAt = Number(hit.metadata?.created_at ?? nowS);
    const ageDays = Math.max(0, (nowS - createdAt) / 86_400);
    const dense = Number(hit.denseScore ?? 0);
    const bm25 = Number(hit.bm25Score ?? 0);
    console.log(
      `  #${idx + 1} [${hit.id}] score=${Number(hit.score).toFixed(4)} ` +
        `(dense=${dense.toFixed(4)}, bm25=${bm25.toFixed(4)}, age=${ageDays.toFixed(1)}d)`,
    );
    console.log(`      ${hit.text}`);
  });
}

async function main() {
  const nowS = Math.floor(Date.now() / 1000);
  const { providerName, embed } = getEmbedder();
  const hasNeuralEmbeddings = !providerName.startsWith("local-fallback");
  const denseWeight = hasNeuralEmbeddings ? 1.0 : 0.35;
  const bm25Weight = 1.0;

  const backend = await openMemoryBackend();
  try {
    console.log(`SutraDB Agent Memory | mode=${backend.modeLabel} | collection=${backend.collectionName}`);
    console.log(`Embeddings: ${providerName}`);

    const records = await Promise.all(
      buildSampleMemories(nowS).map(async (mem) => ({
        id: mem.id,
        vector: await embed(mem.text),
        text: mem.text,
        metadata: mem.metadata,
      })),
    );
    await backend.upsert(records);
    console.log(`Stored ${records.length} agent memories.`);

    const exactQuery = "Which gateway canary environment uses token sk-stg-0041?";
    const hitsA = await backend.query({
      vector: await embed(exactQuery),
      text: exactQuery,
      topK: 2,
      hybrid: true,
      denseWeight,
      bm25Weight,
    });
    printHits("Query A: Hybrid BM25 + Vector (Exact Identifier sk-stg-0041)", hitsA, nowS);

    const prefQuery = "user formatting preference for daily standup summaries";
    const hitsB = await backend.query({
      vector: await embed(prefQuery),
      text: prefQuery,
      topK: 3,
      hybrid: true,
      denseWeight,
      bm25Weight,
      timeDecay: {
        field: "created_at",
        scaleSeconds: RECENCY_HALF_LIFE_DAYS * 86_400,
        curve: "exponential",
        weight: 0.75,
      },
    });
    printHits("Query B: Time-Decay RRF (7d Half-Life Ranks Latest Preference #1)", hitsB, nowS);
  } finally {
    await backend.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
