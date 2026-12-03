# `@samcodesai/sutradb` — Node.js & TypeScript Bindings

Native `napi-rs` bindings for **SutraDB** (embedded Rust SIMD vector + BM25 + WAND sparse + ColBERT hybrid search) with zero-copy `Float32Array` vector ingest/query, instant `.sutra.idx` cold restarts, and a zero-dependency `SutraClient` for remote `sutradb-server` / Edge runtimes.

---

## Install

```bash
npm install @samcodesai/sutradb
```

---

## Embedded Zero-Copy `Float32Array` Quickstart

```ts
import { SutraDB, detectSimd } from "@samcodesai/sutradb";

console.log("Host SIMD:", detectSimd());

const db = new SutraDB("./sutra_data");
const col = db.getOrCreateCollection("kb", 4, { metric: "cosine", enableWal: true });

// Zero-copy TypedArray batch insert (flat row-major: docs * dimension)
const vectors = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
]);

col.insertBatch(
  vectors,
  ["doc_1", "doc_2"],
  ["Rust HNSW with Roaring metadata filtering", "Zero-copy mmap cold start"],
  [{ tier: "prod", latency_ms: 0.18 }, { tier: "prod", latency_ms: 96.6 }]
);

col.buildHnsw({ m: 16, efConstruction: 100, efSearch: 64 });
col.save();

const hits = col.query({
  vector: new Float32Array([1, 0, 0, 0]),
  text: "Roaring filtering",
  filter: { tier: "prod", latency_ms: { $lt: 1.0 } },
  topK: 5,
  useAnn: true,
});

console.log(hits);
```

---

## Remote `SutraClient` (Edge / Serverless Compatible)

Uses standard Web `fetch` (Node 18+, Cloudflare Workers, Vercel Edge, Deno) with zero native addon dependencies when imported from `@samcodesai/sutradb/client`:

```ts
import { SutraClient } from "@samcodesai/sutradb/client";

const client = new SutraClient({
  baseUrl: "http://127.0.0.1:8765",
  apiKey: process.env.SUTRA_API_KEY,
});

await client.createCollection("edge_kb", 384, { metric: "cosine", enableWal: true });
await client.insert("edge_kb", [
  {
    id: "d1",
    vector: new Float32Array(384).fill(0.05),
    text: "Standalone Rust sutradb-server serves gRPC, HTTP, and /ui",
    metadata: { env: "prod" },
  },
]);

const results = await client.query("edge_kb", {
  vector: new Float32Array(384).fill(0.05),
  filter: { env: "prod" },
  topK: 3,
});
```

---

## Quantization & Maintenance

- `col.enableBq()` — 1-Bit Binary Quantization (32× vector RAM compression + hardware `POPCNT`)
- `col.enableSq8()` — 8-Bit Scalar Quantization (4× compression)
- `col.trainPq({ m, maxSamples })` + `col.enablePq()` — Product Quantization (up to 64× compression)
- `col.compact()` — Tombstone reclamation & slab compaction
- `col.save()` / `col.load()` — Atomic `.sutra` + `.sutra.idx` (`SUTRAIDX v2`) sidecar persistence
