# सूत्र DB (SutraDB) v6.3.0: Multi-Segment LSM Engine, Quantized HNSW & Networked Raft/gRPC

[![PyPI](https://img.shields.io/pypi/v/sutradb-core.svg?style=flat&color=blue&logo=pypi)](https://pypi.org/project/sutradb-core/)
[![npm](https://img.shields.io/npm/v/sutradb-core.svg?style=flat&color=cb3837&logo=npm)](https://www.npmjs.com/package/sutradb-core)
[![sutradb-mcp npm](https://img.shields.io/npm/v/sutradb-mcp.svg?style=flat&color=cb3837&logo=npm&label=sutradb-mcp)](https://www.npmjs.com/package/sutradb-mcp)
[![crates.io](https://img.shields.io/crates/v/sutradb-core.svg?style=flat&color=orange&logo=rust)](https://crates.io/crates/sutradb-core)
[![Live Demo](https://img.shields.io/badge/Live_Demo-Playground-00C7B7?style=flat)](https://sutradb-playground.onrender.com)
[![docs.rs](https://img.shields.io/docsrs/sutradb-core?style=flat&logo=docs.rs)](https://docs.rs/sutradb-core)
[![Docker Pulls](https://img.shields.io/docker/pulls/samcodesai/sutradb.svg?style=flat&logo=docker&logoColor=white&color=2496ED)](https://hub.docker.com/r/samcodesai/sutradb)
[![Docker Image Version](https://img.shields.io/docker/v/samcodesai/sutradb/latest?style=flat&logo=docker&logoColor=white&label=docker%20hub&color=2496ED)](https://hub.docker.com/r/samcodesai/sutradb)
[![GitHub Release](https://img.shields.io/github/v/release/Sam-CodesAI/SutraDB?style=flat&logo=github&color=purple)](https://github.com/Sam-CodesAI/SutraDB/releases/tag/v6.3.0)
[![Tests](https://img.shields.io/badge/Tests-400%2F400%20Passing-brightgreen)](https://github.com/Sam-CodesAI/SutraDB)
[![Rust](https://img.shields.io/badge/Engine-Rust%20SIMD%20%2B%20gRPC-orange?logo=rust)](https://www.rust-lang.org)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.14-blue?logo=python)](https://python.org)
[![Cluster](https://img.shields.io/badge/Distributed-Multi--Node%20Raft-purple)](https://github.com/Sam-CodesAI/SutraDB)
[![SIMD](https://img.shields.io/badge/SIMD-AVX512%20%7C%20AVX2%20%7C%20NEON-blue)](https://github.com/Sam-CodesAI/SutraDB)
[![ColBERT](https://img.shields.io/badge/Multi--Vector-ColBERT%20MaxSim-red)](https://github.com/Sam-CodesAI/SutraDB)
[![gRPC](https://img.shields.io/badge/Protocol-Binary%20gRPC%20HTTP%2F2-purple?logo=grpc)](https://grpc.io)
[![Quantization](https://img.shields.io/badge/RAM%20Savings-Up%20to%2064x%20(PQ)-green)](https://github.com/Sam-CodesAI/SutraDB)
[![Workbench](https://img.shields.io/badge/Workbench-Zero--Build%20%2Fui-38bdf8)](https://github.com/Sam-CodesAI/SutraDB)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **सूत्र (Sūtra)**: *An aphorism or thread of knowledge designed to hold vast wisdom in the most concise, unbreakable form.*

**Try Live Playground:** [https://sutradb-playground.onrender.com](https://sutradb-playground.onrender.com) *(Render free tier may take ~45s to wake if idle).*

**SutraDB v6.3.0** is an **embedded & distributed Rust + Python + Node.js/TypeScript hybrid vector database** engineered for **local RAG**, AI agents, and voice pipelines with **zero Docker** required. Inside a single PyO3 ABI3 wheel (`pip install sutradb-core==6.3.0`, including Linux `x86_64` & `aarch64`), native `napi-rs` Node.js package (`npm install sutradb-core@6.3.0`), `crates.io` library (`sutradb-core = "6.3.0"`), or standalone `sutradb-server` binary (plus MCP server `sutradb-mcp@0.2.1` via `npx -y sutradb-mcp`), it combines a **multi-segment LSM storage engine** (`SWB2` LSN WAL + immutable mmap segments + non-blocking background compaction), **Quantized SQ8/BQ HNSW** with Stage-2 disk mmap FP32 reranking (**`22.89 MiB`** heap for **250K × 768d** at **`99.80%`** Recall@10), **native TTL & atomic memory superseding**, **BM25**, **WAND sparse**, **ColBERT** MaxSim, **object-storage R2/B2 durability**, and **networked Tonic gRPC shards + persisted Raft**. Durable disk WAL (`enable_wal=True` when `storage_path` is set), auto-ANN query routing, and `2,048`-doc batch chunking work out of the box with zero configuration.

---

## Quickstart

### Python (PyO3 ABI3 Wheel — Linux `x86_64`/`aarch64`, macOS `arm64`, Windows `x64`)

Install prebuilt Linux, macOS, or Windows wheels (`pip install sutradb-core==6.3.0`) and run embedded hybrid search with **zero Docker** setup:

```bash
pip install sutradb-core==6.3.0
```

```python
from sutradb import SutraDB
db = SutraDB(persist_directory="./sutra_data")
col = db.get_or_create_collection("kb")
col.add_texts(["Rust HNSW with Roaring filtering", "BM25 + ColBERT local RAG"], metadatas=[{"tier": "prod"}, {"tier": "prod"}])
print(col.search("sub-millisecond metadata filtering", filter={"tier": "prod"}, top_k=2))
```

### Node.js / TypeScript (Native `napi-rs`)

Install prebuilt binaries (`npm install sutradb-core@6.3.0` for Linux x64/arm64, macOS arm64/x64, and Windows x64) for zero-copy `Float32Array` Rust SIMD search or zero-native Edge HTTP access:

```bash
npm install sutradb-core@6.3.0
```

```ts
import { SutraDB } from 'sutradb-core';
const db = new SutraDB('./sutra_data');
const col = db.createCollection('kb', 4, { metric: 'cosine' });
col.insertBatch(new Float32Array([1, 0, 0, 0, 0, 1, 0, 0]), ['d1', 'd2'], ['Rust HNSW', 'Node N-API'], [{ tier: 'prod' }, { tier: 'dev' }]);
col.buildHnsw({ m: 16, efConstruction: 100, efSearch: 64 });
console.log(col.query({ vector: new Float32Array([1, 0, 0, 0]), filter: { tier: 'prod' }, topK: 2, useAnn: true }));

import { SutraClient } from 'sutradb-core/client';
const client = new SutraClient({ baseUrl: 'http://127.0.0.1:8765', apiKey: process.env.SUTRA_API_KEY });
```

### 1-Line Embeddings (Zero Extra Dependencies)
```python
from sutradb import Embedder
vec = Embedder().embed("SutraDB agent memory")  # auto: Gemini -> OpenAI -> $0 local
```
```ts
import { createEmbedder } from 'sutradb-core'; // or 'sutradb-core/embeddings'
const vec = await createEmbedder().embed("SutraDB agent memory");
```

### Rust (`crates.io` Standalone Engine & Binary)

Install the standalone `sutradb-server` binary cleanly without `libpython` linkage, or add `sutradb-core = "6.3.0"` (`default-features = false`) to `Cargo.toml` ([docs.rs](https://docs.rs/sutradb-core)):

```bash
cargo install sutradb-core --no-default-features
```

### Interactive `sutra>` CLI Shell (Local Embedded or Remote Server)

```bash
# 1. Inspect or query a local .sutra folder directly (no server needed)
sutra --path ./sutra_data

# 2. Or connect to a running sutradb-server with optional RBAC bearer token
sutra --url http://127.0.0.1:8765 --api-key "$SUTRA_API_KEY"
```

```sql
sutra> SHOW COLLECTIONS;
sutra> USE kb;
sutra (kb)> STATS;
sutra (kb)> SEARCH "sub-millisecond metadata filtering" WHERE {"tier": "prod"} TOP 5;
sutra (kb)> COMPACT;
```

### Optional: 1-Click Workbench & Standalone Rust Server (`:8765` / `:50051`)

```bash
docker run -d --name sutradb -p 8765:8765 -p 50051:50051 -v sutra_data:/data samcodesai/sutradb:latest
# Docker Hub :latest currently serves v5.5.0; build Dockerfile.cloud from source for v6.3.0
# Standalone Rust sutradb-server serves gRPC + REST + Developer Workbench /ui with zero Python process
```

---

## AI Agent Memory & MCP (`npx -y sutradb-mcp`)

[![Sam-CodesAI/SutraDB MCP server](https://glama.ai/mcp/servers/Sam-CodesAI/SutraDB/badges/score.svg)](https://glama.ai/mcp/servers/Sam-CodesAI/SutraDB)

Give Claude Desktop, Cursor, Windsurf, or custom LangChain / Vercel AI SDK agents persistent long-term memory with **Hybrid BM25 + Vector Search** (never misses exact IDs like `sk-stg-0041`) and **Native Time-Decay RRF** (newer preferences automatically outrank stale ones)—running **$0 locally** or synced to **SutraDB Cloud**.

```bash
# Instant MCP server (stdio transport, zero Docker or API keys needed)
npx -y sutradb-mcp
```

- **MCP Server Package:** [`packages/sutradb-mcp`](./packages/sutradb-mcp) (`sutradb-mcp@0.2.1` on npm, powered by `sutradb-core@^6.3.0` — tools: `remember`, `recall`, `correct`, `forget`, `memory_status`)
- **Python & Node.js Agent Starters:** [`examples/agent-memory-starter`](./examples/agent-memory-starter) (`agent_memory.py` + `agent_memory.mjs`, plus 10-line LangChain & Vercel AI SDK snippets)

---

## Verified Large-Scale & Comparison Benchmarks

> **Latest reproducible suite (`sutradb-core==6.3.0`, `2026-12-20T01:13:22Z`):** Full isolated subprocess benchmarks vs. `chromadb==1.5.9` and real `qdrant/qdrant:v1.20.4` Docker (`localhost` gRPC) live in [`benches/reproducible/RESULTS.md`](benches/reproducible/RESULTS.md). On **`50,000 × 768d`** (`Cosine`, `M=16`, `ef_construction=100`, `ef_search=128`, seed `42`): SutraDB `v6.3.0` FP32 HNSW hits **`0.418 ms`** unfiltered, **`0.197 ms`** 1%-filtered, and **`0.372 ms`** 5%-filtered P50 at **`100.00%`** Recall@10 (down from `23.496 ms` on `v6.2.0`; vs. Qdrant Docker `1.469 ms` / `100.00%` and ChromaDB `29.655 ms` / `99.80%` on 5%-filtered), **1-Bit BQ** hits **`0.367 ms`** 5%-filtered (`4.6 MiB` heap BQ + mmap FP32, `92.90%` Recall@10, `49.4 ms` cold restart), and **Native Hybrid (`alpha=0.25`)** hits **`100.0%` Hit@1 / `100.0%` Recall@5** at **`0.356 ms`** P50 (vs. `20.0%` Hit@1 / `48.0%` Recall@5 for dense-only baselines). Historical release tables below are preserved as measured.

### SutraDB v6.0.1 Large-Scale Proof (`250,000 × 768d` — `732.4 MiB` Raw FP32, Historical v6.0.1 Baseline)

| Configuration | Quantized Vector Heap RAM | Unfiltered P50 | Cold LSM Restart | Recall@10 |
| :--- | ---: | ---: | ---: | ---: |
| **SutraDB v6.0.1 BQ-HNSW + 5-Segment LSM** (32× 1-Bit BQ graph + Stage-2 disk mmap FP32 rerank) | **22.89 MiB** | **2.548 ms** | **193.42 ms** | **99.80%** |

### SutraDB vs. ChromaDB 1.5.9 (Same-Host `100,000 × 768d`, Historical v5.6.0 Baseline)

Measured in isolated fresh subprocesses on the same 2-vCPU Linux `x86_64` host (`AMD EPYC 7763`, `AVX2 / FMA`, Cosine space, `M=16`, `ef_construction=100`, `ef_search=128`, `100` unfiltered + `100` 1%-filtered queries vs. exact NumPy top-10 ground truth). Full methodology and phase timings live in [`benches/CHROMA_COMPARISON.md`](benches/CHROMA_COMPARISON.md) and [`benches/compare_chroma.py`](benches/compare_chroma.py).

| Engine & Variant | Ingest + Build (s) | Unfiltered P50 (ms) | 1%-Filtered P50 (ms) | Cold Start + 1st Query | Cold RSS | Steady / Peak RSS | Disk Size |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **ChromaDB 1.5.9** (`PersistentClient`) | 77.80 | 1.961 | 48.018 | 511.7 ms | 437.7 MiB | 933.6 / 961.0 MiB | 383.8 MiB |
| **SutraDB v5.6.0** (`HNSW`, zero-copy mmap + `SUTRAIDX v2`) | **41.71** | **0.398** | **0.183** | **96.6 ms** | **274.2 MiB** | **900.4** / 1,179.6 MiB | **334.8 MiB** |
| **SutraDB v5.6.0** (`1-Bit BQ`, heap index + mmap FP32) | **5.14** | **1.952** | **0.185** | **375.6 ms** | **400.7 MiB** | **9.2 MiB** heap index + disk-backed mmap FP32 (`880.1` steady) | **322.5 MiB** |

* **Clean Sweep on HNSW:** `1.87x` faster ingest+HNSW build (`41.71 s` vs. `77.80 s`), `4.9x` lower unfiltered P50 (`0.398 ms` vs. `1.961 ms`, `100.00%` Recall@10), `263x` faster 1%-filtered P50 (`0.183 ms` vs. `48.018 ms`), `5.3x` faster cold restart (`96.6 ms` vs. `511.7 ms`), lower cold & steady RSS (`274.2` / `900.4 MiB` vs. `437.7` / `933.6 MiB`), and smaller disk footprint (`334.8 MiB` vs. `383.8 MiB`).

### Out-of-L3-Cache Scale (`100,000` vectors × `768` dims — `293.0 MiB` raw FP32, v5.5.0 Baseline)

Measured on a 2-vCPU Linux `x86_64` host (`AMD EPYC 7763`, `AVX2 / FMA`, `Python 3.14.2`, Cosine metric, `top_k=10`). Reproducible scripts live in [`benches/scale_benchmark.py`](benches/scale_benchmark.py) and [`benches/benchmark.py`](benches/benchmark.py).

| Variant | Ingest / Build | P50 (ms) | P99 (ms) | QPS | Vector/Index RAM | Recall@10 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **NumPy** (Exact GEMV baseline) | - | 35.019 | 56.064 | 27.4 | 293.0 MiB | 100.00% |
| **SutraDB Flat** (Rust AVX2 SIMD) | 29,228 docs/s | 14.236 | 21.737 | 68.1 | 293.0 MiB | 100.00% |
| **SutraDB HNSW Unfiltered** (`m=16`) | 1,063 docs/s (build) | **0.417** | **0.645** | **2,291.2** | 326.2 MiB | **100.00%** |
| **SutraDB HNSW 1%-Filtered** (Cost-Based Roaring SIMD) | 1,063 docs/s (build) | **0.187** | **0.297** | **4,913.9** | 326.2 MiB | **100.00%** |
| **SutraDB SQ8** (Mmap-Evicted 4x) | 18,966 docs/s | 6.516 | 10.836 | 141.5 | 73.2 MiB | 97.90% |
| **SutraDB 1-Bit BQ** (Mmap-Evicted 32x) | 19,243 docs/s | 2.043 | 3.580 | 436.2 | **9.2 MiB** | 92.10% |

* **Instant-Restart Snapshot (`.sutra` + `.sutra.idx` sidecar):** Saves `308.3 MiB` + `14.9 MiB` in `1,991 ms` and restores full HNSW search with exact parity in **`3,066 ms`** (vs. `94.1 s` rebuilding HNSW on 2 vCPUs).

### Multi-Modal Suite (`10,000` vectors × `128` dims)

| Variant | Ingestion (docs/s) | P50 (ms) | P99 (ms) | QPS | Vector/Index RAM | Recall@10 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **NumPy** (Exact Brute-Force) | 3,749,940 | 0.153 | 0.263 | 6,285 | 4.9 MB | 100.00% |
| **SutraDB Flat** (Rust SIMD) | 15,237 | 0.480 | 0.618 | 2,068 | 4.9 MB | 100.00% |
| **SutraDB HNSW Graph ANN** (`m=32`) | 710 (`741` build) | 0.321 | 0.402 | 3,075 | 9.0 MB | 99.20% |
| **SutraDB SQ8** (4x Quantized) | 16,103 | 0.467 | 0.571 | 2,117 | 1.2 MB | 98.70% |
| **SutraDB 1-Bit BQ** (32x POPCNT) | 16,564 | 0.332 | 0.465 | 3,008 | 0.2 MB | 91.80% |
| **SutraDB PQ** (`M=16`, 32x ADC) | 2,471 | 0.344 | 0.399 | 2,907 | 0.2 MB | 90.30% |
| **SutraDB BM25 Lexical** | 16,287 | 0.488 | 0.634 | 2,032 | 1.9 MB | N/A |
| **SutraDB Hybrid RRF** (Dense+BM25) | 16,209 | 1.275 | 1.468 | 778 | 4.9 MB | N/A (Hybrid) |

---

## Chaos & Durability Verification

Verified with [`benches/peak_stress_test.py`](benches/peak_stress_test.py) against `target/release/sutradb-server` and `sutradb-core==6.0.1` *(Historical v6.0.1 Multi-Segment LSM verification)*:

| Torture Scenario | Result | Verified Outcome |
| :--- | :---: | :--- |
| **32-Client Concurrent Storm** (`20s`, RBAC + Prometheus + live `compact()`/`save()`) | **PASS** | `3,204 ops` (`160.2 ops/s`), `0` panics, `0` HTTP 500s, exact `/metrics` parity (`2,520` queries, `3,284` ingested) |
| **3× OS `SIGKILL` (`kill -9`) WAL Recovery** | **PASS** | **`744`** acked surviving docs 100% preserved (**100%** durability, `0` ghosts) |
| **50% Churn + Compact + Cold Reload** (`20K × 256d → 10K → 15K`) | **PASS** | `0` ghost docs across HNSW / 1%-filter / BM25 / SQ8 / BQ, HNSW Recall@10 = **`98.20%`** |
| **10,000-Query PyO3 Memory-Leak Soak** | **PASS** | `RSS@1K = 222.16 MiB → RSS@10K = 222.16 MiB` (**`+0.00 MiB` delta**) |
| **Adversarial Fuzz & Security Gauntlet** | **PASS** | `30 / 30` probes cleanly rejected/contained (`NaN`/`1e50`, `../`/NUL, ReDoS regex, cross-tenant RBAC, corrupt `.sutra`/`.sutra.idx`) |

---

## When to Use SutraDB

* **Use SutraDB when:** You want an embedded, multi-segment LSM Rust + Python + Node.js hybrid vector database (dense Quantized HNSW + BM25 + WAND sparse + ColBERT) with zero-Docker single-node speed or networked Tonic gRPC sharding + persisted Raft for local RAG, voice AI agents, desktop/edge apps, and sub-millisecond filtered queries.
* **Use something else when:** You need hyperscale 100M+ globally distributed cloud clusters (consider Qdrant/Milvus) or deep relational ACID SQL joins across normalized tables (consider `pgvector` in PostgreSQL).

---

## Architecture

```
                               CLIENT REQUEST
       [ Text Query: "P99 latency bug" | Vector: [0.12, ...] | Namespace: "tenant_42" ]
       [ Metadata Filter: {"status": "resolved", "priority": {"$lte": 2}} ]
                                      │
                                      ▼
                       ┌──────────────────────────────┐
                       │   Rust Engine Core (GIL-Free)│
                       └──────────────┬───────────────┘
                                      │
         ┌────────────────────────────┼────────────────────────────┐
         ▼                            ▼                            ▼
┌──────────────────┐        ┌──────────────────┐         ┌──────────────────┐
│ Roaring Secondary│        │ Dense / Cost-    │         │ Sparse BM25 &    │
│ & AST Filter     │        │ Based HNSW/SIMD  │         │ WAND SPLADE Core │
└────────┬─────────┘        └────────┬─────────┘         └────────┬─────────┘
         │                           │                            │
         │ Bitmap Mask               │ Exact / ANN Scores         │ Sparse Scores
         │ (valid_count <= 2048      │ (AVX-512/AVX2/NEON         │ (Block-Max WAND
         │  bypasses HNSW hops)      │  or 2-Stage BQ/SQ8/PQ)     │  & ColBERT MaxSim)
         └─────────────┬─────────────┴──────────────┬─────────────┘
                       │                            │
                       ▼                            ▼
                    ┌───────────────────────────────┐
                    │ Reciprocal Rank Fusion (RRF)  │
                    │  & Weighted Linear Scorer     │
                    └───────────────┬───────────────┘
                                    │
                                    ▼
                    ┌───────────────────────────────┐
                    │ Ranked Final Results + WAL/   │
                    │ .sutra.idx Atomic Sidecar     │
                    └───────────────────────────────┘
```

* **Multi-Segment LSM Storage & Non-Blocking Compaction:** Mutable `ActiveMemtable` + immutable `mmap`-backed `SealedSegment` directories (`MANIFEST.json`, per-segment `RoaringBitmap` tombstones, seamless v5.6 `.sutra` auto-migration) with non-blocking background `compact_segments()` and atomic `SWB2` LSN WAL recovery (enabled by default on disk-backed collections with `Drop` / `weakref.finalize` exit flushes and `2,048`-doc batch chunking).
* **Quantized SQ8/BQ HNSW & `SUTRAIDX v2` Persistence:** Graph hops execute directly over 4× SQ8 or 32× 1-Bit BQ slabs in RAM (zero FP32 heap required), followed by Stage-2 exact AVX-512/AVX2/NEON FP32 reranking from disk `mmap` — and `query()`/`search()` automatically route through built HNSW/IVF indexes unless `use_ann=False` is passed.
* **Networked Tonic gRPC Shards & Persisted Raft:** Pooled `tonic` gRPC scatter-gather over remote shards, 2-phase distributed BM25 with global IDF (`TermStats` RPC), coordinator-level global RRF fusion, and atomic disk-persisted Raft log/snapshot recovery.
* **Linguistic NLP Analyzer Pipeline:** Zero-dependency English Porter stemmer, Spanish/French/German suffix stemmers, CJK bigrams, and code identifier splitting (`getUserProfile` → `["get", "user", "profile"]`).
* **Persistence, Auth & Observability:** Atomic `.sutra.idx` sidecars, CRC32 partial-tail WAL auto-healing, constant-time API key RBAC (`admin` | `write` | `read`), Prometheus `0.0.4` histograms (`GET /metrics`), and zero-build Developer Workbench (`/ui`).

---

## Detailed Usage Examples (Python, LangChain & LlamaIndex)

### 1. Local Source Build (`maturin`)

```bash
git clone https://github.com/Sam-CodesAI/SutraDB.git
cd SutraDB
maturin develop --release
```

### 2. Automated Text Ingestion & Instant Search (`add_texts` & `search`)

SutraDB features an end-to-end automated embedding and ingestion pipeline. Ingest raw text strings directly without manual vectorization:

```python
from sutradb import SutraDB, DefaultEmbeddingFunction, OpenAIEmbeddingFunction

# Initialize SutraDB with disk persistence
db = SutraDB(persist_directory="./sutra_data")

# Create collection (defaults to zero-dependency 384-dim DefaultEmbeddingFunction)
col = db.get_or_create_collection("support_kb")

# 1. Ingest raw text strings with automatic embedding & BM25 indexing
col.add_texts(
    texts=[
        "Rust delivers memory safety without garbage collection and zero-cost abstractions.",
        "Python is the lingua franca of machine learning, PyTorch, and AI agents.",
        "SutraDB combines SIMD hardware acceleration with multi-modal hybrid retrieval."
    ],
    metadatas=[
        {"tier": "gold", "lang": "rust"},
        {"tier": "silver", "lang": "python"},
        {"tier": "gold", "lang": "hybrid"}
    ],
    namespace="tenant_enterprise"
)

# 2. Instant multi-modal search directly with query string!
results = col.search(
    query="vector search in rust with SIMD",
    namespace="tenant_enterprise",
    filter={"tier": "gold"},
    top_k=2
)

for r in results:
    print(f"[{r.score:.4f}] {r.text} | Metadata: {r.metadata}")

# Pluggable embeddings: OpenAI, FastEmbed (ONNX local + SPLADE), HuggingFace:
# col_openai = db.create_collection("openai_docs", embedding_function=OpenAIEmbeddingFunction())
```

### 3. Multi-Tenant Hybrid Search & SQ8 Quantization

```python
from sutradb import SutraDB, Document

# 1. Initialize SutraDB with disk persistence
db = SutraDB(persist_directory="./sutra_data")
col = db.get_or_create_collection("enterprise_kb", dimension=4, metric="cosine")

# 2. Insert multi-tenant documents
col.insert([
    Document(
        id="doc_1",
        namespace="tenant_acme",
        vector=[0.95, 0.05, 0.10, 0.00],
        text="Deploying Kubernetes microservices and container ingress",
        metadata={"category": "devops", "env": "prod"}
    ),
    Document(
        id="doc_2",
        namespace="tenant_globex",
        vector=[0.02, 0.98, 0.05, 0.01],
        text="PostgreSQL connection pooling and query optimization",
        metadata={"category": "database", "env": "prod"}
    )
])

# 3. Build HNSW index for O(log N) ANN vector search
col.build_hnsw(m=16, ef_construction=64, ef_search=32)

# 4. Enable SQ8 8-bit quantization (75% RAM savings)
col.enable_sq8()

# 5. Hybrid search isolated to tenant_acme
results = col.query(
    vector=[1.0, 0.0, 0.0, 0.0],
    text="Kubernetes microservices",
    namespace="tenant_acme",
    filter={"category": "devops"},
    top_k=5,
    hybrid=True
)

for r in results:
    print(f"[{r.score:.4f}] ({r.namespace}) {r.id}: {r.text}")
```

### 4. Direct Native Rust Acceleration (Python)

```python
from sutradb import NativeCollection

# Direct zero-overhead C/Rust engine
col = NativeCollection("fast_kb", dimension=128, metric="cosine")
col.insert(docs, vectors)
col.build_hnsw()
results = col.query(vector=q_vec, top_k=10, use_ann=True)
```

### 5. Official LangChain VectorStore Integration

```python
from sutradb import SutraDBVectorStore
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
store = SutraDBVectorStore(
    collection_name="production_rag",
    dimension=1536,
    embedding_function=embeddings,
    persist_directory="./sutra_data",
    hybrid=True,  # Combines dense embeddings + BM25Okapi via RRF
)

# Standard similarity search or Maximal Marginal Relevance (MMR)
results = store.similarity_search("How to optimize vector search?", k=5)
diverse_results = store.max_marginal_relevance_search("P99 latency", k=4, fetch_k=20)
retriever = store.as_retriever(k=3)
```

### 6. Official LlamaIndex VectorStore Integration

```python
from sutradb import SutraDBLlamaIndexVectorStore
from llama_index.core import VectorStoreIndex, StorageContext

vector_store = SutraDBLlamaIndexVectorStore(
    collection_name="knowledge_vault",
    dimension=1536,
    hybrid=True,
)
storage_context = StorageContext.from_defaults(vector_store=vector_store)
index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)

# Query with hybrid mode
query_engine = index.as_query_engine(vector_store_query_mode="hybrid")
response = query_engine.query("Explain memory mapping persistence")
```

### 7. Nested JSON Metadata & Array Filtering

Filter nested object paths with dot-notation and advanced operators:

```python
results = col.query(
    text="distributed microservices",
    filter={
        "user.profile.city": "San Francisco",
        "user.profile.score": {"$gte": 90.0},
        "tags": {"$all": ["cloud", "docker"]},
        "tags": {"$size": 3},
        "env": {"$in": ["prod", "staging"]}
    },
    top_k=5
)
```

### 8. 1-Bit Binary Quantization (32x RAM Reduction & Two-Stage Search)

Compress high-dimensional vectors by 32x and evaluate Hamming candidate distances via hardware `POPCNT`:

```python
# Enable 1-bit quantization
col.enable_bq()

# Queries automatically run Two-Stage Search:
# Stage 1: Fast Hamming distance scan over 1-bit bitmasks to select top candidates
# Stage 2: Exact full-precision distance reranking of top candidate pool
results = col.query(vector=query_vector, top_k=5)
```

### 9. Geo-Spatial Metadata Filtering ($geo_within & $geo_box)

Filter vectors using great-circle Haversine distances in meters or rectangular bounding boxes:

```python
# Radius query within 5,000 meters of San Francisco center
sf_results = col.query(
    vector=query_vector,
    filter={
        "location": {
            "$geo_within": {
                "center": [37.7749, -122.4194],
                "radius_meters": 5000.0
            }
        }
    },
    top_k=10
)

# Bounding box query covering SF Bay Area
bay_results = col.query(
    text="local restaurants",
    filter={
        "location": {
            "$geo_box": {
                "bottom_left": [37.70, -122.50],
                "top_right": [37.85, -122.20]
            }
        }
    },
    top_k=10
)
```

### 10. Product Quantization (PQ) & Asymmetric Distance Computation (ADC)

Compress high-dimensional vectors by up to **64x** using sub-space decomposition and evaluate similarities in sub-milliseconds via L1-cache Look-Up Tables (LUT):

```python
# 1. Train codebook using k-means across sub-spaces
codebook = col.train_pq(num_subspaces=16, k_centroids=256, max_iter=20)

# 2. Enable PQ mode for the collection
col.enable_pq(codebook)

# 3. Two-Stage ADC Query:
# Stage 1: Asymmetric Distance Computation via precomputed query-to-centroid Look-Up Table (LUT)
# Stage 2: Top candidate pool reranked with full-precision vectors
results = col.query(vector=query_vector, top_k=5)
```

### 11. Linguistic NLP Pipeline & Hardware SIMD Dispatch

Configure advanced stemming, stopword pruning, identifier splitting, and CJK tokenization directly on collections:

```python
from sutradb import SutraDB, Analyzer, AnalyzerConfig

# 1. Initialize collection with custom multi-lingual analyzer
db = SutraDB()
col = db.create_collection(
    name="multilingual_kb",
    dimension=128,
    analyzer={
        "language": "english",          # "english", "spanish", "french", "german"
        "stemmer": True,                # Algorithmic Porter / Romance suffix stemmer
        "stopwords": True,              # Pre-compiled stopword removal
        "split_identifiers": True,      # getUserProfile -> ["get", "user", "profile"]
        "cjk_bigrams": True             # 自然语言处理 -> ["自然", "语言", "处理"]
    }
)

# 2. Inspect host CPU SIMD acceleration features at runtime
from sutradb._sutradb import detect_simd, batch_vector_distances
simd_level = detect_simd()
print(f"Host SIMD Acceleration: {simd_level}")  # e.g., "AVX-512", "AVX2", "ARM NEON"

# 3. Multicore batch distance calculation (GIL-free via Rayon)
distances = batch_vector_distances(
    query=[0.1] * 128,
    vectors=[[0.2] * 128 for _ in range(10000)],
    metric="cosine",
    is_normalized=True
)
```

### 12. Distributed Multi-Node Cluster & Raft Consensus

SutraDB v5.0 introduces native multi-shard horizontal partitioning and Raft consensus replication:

```python
from sutradb import DistributedCluster

# Initialize multi-node cluster coordinator
cluster = DistributedCluster(node_id="coordinator-0", vnodes_per_node=64)

# Create collection partitioned across 3 logical shards
col = cluster.create_collection("enterprise_wiki", dimension=384, shard_count=3)

# 1. Ingest texts with automatic consistent-hash partition routing
col.add_texts(
    texts=[
        "Kubernetes container orchestration and ingress controllers.",
        "Raft consensus protocol for distributed state machines.",
        "ColBERT multi-vector token late interaction retrieval."
    ],
    metadatas=[{"tier": "gold"}, {"tier": "gold"}, {"tier": "silver"}],
    namespace="tenant_alpha"
)

# 2. Parallel scatter-gather search across all shards with global top-K RRF fusion
results = col.search(
    query="Raft consensus in distributed systems",
    namespace="tenant_alpha",
    top_k=2
)

for r in results:
    print(f"[{r.score:.4f}] {r.text} | Metadata: {r.metadata}")
```

---

## 🛠️ Zero-Build Embedded Developer Workbench (`/ui`)

SutraDB v6.3.0 embeds its **zero-build, zero-external-CDN Developer Workbench** (`src/ui_assets/workbench.html`) directly into the standalone Rust `sutradb-server` binary — serving `GET /ui`, `GET /dashboard`, and RBAC-filtered `GET /ui/stats` natively on `--http-bridge-addr` with **zero Python process required** (while Python `sutradb/ui.py` serves the exact same UI). Supports `sessionStorage`-scoped Bearer API key authentication (`Authorization: Bearer <key>`) for RBAC-protected clusters.

```
┌────────────────────────────────────────────────────────────────────────┐
│ ⚡ SutraDB Console | Developer Workbench                       v6.3.0  │
├────────────┬─────────────┬──────────────┬──────────┬──────────┬────────┤
│ Hybrid Lab │ Batch Ingest│ Doc Explorer │  2D PCA  │ Admin    │ Code   │
├────────────┴─────────────┴──────────────┴──────────┴──────────┴────────┤
│ Query: [ "p99 latency in SIMD vector engine"                          ]│
│ Filter: [ {"status": "resolved", "tier": "gold"}                      ]│
│ RRF Balance: [===●=======] Dense 0.40 / BM25 0.60    Latency: ⚡ 0.12ms │
├────────────────────────────────────────────────────────────────────────┤
│ 1. [RRF: 0.9412] "Hardware SIMD auto-dispatch (AVX-512 / NEON)..."     │
│ 2. [RRF: 0.8120] "ColBERT token late-interaction MaxSim scoring..."    │
└────────────────────────────────────────────────────────────────────────┘
```

### 1-Click Launch Options

**Option A: Instant Docker Container (Recommended)**
```bash
docker run -d \
  --name sutradb \
  -p 8765:8765 \
  -p 50051:50051 \
  -v sutra_data:/data \
  samcodesai/sutradb:latest

# Open your browser at:
# 👉 http://localhost:8765/ui
```

**Option B: Python CLI**
```bash
pip install sutradb-core
python3 -m sutradb.server 8765
```

---

### Interactive Workbench Panels

| Panel | Core Features & Capabilities |
| :--- | :--- |
| **⚡ Hybrid Query Lab** | • Real-time Dense Vector + BM25 Lexical search execution.<br>• Interactive Reciprocal Rank Fusion (RRF) balance slider (`0.0` dense-only to `1.0` BM25-only).<br>• Full AST JSON metadata filter expression support (`{"tier": "gold", "price": {"$lte": 100}}`).<br>• Real-time microsecond query latency stopwatch (`⚡ 0.12ms`). |
| **📥 Ingestion & Batch Upsert** | • Single-document manual insertion with raw vector and metadata editors.<br>• Bulk JSON array and newline-delimited JSONL drag-and-drop or copy-paste ingestion zone.<br>• Automatic schema validation and vector dimension verification. |
| **🗂️ Document Explorer** | • Paginated collection document browser (`GET /collections/{name}/documents`).<br>• Real-time Document ID filtering and search.<br>• In-place modal metadata patcher (`PATCH /collections/{name}/documents/{id}/metadata`).<br>• 1-click document deletion with automatic secondary index and BM25 term pruning. |
| **📊 2D Vector Projection (PCA)** | • Zero-dependency in-browser HTML5 Canvas covariance eigenvector decomposition.<br>• Color-coded cluster scatter plot with responsive zoom and pan.<br>• Interactive hover tooltips displaying Document ID, text preview, and metadata. |
| **🛠️ Collection Administration** | • Live collection inventory with document counters, dimensionality, and storage breakdown.<br>• 1-click index builders: **HNSW Graph**, **SQ8 Quantization** (75% RAM savings), **1-Bit BQ** (32x savings), **PQ** (up to 64x savings), and **WAL Compaction**.<br>• Collection drop confirmation modal. |
| **💻 Dynamic Code Generator** | • Automatically synchronizes with your active query, filters, and RRF weights.<br>• Live, syntax-highlighted snippets ready to copy for **Python SDK**, **LangChain**, **cURL REST**, and **Rust gRPC**. |

### 🔒 Zero-Build & Air-Gapped Supply-Chain Guarantee
- **Zero Python Runtime Needed for `/ui`:** Compiled directly into `sutradb-server` via `include_str!("../ui_assets/workbench.html")` using standard HTML5, CSS Grid, and vanilla ES6 (shared by `sutradb/ui.py`).
- **Zero External CDNs:** 100% offline and air-gapped compliant. No external fonts, icons, or JavaScript bundles that could leak telemetry or cause supply-chain poisoning.
- **Unprivileged Runtime:** Packaged inside Docker running strictly under non-root UID `10001:10001`.

---

## 💻 Interactive `sutra>` CLI Shell

Connect directly to an embedded local `.sutra` data folder or a remote `sutradb-server` HTTP bridge (with RBAC Bearer auth support via `--api-key` or `SUTRA_API_KEY`):

```bash
# Local embedded folder (interactive REPL or one-shot -e script)
sutra --path ./sutra_data
sutra --path ./sutra_data -e "SHOW COLLECTIONS; USE kb; STATS;"

# Remote sutradb-server HTTP bridge
sutra --url http://127.0.0.1:8765 --api-key "$SUTRA_API_KEY"
```

Supported commands:
- `SHOW COLLECTIONS` · `USE <collection>` · `CREATE COLLECTION <name> DIM <dim> [METRIC cosine|dot|l2]` · `DROP COLLECTION <name>`
- `STATS` · `GET <doc_id>` · `SEARCH "<query>" [WHERE <json_filter>] [TOP <k>]`
- `BUILD HNSW` · `ENABLE BQ` · `ENABLE SQ8` · `COMPACT` · `SAVE` · `HELP` · `EXIT` / `QUIT`

---

## ⚡ High-Throughput Binary gRPC Server (`sutradb-server`)

SutraDB v4.0 introduces a native, asynchronous **binary gRPC engine** built directly in Rust using `tonic` (HTTP/2) and `prost` (Protocol Buffers). By streaming raw IEEE-754 binary floats directly across network interfaces, SutraDB eliminates the ~3–5ms JSON serialization overhead of traditional REST endpoints, driving query round-trip latency below **0.4ms**.

### Running the Standalone Native Server

```bash
# Build & run high-performance release binary
cargo run --release --bin sutradb-server -- --host 0.0.0.0 --port 50051 --data-dir ./sutra_data

# Or inspect options
sutradb-server --help
```

### Protocol Buffers Contract (`proto/sutra.proto`)

```protobuf
syntax = "proto3";
package sutra;

service SutraService {
  rpc Query(QueryRequest) returns (QueryResponse);
  rpc BatchQuery(BatchQueryRequest) returns (BatchQueryResponse);
  rpc Insert(InsertRequest) returns (InsertResponse);
  rpc Delete(DeleteRequest) returns (DeleteResponse);
  rpc Health(HealthRequest) returns (HealthResponse);
  rpc CreateCollection(CreateCollectionRequest) returns (CreateCollectionResponse);
  rpc DropCollection(DropCollectionRequest) returns (DropCollectionResponse);
  rpc ListCollections(ListCollectionsRequest) returns (ListCollectionsResponse);
  rpc GetStats(CollectionStatsRequest) returns (CollectionStatsResponse);
  rpc BatchDistances(BatchDistanceRequest) returns (BatchDistanceResponse);
}
```

---

## 🌐 REST Microservice Endpoints

- `GET /ui` & `GET /dashboard` - Zero-Build Embedded Developer Workbench
- `GET /ui/stats` - Telemetry metrics for developer workbench
- `GET /health` - Health check & collection registry
- `GET /metrics` - Prometheus metrics exporter
- `GET /collections/{name}/documents` - Paginated document explorer (`limit`, `offset`)
- `GET /collections/{name}/documents/{id}` - Single document retrieval
- `DELETE /collections/{name}/documents/{id}` - Document deletion with index cleanup
- `GET /collections/{name}/sample_vectors` - Sample vectors for 2D visual projection
- `POST /collections/{name}/upsert` - Idempotent upsert
- `PATCH /collections/{name}/documents/{id}/metadata` - In-place metadata patch
- `POST /collections/{name}/hnsw` - Trigger HNSW graph build
- `POST /collections/{name}/pq` - Train & enable Product Quantization (up to 64x RAM reduction)
- `POST /collections/{name}/bq` - Enable 1-Bit Binary Quantization (32x RAM reduction)
- `POST /collections/{name}/sq8` - Enable SQ8 vector quantization
- `POST /collections/{name}/query` - Hybrid, vector, or lexical search

---

## 🚀 Production Deployment (Docker & Kubernetes)

SutraDB is packaged as a supply-chain hardened, multi-stage container image conforming strictly to production security invariants:
- **Unprivileged Execution:** Runs strictly under non-root UID/GID `10001:10001`.
- **Zero Attack Surface:** All compilers, Rust toolchains, and package managers are excluded from the runtime image (`python:3.12-slim`).
- **Dual-Daemon Orchestration:** Native binary gRPC daemon on port `50051` and FastAPI REST / Developer Workbench on port `8765`.
- **Graceful Signal Handling:** Intercepts `SIGTERM` and `SIGINT` to safely flush Write-Ahead Logs and drain active connections without data loss.

### Official Container Images

| Registry | Image Name | Pull Command |
| :--- | :--- | :--- |
| **Docker Hub** | `samcodesai/sutradb` | `docker pull samcodesai/sutradb:latest` *(currently `v5.5.0`; build `Dockerfile.cloud` from source for `v6.3.0`)* |

### 1. Docker Compose (Quickstart)

```bash
# Clone and launch dual daemons (gRPC :50051 & REST :8765) with persistent volume
docker compose up -d

# Verify container status and automated healthcheck
docker compose ps
docker compose logs -f
```

### 2. Standalone Docker Run

```bash
# Run in dual-daemon mode (default with Developer Workbench on :8765)
docker run -d \
  --name sutradb \
  -p 50051:50051 \
  -p 8765:8765 \
  -v sutra_data:/data \
  samcodesai/sutradb:latest

# Run strictly as high-throughput binary gRPC engine
docker run -d \
  --name sutradb-grpc \
  -p 50051:50051 \
  -v sutra_data:/data \
  -e SUTRA_MODE=grpc \
  samcodesai/sutradb:latest

# Run strictly as REST microservice + Developer Workbench
docker run -d \
  --name sutradb-rest \
  -p 8765:8765 \
  -v sutra_data:/data \
  -e SUTRA_MODE=rest \
  samcodesai/sutradb:latest
```

### 3. Kubernetes Deployment (`k8s/`)

Deploy SutraDB as a production StatefulSet with persistent volume claims, automated liveness/readiness probes, and unprivileged security context:

```bash
# Apply with Kustomize
kubectl apply -k k8s/

# Or apply individual manifests
kubectl apply -f k8s/sutradb-namespace.yaml
kubectl apply -f k8s/sutradb-configmap.yaml
kubectl apply -f k8s/sutradb-service.yaml
kubectl apply -f k8s/sutradb-statefulset.yaml

# Check rollout status
kubectl rollout status statefulset/sutradb -n sutradb
```

### 4. Security & TLS (Self-Hosting)

`sutradb-server` serves plain HTTP/gRPC by design (keeping the binary lean with zero native TLS bloat) — matching **SutraDB Cloud** on Render, which terminates HTTPS at the edge while keeping gRPC bound to loopback `127.0.0.1:50051`. Public self-hosted deployments **must** sit behind a TLS-terminating reverse proxy (Caddy, Nginx, Cloudflare, or Render) so `Authorization: Bearer sk_sutra_...` API keys are never transmitted in plaintext.

Pass `--http-bridge-addr 127.0.0.1:8765` (matching `Dockerfile.cloud` and `sutradb/server.py`; `sutradb-server` has no built-in default HTTP bridge port, and gRPC defaults to `:50051`), then front it with a minimal 4-line `Caddyfile`:

```caddyfile
api.example.com {
    reverse_proxy 127.0.0.1:8765
    header -Server
}
```

When a container or host must bind to `0.0.0.0` behind a TLS-terminating reverse proxy (for example `Dockerfile.cloud` on Render), `sutradb-server` logs a startup warning unless you explicitly set `SUTRA_BEHIND_TLS_PROXY=1` (already enabled in `Dockerfile.cloud`).

---

## 🧪 Test Suite

Run native Rust, Python, and Node.js test suites (`400/400` passing):

```bash
# 1. Rust engine, cluster & gRPC integration tests (139 tests)
cargo test --release

# 2. Python test suite (252 tests)
pytest -v

# 3. Node.js N-API & SutraClient test suite (9 tests)
(cd bindings/node && node --test test/sutradb.test.mjs)
```

---

## 📜 License

MIT License. Engineered by [Samarth](https://github.com/Sam-CodesAI).
