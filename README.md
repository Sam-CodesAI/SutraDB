<div align="center">

# SutraDB (`v6.4.0`)

**Persistent memory and hybrid retrieval for AI applications.**

Embedded Rust engine (Python · Node.js · Rust · MCP) with exact parity to [SutraDB Cloud](https://sutradb-cloud.vercel.app) — zero Docker required.

[![GitHub Release](https://img.shields.io/github/v/release/Sam-CodesAI/SutraDB?style=flat&logo=github&color=64D8E8)](https://github.com/Sam-CodesAI/SutraDB/releases/tag/v6.4.0)
[![PyPI](https://img.shields.io/pypi/v/sutradb-core.svg?style=flat&logo=pypi&color=3776AB)](https://pypi.org/project/sutradb-core/)
[![npm sutradb-core](https://img.shields.io/npm/v/sutradb-core.svg?style=flat&logo=npm&color=CB3837)](https://www.npmjs.com/package/sutradb-core)
[![npm sutradb-mcp](https://img.shields.io/npm/v/sutradb-mcp.svg?style=flat&logo=npm&label=sutradb-mcp&color=CB3837)](https://www.npmjs.com/package/sutradb-mcp)
[![crates.io](https://img.shields.io/crates/v/sutradb-core.svg?style=flat&logo=rust&color=F2B766)](https://crates.io/crates/sutradb-core)
[![Glama MCP Score](https://glama.ai/mcp/servers/Sam-CodesAI/SutraDB/badges/score.svg)](https://glama.ai/mcp/servers/Sam-CodesAI/SutraDB)
[![Docker Pulls](https://img.shields.io/docker/pulls/samcodesai/sutradb.svg?style=flat&logo=docker&logoColor=white&color=2496ED)](https://hub.docker.com/r/samcodesai/sutradb)
[![License: MIT](https://img.shields.io/badge/License-MIT-42D69A.svg?style=flat)](https://github.com/Sam-CodesAI/SutraDB/blob/main/LICENSE)

[Docs](https://sutradb-cloud.vercel.app/docs) · [Live Playground](https://sutradb-playground.onrender.com) · [SutraDB Cloud](https://sutradb-cloud.vercel.app) · [Benchmarks](https://github.com/Sam-CodesAI/SutraDB/blob/main/benches/reproducible/RESULTS.md) · [MCP Server](https://github.com/Sam-CodesAI/SutraDB/tree/main/packages/sutradb-mcp)

<br />

<img src="https://raw.githubusercontent.com/Sam-CodesAI/SutraDB/main/assets/readme/sutradb-memory-lifecycle.gif" alt="SutraDB v6.4.0 agent memory lifecycle: remember, correct with logical-key superseding, and hybrid recall" width="880" />

</div>

---

## Why SutraDB Exists

Most vector databases were built for static document chunks, not living AI agents.

1. **Cosine similarity alone misses exact identifiers.** Error codes (`ERR_TIMEOUT_504`), API key prefixes (`sk-stg-0041`), file paths, and symbol names get washed out in dense embeddings. SutraDB fuses **Dense Vector + BM25 + Sparse/ColBERT** with **Time-Decay Reciprocal Rank Fusion (RRF)** natively in Rust — hitting **`100.0%` Hit@1** on exact-ID agent queries where dense-only baselines score **`20.0%`**.
2. **Append-only memory rots over long sessions.** When a user rotates a key or changes a preference, stale vectors keep surfacing. SutraDB adds **Logical-Key Superseding** (`supersedes_id` / `logical_key`) to tombstone superseded facts immediately (non-atomic upsert-then-tombstone) and **Native TTL** (`ttl_secs` / `expires_at`) filtered at query time and reclaimed during LSM compaction.
3. **Operational overhead kills local-first workflows.** SutraDB embeds directly inside Python, Node.js, Rust, or `npx -y sutradb-mcp` at **$0** with durable `SWB2` WAL + mmap LSM segments — and switches cleanly to multi-tenant **SutraDB Cloud** (`SUTRA_URL` + `SUTRA_API_KEY`) with identical API semantics.

---

## Verified `v6.3.0` Benchmarks

Measured in **isolated subprocesses** on `50,000 × 768d` (`Cosine`, `M=16`, `ef_construction=100`, `ef_search=128`, `seed=42`) at commit `1c3ce55` (`2026-12-20T15:52:49Z`). Host: 2-vCPU `AMD EPYC 7763` (`AVX2 / FMA`), `7.76 GiB` RAM, `Linux 6.8.0-1073-azure (x86_64)`, Python `3.14.2`.

> **Transport Fairness:** `sutradb-core==6.3.0` and `chromadb==1.5.9` execute **in-process (`Embedded`)**, while `qdrant/qdrant:v1.20.4` (`qdrant-client==1.20.1`) runs in a real **Docker container on `localhost` gRPC** (~0.3–1.0 ms loopback RPC overhead per call). Full raw data & `quick` (`10K × 384d`) results: [`benches/reproducible/RESULTS.md`](https://github.com/Sam-CodesAI/SutraDB/blob/main/benches/reproducible/RESULTS.md).

<p align="center">
  <img src="https://raw.githubusercontent.com/Sam-CodesAI/SutraDB/main/assets/readme/bench-filtered-latency.png" alt="Filtered vector search P50 latency at 50K x 768d: SutraDB v6.3.0 vs Qdrant v1.20.4 vs v6.2.0 baseline vs ChromaDB 1.5.9" width="900" />
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/Sam-CodesAI/SutraDB/main/assets/readme/bench-hybrid-and-cold.png" alt="Hybrid agent memory accuracy Hit@1 and Recall@5 plus cold open plus first query latency" width="900" />
</p>

### Summary — `50,000 × 768d` (Workloads A & C)

| Engine & Variant | Transport | Unfiltered P50 (R@10) | 1%-Filtered P50 (R@10) | 5%-Filtered P50 (R@10) | Ingest+Build | Cold Open + 1st Query | Disk | Steady RSS / Heap |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **SutraDB `v6.3.0`** FP32 HNSW | Embedded (Rust PyO3) | **0.379 ms** (100.00%) | **0.181 ms** (100.00%) | **0.377 ms** (100.00%) | 21.94 s | 53.3 ms | 171.2 MiB | 457.3 MiB steady |
| **SutraDB `v6.3.0`** 1-Bit BQ | Embedded (Rust PyO3) | 1.213 ms (99.70%) | **0.175 ms** (100.00%) | **0.353 ms** (92.90%) | **2.67 s** | **42.7 ms** | **169.6 MiB** | **4.6 MiB** heap BQ + mmap FP32 |
| **ChromaDB `1.5.9`** Persistent | Embedded (Rust/SQLite) | 1.935 ms (100.00%) | 31.295 ms (99.60%) | 29.040 ms (99.80%) | 40.06 s | 312.6 ms | 199.1 MiB | 370.3 MiB steady |
| **Qdrant `v1.20.4`** Docker | Localhost gRPC | 1.195 ms (100.00%) | 0.968 ms (100.00%) | 1.266 ms (100.00%) | 33.66 s | 881.8 ms | 529.6 MiB | 120.2 MiB srv + 118.5 MiB cli |

*On 5%-filtered FP32 HNSW (`2,500` matching docs), `v6.3.0` (`0.377 ms`) is **62.3× faster** than the `v6.2.0` baseline (`23.496 ms`, commit `ec667dc`) at identical `100.00%` Recall@10.*

### Agent Memory Hybrid Retrieval — `2,500 × 384d` (Workload B)

| Engine & Mode | Hit@1 | Recall@5 | P50 (ms) | P95 (ms) |
| :--- | ---: | ---: | ---: | ---: |
| **SutraDB `v6.3.0`** Native Hybrid (BM25 + Vector RRF, `alpha=0.25`) | **100.0%** | **100.0%** | 0.339 | 0.378 |
| **SutraDB `v6.3.0`** Native Hybrid (BM25 + Vector RRF, `1.0/1.0`) | **98.0%** | **100.0%** | 0.315 | 0.346 |
| **SutraDB `v6.3.0`** Dense-Only (HNSW ablation) | 20.0% | 48.0% | 0.218 | 0.262 |
| **ChromaDB `1.5.9`** Dense-Only (Default HNSW) | 20.0% | 48.0% | 1.611 | 1.757 |
| **Qdrant `v1.20.4`** Dense-Only (Default HNSW, Docker gRPC) | 20.0% | 48.0% | 0.947 | 1.087 |

### Reproduce in One Command

```bash
python3 benches/reproducible/run_benchmarks.py --scale both
```

---

## 1-Line Quickstarts

### MCP Server — Claude Desktop, Cursor & Windsurf (`sutradb-mcp@0.3.0`)

Runs locally at **$0** over `stdio` (zero API keys required). Tools: `remember`, `recall`, `list_memories`, `get_memory`, `correct`, `forget`, `memory_status`.

```bash
npx -y sutradb-mcp
```

```json
{
  "mcpServers": {
    "sutradb-memory": {
      "command": "npx",
      "args": ["-y", "sutradb-mcp"],
      "env": {
        "SUTRA_URL": "https://sutradb.onrender.com",
        "SUTRA_API_KEY": "sk_sutra_your_key",
        "SUTRA_NAMESPACE": "your_workspace",
        "SUTRA_COLLECTION": "agent_memory"
      }
    }
  }
}
```

Omit `SUTRA_URL` / `SUTRA_API_KEY` for local embedded persistence in `~/.sutradb/mcp-memory`. Full package docs: [`packages/sutradb-mcp`](https://github.com/Sam-CodesAI/SutraDB/tree/main/packages/sutradb-mcp) · Starter examples: [`examples/agent-memory-starter`](https://github.com/Sam-CodesAI/SutraDB/tree/main/examples/agent-memory-starter).

### Python (`sutradb-core==6.4.0`)

```bash
pip install sutradb-core==6.4.0
```

```python
from sutradb import SutraDB, Embedder

embedder = Embedder()  # auto: Gemini -> OpenAI -> $0 local deterministic fallback
db = SutraDB(persist_directory="./sutra_data")
col = db.get_or_create_collection("agent_memory", dimension=384)
col.upsert([
    {"id": "m1", "vector": embedder.embed("Staging key is sk-stg-0041"), "text": "Staging key is sk-stg-0041", "logical_key": "stg_key", "ttl_secs": 86400},
])
hits = col.query(vector=embedder.embed("staging API key"), text="sk-stg-0041", top_k=3)
```

### Node.js / TypeScript (`sutradb-core@6.4.0`)

```bash
npm i sutradb-core@6.4.0
```

```ts
import { SutraDB, SutraClient, createEmbedder } from "sutradb-core";

const embedder = createEmbedder();
const db = new SutraDB("./sutra_data");
const col = db.createCollection("agent_memory", 384, { metric: "cosine" });
const vec = new Float32Array(await embedder.embed("Staging key is sk-stg-0041"));
col.insertBatch(vec, ["m1"], ["Staging key is sk-stg-0041"], [{ tier: "prod" }]);
console.log(col.query({ vector: vec, text: "sk-stg-0041", topK: 3 }));

// Switch to SutraDB Cloud with zero engine changes:
const cloud = new SutraClient({ baseUrl: "https://sutradb.onrender.com", apiKey: process.env.SUTRA_API_KEY });
```

### Rust (`sutradb-core = "6.4.0"`)

```bash
cargo add sutradb-core --no-default-features
# Or install the standalone server binary (no libpython required):
cargo install sutradb-core --no-default-features
```

### SutraDB Cloud

Provision an isolated multi-tenant workspace, mint short-lived per-agent keys (`agent_id` + `expires_in_secs`), run live Query Lab checks, and copy pre-filled MCP configs at **[sutradb-cloud.vercel.app](https://sutradb-cloud.vercel.app)**.

---

## Architecture Overview

```mermaid
flowchart LR
    C["Client / SDK / MCP<br/>(Python · Node · Rust · HTTP · gRPC)"]
    A["Auth & Tenant Isolation<br/>(SHA-256 RBAC · Rate/Doc Quotas)"]
    F["Metadata Filter & TTL<br/>(RoaringBitmap · expires_at)"]
    V["Dense Vector Engine<br/>(FP32 / SQ8 / 1-Bit BQ HNSW + PQ ADC)"]
    B["Lexical & Sparse<br/>(BM25 · WAND · ColBERT MaxSim)"]
    R["Time-Decay RRF<br/>(Exact-ID + Semantic + Recency)"]
    S["SWB2 WAL + LSM Segments<br/>(CRC32 Tombstones · Mmap)"]
    O["Object Storage Sync<br/>(Cloudflare R2 / Backblaze B2)"]

    C --> A --> F
    A --> V
    A --> B
    F --> R
    V --> R
    B --> R
    R --> S --> O
```

- **Storage & Durability:** Multi-segment LSM (`MANIFEST.json` v6, immutable mmap segments, rotated `SWB2` LSN WAL, versioned CRC32 tombstones) with non-blocking background compaction and optional R2/B2 sync (`--features cloud-r2`, auto-restoring `__meta/keys.json` on startup when `SUTRA_R2_AUTO_RESTORE=true`).
- **Multi-Tenancy:** Pin-counted LRU `CollectionPool` with OS `flock` directory guards, fail-closed hashed API keys, per-tenant namespace prefix enforcement, and Prometheus `/metrics`.
- **Integrations:** Official LangChain (`SutraDBVectorStore`), LlamaIndex (`SutraDBLlamaIndexVectorStore`), zero-build embedded Developer Workbench (`/ui`), and interactive `sutra>` CLI shell.
- **Clustering Note:** Multi-node Raft consensus (`src/cluster/raft.rs`) is experimental; production deployments should run single-node embedded or single-VPS `sutradb-server` backed by R2/B2 object storage sync.

---

## Self-Hosting, Security & TLS

`sutradb-server` serves plain HTTP/gRPC by design (keeping the binary lean with zero native TLS bloat) — matching SutraDB Cloud on Render, which terminates HTTPS at the edge while keeping gRPC bound to `127.0.0.1:50051`. Public self-hosted deployments **must** sit behind a TLS-terminating reverse proxy so `Authorization: Bearer sk_sutra_...` keys are never sent in plaintext.

Start `sutradb-server` with `--http-bridge-addr 127.0.0.1:8765`, then place Caddy in front:

```caddyfile
api.example.com {
    reverse_proxy 127.0.0.1:8765
    header -Server
}
```

When binding to `0.0.0.0` behind an edge proxy (such as `Dockerfile.cloud` on Render), set `SUTRA_BEHIND_TLS_PROXY=1` to silence the non-loopback plaintext startup warning.

- **Node / MCP Container Base Image:** `sutradb-core` Node N-API prebuilds target glibc (`linux-*-gnu`). Always use **`node:22-slim`** — never `node:22-alpine` (`musl`) — when containerizing `sutradb-mcp`.
- **Full Documentation:** [https://sutradb-cloud.vercel.app/docs](https://sutradb-cloud.vercel.app/docs)
- **Docker Hub Note:** `samcodesai/sutradb:latest` currently serves an older snapshot (`v5.5.0`); build [`Dockerfile.cloud`](https://github.com/Sam-CodesAI/SutraDB/blob/main/Dockerfile.cloud) from source for `v6.4.0` + `cloud-r2`.

---

## Historical Baselines & Stress Proofs

Preserved verbatim for longitudinal comparison against older releases (superseded by `v6.3.0` above for current performance):

<details>
<summary><strong>Historical v6.0.1 Scale Proof (250K × 768d) &amp; Chaos Verification</strong></summary>

| Scenario (v6.0.1 Historical) | Result | Key Metrics |
| :--- | :---: | :--- |
| `250,000 × 768d` 1-Bit BQ-HNSW + 5-Segment LSM | **PASS** | `22.89 MiB` quantized heap, `2.548 ms` unfiltered P50, `193.42 ms` cold LSM restart, `99.80%` R@10 |
| 32-Client Concurrent Storm (`20s`) | **PASS** | `3,204 ops` (`160.2 ops/s`), `0` panics, `0` HTTP 500s |
| 3× OS `SIGKILL` (`kill -9`) WAL Recovery | **PASS** | `744 / 744` acked docs recovered (`100%` durability) |
| 10,000-Query PyO3 Memory-Leak Soak | **PASS** | `+0.00 MiB` RSS delta (`222.16 MiB` → `222.16 MiB`) |
| Adversarial Fuzz & Security Gauntlet | **PASS** | `30 / 30` probes cleanly rejected/contained |

</details>

<details>
<summary><strong>Historical v5.6.0 vs. ChromaDB 1.5.9 (100K × 768d)</strong></summary>

See [`benches/CHROMA_COMPARISON.md`](https://github.com/Sam-CodesAI/SutraDB/blob/main/benches/CHROMA_COMPARISON.md) — SutraDB `v5.6.0` HNSW: `41.71 s` build, `0.398 ms` unfiltered P50, `0.183 ms` 1%-filtered P50, `96.6 ms` cold restart (vs. ChromaDB `1.5.9`: `77.80 s`, `1.961 ms`, `48.018 ms`, `511.7 ms`).

</details>

---

## License

MIT License — built by [Samarth](https://github.com/Sam-CodesAI).
