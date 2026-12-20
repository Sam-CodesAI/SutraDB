# Reproducible Vector & Agent Memory Benchmarks — SutraDB v6.3.0 vs. ChromaDB vs. Qdrant

## Hardware, Versions & Transport Fairness

- **Timestamp (UTC):** `2026-12-20T01:13:22Z`
- **Host:** `AMD EPYC 7763 64-Core Processor` (`2` vCPUs), `7.76 GiB` RAM, `Linux 6.8.0-1073-azure (x86_64)`
- **SIMD (SutraDB):** `AVX2 / FMA` | **Python:** `3.14.2` | **Seed:** `42`
- **Pinned Packages:** `sutradb-core==6.3.0`, `chromadb==1.5.9`, `qdrant-client==1.20.1`, `numpy==2.5.5`, `psutil==7.2.2`
- **Qdrant Server:** `qdrant/qdrant:v1.20.4` Docker container on `localhost` (`prefer_grpc=True`, keyword payload indexes enabled)
- **Matched HNSW Settings:** Cosine distance, `M=16`, `ef_construction=100`, `ef_search=128`
- **Transport Note:** SutraDB and ChromaDB execute in-process (`Embedded`), while Qdrant runs over `localhost` gRPC (`Client-Server`), which incurs ~0.3–1.0 ms loopback RPC overhead per request vs. embedded calls. Every engine runs in a separate Python subprocess for isolated RSS measurement.

---

## Scale Preset: `quick` (`10,000 × 384d`, Raw FP32 = `14.6 MiB`)

### Workload A — Selective Metadata Filtering (`Unfiltered`, `1%`, `5%`)

Evaluated on `100` timed queries per bucket (`10` warmup queries excluded) against exact brute-force NumPy FP32 ground truth (`top_k=10`).

| Engine & Variant | Transport | Unfiltered P50 / P95 / P99 (ms) | Unfiltered Recall@10 | 1%-Filtered P50 / P95 / P99 (ms) | 1%-Filtered Recall@10 | 5%-Filtered P50 / P95 / P99 (ms) | 5%-Filtered Recall@10 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SutraDB** (HNSW (M=16, ef_c=100, ef_s=128)) | Embedded (In-Process Rust PyO3) | 0.282 / 0.333 / 0.377 | 100.00% | 0.048 / 0.086 / 0.089 | 100.00% | 0.080 / 0.114 / 0.134 | 100.00% |
| **SutraDB** (1-Bit BQ (32x Packed Heap + Mmap FP32)) | Embedded (In-Process Rust PyO3) | 0.352 / 0.397 / 0.418 | 100.00% | 0.049 / 0.069 / 0.088 | 100.00% | 0.082 / 0.118 / 0.157 | 100.00% |
| **ChromaDB** (PersistentClient (HNSW M=16, ef_c=100, ef_s=128)) | Embedded (In-Process Rust/SQLite) | 1.963 / 2.105 / 2.585 | 100.00% | 8.079 / 12.515 / 13.867 | 100.00% | 7.591 / 16.298 / 21.116 | 100.00% |
| **Qdrant** (Docker Server v1.20.4 (HNSW M=16, ef_c=100, ef_s=128)) | Client-Server (Docker localhost gRPC) | 1.299 / 1.394 / 1.459 | 100.00% | 0.931 / 1.005 / 1.161 | 100.00% | 0.991 / 1.041 / 1.180 | 100.00% |

### Workload B — Agent Memory Hybrid Retrieval (`Exact Tokens + Semantic`)

Evaluated on `1,000` clustered agent memories (`384d`, `50` natural-language queries with exact identifiers such as `sk-stg-0041`, error codes, and release tags; `5` warmup excluded).

| Engine | Mode | Transport | Hit@1 | Recall@5 | P50 (ms) | P95 (ms) | Notes |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **SutraDB** | Native Hybrid (BM25 + Vector RRF, alpha=0.25) | Embedded (In-Process Rust PyO3) | 100.0% | 100.0% | 0.212 | 0.250 | Native BM25 + RRF k=60 (exact-ID tuned alpha=0.25) |
| **SutraDB** | Native Hybrid (BM25 + Vector RRF, 1.0/1.0) | Embedded (In-Process Rust PyO3) | 88.0% | 100.0% | 0.210 | 0.261 | Native BM25 + RRF k=60 (equal default weights) |
| **SutraDB** | Dense-Only (HNSW) | Embedded (In-Process Rust PyO3) | 4.0% | 58.0% | 0.133 | 0.149 | Dense HNSW ablation (hybrid=False) |
| **ChromaDB** | Dense-Only (Default HNSW) | Embedded (PersistentClient) | 4.0% | 58.0% | 1.605 | 1.744 | Standard dense vector search (no built-in BM25 RRF fusion) |
| **Qdrant** | Dense-Only (Default HNSW) | Client-Server (Docker localhost gRPC) | 4.0% | 58.0% | 0.904 | 2.166 | Dense baseline; sparse/BM25 requires client-side SPLADE/FastEmbed vectors |

### Workload C — Memory Footprint, Disk Size & Cold Restart

| Engine & Variant | Ingest+Build (s) | Steady / Peak RSS (MiB) | Server Container RSS (MiB) | Disk Size (MiB) | Cold Open + 1st Query (ms) | Cold RSS (MiB) | Cold Parity |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | :---: |
| **SutraDB** (HNSW (M=16, ef_c=100, ef_s=128)) | 2.41 | 114.8 MiB steady (130.1 MiB peak) | n/a (embedded) | 19.6 | 13.3 (11.5 + 1.9) | 78.8 | PASS (exact) |
| **SutraDB** (1-Bit BQ (32x Packed Heap + Mmap FP32)) | 0.41 | 15.1 MiB heap BQ + mmap FP32 (114.9 MiB steady / 130.4 MiB peak) | n/a (embedded) | 18.8 | 11.3 (9.6 + 1.7) | 77.2 | PASS (exact) |
| **ChromaDB** (PersistentClient (HNSW M=16, ef_c=100, ef_s=128)) | 5.89 | 192.6 MiB steady (202.8 MiB peak) | n/a (embedded) | 28.0 | 145.8 (111.1 + 34.7) | 129.8 | PASS (exact) |
| **Qdrant** (Docker Server v1.20.4 (HNSW M=16, ef_c=100, ef_s=128)) | 4.34 | 95.3 MiB server + 127.6 MiB client | 95.3 (cold: 144.7) | 361.0 | 740.8 (725.5 + 15.4) | 112.8 | PASS (exact) |

---

## Scale Preset: `full` (`50,000 × 768d`, Raw FP32 = `146.5 MiB`)

### Workload A — Selective Metadata Filtering (`Unfiltered`, `1%`, `5%`)

Evaluated on `100` timed queries per bucket (`10` warmup queries excluded) against exact brute-force NumPy FP32 ground truth (`top_k=10`).

| Engine & Variant | Transport | Unfiltered P50 / P95 / P99 (ms) | Unfiltered Recall@10 | 1%-Filtered P50 / P95 / P99 (ms) | 1%-Filtered Recall@10 | 5%-Filtered P50 / P95 / P99 (ms) | 5%-Filtered Recall@10 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SutraDB** (HNSW (M=16, ef_c=100, ef_s=128)) | Embedded (In-Process Rust PyO3) | 0.418 / 0.586 / 0.635 | 100.00% | 0.197 / 0.227 / 0.568 | 100.00% | 0.372 / 0.407 / 0.428 | 100.00% |
| **SutraDB** (1-Bit BQ (32x Packed Heap + Mmap FP32)) | Embedded (In-Process Rust PyO3) | 1.239 / 1.965 / 3.320 | 99.70% | 0.187 / 0.213 / 0.228 | 100.00% | 0.367 / 0.405 / 0.441 | 92.90% |
| **ChromaDB** (PersistentClient (HNSW M=16, ef_c=100, ef_s=128)) | Embedded (In-Process Rust/SQLite) | 2.046 / 2.176 / 2.237 | 100.00% | 32.204 / 34.441 / 36.096 | 99.60% | 29.655 / 31.608 / 34.376 | 99.80% |
| **Qdrant** (Docker Server v1.20.4 (HNSW M=16, ef_c=100, ef_s=128)) | Client-Server (Docker localhost gRPC) | 1.292 / 1.466 / 1.634 | 100.00% | 1.221 / 1.937 / 2.795 | 100.00% | 1.469 / 2.197 / 3.131 | 100.00% |

### Workload B — Agent Memory Hybrid Retrieval (`Exact Tokens + Semantic`)

Evaluated on `2,500` clustered agent memories (`384d`, `50` natural-language queries with exact identifiers such as `sk-stg-0041`, error codes, and release tags; `5` warmup excluded).

| Engine | Mode | Transport | Hit@1 | Recall@5 | P50 (ms) | P95 (ms) | Notes |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **SutraDB** | Native Hybrid (BM25 + Vector RRF, alpha=0.25) | Embedded (In-Process Rust PyO3) | 100.0% | 100.0% | 0.356 | 0.413 | Native BM25 + RRF k=60 (exact-ID tuned alpha=0.25) |
| **SutraDB** | Native Hybrid (BM25 + Vector RRF, 1.0/1.0) | Embedded (In-Process Rust PyO3) | 98.0% | 100.0% | 0.327 | 0.376 | Native BM25 + RRF k=60 (equal default weights) |
| **SutraDB** | Dense-Only (HNSW) | Embedded (In-Process Rust PyO3) | 20.0% | 48.0% | 0.226 | 0.267 | Dense HNSW ablation (hybrid=False) |
| **ChromaDB** | Dense-Only (Default HNSW) | Embedded (PersistentClient) | 20.0% | 48.0% | 1.650 | 1.808 | Standard dense vector search (no built-in BM25 RRF fusion) |
| **Qdrant** | Dense-Only (Default HNSW) | Client-Server (Docker localhost gRPC) | 20.0% | 48.0% | 0.973 | 1.069 | Dense baseline; sparse/BM25 requires client-side SPLADE/FastEmbed vectors |

### Workload C — Memory Footprint, Disk Size & Cold Restart

| Engine & Variant | Ingest+Build (s) | Steady / Peak RSS (MiB) | Server Container RSS (MiB) | Disk Size (MiB) | Cold Open + 1st Query (ms) | Cold RSS (MiB) | Cold Parity |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | :---: |
| **SutraDB** (HNSW (M=16, ef_c=100, ef_s=128)) | 23.18 | 457.5 MiB steady (631.4 MiB peak) | n/a (embedded) | 171.2 | 55.5 (51.6 + 3.8) | 194.5 | PASS (exact) |
| **SutraDB** (1-Bit BQ (32x Packed Heap + Mmap FP32)) | 2.69 | 4.6 MiB heap BQ + mmap FP32 (440.9 MiB steady / 602.7 MiB peak) | n/a (embedded) | 169.6 | 49.4 (45.7 + 3.8) | 142.4 | PASS (exact) |
| **ChromaDB** (PersistentClient (HNSW M=16, ef_c=100, ef_s=128)) | 42.88 | 358.9 MiB steady (525.7 MiB peak) | n/a (embedded) | 199.1 | 321.2 (100.0 + 221.2) | 279.8 | PASS (exact) |
| **Qdrant** (Docker Server v1.20.4 (HNSW M=16, ef_c=100, ef_s=128)) | 30.38 | 174.7 MiB server + 118.8 MiB client | 174.7 (cold: 255.9) | 529.6 | 914.2 (898.7 + 15.5) | 113.1 | PASS (exact) |

