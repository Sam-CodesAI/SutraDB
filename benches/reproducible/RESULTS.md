# Reproducible Vector & Agent Memory Benchmarks — SutraDB v6.2.0 vs. ChromaDB vs. Qdrant

## Hardware, Versions & Transport Fairness

- **Timestamp (UTC):** `2026-12-18T11:44:02Z`
- **Host:** `AMD EPYC 7763 64-Core Processor` (`2` vCPUs), `7.76 GiB` RAM, `Linux 6.8.0-1073-azure (x86_64)`
- **SIMD (SutraDB):** `AVX2 / FMA` | **Python:** `3.14.2` | **Seed:** `42`
- **Pinned Packages:** `sutradb-core==6.2.0`, `chromadb==1.5.9`, `qdrant-client==1.20.1`, `numpy==2.5.5`, `psutil==7.2.2`
- **Qdrant Server:** `qdrant/qdrant:v1.20.4` Docker container on `localhost` (`prefer_grpc=True`, keyword payload indexes enabled)
- **Matched HNSW Settings:** Cosine distance, `M=16`, `ef_construction=100`, `ef_search=128`
- **Transport Note:** SutraDB and ChromaDB execute in-process (`Embedded`), while Qdrant runs over `localhost` gRPC (`Client-Server`), which incurs ~0.3–1.0 ms loopback RPC overhead per request vs. embedded calls. Every engine runs in a separate Python subprocess for isolated RSS measurement.

---

## Scale Preset: `quick` (`10,000 × 384d`, Raw FP32 = `14.6 MiB`)

### Workload A — Selective Metadata Filtering (`Unfiltered`, `1%`, `5%`)

Evaluated on `100` timed queries per bucket (`10` warmup queries excluded) against exact brute-force NumPy FP32 ground truth (`top_k=10`).

| Engine & Variant | Transport | Unfiltered P50 / P95 / P99 (ms) | Unfiltered Recall@10 | 1%-Filtered P50 / P95 / P99 (ms) | 1%-Filtered Recall@10 | 5%-Filtered P50 / P95 / P99 (ms) | 5%-Filtered Recall@10 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SutraDB** (HNSW (M=16, ef_c=100, ef_s=128)) | Embedded (In-Process Rust PyO3) | 0.234 / 0.268 / 0.291 | 100.00% | 0.041 / 0.051 / 0.073 | 100.00% | 0.076 / 0.124 / 0.132 | 100.00% |
| **SutraDB** (1-Bit BQ (32x Packed Heap + Mmap FP32)) | Embedded (In-Process Rust PyO3) | 0.327 / 0.362 / 0.438 | 100.00% | 0.042 / 0.047 / 0.063 | 100.00% | 0.077 / 0.113 / 0.127 | 100.00% |
| **ChromaDB** (PersistentClient (HNSW M=16, ef_c=100, ef_s=128)) | Embedded (In-Process Rust/SQLite) | 1.835 / 1.912 / 2.368 | 100.00% | 6.550 / 7.181 / 8.447 | 100.00% | 6.340 / 7.027 / 10.535 | 100.00% |
| **Qdrant** (Docker Server v1.20.4 (HNSW M=16, ef_c=100, ef_s=128)) | Client-Server (Docker localhost gRPC) | 1.240 / 1.336 / 1.440 | 100.00% | 0.912 / 0.984 / 1.297 | 100.00% | 0.967 / 1.008 / 1.036 | 100.00% |

### Workload B — Agent Memory Hybrid Retrieval (`Exact Tokens + Semantic`)

Evaluated on `1,000` clustered agent memories (`384d`, `50` natural-language queries with exact identifiers such as `sk-stg-0041`, error codes, and release tags; `5` warmup excluded).

| Engine | Mode | Transport | Hit@1 | Recall@5 | P50 (ms) | P95 (ms) | Notes |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **SutraDB** | Native Hybrid (BM25 + Vector RRF, alpha=0.25) | Embedded (In-Process Rust PyO3) | 100.0% | 100.0% | 0.237 | 0.283 | Native BM25 + RRF k=60 (exact-ID tuned alpha=0.25) |
| **SutraDB** | Native Hybrid (BM25 + Vector RRF, 1.0/1.0) | Embedded (In-Process Rust PyO3) | 88.0% | 100.0% | 0.197 | 0.230 | Native BM25 + RRF k=60 (equal default weights) |
| **SutraDB** | Dense-Only (HNSW) | Embedded (In-Process Rust PyO3) | 4.0% | 58.0% | 0.134 | 0.152 | Dense HNSW ablation (hybrid=False) |
| **ChromaDB** | Dense-Only (Default HNSW) | Embedded (PersistentClient) | 4.0% | 58.0% | 1.507 | 1.563 | Standard dense vector search (no built-in BM25 RRF fusion) |
| **Qdrant** | Dense-Only (Default HNSW) | Client-Server (Docker localhost gRPC) | 4.0% | 58.0% | 0.874 | 0.991 | Dense baseline; sparse/BM25 requires client-side SPLADE/FastEmbed vectors |

### Workload C — Memory Footprint, Disk Size & Cold Restart

| Engine & Variant | Ingest+Build (s) | Steady / Peak RSS (MiB) | Server Container RSS (MiB) | Disk Size (MiB) | Cold Open + 1st Query (ms) | Cold RSS (MiB) | Cold Parity |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | :---: |
| **SutraDB** (HNSW (M=16, ef_c=100, ef_s=128)) | 2.19 | 115.7 MiB steady (130.0 MiB peak) | n/a (embedded) | 19.6 | 13.0 (11.4 + 1.6) | 78.9 | PASS (exact) |
| **SutraDB** (1-Bit BQ (32x Packed Heap + Mmap FP32)) | 0.39 | 15.1 MiB heap BQ + mmap FP32 (113.6 MiB steady / 130.0 MiB peak) | n/a (embedded) | 18.8 | 11.1 (9.5 + 1.7) | 77.2 | PASS (exact) |
| **ChromaDB** (PersistentClient (HNSW M=16, ef_c=100, ef_s=128)) | 5.34 | 182.7 MiB steady (197.1 MiB peak) | n/a (embedded) | 28.0 | 129.7 (97.6 + 32.1) | 129.5 | PASS (exact) |
| **Qdrant** (Docker Server v1.20.4 (HNSW M=16, ef_c=100, ef_s=128)) | 4.42 | 94.5 MiB server + 131.1 MiB client | 94.5 (cold: 148.4) | 361.0 | 732.9 (712.5 + 20.4) | 113.1 | PASS (exact) |

---

## Scale Preset: `full` (`50,000 × 768d`, Raw FP32 = `146.5 MiB`)

### Workload A — Selective Metadata Filtering (`Unfiltered`, `1%`, `5%`)

Evaluated on `100` timed queries per bucket (`10` warmup queries excluded) against exact brute-force NumPy FP32 ground truth (`top_k=10`).

| Engine & Variant | Transport | Unfiltered P50 / P95 / P99 (ms) | Unfiltered Recall@10 | 1%-Filtered P50 / P95 / P99 (ms) | 1%-Filtered Recall@10 | 5%-Filtered P50 / P95 / P99 (ms) | 5%-Filtered Recall@10 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SutraDB** (HNSW (M=16, ef_c=100, ef_s=128)) | Embedded (In-Process Rust PyO3) | 0.420 / 0.594 / 0.640 | 100.00% | 0.184 / 0.211 / 0.239 | 100.00% | 23.496 / 24.453 / 25.820 | 100.00% |
| **SutraDB** (1-Bit BQ (32x Packed Heap + Mmap FP32)) | Embedded (In-Process Rust PyO3) | 1.224 / 1.502 / 1.701 | 99.70% | 0.184 / 0.214 / 0.227 | 100.00% | 1.103 / 1.144 / 1.545 | 92.90% |
| **ChromaDB** (PersistentClient (HNSW M=16, ef_c=100, ef_s=128)) | Embedded (In-Process Rust/SQLite) | 1.984 / 2.119 / 2.209 | 100.00% | 31.990 / 37.956 / 54.369 | 99.60% | 29.720 / 38.072 / 39.908 | 99.80% |
| **Qdrant** (Docker Server v1.20.4 (HNSW M=16, ef_c=100, ef_s=128)) | Client-Server (Docker localhost gRPC) | 1.259 / 2.226 / 3.657 | 100.00% | 1.011 / 1.153 / 1.290 | 100.00% | 1.322 / 1.480 / 1.582 | 100.00% |

### Workload B — Agent Memory Hybrid Retrieval (`Exact Tokens + Semantic`)

Evaluated on `2,500` clustered agent memories (`384d`, `50` natural-language queries with exact identifiers such as `sk-stg-0041`, error codes, and release tags; `5` warmup excluded).

| Engine | Mode | Transport | Hit@1 | Recall@5 | P50 (ms) | P95 (ms) | Notes |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **SutraDB** | Native Hybrid (BM25 + Vector RRF, alpha=0.25) | Embedded (In-Process Rust PyO3) | 100.0% | 100.0% | 0.360 | 0.482 | Native BM25 + RRF k=60 (exact-ID tuned alpha=0.25) |
| **SutraDB** | Native Hybrid (BM25 + Vector RRF, 1.0/1.0) | Embedded (In-Process Rust PyO3) | 98.0% | 100.0% | 0.328 | 0.355 | Native BM25 + RRF k=60 (equal default weights) |
| **SutraDB** | Dense-Only (HNSW) | Embedded (In-Process Rust PyO3) | 20.0% | 48.0% | 0.171 | 0.237 | Dense HNSW ablation (hybrid=False) |
| **ChromaDB** | Dense-Only (Default HNSW) | Embedded (PersistentClient) | 20.0% | 48.0% | 1.625 | 1.716 | Standard dense vector search (no built-in BM25 RRF fusion) |
| **Qdrant** | Dense-Only (Default HNSW) | Client-Server (Docker localhost gRPC) | 20.0% | 48.0% | 0.946 | 1.010 | Dense baseline; sparse/BM25 requires client-side SPLADE/FastEmbed vectors |

### Workload C — Memory Footprint, Disk Size & Cold Restart

| Engine & Variant | Ingest+Build (s) | Steady / Peak RSS (MiB) | Server Container RSS (MiB) | Disk Size (MiB) | Cold Open + 1st Query (ms) | Cold RSS (MiB) | Cold Parity |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | :---: |
| **SutraDB** (HNSW (M=16, ef_c=100, ef_s=128)) | 21.93 | 457.5 MiB steady (631.3 MiB peak) | n/a (embedded) | 171.2 | 92.5 (84.5 + 7.9) | 196.6 | PASS (exact) |
| **SutraDB** (1-Bit BQ (32x Packed Heap + Mmap FP32)) | 2.74 | 4.6 MiB heap BQ + mmap FP32 (457.2 MiB steady / 600.1 MiB peak) | n/a (embedded) | 169.6 | 42.3 (38.6 + 3.6) | 142.7 | PASS (exact) |
| **ChromaDB** (PersistentClient (HNSW M=16, ef_c=100, ef_s=128)) | 41.86 | 358.6 MiB steady (525.6 MiB peak) | n/a (embedded) | 199.1 | 306.0 (97.6 + 208.4) | 279.5 | PASS (exact) |
| **Qdrant** (Docker Server v1.20.4 (HNSW M=16, ef_c=100, ef_s=128)) | 32.19 | 130.1 MiB server + 120.6 MiB client | 130.1 (cold: 287.2) | 529.6 | 896.4 (882.2 + 14.2) | 113.3 | PASS (exact) |

