# Reproducible Vector & Agent Memory Benchmarks — SutraDB v6.3.0 vs. ChromaDB vs. Qdrant

## Hardware, Versions & Transport Fairness

- **Timestamp (UTC):** `2026-12-20T15:52:49Z` | **Commit:** `1c3ce55`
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
| **SutraDB** (HNSW (M=16, ef_c=100, ef_s=128)) | Embedded (In-Process Rust PyO3) | 0.221 / 0.335 / 0.423 | 100.00% | 0.046 / 0.058 / 0.067 | 100.00% | 0.079 / 0.113 / 0.118 | 100.00% |
| **SutraDB** (1-Bit BQ (32x Packed Heap + Mmap FP32)) | Embedded (In-Process Rust PyO3) | 0.355 / 0.399 / 0.416 | 100.00% | 0.046 / 0.058 / 0.068 | 100.00% | 0.081 / 0.103 / 0.106 | 100.00% |
| **ChromaDB** (PersistentClient (HNSW M=16, ef_c=100, ef_s=128)) | Embedded (In-Process Rust/SQLite) | 1.807 / 2.198 / 4.007 | 100.00% | 6.761 / 8.095 / 10.588 | 100.00% | 7.439 / 19.266 / 25.296 | 100.00% |
| **Qdrant** (Docker Server v1.20.4 (HNSW M=16, ef_c=100, ef_s=128)) | Client-Server (Docker localhost gRPC) | 1.547 / 3.097 / 3.475 | 100.00% | 0.860 / 0.904 / 0.936 | 100.00% | 0.921 / 0.997 / 1.046 | 100.00% |

### Workload B — Agent Memory Hybrid Retrieval (`Exact Tokens + Semantic`)

Evaluated on `1,000` clustered agent memories (`384d`, `50` natural-language queries with exact identifiers such as `sk-stg-0041`, error codes, and release tags; `5` warmup excluded).

| Engine | Mode | Transport | Hit@1 | Recall@5 | P50 (ms) | P95 (ms) | Notes |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **SutraDB** | Native Hybrid (BM25 + Vector RRF, alpha=0.25) | Embedded (In-Process Rust PyO3) | 100.0% | 100.0% | 0.205 | 0.238 | Native BM25 + RRF k=60 (exact-ID tuned alpha=0.25) |
| **SutraDB** | Native Hybrid (BM25 + Vector RRF, 1.0/1.0) | Embedded (In-Process Rust PyO3) | 88.0% | 100.0% | 0.208 | 0.236 | Native BM25 + RRF k=60 (equal default weights) |
| **SutraDB** | Dense-Only (HNSW) | Embedded (In-Process Rust PyO3) | 4.0% | 58.0% | 0.130 | 0.160 | Dense HNSW ablation (hybrid=False) |
| **ChromaDB** | Dense-Only (Default HNSW) | Embedded (PersistentClient) | 4.0% | 58.0% | 1.504 | 1.649 | Standard dense vector search (no built-in BM25 RRF fusion) |
| **Qdrant** | Dense-Only (Default HNSW) | Client-Server (Docker localhost gRPC) | 4.0% | 58.0% | 0.844 | 0.998 | Dense baseline; sparse/BM25 requires client-side SPLADE/FastEmbed vectors |

### Workload C — Memory Footprint, Disk Size & Cold Restart

| Engine & Variant | Ingest+Build (s) | Steady / Peak RSS (MiB) | Server Container RSS (MiB) | Disk Size (MiB) | Cold Open + 1st Query (ms) | Cold RSS (MiB) | Cold Parity |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | :---: |
| **SutraDB** (HNSW (M=16, ef_c=100, ef_s=128)) | 2.39 | 115.0 MiB steady (130.5 MiB peak) | n/a (embedded) | 19.6 | 18.2 (15.7 + 2.5) | 78.8 | PASS (exact) |
| **SutraDB** (1-Bit BQ (32x Packed Heap + Mmap FP32)) | 0.39 | 15.1 MiB heap BQ + mmap FP32 (114.8 MiB steady / 130.2 MiB peak) | n/a (embedded) | 18.8 | 10.1 (8.4 + 1.7) | 77.1 | PASS (exact) |
| **ChromaDB** (PersistentClient (HNSW M=16, ef_c=100, ef_s=128)) | 5.47 | 190.2 MiB steady (204.5 MiB peak) | n/a (embedded) | 28.0 | 131.6 (97.9 + 33.7) | 128.4 | PASS (exact) |
| **Qdrant** (Docker Server v1.20.4 (HNSW M=16, ef_c=100, ef_s=128)) | 3.96 | 91.6 MiB server + 126.8 MiB client | 91.6 (cold: 142.2) | 361.0 | 691.4 (677.2 + 14.2) | 112.2 | PASS (exact) |

---

## Scale Preset: `full` (`50,000 × 768d`, Raw FP32 = `146.5 MiB`)

### Workload A — Selective Metadata Filtering (`Unfiltered`, `1%`, `5%`)

Evaluated on `100` timed queries per bucket (`10` warmup queries excluded) against exact brute-force NumPy FP32 ground truth (`top_k=10`).

| Engine & Variant | Transport | Unfiltered P50 / P95 / P99 (ms) | Unfiltered Recall@10 | 1%-Filtered P50 / P95 / P99 (ms) | 1%-Filtered Recall@10 | 5%-Filtered P50 / P95 / P99 (ms) | 5%-Filtered Recall@10 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SutraDB** (HNSW (M=16, ef_c=100, ef_s=128)) | Embedded (In-Process Rust PyO3) | 0.379 / 0.553 / 0.877 | 100.00% | 0.181 / 0.208 / 0.227 | 100.00% | 0.377 / 0.441 / 0.545 | 100.00% |
| **SutraDB** (1-Bit BQ (32x Packed Heap + Mmap FP32)) | Embedded (In-Process Rust PyO3) | 1.213 / 1.518 / 1.792 | 99.70% | 0.175 / 0.194 / 0.198 | 100.00% | 0.353 / 0.717 / 1.679 | 92.90% |
| **ChromaDB** (PersistentClient (HNSW M=16, ef_c=100, ef_s=128)) | Embedded (In-Process Rust/SQLite) | 1.935 / 2.094 / 2.472 | 100.00% | 31.295 / 33.813 / 37.163 | 99.60% | 29.040 / 32.714 / 51.389 | 99.80% |
| **Qdrant** (Docker Server v1.20.4 (HNSW M=16, ef_c=100, ef_s=128)) | Client-Server (Docker localhost gRPC) | 1.195 / 1.319 / 1.528 | 100.00% | 0.968 / 1.030 / 1.294 | 100.00% | 1.266 / 1.587 / 1.805 | 100.00% |

### Workload B — Agent Memory Hybrid Retrieval (`Exact Tokens + Semantic`)

Evaluated on `2,500` clustered agent memories (`384d`, `50` natural-language queries with exact identifiers such as `sk-stg-0041`, error codes, and release tags; `5` warmup excluded).

| Engine | Mode | Transport | Hit@1 | Recall@5 | P50 (ms) | P95 (ms) | Notes |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **SutraDB** | Native Hybrid (BM25 + Vector RRF, alpha=0.25) | Embedded (In-Process Rust PyO3) | 100.0% | 100.0% | 0.339 | 0.378 | Native BM25 + RRF k=60 (exact-ID tuned alpha=0.25) |
| **SutraDB** | Native Hybrid (BM25 + Vector RRF, 1.0/1.0) | Embedded (In-Process Rust PyO3) | 98.0% | 100.0% | 0.315 | 0.346 | Native BM25 + RRF k=60 (equal default weights) |
| **SutraDB** | Dense-Only (HNSW) | Embedded (In-Process Rust PyO3) | 20.0% | 48.0% | 0.218 | 0.262 | Dense HNSW ablation (hybrid=False) |
| **ChromaDB** | Dense-Only (Default HNSW) | Embedded (PersistentClient) | 20.0% | 48.0% | 1.611 | 1.757 | Standard dense vector search (no built-in BM25 RRF fusion) |
| **Qdrant** | Dense-Only (Default HNSW) | Client-Server (Docker localhost gRPC) | 20.0% | 48.0% | 0.947 | 1.087 | Dense baseline; sparse/BM25 requires client-side SPLADE/FastEmbed vectors |

### Workload C — Memory Footprint, Disk Size & Cold Restart

| Engine & Variant | Ingest+Build (s) | Steady / Peak RSS (MiB) | Server Container RSS (MiB) | Disk Size (MiB) | Cold Open + 1st Query (ms) | Cold RSS (MiB) | Cold Parity |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | :---: |
| **SutraDB** (HNSW (M=16, ef_c=100, ef_s=128)) | 21.94 | 457.3 MiB steady (631.3 MiB peak) | n/a (embedded) | 171.2 | 53.3 (49.9 + 3.4) | 194.2 | PASS (exact) |
| **SutraDB** (1-Bit BQ (32x Packed Heap + Mmap FP32)) | 2.67 | 4.6 MiB heap BQ + mmap FP32 (439.7 MiB steady / 602.3 MiB peak) | n/a (embedded) | 169.6 | 42.7 (39.1 + 3.6) | 142.2 | PASS (exact) |
| **ChromaDB** (PersistentClient (HNSW M=16, ef_c=100, ef_s=128)) | 40.06 | 370.3 MiB steady (537.4 MiB peak) | n/a (embedded) | 199.1 | 312.6 (99.2 + 213.5) | 278.2 | PASS (exact) |
| **Qdrant** (Docker Server v1.20.4 (HNSW M=16, ef_c=100, ef_s=128)) | 33.66 | 120.2 MiB server + 118.5 MiB client | 120.2 (cold: 244.9) | 529.6 | 881.8 (865.3 + 16.5) | 112.2 | PASS (exact) |

