# ChromaDB vs. SutraDB v5.5.0 — Head-to-Head Benchmark Report

## Test Hardware & Fair Protocol

- **Host:** `AMD EPYC 7763 64-Core Processor` (2 vCPUs), `7.8 GiB` RAM, Linux `x86_64`
- **SIMD Active (SutraDB):** `AVX2 / FMA`
- **Versions Tested:** `chromadb==1.5.9` vs. `sutradb-core==5.5.0` (`numpy==2.5.5`, Python `3.12.3`)
- **Dataset:** `100,000 × 768d` normalized Cosine clustered vectors (`250` clusters, `seed=42`, `noise_std=0.035`, raw FP32 size = `293.0 MiB`)
- **Metadata Filter:** `tenant_id == "tenant_00"` across 100 uniform buckets (`1,000` matching docs = `1.0%` selectivity)
- **Queries & Ground Truth:** `100` unfiltered queries + `100` 1%-filtered queries (`5` warmup queries excluded), evaluated against exact NumPy FP32 `top_k=10` ground truth
- **Matched HNSW Config:** Cosine space, `M=16`, `ef_construction=100`, `ef_search=128`, ChromaDB batch insert = `5,000` docs/batch
- **Process Isolation:** Build/query and cold-restart phases for every engine ran in fresh, isolated Python subprocesses so `Peak RSS` (`ru_maxrss`) and `Cold Restart` measurements have zero cross-contamination.
- **SutraDB 1-Bit BQ Clarification:** SutraDB 1-Bit BQ stores packed 1-bit codes as `heap index RAM` (`32x` smaller) backed by an on-disk `mmap` FP32 store for exact Stage-2 reranking (`heap index RAM + disk-backed mmap FP32`). During initial ingest before `enable_bq()` evicts the FP32 heap arena, build-time `Peak RSS` reflects the full pre-eviction load.

## Head-to-Head Comparison Table

| Engine & Variant | Ingest+Build (s) | Persist Total (s) | Throughput (docs/s) | Unfiltered P50 / P99 (ms) | Unfiltered Serial QPS | Unfiltered Recall@10 | 1%-Filtered P50 / P99 (ms) | 1%-Filtered Serial QPS | 1%-Filtered Recall@10 | Steady / Peak RSS (MiB) | Disk Size (MiB) | Cold Open + 1st Query (ms) | Cold Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :---: |
| **ChromaDB** (PersistentClient (HNSW M=16, ef_c=100, ef_s=128)) | 79.74 | 79.74 | 1,254 | 2.194 / 4.811 | 412.3 | 99.90% | 45.160 / 71.764 | 21.5 | 99.20% | 940.7 MiB steady / 963.2 MiB peak RSS | 383.8 | 522.3 (85.3 + 437.0) | PASS (exact) |
| **SutraDB** (HNSW (m=16, ef_c=100, ef_s=128)) | 94.90 | 96.83 | 1,054 | 0.422 / 0.638 | 2,254.9 | 100.00% | 0.180 / 0.230 | 5,374.7 | 100.00% | 1083.4 MiB steady (293.0 vec + 33.2 HNSW) / 1180.1 MiB peak | 323.2 | 3109.3 (3076.9 + 32.4) | PASS (exact) |
| **SutraDB** (1-Bit BQ (Mmap-Evicted 32x; heap index RAM + disk-backed mmap FP32)) | 5.43 | 5.43 | 18,424 | 1.997 / 2.517 | 484.7 | 92.10% | 0.184 / 0.230 | 5,325.6 | 100.00% | 9.2 MiB heap BQ index + disk-backed mmap FP32 (1030.2 MiB steady RSS / 1179.8 MiB build peak) | 308.3 | 3395.6 (3392.8 + 2.8) | PASS (exact) |

## Analysis: Wins, Tradeoffs & Honest Observations

### Where SutraDB Wins (100K × 768d)

- **Unfiltered HNSW Latency & Serial QPS (`5.2x` faster P50):** SutraDB P50 `0.422 ms` (`2,254.9 QPS`, `100.00%` Recall@10) vs. ChromaDB P50 `2.194 ms` (`412.3 QPS`, `99.90%` Recall@10) — **5.2x** lower P50 latency and **5.5x** higher serial QPS with zero recall loss.
- **1%-Filtered Search (`250.3x` faster P50):** On `tenant_id == "tenant_00"` (`1,000` matching docs), SutraDB P50 `0.180 ms` (`5,374.7 QPS`, `100.00%` Recall@10) vs. ChromaDB P50 `45.160 ms` (`21.5 QPS`, `99.20%` Recall@10). SutraDB's cost-based `RoaringBitmap` planner detects tight selectivity and switches to a direct AVX2 SIMD scan over matching IDs instead of filtered HNSW traversal.
- **Disk Footprint (`15.8%` smaller):** SutraDB HNSW persisted `323.2 MiB` (`.sutra` + `.sutra.idx`) vs. ChromaDB `383.8 MiB` (`1-Bit BQ` persisted `308.3 MiB`).
- **1-Bit BQ Index Build Speed (`14.7x` faster than HNSW builds):** Persisted `1-Bit BQ` completed ingest + save + quantization in `5.43s` (`18,424 docs/s`) vs. `79.74s` for ChromaDB HNSW, while delivering `1.997 ms` unfiltered (`484.7 QPS`) and `0.184 ms` 1%-filtered (`5,325.6 QPS`, `100.00%` Recall@10) over `9.2 MiB` heap BQ index RAM + disk-backed mmap FP32.

### Where ChromaDB Wins (Honest Losses)

- **Ingest + HNSW Graph Build (`1.19x` faster on 2 vCPUs):** ChromaDB built and persisted its HNSW index in `79.74s` (`1,254 docs/s`) vs. SutraDB's `94.90s` (`96.83s` including `.sutra` + `.sutra.idx` disk save, `1,054 docs/s`) — ChromaDB's C++ `hnswlib` builder was **1.19x** faster than SutraDB's pure-Rust HNSW builder (`1.21x` vs. persisted total).
- **Cold Restart Speed & Cold RSS (`6.0x` faster cold start, `2.3x` lower cold RSS):** ChromaDB opened + served its first query in `522.3 ms` (`85.3 ms` open + `437.0 ms` 1st query) at `438.4 MiB` cold RSS by memory-mapping/lazy-loading segments. SutraDB eagerly parses documents, metadata, and `.sutra.idx` into heap on `col.load()`, taking `3,109.3 ms` (`3,076.9 ms` open + `32.4 ms` 1st query) at `1,017.2 MiB` cold RSS.
- **Lower Process RSS on Standard HNSW (`13.2%` lower steady RSS, `18.4%` lower peak RSS):** ChromaDB held `940.7 MiB` steady (`963.2 MiB` peak) RSS vs. SutraDB HNSW `1,083.4 MiB` steady (`1,180.1 MiB` peak) RSS. Even with SutraDB 1-Bit BQ (`9.2 MiB` packed heap vector index), build-phase peak RSS hit `1,179.8 MiB` prior to `enable_bq()` eviction and resident RSS stayed `1,030.2 MiB` in-process (`698.7 MiB` on cold restart) due to mmap page faults and heap document/metadata storage, while unfiltered BQ recall (`92.10%`) traded `7.8–7.9%` recall vs. FP32 HNSW.

## Per-Engine Phase Breakdown

- **ChromaDB (PersistentClient (HNSW M=16, ef_c=100, ef_s=128))** v`1.5.9`: cold RSS `438.4 MiB`, peak RSS `963.2 MiB`, disk `383.8 MiB`
- **SutraDB (HNSW (m=16, ef_c=100, ef_s=128))** v`5.5.0`: cold RSS `1017.2 MiB`, peak RSS `1180.1 MiB`, disk `323.2 MiB` — `insert_numpy=3.16s, build_hnsw=91.74s, save(.sutra+.idx)=1.92s`
- **SutraDB (1-Bit BQ (Mmap-Evicted 32x; heap index RAM + disk-backed mmap FP32))** v`5.5.0`: cold RSS `698.7 MiB`, peak RSS `1179.8 MiB`, disk `308.3 MiB` — `insert_numpy=3.24s, save=1.90s, enable_bq=0.30s (evicts FP32 heap arena)`
