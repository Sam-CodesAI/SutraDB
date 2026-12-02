# ChromaDB 1.5.9 vs. SutraDB v5.5.0 vs. SutraDB v5.6-dev — Head-to-Head Benchmark Report

## Test Hardware & Fair Protocol

- **Host:** `AMD EPYC 7763 64-Core Processor` (2 vCPUs), `7.8 GiB` RAM, Linux `x86_64`
- **SIMD Active (SutraDB):** `AVX2 / FMA`
- **Versions Tested:** `chromadb==1.5.9`, `sutradb-core==5.5.0` (baseline from `ecd5998`), and `sutradb-core` `v5.6-dev` (branch `v5.6-coldstart-ram-hnsw`, `numpy==2.5.5`, Python `3.12.3`)
- **Dataset:** `100,000 × 768d` normalized Cosine clustered vectors (`250` clusters, `seed=42`, `noise_std=0.035`, raw FP32 size = `293.0 MiB`)
- **Metadata Filter:** `tenant_id == "tenant_00"` across 100 uniform buckets (`1,000` matching docs = `1.0%` selectivity)
- **Queries & Ground Truth:** `100` unfiltered queries + `100` 1%-filtered queries (`5` warmup queries excluded), evaluated against exact NumPy FP32 `top_k=10` ground truth
- **Matched HNSW Config:** Cosine space, `M=16`, `ef_construction=100`, `ef_search=128`, ChromaDB batch insert = `5,000` docs/batch
- **Process Isolation:** Build/query and cold-restart phases for every engine ran in fresh, isolated Python subprocesses so `Peak RSS` (`ru_maxrss`) and `Cold Restart` measurements have zero cross-contamination.
- **SutraDB 1-Bit BQ Clarification:** SutraDB 1-Bit BQ stores packed 1-bit codes as `heap index RAM` (`32x` smaller, `9.2 MiB`) backed by an on-disk `mmap` FP32 store for exact Stage-2 reranking (`heap index RAM + disk-backed mmap FP32`). During initial ingest before `enable_bq()` evicts the FP32 heap arena, build-time `Peak RSS` reflects the full pre-eviction load.

## Head-to-Head Comparison Table (`100,000 × 768d`)

| Engine & Variant | Ingest+Build (s) | Persist Total (s) | Throughput (docs/s) | Unfiltered P50 / P99 (ms) | Unfiltered Serial QPS | Unfiltered Recall@10 | 1%-Filtered P50 / P99 (ms) | 1%-Filtered Serial QPS | 1%-Filtered Recall@10 | Steady / Peak RSS (MiB) | Cold RSS (MiB) | Disk Size (MiB) | Cold Open + 1st Query (ms) | Cold Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | :---: |
| **ChromaDB 1.5.9** (`PersistentClient`) | 77.80 | 77.80 | 1,285 | 1.961 / 2.468 | 504.2 | 99.90% | 48.018 / 71.781 | 20.4 | 99.20% | 933.6 steady / 961.0 peak | 437.7 | 383.8 | 511.7 (75.9 + 435.8) | PASS (exact) |
| **SutraDB v5.5.0** (`HNSW`, baseline `ecd5998`) | 94.90 | 96.83 | 1,054 | 0.422 / 0.638 | 2,254.9 | 100.00% | 0.180 / 0.230 | 5,374.7 | 100.00% | 1,083.4 steady (293.0 vec + 33.2 HNSW) / 1,180.1 peak | 1,017.2 | 323.2 | 3,109.3 (3,076.9 + 32.4) | PASS (exact) |
| **SutraDB v5.6-dev** (`HNSW`) | **41.71** | **43.47** | **2,397** | **0.398** / 0.809 | **2,269.5** | **100.00%** | **0.183** / **0.231** | **5,320.6** | **100.00%** | **900.4 steady** (293.0 vec + 32.7 HNSW) / 1,179.6 peak | **274.2** | 334.8 | **96.6** (92.2 + 4.4) | PASS (exact) |
| **SutraDB v5.5.0** (`1-Bit BQ`, baseline `ecd5998`) | 5.43 | 5.43 | 18,424 | 1.997 / 2.517 | 484.7 | 92.10% | 0.184 / 0.230 | 5,325.6 | 100.00% | 9.2 heap BQ + mmap FP32 (1,030.2 steady / 1,179.8 peak) | 698.7 | 308.3 | 3,395.6 (3,392.8 + 2.8) | PASS (exact) |
| **SutraDB v5.6-dev** (`1-Bit BQ`, heap index RAM + disk-backed mmap FP32) | **5.14** | **5.14** | **19,456** | **1.952** / 2.762 | 490.8 | 92.10% | 0.185 / 0.288 | 5,169.3 | 100.00% | 9.2 heap BQ + mmap FP32 (**880.1 steady** / 1,180.2 build peak) | **400.7** | **322.5** | **375.6** (371.3 + 4.3) | PASS (exact) |

## Analysis: Closing All Three v5.5.0 Gaps & Remaining Tradeoffs

### Improvements vs. SutraDB v5.5.0 & ChromaDB 1.5.9

- **Cold Restart (`32.2x` faster than v5.5.0, `5.3x` faster than ChromaDB):** `SutraDB v5.6-dev` HNSW opens `.sutra.idx` (`SUTRAIDX v2`) and serves its first query in **`96.6 ms`** (`92.2 ms` open + `4.4 ms` 1st query), down from `3,109.3 ms` in v5.5.0 and faster than ChromaDB's `511.7 ms` (`75.9 ms` open + `435.8 ms` 1st query). Zero-copy `VectorArena::from_mmap`, persisted Roaring `SecondaryMetadataIndex` / `BM25Index`, and offset-indexed `LazyDocState` skip deserializing 100K `serde_json::Value` DOM trees on `load()`.
- **Cold & Steady RSS (`3.7x` lower cold RSS than v5.5.0, `1.60x` lower than ChromaDB):** Cold-restart RSS dropped from `1,017.2 MiB` (v5.5.0) to **`274.2 MiB`** (`v5.6-dev`) vs. ChromaDB `437.7 MiB`. In-process steady query RSS dropped from `1,083.4 MiB` (v5.5.0) to **`900.4 MiB`** (`v5.6-dev`) vs. ChromaDB `933.6 MiB`.
- **Ingest + HNSW Build (`2.28x` faster than v5.5.0, `1.87x` faster than ChromaDB):** Ingest + HNSW build dropped from `94.90s` (`96.83s` persisted) in v5.5.0 to **`41.71s`** (`43.47s` persisted, `2,397 docs/s`, `build_hnsw=38.51s`), beating ChromaDB's `77.80s` (`1,285 docs/s`) on the same 2 vCPUs while retaining `100.00%` Recall@10.
- **Unfiltered & 1%-Filtered Query Latency:** `0.398 ms` P50 (`2,269.5 QPS`, `100.00%` Recall@10) unfiltered (**4.9x** faster P50 than ChromaDB's `1.961 ms`) and `0.183 ms` P50 (`5,320.6 QPS`, `100.00%` Recall@10) at 1% selectivity (**263.0x** faster P50 than ChromaDB's `48.018 ms`).

### Honest Remaining Tradeoffs

- **Build-Time Peak RSS (`1,179.6 MiB` vs. ChromaDB `961.0 MiB`):** SutraDB's single-shot `insert_numpy` ingests all `293 MiB` vectors + `100,000` documents in one call while the caller's NumPy input buffer is still resident in Python, giving a `218.6 MiB` higher transient build peak (`ru_maxrss`) than ChromaDB's 5,000-doc batched streaming inserts (`961.0 MiB`).
- **On-Disk Footprint Growth (`+11.6 MiB` vs. v5.5.0):** Persisting Roaring `SecondaryMetadataIndex`, `BM25Index`, and the `SUTRAIDX v2` doc-offset directory adds `~11.6 MiB` on disk (`334.8 MiB` HNSW vs. `323.2 MiB` in v5.5.0), still `49.0 MiB` (`12.8%`) smaller than ChromaDB's `383.8 MiB`.
- **1-Bit BQ Recall & Cold Start:** `1-Bit BQ` delivers `19,456 docs/s` build and `9.2 MiB` heap vector index RAM, but unfiltered recall (`92.10%`) trades `7.8–7.9%` accuracy vs. FP32 HNSW, and cold restart triggers `enable_bq()` re-quantization (`371.3 ms`, `400.7 MiB` cold RSS).

## Per-Engine Phase Breakdown (Latest Same-Host Run)

- **ChromaDB (PersistentClient, HNSW M=16, ef_c=100, ef_s=128)** v`1.5.9`: cold RSS `437.7 MiB`, steady RSS `933.6 MiB`, peak RSS `961.0 MiB`, disk `383.8 MiB`
- **SutraDB v5.6-dev (HNSW m=16, ef_c=100, ef_s=128)**: cold RSS `274.2 MiB`, steady RSS `900.4 MiB`, peak RSS `1,179.6 MiB`, disk `334.8 MiB` — `insert_numpy=3.20s, build_hnsw=38.51s, save(.sutra+.idx)=1.76s`
- **SutraDB v5.6-dev (1-Bit BQ Mmap-Evicted 32x; heap index RAM + disk-backed mmap FP32)**: cold RSS `400.7 MiB`, steady RSS `880.1 MiB`, peak RSS `1,180.2 MiB`, disk `322.5 MiB` — `insert_numpy=3.12s, save=1.71s, enable_bq=0.30s (evicts FP32 heap arena)`
