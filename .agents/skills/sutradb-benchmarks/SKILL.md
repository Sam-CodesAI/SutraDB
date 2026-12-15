---
name: sutradb-benchmarks
description: >-
  Use when creating, updating, or auditing performance benchmarks, ChromaDB/Qdrant
  comparisons, recall evaluation, memory profiling, or scale scripts inside benches/.
---

# SutraDB Fair & Reproducible Benchmarking

Scientific measurement standards for `benches/`.

## Repository Benchmark Scripts & CLI Flags
| Script | Purpose | Key Output |
| :--- | :--- | :--- |
| `benches/benchmark.py` | Quick (`1K×64d`), standard (`10K×128d`), stress (`50K×128d`) suite | Throughput, P50/P90/P95/P99, Recall@10 |
| `benches/compare_chroma.py` | Isolated head-to-head vs `chromadb` `PersistentClient` | `100K×768d`, 1%-filtered, RSS, cold restart |
| `benches/scale_benchmark.py` | Large-scale latency, RSS, and optional competitor comparison | Multi-engine scaling & skipped-dep reporting |
| `benches/peak_stress_test.py` | Sustained heavy load & high-cardinality validation | Memory pressure & tail-latency stability |

- Standard `benchmark.py` flags (`benches/README.md`):
  - `--docs` (`10000`): document count to ingest and index
  - `--dim` (`128`): dense vector dimensionality
  - `--queries` (`100`), `--top-k` (`10`): evaluation query count and recall cutoff
  - `--quick` (1K preset), `--stress` (50K preset)
  - `--report` (`benches/BENCHMARK_REPORT.md`), `--json-out` (`benches/benchmark_results.json`)

## Isolation & Experimental Control Invariants
- **Deterministic Shared Corpus**:
  - Generate datasets once with a fixed seed (`seed=42`, `np.random.default_rng(42)`) and normalized contiguous `float32` clustered embeddings (`250` clusters, `noise_std=0.035`).
  - Create uniform metadata buckets (e.g., 100 `tenant_id` buckets `"tenant_00".."tenant_99"` for `1%` selectivity).
  - Precompute exact NumPy FP32 `top_k=10` ground truth (`q @ vectors.T`) and save inputs (`.npy` + JSON) before spawning engine workers.
- **Separate Subprocess per Engine**:
  - Run `ChromaDB PersistentClient`, SutraDB FP32 HNSW, and SutraDB 1-Bit BQ in fresh, isolated Python subprocesses.
  - Measure `Peak RSS` via `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0` (Linux KiB -> MiB) so allocators never cross-contaminate.
- **Isolated Cold Restart Phase**:
  - Measure cold open + first query latency and `Cold RSS` (`psutil.Process().memory_info().rss`) in a brand-new subprocess after ingestion completes.
  - Assert exact `Cold Parity` against saved top-10 truth.
- **Matched Index Configuration**:
  - Align metric and HNSW params across engines (`space=cosine`, `M=16`, `ef_construction=100`, `ef_search=128`).
  - Record exact ingest batch sizes (e.g., ChromaDB `5,000` docs/batch vs SutraDB `insert_numpy`).

## Required Metrics & Representative Workloads
- Always discard warmup iterations (`warmup >= 5`) before recording `time.perf_counter()` latencies.
- Report complete speed, memory, disk, and quality pairs:
  - Latency & throughput: `P50`, `P95`, `P99` (ms), serial `QPS`, `ingest_build_s`, `persisted_total_s`, `docs/s`
  - Accuracy: exact `Recall@10` on both unfiltered and filtered queries
  - Memory & disk: `Steady RSS`, `Peak RSS`, `Cold RSS`, disk footprint (MiB), cold open + 1st query (ms)
- Cover representative workloads:
  - Unfiltered ANN vs selective filters (`1%` and `5%` RoaringBitmap selectivity)
  - Hybrid dense + BM25 + exact-ID RRF / Time-Decay retrieval
  - Persistence and cold restart parity (`SUTRAIDX v2` / LSM segments)
- Explain 1-Bit BQ memory honestly:
  - Separate packed heap BQ index RAM (`32x` smaller) from disk-backed `mmap` FP32 Stage-2 reranking RSS.
  - Disclose build-time `Peak RSS` prior to `enable_bq()` heap eviction alongside recall vs FP32 HNSW.
- **Ground Truth & Reporting Checklist**:
  - Pin exact tested package versions (`chromadb==1.5.9`, `sutradb-core`, `numpy`, Python version), CPU/RAM specs, and active SIMD (`AVX-512` / `AVX2 / FMA` / `NEON`).
  - Save exact `top_k=10` ground-truth sets (`gt_unfiltered`, `gt_filtered`) and query arrays to `.npy`/JSON so re-runs are reproducible.
  - Record exact `Cold Open (ms) + 1st Query (ms)` breakdown alongside `Steady / Peak RSS (MiB)` and on-disk size (`MiB`).
  - When a competitor dependency (`chromadb`) is absent from `.venv`, emit explicit skipped notices instead of fabricating baseline rows.

## Anti-Rationalization & Standard Commands
| Excuse | Required Reality |
| :--- | :--- |
| "Run both engines in one script for convenience." | Shared heap allocators invalidate `Peak RSS` and `Cold RSS`; isolate subprocesses. |
| "Skip Recall@10 since latency looks fast." | Approximate ANN gains mean nothing without verified `Recall@10` parity. |
| "Lower Chroma `ef_search` or omit failed baselines." | Keep `M` and `ef_search` matched and report skipped dependencies transparently. |
| "Compare single-shot build RSS against streaming without noting batching." | Explicitly state batching differences (`insert_numpy` vs 5K chunks) in analysis. |

```bash
python benches/benchmark.py --quick
python benches/benchmark.py --docs 10000 --dim 128 --queries 100 --top-k 10
python benches/compare_chroma.py
cargo run --release --example simd_distances
```

## Never Do
- **Never** run competing engines in the same Python process for Peak or Cold RSS numbers.
- **Never** publish latency/QPS metrics without matched `Recall@10` on identical queries.
- **Never** include warmup queries or cached handles inside Cold Restart timings.
- **Never** extrapolate unmeasured percentiles, counts, or competitor versions into markdown reports.
