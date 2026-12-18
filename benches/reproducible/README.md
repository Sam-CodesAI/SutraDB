# Reproducible SutraDB Benchmarks (`sutradb-core` vs. ChromaDB vs. Qdrant)

Fair, process-isolated benchmark suite comparing:

- **SutraDB (`sutradb-core==6.2.0`)** — Embedded Rust engine (`HNSW` & `1-Bit BQ`) + native BM25/Vector RRF
- **ChromaDB (`chromadb==1.5.9`)** — Embedded `PersistentClient` (`HNSW` + SQLite metadata)
- **Qdrant (`qdrant/qdrant:v1.20.4`)** — Real Rust Docker server over `localhost` gRPC (`prefer_grpc=True`), **not** Python `:memory:` simulation (auto-skipped with an explicit notice only if Docker is unavailable)

## Workloads

1. **Workload A — Selective Metadata Filtering (`Unfiltered`, `1%`, `5%`)**: Measures P50 / P95 / P99 latency (ms), Serial QPS, and exact **Recall@10** against brute-force NumPy FP32 ground truth (`M=16`, `ef_construction=100`, `ef_search=128`, Cosine).
2. **Workload B — Agent Memory Hybrid Retrieval**: Natural-language agent queries targeting exact identifiers (`sk-stg-0041`, error codes, release tags) inside semantically clustered memories; reports **Hit@1**, **Recall@5**, and P50 latency.
3. **Workload C — Memory Footprint & Cold Restart**: Isolated per-engine subprocesses measuring `Steady RSS`, `Peak Build RSS`, `Cold Restart RSS` (and Docker container RSS for Qdrant), on-disk footprint, cold reload + first-query latency, and exact cold-restart top-10 parity.

## 1-Command Reproduction

```bash
python3 -m venv /tmp/sutra-bench-venv && \
  /tmp/sutra-bench-venv/bin/pip install -r benches/reproducible/requirements.txt && \
  /tmp/sutra-bench-venv/bin/python benches/reproducible/run_benchmarks.py --scale full
```

Use `--scale quick` (`10K × 384d`), `--scale full` (`50K × 768d`), or `--scale both` (to generate full tables for both scale presets in a single run).

## Outputs

- [`RESULTS.md`](./RESULTS.md) — Human-readable Markdown report with hardware metadata, transport notes, and full comparison tables.
- [`results.json`](./results.json) — Machine-readable JSON telemetry for every workload and engine.
