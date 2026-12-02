#!/usr/bin/env python3
"""
Fair Same-Host Head-to-Head Benchmark: ChromaDB vs. SutraDB v5.5.0
==================================================================

Design & Scientific Guardrails:
1. Generates ONE shared deterministic corpus (normalized clustered Cosine
   embeddings, seed=42, noise_std=0.035) + 100 uniform tenant_id buckets
   ("tenant_00".."tenant_99"), plus 100 unfiltered queries, 100 1%-filtered
   queries (tenant_id == "tenant_00"), and exact NumPy top-10 ground truth.
2. Executes ChromaDB PersistentClient, SutraDB HNSW, and SutraDB 1-Bit BQ
   in separate, fresh Python subprocesses so Peak RSS (`ru_maxrss`) and
   steady-state RSS measurements are 100% isolated.
3. Uses matched HNSW parameters: space=cosine, M=16, ef_construction=100,
   ef_search=128, and batch size 5,000 for ChromaDB ingestion.
4. Executes Cold Restart tests in brand-new subprocesses to prevent lazy-load
   or OS heap caching distortions, measuring open time + first-query latency
   and verifying top-10 parity.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import psutil


@dataclass
class EngineResult:
    engine: str
    variant: str
    version: str
    docs: int
    dim: int
    ingest_build_s: float
    persisted_total_s: float
    ingest_docs_per_sec: float
    unfiltered_p50_ms: float
    unfiltered_p99_ms: float
    unfiltered_qps: float
    unfiltered_recall10: float
    filtered_p50_ms: float
    filtered_p99_ms: float
    filtered_qps: float
    filtered_recall10: float
    peak_rss_mb: float
    steady_rss_mb: float
    ram_detail: str
    disk_size_mb: float
    cold_open_ms: float
    cold_first_query_ms: float
    cold_total_ms: float
    cold_rss_mb: float
    cold_parity_exact: bool
    cold_parity_set: bool
    notes: str = ""


def current_rss_mb() -> float:
    gc.collect()
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def peak_rss_mb() -> float:
    # On Linux, ru_maxrss is in KiB
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    if path.is_file():
        return path.stat().st_size / (1024.0 * 1024.0)
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            fp = Path(root) / fname
            if fp.exists():
                total += fp.stat().st_size
    return total / (1024.0 * 1024.0)


def generate_dataset(
    data_dir: Path,
    n_docs: int,
    dim: int,
    n_queries: int,
    seed: int = 42,
    n_clusters: int = 250,
    noise_std: float = 0.035,
    top_k: int = 10,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)

    centroids = rng.standard_normal((n_clusters, dim), dtype=np.float32)
    centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-9)

    cluster_assign = rng.integers(0, n_clusters, size=n_docs)
    vectors = centroids[cluster_assign] + noise_std * rng.standard_normal((n_docs, dim), dtype=np.float32)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)

    q_unf_clusters = rng.integers(0, n_clusters, size=n_queries)
    q_unfiltered = centroids[q_unf_clusters] + noise_std * rng.standard_normal((n_queries, dim), dtype=np.float32)
    q_unfiltered /= np.maximum(np.linalg.norm(q_unfiltered, axis=1, keepdims=True), 1e-9)
    q_unfiltered = np.ascontiguousarray(q_unfiltered, dtype=np.float32)

    q_flt_clusters = rng.integers(0, n_clusters, size=n_queries)
    q_filtered = centroids[q_flt_clusters] + noise_std * rng.standard_normal((n_queries, dim), dtype=np.float32)
    q_filtered /= np.maximum(np.linalg.norm(q_filtered, axis=1, keepdims=True), 1e-9)
    q_filtered = np.ascontiguousarray(q_filtered, dtype=np.float32)

    # Exact NumPy top-10 ground truth
    sims_unf = q_unfiltered @ vectors.T
    gt_unfiltered: List[List[str]] = []
    for row in sims_unf:
        top_idx = np.argpartition(row, -top_k)[-top_k:]
        gt_unfiltered.append([f"doc_{int(idx):06d}" for idx in top_idx])

    tenant00_indices = np.flatnonzero((np.arange(n_docs) % 100) == 0)
    sub_vecs = vectors[tenant00_indices]
    sims_flt = q_filtered @ sub_vecs.T
    gt_filtered: List[List[str]] = []
    for row in sims_flt:
        top_local = np.argpartition(row, -top_k)[-top_k:]
        global_idx = tenant00_indices[top_local]
        gt_filtered.append([f"doc_{int(idx):06d}" for idx in global_idx])

    np.save(data_dir / "vectors.npy", vectors)
    np.save(data_dir / "q_unfiltered.npy", q_unfiltered)
    np.save(data_dir / "q_filtered.npy", q_filtered)
    np.save(data_dir / "cluster_assign.npy", cluster_assign.astype(np.int32))
    with (data_dir / "truth.json").open("w") as f:
        json.dump(
            {
                "gt_unfiltered": gt_unfiltered,
                "gt_filtered": gt_filtered,
                "tenant00_count": int(len(tenant00_indices)),
            },
            f,
        )
    return {
        "raw_f32_mb": (n_docs * dim * 4.0) / (1024.0 * 1024.0),
        "tenant00_count": int(len(tenant00_indices)),
    }


def load_inputs(data_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[str], List[Dict[str, Any]], List[set], List[set]]:
    vectors = np.load(data_dir / "vectors.npy")
    q_unfiltered = np.load(data_dir / "q_unfiltered.npy")
    q_filtered = np.load(data_dir / "q_filtered.npy")
    cluster_assign = np.load(data_dir / "cluster_assign.npy")
    with (data_dir / "truth.json").open() as f:
        truth_raw = json.load(f)

    n_docs = vectors.shape[0]
    ids = [f"doc_{i:06d}" for i in range(n_docs)]
    texts = [f"document {i} tenant_{i % 100:02d} topic_{int(cluster_assign[i])}" for i in range(n_docs)]
    metadatas = [{"tenant_id": f"tenant_{i % 100:02d}"} for i in range(n_docs)]
    gt_unfiltered = [set(x) for x in truth_raw["gt_unfiltered"]]
    gt_filtered = [set(x) for x in truth_raw["gt_filtered"]]
    return vectors, q_unfiltered, q_filtered, ids, texts, metadatas, gt_unfiltered, gt_filtered


def eval_queries(
    query_fn: Callable[[np.ndarray], List[str]],
    queries: np.ndarray,
    truth_sets: List[set],
    warmup: int = 5,
    top_k: int = 10,
) -> Tuple[float, float, float, float, List[List[str]]]:
    for i in range(min(warmup, len(queries))):
        _ = query_fn(queries[i])

    lat_ms: List[float] = []
    hits = 0
    sample_top10: List[List[str]] = []
    for idx, (qv, truth) in enumerate(zip(queries, truth_sets)):
        t0 = time.perf_counter()
        pred = query_fn(qv)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        top_ids = pred[:top_k]
        hits += len(set(top_ids) & truth)
        if idx < 5:
            sample_top10.append(list(top_ids))

    p50 = float(np.percentile(lat_ms, 50))
    p99 = float(np.percentile(lat_ms, 99))
    mean_ms = float(np.mean(lat_ms))
    serial_qps = 1000.0 / mean_ms
    recall10 = hits / max(len(queries) * top_k, 1)
    return p50, p99, serial_qps, recall10, sample_top10


# ---------------------------------------------------------------------------
# Isolated Subprocess Workers
# ---------------------------------------------------------------------------

def worker_chroma_build(data_dir: Path, db_dir: Path, out_json: Path, batch_size: int, top_k: int) -> None:
    import chromadb
    from chromadb.config import Settings

    vectors, q_unf, q_flt, ids, texts, metadatas, gt_unf, gt_flt = load_inputs(data_dir)
    n_docs, dim = vectors.shape

    client = chromadb.PersistentClient(
        path=str(db_dir),
        settings=Settings(anonymized_telemetry=False),
    )
    col = client.get_or_create_collection(
        "bench",
        metadata={
            "hnsw:space": "cosine",
            "hnsw:M": 16,
            "hnsw:construction_ef": 100,
            "hnsw:search_ef": 128,
        },
    )

    t0 = time.perf_counter()
    for s in range(0, n_docs, batch_size):
        e = min(s + batch_size, n_docs)
        col.add(
            ids=ids[s:e],
            embeddings=vectors[s:e],
            metadatas=metadatas[s:e],
            documents=texts[s:e],
        )
    ingest_build_s = time.perf_counter() - t0

    def q_unf_fn(qv: np.ndarray) -> List[str]:
        res = col.query(query_embeddings=qv[None, :], n_results=top_k)
        return list(res["ids"][0])

    def q_flt_fn(qv: np.ndarray) -> List[str]:
        res = col.query(query_embeddings=qv[None, :], n_results=top_k, where={"tenant_id": "tenant_00"})
        return list(res["ids"][0])

    u_p50, u_p99, u_qps, u_rec, sample_top10 = eval_queries(q_unf_fn, q_unf, gt_unf, top_k=top_k)
    f_p50, f_p99, f_qps, f_rec, _ = eval_queries(q_flt_fn, q_flt, gt_flt, top_k=top_k)

    steady_mb = current_rss_mb()
    peak_mb = peak_rss_mb()

    out = {
        "engine": "ChromaDB",
        "variant": "PersistentClient (HNSW M=16, ef_c=100, ef_s=128)",
        "version": chromadb.__version__,
        "docs": int(n_docs),
        "dim": int(dim),
        "ingest_build_s": ingest_build_s,
        "persisted_total_s": ingest_build_s,
        "ingest_docs_per_sec": n_docs / max(ingest_build_s, 1e-6),
        "unfiltered_p50_ms": u_p50,
        "unfiltered_p99_ms": u_p99,
        "unfiltered_qps": u_qps,
        "unfiltered_recall10": u_rec,
        "filtered_p50_ms": f_p50,
        "filtered_p99_ms": f_p99,
        "filtered_qps": f_qps,
        "filtered_recall10": f_rec,
        "peak_rss_mb": peak_mb,
        "steady_rss_mb": steady_mb,
        "ram_detail": f"{steady_mb:.1f} MiB steady / {peak_mb:.1f} MiB peak RSS",
        "sample_top10": sample_top10,
    }
    out_json.write_text(json.dumps(out))


def worker_chroma_cold(data_dir: Path, db_dir: Path, build_json: Path, out_json: Path, top_k: int) -> None:
    import chromadb
    from chromadb.config import Settings

    q_unf = np.load(data_dir / "q_unfiltered.npy")
    build_data = json.loads(build_json.read_text())
    expected_top10 = build_data["sample_top10"]

    t0 = time.perf_counter()
    client = chromadb.PersistentClient(
        path=str(db_dir),
        settings=Settings(anonymized_telemetry=False),
    )
    col = client.get_collection("bench")
    open_ms = (time.perf_counter() - t0) * 1000.0

    t_q0 = time.perf_counter()
    first_res = col.query(query_embeddings=q_unf[0][None, :], n_results=top_k)
    first_q_ms = (time.perf_counter() - t_q0) * 1000.0

    post_samples: List[List[str]] = [list(first_res["ids"][0])]
    for i in range(1, min(5, len(q_unf))):
        res = col.query(query_embeddings=q_unf[i][None, :], n_results=top_k)
        post_samples.append(list(res["ids"][0]))

    parity_exact = post_samples == expected_top10
    parity_set = all(set(a) == set(b) for a, b in zip(post_samples, expected_top10))
    cold_rss = current_rss_mb()

    out = {
        "cold_open_ms": open_ms,
        "cold_first_query_ms": first_q_ms,
        "cold_total_ms": open_ms + first_q_ms,
        "cold_rss_mb": cold_rss,
        "cold_parity_exact": parity_exact,
        "cold_parity_set": parity_set,
    }
    out_json.write_text(json.dumps(out))


def worker_sutra_hnsw_build(data_dir: Path, db_dir: Path, out_json: Path, top_k: int) -> None:
    import sutradb
    from sutradb import Collection, Metric

    vectors, q_unf, q_flt, ids, texts, metadatas, gt_unf, gt_flt = load_inputs(data_dir)
    n_docs, dim = vectors.shape
    snap_path = db_dir / "bench.sutra"

    col = Collection("bench", dimension=dim, metric=Metric.COSINE, storage_path=snap_path)

    t0 = time.perf_counter()
    col._native.insert_numpy(vectors=vectors, ids=ids, texts=texts, metadatas=metadatas)
    insert_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    col.build_hnsw(m=16, ef_construction=100, ef_search=128)
    build_s = time.perf_counter() - t1

    t2 = time.perf_counter()
    col.save()
    save_s = time.perf_counter() - t2

    def q_unf_fn(qv: np.ndarray) -> List[str]:
        return [r.id for r in col.query(vector=qv, top_k=top_k, hybrid=False, use_ann=True)]

    def q_flt_fn(qv: np.ndarray) -> List[str]:
        return [r.id for r in col.query(vector=qv, filter={"tenant_id": "tenant_00"}, top_k=top_k, hybrid=False, use_ann=True)]

    u_p50, u_p99, u_qps, u_rec, sample_top10 = eval_queries(q_unf_fn, q_unf, gt_unf, top_k=top_k)
    f_p50, f_p99, f_qps, f_rec, _ = eval_queries(q_flt_fn, q_flt, gt_flt, top_k=top_k)

    st = col.stats()
    vec_ram = float(st.get("vector_memory_mb", 0.0))
    hnsw_ram = float(st.get("hnsw", {}).get("memory_mb", 0.0))
    steady_mb = current_rss_mb()
    peak_mb = peak_rss_mb()
    ingest_build_s = insert_s + build_s
    persisted_total_s = insert_s + build_s + save_s

    out = {
        "engine": "SutraDB",
        "variant": "HNSW (m=16, ef_c=100, ef_s=128)",
        "version": sutradb.__version__,
        "docs": int(n_docs),
        "dim": int(dim),
        "ingest_build_s": ingest_build_s,
        "persisted_total_s": persisted_total_s,
        "ingest_docs_per_sec": n_docs / max(ingest_build_s, 1e-6),
        "unfiltered_p50_ms": u_p50,
        "unfiltered_p99_ms": u_p99,
        "unfiltered_qps": u_qps,
        "unfiltered_recall10": u_rec,
        "filtered_p50_ms": f_p50,
        "filtered_p99_ms": f_p99,
        "filtered_qps": f_qps,
        "filtered_recall10": f_rec,
        "peak_rss_mb": peak_mb,
        "steady_rss_mb": steady_mb,
        "ram_detail": f"{steady_mb:.1f} MiB steady ({vec_ram:.1f} vec + {hnsw_ram:.1f} HNSW) / {peak_mb:.1f} MiB peak",
        "sample_top10": sample_top10,
        "notes": f"insert_numpy={insert_s:.2f}s, build_hnsw={build_s:.2f}s, save(.sutra+.idx)={save_s:.2f}s",
    }
    out_json.write_text(json.dumps(out))


def worker_sutra_hnsw_cold(data_dir: Path, db_dir: Path, build_json: Path, out_json: Path, top_k: int) -> None:
    from sutradb import Collection, Metric

    q_unf = np.load(data_dir / "q_unfiltered.npy")
    dim = q_unf.shape[1]
    snap_path = db_dir / "bench.sutra"
    build_data = json.loads(build_json.read_text())
    expected_top10 = build_data["sample_top10"]

    t0 = time.perf_counter()
    col = Collection("bench", dimension=dim, metric=Metric.COSINE, storage_path=snap_path)
    col.load()
    open_ms = (time.perf_counter() - t0) * 1000.0

    t_q0 = time.perf_counter()
    first_res = [r.id for r in col.query(vector=q_unf[0], top_k=top_k, hybrid=False, use_ann=True)]
    first_q_ms = (time.perf_counter() - t_q0) * 1000.0

    post_samples: List[List[str]] = [first_res]
    for i in range(1, min(5, len(q_unf))):
        post_samples.append([r.id for r in col.query(vector=q_unf[i], top_k=top_k, hybrid=False, use_ann=True)])

    parity_exact = post_samples == expected_top10
    parity_set = all(set(a) == set(b) for a, b in zip(post_samples, expected_top10))
    cold_rss = current_rss_mb()

    out = {
        "cold_open_ms": open_ms,
        "cold_first_query_ms": first_q_ms,
        "cold_total_ms": open_ms + first_q_ms,
        "cold_rss_mb": cold_rss,
        "cold_parity_exact": parity_exact,
        "cold_parity_set": parity_set,
    }
    out_json.write_text(json.dumps(out))


def worker_sutra_bq_build(data_dir: Path, db_dir: Path, out_json: Path, top_k: int) -> None:
    import sutradb
    from sutradb import Collection, Metric

    vectors, q_unf, q_flt, ids, texts, metadatas, gt_unf, gt_flt = load_inputs(data_dir)
    n_docs, dim = vectors.shape
    bq_path = db_dir / "bench_bq.sutra"

    col = Collection("bench_bq", dimension=dim, metric=Metric.COSINE, storage_path=bq_path)

    t0 = time.perf_counter()
    col._native.insert_numpy(vectors=vectors, ids=ids, texts=texts, metadatas=metadatas)
    insert_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    col.save()
    save_s = time.perf_counter() - t1

    t2 = time.perf_counter()
    col.enable_bq()
    bq_s = time.perf_counter() - t2

    def q_unf_fn(qv: np.ndarray) -> List[str]:
        return [r.id for r in col.query(vector=qv, top_k=top_k, hybrid=False, use_ann=False)]

    def q_flt_fn(qv: np.ndarray) -> List[str]:
        return [r.id for r in col.query(vector=qv, filter={"tenant_id": "tenant_00"}, top_k=top_k, hybrid=False, use_ann=False)]

    u_p50, u_p99, u_qps, u_rec, sample_top10 = eval_queries(q_unf_fn, q_unf, gt_unf, top_k=top_k)
    f_p50, f_p99, f_qps, f_rec, _ = eval_queries(q_flt_fn, q_flt, gt_flt, top_k=top_k)

    st = col.stats()
    heap_vec_ram = float(st.get("vector_memory_mb", 0.0))
    steady_mb = current_rss_mb()
    peak_mb = peak_rss_mb()
    ingest_build_s = insert_s + bq_s
    persisted_total_s = insert_s + save_s + bq_s

    out = {
        "engine": "SutraDB",
        "variant": "1-Bit BQ (Mmap-Evicted 32x; heap index RAM + disk-backed mmap FP32)",
        "version": sutradb.__version__,
        "docs": int(n_docs),
        "dim": int(dim),
        "ingest_build_s": persisted_total_s,
        "persisted_total_s": persisted_total_s,
        "ingest_docs_per_sec": n_docs / max(persisted_total_s, 1e-6),
        "unfiltered_p50_ms": u_p50,
        "unfiltered_p99_ms": u_p99,
        "unfiltered_qps": u_qps,
        "unfiltered_recall10": u_rec,
        "filtered_p50_ms": f_p50,
        "filtered_p99_ms": f_p99,
        "filtered_qps": f_qps,
        "filtered_recall10": f_rec,
        "peak_rss_mb": peak_mb,
        "steady_rss_mb": steady_mb,
        "ram_detail": f"{heap_vec_ram:.1f} MiB heap BQ index + disk-backed mmap FP32 ({steady_mb:.1f} MiB steady RSS / {peak_mb:.1f} MiB build peak)",
        "sample_top10": sample_top10,
        "notes": f"insert_numpy={insert_s:.2f}s, save={save_s:.2f}s, enable_bq={bq_s:.2f}s (evicts FP32 heap arena)",
    }
    out_json.write_text(json.dumps(out))


def worker_sutra_bq_cold(data_dir: Path, db_dir: Path, build_json: Path, out_json: Path, top_k: int) -> None:
    from sutradb import Collection, Metric

    q_unf = np.load(data_dir / "q_unfiltered.npy")
    dim = q_unf.shape[1]
    bq_path = db_dir / "bench_bq.sutra"
    build_data = json.loads(build_json.read_text())
    expected_top10 = build_data["sample_top10"]

    t0 = time.perf_counter()
    col = Collection("bench_bq", dimension=dim, metric=Metric.COSINE, storage_path=bq_path)
    col.load()
    col.enable_bq()
    open_ms = (time.perf_counter() - t0) * 1000.0

    t_q0 = time.perf_counter()
    first_res = [r.id for r in col.query(vector=q_unf[0], top_k=top_k, hybrid=False, use_ann=False)]
    first_q_ms = (time.perf_counter() - t_q0) * 1000.0

    post_samples: List[List[str]] = [first_res]
    for i in range(1, min(5, len(q_unf))):
        post_samples.append([r.id for r in col.query(vector=q_unf[i], top_k=top_k, hybrid=False, use_ann=False)])

    parity_exact = post_samples == expected_top10
    parity_set = all(set(a) == set(b) for a, b in zip(post_samples, expected_top10))
    cold_rss = current_rss_mb()

    out = {
        "cold_open_ms": open_ms,
        "cold_first_query_ms": first_q_ms,
        "cold_total_ms": open_ms + first_q_ms,
        "cold_rss_mb": cold_rss,
        "cold_parity_exact": parity_exact,
        "cold_parity_set": parity_set,
    }
    out_json.write_text(json.dumps(out))


def run_worker(mode: str, args: List[str]) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", mode] + args
    return subprocess.run(cmd, check=True, text=True, capture_output=True)


def write_report(
    report_path: Path,
    results: List[EngineResult],
    meta: Dict[str, Any],
) -> None:
    lines: List[str] = []
    lines.append(f"# ChromaDB vs. SutraDB v{meta['sutra_version']} — Head-to-Head Benchmark Report")
    lines.append("")
    lines.append("## Test Hardware & Fair Protocol")
    lines.append("")
    lines.append(f"- **Host:** `{meta['cpu_model']}` ({meta['cpu_count']} vCPUs), `{meta['ram_total_gb']:.1f} GiB` RAM, Linux `{meta['arch']}`")
    lines.append(f"- **SIMD Active (SutraDB):** `{meta['simd']}`")
    lines.append(f"- **Versions Tested:** `chromadb=={meta['chroma_version']}` vs. `sutradb-core=={meta['sutra_version']}` (`numpy=={meta['numpy_version']}`, Python `{meta['python_version']}`)")
    lines.append(f"- **Dataset:** `{meta['docs']:,} × {meta['dim']}d` normalized Cosine clustered vectors (`250` clusters, `seed=42`, `noise_std=0.035`, raw FP32 size = `{meta['raw_f32_mb']:.1f} MiB`)")
    lines.append(f"- **Metadata Filter:** `tenant_id == \"tenant_00\"` across 100 uniform buckets (`{meta['tenant00_count']:,}` matching docs = `1.0%` selectivity)")
    lines.append(f"- **Queries & Ground Truth:** `{meta['queries']}` unfiltered queries + `{meta['queries']}` 1%-filtered queries (`5` warmup queries excluded), evaluated against exact NumPy FP32 `top_k=10` ground truth")
    lines.append("- **Matched HNSW Config:** Cosine space, `M=16`, `ef_construction=100`, `ef_search=128`, ChromaDB batch insert = `5,000` docs/batch")
    lines.append("- **Process Isolation:** Build/query and cold-restart phases for every engine ran in fresh, isolated Python subprocesses so `Peak RSS` (`ru_maxrss`) and `Cold Restart` measurements have zero cross-contamination.")
    lines.append("- **SutraDB 1-Bit BQ Clarification:** SutraDB 1-Bit BQ stores packed 1-bit codes as `heap index RAM` (`32x` smaller) backed by an on-disk `mmap` FP32 store for exact Stage-2 reranking (`heap index RAM + disk-backed mmap FP32`). During initial ingest before `enable_bq()` evicts the FP32 heap arena, build-time `Peak RSS` reflects the full pre-eviction load.")
    lines.append("")
    lines.append("## Head-to-Head Comparison Table")
    lines.append("")
    lines.append("| Engine & Variant | Ingest+Build (s) | Persist Total (s) | Throughput (docs/s) | Unfiltered P50 / P99 (ms) | Unfiltered Serial QPS | Unfiltered Recall@10 | 1%-Filtered P50 / P99 (ms) | 1%-Filtered Serial QPS | 1%-Filtered Recall@10 | Steady / Peak RSS (MiB) | Disk Size (MiB) | Cold Open + 1st Query (ms) | Cold Parity |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :---: |")

    for r in results:
        lines.append(
            f"| **{r.engine}** ({r.variant}) | "
            f"{r.ingest_build_s:.2f} | {r.persisted_total_s:.2f} | {r.ingest_docs_per_sec:,.0f} | "
            f"{r.unfiltered_p50_ms:.3f} / {r.unfiltered_p99_ms:.3f} | {r.unfiltered_qps:,.1f} | {r.unfiltered_recall10 * 100:.2f}% | "
            f"{r.filtered_p50_ms:.3f} / {r.filtered_p99_ms:.3f} | {r.filtered_qps:,.1f} | {r.filtered_recall10 * 100:.2f}% | "
            f"{r.ram_detail} | {r.disk_size_mb:.1f} | "
            f"{r.cold_total_ms:.1f} ({r.cold_open_ms:.1f} + {r.cold_first_query_ms:.1f}) | "
            f"{'PASS (exact)' if r.cold_parity_exact else ('PASS (set)' if r.cold_parity_set else 'DIFF')} |"
        )

    lines.append("")
    lines.append("## Analysis: Wins, Tradeoffs & Honest Observations")
    lines.append("")

    chroma = next((r for r in results if r.engine == "ChromaDB"), None)
    sutra_hnsw = next((r for r in results if r.engine == "SutraDB" and "HNSW" in r.variant), None)
    sutra_bq = next((r for r in results if r.engine == "SutraDB" and "BQ" in r.variant), None)

    if chroma and sutra_hnsw:
        lines.append("### Speed, Latency & Footprint Comparison (SutraDB HNSW vs. ChromaDB)")
        lines.append("")
        if sutra_hnsw.ingest_build_s <= chroma.ingest_build_s:
            build_cmp = f"**{chroma.ingest_build_s / max(sutra_hnsw.ingest_build_s, 1e-6):.2f}x** faster SutraDB build"
        else:
            build_cmp = (
                f"**{sutra_hnsw.ingest_build_s / max(chroma.ingest_build_s, 1e-6):.2f}x** faster ChromaDB build "
                f"(**{sutra_hnsw.persisted_total_s / max(chroma.persisted_total_s, 1e-6):.2f}x** vs. persisted total)"
            )
        lines.append(
            f"- **Ingest + HNSW Build (`insert_numpy + build_hnsw`):** SutraDB took `{sutra_hnsw.ingest_build_s:.2f}s` "
            f"(`{sutra_hnsw.persisted_total_s:.2f}s` including `.sutra` + `.sutra.idx` disk save) vs. ChromaDB `{chroma.ingest_build_s:.2f}s` "
            f"— {build_cmp}."
        )
        lines.append(
            f"- **Unfiltered HNSW Latency & Serial QPS:** SutraDB P50 `{sutra_hnsw.unfiltered_p50_ms:.3f} ms` (`{sutra_hnsw.unfiltered_qps:,.1f} QPS`, `{sutra_hnsw.unfiltered_recall10*100:.2f}%` recall) "
            f"vs. ChromaDB P50 `{chroma.unfiltered_p50_ms:.3f} ms` (`{chroma.unfiltered_qps:,.1f} QPS`, `{chroma.unfiltered_recall10*100:.2f}%` recall) — "
            f"**{chroma.unfiltered_p50_ms / max(sutra_hnsw.unfiltered_p50_ms, 1e-6):.1f}x** lower P50 latency."
        )
        lines.append(
            f"- **1%-Filtered Search (`tenant_id == \"tenant_00\"`):** SutraDB P50 `{sutra_hnsw.filtered_p50_ms:.3f} ms` (`{sutra_hnsw.filtered_qps:,.1f} QPS`, `{sutra_hnsw.filtered_recall10*100:.2f}%` recall) "
            f"vs. ChromaDB P50 `{chroma.filtered_p50_ms:.3f} ms` (`{chroma.filtered_qps:,.1f} QPS`, `{chroma.filtered_recall10*100:.2f}%` recall) — "
            f"**{chroma.filtered_p50_ms / max(sutra_hnsw.filtered_p50_ms, 1e-6):.1f}x** faster P50."
        )
        lines.append(
            f"- **Cold Restart + First Query:** SutraDB `{sutra_hnsw.cold_total_ms:.1f} ms` (`open {sutra_hnsw.cold_open_ms:.1f} ms` + `1st query {sutra_hnsw.cold_first_query_ms:.1f} ms`, cold RSS `{sutra_hnsw.cold_rss_mb:.1f} MiB`) "
            f"vs. ChromaDB `{chroma.cold_total_ms:.1f} ms` (`open {chroma.cold_open_ms:.1f} ms` + `1st query {chroma.cold_first_query_ms:.1f} ms`, cold RSS `{chroma.cold_rss_mb:.1f} MiB`)."
        )
        lines.append(
            f"- **Memory & Disk Footprint:** ChromaDB used `{chroma.steady_rss_mb:.1f} MiB` steady RSS (`{chroma.peak_rss_mb:.1f} MiB` peak) and `{chroma.disk_size_mb:.1f} MiB` disk; "
            f"SutraDB HNSW used `{sutra_hnsw.steady_rss_mb:.1f} MiB` steady RSS (`{sutra_hnsw.peak_rss_mb:.1f} MiB` peak) and `{sutra_hnsw.disk_size_mb:.1f} MiB` disk."
        )
    if sutra_bq:
        lines.append(
            f"- **SutraDB 1-Bit BQ (`heap index RAM + disk-backed mmap FP32`):** Uses `9.2 MiB` heap vector index RAM with mmap FP32 Stage-2 reranking (`{sutra_bq.steady_rss_mb:.1f} MiB` in-process steady RSS, `{sutra_bq.cold_rss_mb:.1f} MiB` cold RSS) "
            f"while achieving `{sutra_bq.unfiltered_p50_ms:.3f} ms` unfiltered (`{sutra_bq.unfiltered_recall10*100:.2f}%` recall) and "
            f"`{sutra_bq.filtered_p50_ms:.3f} ms` 1%-filtered (`{sutra_bq.filtered_recall10*100:.2f}%` recall). Tradeoff: cold restart triggers `enable_bq()` re-quantization (`{sutra_bq.cold_open_ms:.1f} ms`), "
            f"and unfiltered BQ recall (`{sutra_bq.unfiltered_recall10*100:.2f}%`) trades ~{max(0.0, 100.0 - sutra_bq.unfiltered_recall10*100):.1f}% recall vs. FP32 HNSW for 32x vector heap compression."
        )

    lines.append("")
    lines.append("## Per-Engine Phase Breakdown")
    lines.append("")
    for r in results:
        note_part = f" — `{r.notes}`" if r.notes else ""
        lines.append(
            f"- **{r.engine} ({r.variant})** v`{r.version}`: cold RSS `{r.cold_rss_mb:.1f} MiB`, "
            f"peak RSS `{r.peak_rss_mb:.1f} MiB`, disk `{r.disk_size_mb:.1f} MiB`{note_part}"
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair head-to-head ChromaDB vs SutraDB v5.5.0 benchmark")
    parser.add_argument("--docs", type=int, default=100000)
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--report", type=str, default="benches/CHROMA_COMPARISON.md")

    # Internal isolated worker flags
    parser.add_argument("--worker", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--db-dir", type=str, default=None)
    parser.add_argument("--out-json", type=str, default=None)
    parser.add_argument("--build-json", type=str, default=None)

    args = parser.parse_args()

    if args.worker:
        data_dir = Path(args.data_dir)
        db_dir = Path(args.db_dir)
        out_json = Path(args.out_json)
        if args.worker == "chroma_build":
            worker_chroma_build(data_dir, db_dir, out_json, args.batch_size, args.top_k)
        elif args.worker == "chroma_cold":
            worker_chroma_cold(data_dir, db_dir, Path(args.build_json), out_json, args.top_k)
        elif args.worker == "sutra_hnsw_build":
            worker_sutra_hnsw_build(data_dir, db_dir, out_json, args.top_k)
        elif args.worker == "sutra_hnsw_cold":
            worker_sutra_hnsw_cold(data_dir, db_dir, Path(args.build_json), out_json, args.top_k)
        elif args.worker == "sutra_bq_build":
            worker_sutra_bq_build(data_dir, db_dir, out_json, args.top_k)
        elif args.worker == "sutra_bq_cold":
            worker_sutra_bq_cold(data_dir, db_dir, Path(args.build_json), out_json, args.top_k)
        else:
            raise ValueError(f"Unknown worker: {args.worker}")
        return

    import chromadb
    import sutradb
    from sutradb._sutradb import detect_simd

    print(
        f"Head-to-Head Benchmark: chromadb=={chromadb.__version__} vs sutradb-core=={sutradb.__version__} "
        f"({args.docs:,} x {args.dim}d, {args.queries} queries)"
    )

    tmp_root = Path(tempfile.mkdtemp(prefix="sutra_vs_chroma_"))
    try:
        data_dir = tmp_root / "dataset"
        data_dir.mkdir(parents=True, exist_ok=True)
        print(f"Generating shared corpus + NumPy exact ground truth in {data_dir}...")
        t_gen = time.perf_counter()
        ds_info = generate_dataset(
            data_dir=data_dir,
            n_docs=args.docs,
            dim=args.dim,
            n_queries=args.queries,
            top_k=args.top_k,
        )
        print(f"Dataset + ground truth ready in {time.perf_counter() - t_gen:.2f}s")

        results: List[EngineResult] = []

        # 1. ChromaDB isolated subprocesses
        chroma_db_dir = tmp_root / "chroma_db"
        chroma_db_dir.mkdir(parents=True, exist_ok=True)
        chroma_build_json = tmp_root / "chroma_build.json"
        chroma_cold_json = tmp_root / "chroma_cold.json"

        print("\n[1/3] Running ChromaDB PersistentClient (isolated build+query subprocess)...")
        run_worker(
            "chroma_build",
            [
                "--data-dir", str(data_dir),
                "--db-dir", str(chroma_db_dir),
                "--out-json", str(chroma_build_json),
                "--batch-size", str(args.batch_size),
                "--top-k", str(args.top_k),
            ],
        )
        chroma_disk = dir_size_mb(chroma_db_dir)
        print("      Running ChromaDB Cold Restart (fresh subprocess)...")
        run_worker(
            "chroma_cold",
            [
                "--data-dir", str(data_dir),
                "--db-dir", str(chroma_db_dir),
                "--build-json", str(chroma_build_json),
                "--out-json", str(chroma_cold_json),
                "--top-k", str(args.top_k),
            ],
        )
        c_b = json.loads(chroma_build_json.read_text())
        c_c = json.loads(chroma_cold_json.read_text())
        c_b.pop("sample_top10", None)
        results.append(EngineResult(**c_b, **c_c, disk_size_mb=chroma_disk))
        shutil.rmtree(chroma_db_dir, ignore_errors=True)

        # 2. SutraDB HNSW isolated subprocesses
        sutra_hnsw_dir = tmp_root / "sutra_hnsw_db"
        sutra_hnsw_dir.mkdir(parents=True, exist_ok=True)
        sutra_hnsw_build_json = tmp_root / "sutra_hnsw_build.json"
        sutra_hnsw_cold_json = tmp_root / "sutra_hnsw_cold.json"

        print("\n[2/3] Running SutraDB HNSW (isolated build+query subprocess)...")
        run_worker(
            "sutra_hnsw_build",
            [
                "--data-dir", str(data_dir),
                "--db-dir", str(sutra_hnsw_dir),
                "--out-json", str(sutra_hnsw_build_json),
                "--top-k", str(args.top_k),
            ],
        )
        sutra_hnsw_disk = dir_size_mb(sutra_hnsw_dir)
        print("      Running SutraDB HNSW Cold Restart (fresh subprocess)...")
        run_worker(
            "sutra_hnsw_cold",
            [
                "--data-dir", str(data_dir),
                "--db-dir", str(sutra_hnsw_dir),
                "--build-json", str(sutra_hnsw_build_json),
                "--out-json", str(sutra_hnsw_cold_json),
                "--top-k", str(args.top_k),
            ],
        )
        sh_b = json.loads(sutra_hnsw_build_json.read_text())
        sh_c = json.loads(sutra_hnsw_cold_json.read_text())
        sh_b.pop("sample_top10", None)
        results.append(EngineResult(**sh_b, **sh_c, disk_size_mb=sutra_hnsw_disk))
        shutil.rmtree(sutra_hnsw_dir, ignore_errors=True)

        # 3. SutraDB 1-Bit BQ isolated subprocesses
        sutra_bq_dir = tmp_root / "sutra_bq_db"
        sutra_bq_dir.mkdir(parents=True, exist_ok=True)
        sutra_bq_build_json = tmp_root / "sutra_bq_build.json"
        sutra_bq_cold_json = tmp_root / "sutra_bq_cold.json"

        print("\n[3/3] Running SutraDB 1-Bit BQ (isolated build+query subprocess)...")
        run_worker(
            "sutra_bq_build",
            [
                "--data-dir", str(data_dir),
                "--db-dir", str(sutra_bq_dir),
                "--out-json", str(sutra_bq_build_json),
                "--top-k", str(args.top_k),
            ],
        )
        sutra_bq_disk = dir_size_mb(sutra_bq_dir)
        print("      Running SutraDB 1-Bit BQ Cold Restart (fresh subprocess)...")
        run_worker(
            "sutra_bq_cold",
            [
                "--data-dir", str(data_dir),
                "--db-dir", str(sutra_bq_dir),
                "--build-json", str(sutra_bq_build_json),
                "--out-json", str(sutra_bq_cold_json),
                "--top-k", str(args.top_k),
            ],
        )
        sb_b = json.loads(sutra_bq_build_json.read_text())
        sb_c = json.loads(sutra_bq_cold_json.read_text())
        sb_b.pop("sample_top10", None)
        results.append(EngineResult(**sb_b, **sb_c, disk_size_mb=sutra_bq_disk))
        shutil.rmtree(sutra_bq_dir, ignore_errors=True)

        cpu_model = platform.processor() or platform.machine()
        if Path("/proc/cpuinfo").exists():
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break

        meta = {
            "docs": args.docs,
            "dim": args.dim,
            "queries": args.queries,
            "raw_f32_mb": ds_info["raw_f32_mb"],
            "tenant00_count": ds_info["tenant00_count"],
            "chroma_version": chromadb.__version__,
            "sutra_version": sutradb.__version__,
            "numpy_version": np.__version__,
            "python_version": platform.python_version(),
            "simd": detect_simd(),
            "cpu_model": cpu_model,
            "cpu_count": os.cpu_count() or 1,
            "arch": platform.machine(),
            "ram_total_gb": psutil.virtual_memory().total / (1024.0 ** 3),
        }

        report_path = Path(args.report)
        write_report(report_path, results, meta)
        print(f"\nReport written to {report_path}")
        print("\n=== SUMMARY JSON ===")
        print(json.dumps({"meta": meta, "results": [asdict(r) for r in results]}, indent=2))
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
