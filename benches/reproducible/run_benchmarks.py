#!/usr/bin/env python3
"""
Fair, Process-Isolated Reproducible Benchmark Suite
===================================================

Compares SutraDB (sutradb-core==6.3.0), ChromaDB (PersistentClient), and Qdrant
(real qdrant/qdrant Docker server over localhost gRPC) across three workloads:
  - Workload A: Selective Metadata Filtering (Unfiltered, 1%, 5%) with Recall@10
  - Workload B: Agent Memory Hybrid Retrieval (Exact IDs + Semantic, Hit@1 & Recall@5)
  - Workload C: Memory Footprint (RSS) & Cold Restart across scale presets

Every engine runs in an isolated Python subprocess so heap/RSS measurements
never cross-contaminate across allocators.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import resource
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import psutil

SEED = 42
N_CLUSTERS = 250
NOISE_STD = 0.035
QDRANT_IMAGE = "qdrant/qdrant:v1.20.4"
HNSW_M = 16
HNSW_EF_CONSTRUCT = 100
HNSW_EF_SEARCH = 128

SCALE_PRESETS: Dict[str, Dict[str, int]] = {
    "quick": {
        "docs": 10_000,
        "dim": 384,
        "queries": 100,
        "warmup": 10,
        "top_k": 10,
        "batch_size": 2_500,
        "hybrid_docs": 1_000,
        "hybrid_queries": 50,
        "hybrid_warmup": 5,
    },
    "full": {
        "docs": 50_000,
        "dim": 768,
        "queries": 100,
        "warmup": 10,
        "top_k": 10,
        "batch_size": 2_500,
        "hybrid_docs": 2_500,
        "hybrid_queries": 50,
        "hybrid_warmup": 5,
    },
}

AGENT_SCENARIOS: List[Tuple[str, str, str, str]] = [
    ("token", "Staging gateway API token rotated to {tok} for eu-west canary verification.", "Which gateway canary environment uses token {tok}?", "infra"),
    ("error", "Worker failed during deployment with database deadlock code {tok} on orders shard.", "What triggered deadlock error code {tok} during deployment?", "incident"),
    ("vendor", "Signed multi-region failover SLA with telemetry partner {tok} based in Zurich.", "Who signed the Zurich failover SLA as partner {tok}?", "vendor"),
    ("release", "Regression traced to canary release artifact {tok} built on Thursday.", "Which release artifact tag {tok} introduced the regression?", "release"),
    ("pod", "Container {tok} hit OOMKilled limit at 512MiB during nightly backfill.", "Which container instance {tok} hit OOMKilled during backfill?", "k8s"),
    ("flag", "Feature flag {tok} enables zero-copy WAL compaction for Enterprise tenants.", "What does feature flag {tok} control in production?", "config"),
    ("cert", "Internal mTLS leaf certificate serial {tok} expires next quarter on ingress-2.", "When does mTLS certificate serial {tok} expire?", "security"),
    ("cve", "Patched transitive crate advisory {tok} before cutting production container.", "Which security advisory {tok} was patched before release?", "security"),
    ("shard", "Tenant batch job routed to partition shard {tok} under Tokyo cluster.", "Which cluster hosts partition shard {tok}?", "ops"),
    ("ticket", "Escalation ticket {tok} documented root cause for duplicate webhook retries.", "What was the root cause logged in escalation {tok}?", "incident"),
]


@dataclass
class SelectivityMetrics:
    p50_ms: float
    p95_ms: float
    p99_ms: float
    serial_qps: float
    recall_at_10: float


@dataclass
class WorkloadACResult:
    scale: str
    docs: int
    dim: int
    engine: str
    variant: str
    version: str
    transport: str
    ingest_build_s: float
    persisted_total_s: float
    throughput_docs_per_s: float
    unfiltered: SelectivityMetrics
    filter_1pct: SelectivityMetrics
    filter_5pct: SelectivityMetrics
    steady_rss_mb: float
    peak_rss_mb: float
    server_rss_mb: Optional[float]
    ram_summary: str
    disk_size_mb: float
    cold_open_ms: float
    cold_first_query_ms: float
    cold_total_ms: float
    cold_rss_mb: float
    cold_server_rss_mb: Optional[float]
    cold_parity_exact: bool
    cold_parity_set: bool
    notes: str = ""


@dataclass
class WorkloadBResult:
    scale: str
    hybrid_docs: int
    hybrid_queries: int
    engine: str
    mode: str
    transport: str
    hit_at_1: float
    recall_at_5: float
    p50_ms: float
    p95_ms: float
    notes: str = ""


# ---------------------------------------------------------------------------
# System / Process / Disk Helpers
# ---------------------------------------------------------------------------

def current_rss_mb() -> float:
    gc.collect()
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def peak_rss_mb() -> float:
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


def parse_size_to_mib(raw: str) -> Optional[float]:
    token = raw.strip().split("/", 1)[0].strip()
    m = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]+)$", token)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    factors = {
        "b": 1.0 / (1024.0 * 1024.0),
        "kib": 1.0 / 1024.0,
        "kb": 1000.0 / (1024.0 * 1024.0),
        "mib": 1.0,
        "mb": (1000.0 * 1000.0) / (1024.0 * 1024.0),
        "gib": 1024.0,
        "gb": (1000.0 ** 3) / (1024.0 * 1024.0),
    }
    return val * factors[unit] if unit in factors else None


def find_free_ports() -> Tuple[int, int]:
    sockets = []
    ports = []
    for _ in range(2):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        ports.append(int(s.getsockname()[1]))
        sockets.append(s)
    for s in sockets:
        s.close()
    return ports[0], ports[1]


def pkg_version(name: str, fallback: str = "unknown") -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return fallback


def collect_host_metadata() -> Dict[str, Any]:
    cpu_model = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break

    simd = "unknown"
    try:
        from sutradb._sutradb import detect_simd  # type: ignore

        simd = str(detect_simd())
    except Exception:
        pass

    git_commit = "unknown"
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parent),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        pass

    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit,
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count() or 1,
        "ram_total_gib": round(psutil.virtual_memory().total / (1024.0 ** 3), 2),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "simd": simd,
        "seed": SEED,
        "hnsw": {"M": HNSW_M, "ef_construction": HNSW_EF_CONSTRUCT, "ef_search": HNSW_EF_SEARCH},
        "versions": {
            "sutradb-core": pkg_version("sutradb-core"),
            "chromadb": pkg_version("chromadb"),
            "qdrant-client": pkg_version("qdrant-client"),
            "qdrant-server-image": QDRANT_IMAGE,
            "numpy": pkg_version("numpy"),
            "psutil": pkg_version("psutil"),
        },
    }


# ---------------------------------------------------------------------------
# Docker Qdrant Helpers
# ---------------------------------------------------------------------------

def check_docker_ready() -> Tuple[bool, str]:
    docker_bin = shutil.which("docker")
    if not docker_bin:
        return False, "Docker CLI not found in PATH"
    try:
        proc = subprocess.run(
            [docker_bin, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=8,
        )
        if proc.returncode != 0:
            msg = (proc.stderr or proc.stdout or "docker daemon unreachable").strip()
            return False, f"Docker daemon unavailable: {msg}"
        return True, proc.stdout.strip()
    except Exception as exc:
        return False, f"Docker check failed: {exc}"


def start_qdrant_container(name: str, storage_dir: Path, http_port: int, grpc_port: int) -> float:
    storage_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(storage_dir, 0o777)
    t0 = time.perf_counter()
    subprocess.run(
        [
            "docker", "run", "-d",
            "--name", name,
            "-p", f"127.0.0.1:{http_port}:6333",
            "-p", f"127.0.0.1:{grpc_port}:6334",
            "-v", f"{storage_dir}:/qdrant/storage",
            QDRANT_IMAGE,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    deadline = time.perf_counter() + 45.0
    ready_url = f"http://127.0.0.1:{http_port}/readyz"
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(ready_url, timeout=1.5) as resp:
                if resp.status == 200:
                    return (time.perf_counter() - t0) * 1000.0
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(0.1)
    raise RuntimeError(f"Qdrant container {name} did not become ready within 45s")


def stop_qdrant_container(name: str, remove_storage: Optional[Path] = None) -> None:
    subprocess.run(["docker", "stop", "-t", "15", name], capture_output=True, text=True)
    subprocess.run(["docker", "rm", "-f", name], capture_output=True, text=True)
    if remove_storage and remove_storage.exists():
        # Qdrant writes root-owned files into the bind mount; clean via container before rmtree.
        subprocess.run(
            [
                "docker", "run", "--rm",
                "-v", f"{remove_storage}:/mnt",
                "--entrypoint", "/bin/sh",
                QDRANT_IMAGE,
                "-c", "rm -rf /mnt/* /mnt/.[!.]* 2>/dev/null || true",
            ],
            capture_output=True,
            text=True,
        )
        shutil.rmtree(remove_storage, ignore_errors=True)


def measure_container_dir_mb(storage_dir: Path) -> float:
    proc = subprocess.run(
        [
            "docker", "run", "--rm",
            "-v", f"{storage_dir}:/mnt:ro",
            "--entrypoint", "du",
            QDRANT_IMAGE,
            "-sb", "/mnt",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        bytes_val = int(proc.stdout.strip().split()[0])
        return bytes_val / (1024.0 * 1024.0)
    return dir_size_mb(storage_dir)


def measure_container_rss_mb(name: str) -> Optional[float]:
    proc = subprocess.run(
        ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", name],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    return parse_size_to_mib(proc.stdout.strip())


# ---------------------------------------------------------------------------
# Deterministic Corpus & Exact Ground Truth Generators
# ---------------------------------------------------------------------------

def _make_clustered_vectors(rng: np.random.Generator, n: int, dim: int, centroids: np.ndarray, noise_std: float) -> Tuple[np.ndarray, np.ndarray]:
    assign = rng.integers(0, len(centroids), size=n)
    vecs = centroids[assign] + noise_std * rng.standard_normal((n, dim), dtype=np.float32)
    vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
    return np.ascontiguousarray(vecs, dtype=np.float32), assign.astype(np.int32)


def _exact_topk(queries: np.ndarray, matrix: np.ndarray, idx_map: Optional[np.ndarray], top_k: int) -> List[List[str]]:
    sims = queries @ matrix.T
    out: List[List[str]] = []
    for row in sims:
        local_idx = np.argpartition(row, -top_k)[-top_k:]
        local_idx = local_idx[np.argsort(-row[local_idx])]
        global_idx = idx_map[local_idx] if idx_map is not None else local_idx
        out.append([f"doc_{int(i):06d}" for i in global_idx])
    return out


def generate_workload_ac_corpus(data_dir: Path, cfg: Dict[str, int]) -> Dict[str, Any]:
    rng = np.random.default_rng(SEED)
    n_docs = cfg["docs"]
    dim = cfg["dim"]
    n_q = cfg["queries"]
    warmup = cfg["warmup"]
    top_k = cfg["top_k"]
    total_q = n_q + warmup

    centroids = rng.standard_normal((N_CLUSTERS, dim), dtype=np.float32)
    centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-9)

    vectors, cluster_assign = _make_clustered_vectors(rng, n_docs, dim, centroids, NOISE_STD)
    q_unf, _ = _make_clustered_vectors(rng, total_q, dim, centroids, NOISE_STD)
    q_1pct, _ = _make_clustered_vectors(rng, total_q, dim, centroids, NOISE_STD)
    q_5pct, _ = _make_clustered_vectors(rng, total_q, dim, centroids, NOISE_STD)

    idx_1pct = np.flatnonzero((np.arange(n_docs) % 100) == 0)
    idx_5pct = np.flatnonzero((np.arange(n_docs) % 20) == 0)

    truth = {
        "top_k": top_k,
        "warmup": warmup,
        "gt_unf": _exact_topk(q_unf[warmup:], vectors, None, top_k),
        "gt_1pct": _exact_topk(q_1pct[warmup:], vectors[idx_1pct], idx_1pct, top_k),
        "gt_5pct": _exact_topk(q_5pct[warmup:], vectors[idx_5pct], idx_5pct, top_k),
        "count_1pct": int(len(idx_1pct)),
        "count_5pct": int(len(idx_5pct)),
    }

    np.save(data_dir / "vectors.npy", vectors)
    np.save(data_dir / "q_unf.npy", q_unf)
    np.save(data_dir / "q_1pct.npy", q_1pct)
    np.save(data_dir / "q_5pct.npy", q_5pct)
    np.save(data_dir / "cluster_assign.npy", cluster_assign)
    (data_dir / "truth_ac.json").write_text(json.dumps(truth))
    return {
        "raw_f32_mb": (n_docs * dim * 4.0) / (1024.0 * 1024.0),
        "count_1pct": truth["count_1pct"],
        "count_5pct": truth["count_5pct"],
    }


def load_workload_ac_inputs(data_dir: Path) -> Dict[str, Any]:
    vectors = np.load(data_dir / "vectors.npy")
    cluster_assign = np.load(data_dir / "cluster_assign.npy")
    truth = json.loads((data_dir / "truth_ac.json").read_text())
    n_docs = vectors.shape[0]
    ids = [f"doc_{i:06d}" for i in range(n_docs)]
    texts = [f"document {i} tenant_{i % 100:02d} bucket b_{i % 20:02d} topic_{int(cluster_assign[i])}" for i in range(n_docs)]
    metadatas = [{"tenant_id": f"tenant_{i % 100:02d}", "bucket_20": f"b_{i % 20:02d}"} for i in range(n_docs)]
    return {
        "vectors": vectors,
        "q_unf": np.load(data_dir / "q_unf.npy"),
        "q_1pct": np.load(data_dir / "q_1pct.npy"),
        "q_5pct": np.load(data_dir / "q_5pct.npy"),
        "ids": ids,
        "texts": texts,
        "metadatas": metadatas,
        "gt_unf": [set(x) for x in truth["gt_unf"]],
        "gt_1pct": [set(x) for x in truth["gt_1pct"]],
        "gt_5pct": [set(x) for x in truth["gt_5pct"]],
        "warmup": int(truth["warmup"]),
        "top_k": int(truth["top_k"]),
    }


def generate_workload_b_corpus(data_dir: Path, cfg: Dict[str, int]) -> None:
    rng = np.random.default_rng(SEED + 101)
    n_docs = cfg["hybrid_docs"]
    n_q = cfg["hybrid_queries"]
    warmup = cfg["hybrid_warmup"]
    dim = 384
    n_clusters = max(50, n_docs // 10)
    n_scenarios = len(AGENT_SCENARIOS)

    phrases = [
        "Production deployment verification note for",
        "Weekly architecture sync summary recorded around",
        "On-call handoff checklist updated for",
        "Automated CI canary telemetry alert captured in",
        "Post-incident engineering review tracked for",
    ]
    domains = [
        "gateway", "postgres", "failover", "kubernetes", "billing",
        "certificate", "webhook", "shard", "compaction", "auth",
    ]

    topic_centroids = rng.standard_normal((n_clusters, dim), dtype=np.float32)
    topic_centroids /= np.maximum(np.linalg.norm(topic_centroids, axis=1, keepdims=True), 1e-9)

    vectors = np.zeros((n_docs, dim), dtype=np.float32)
    ids: List[str] = []
    texts: List[str] = []
    tokens: List[str] = []
    metadatas: List[Dict[str, Any]] = []

    for i in range(n_docs):
        c_idx = i % n_clusters
        kind, _, _, tag = AGENT_SCENARIOS[c_idx % n_scenarios]
        if i == 0:
            tok = "sk-stg-0041"
        elif kind == "token":
            tok = f"sk-stg-{i + 1000:04d}"
        elif kind == "error":
            tok = f"ERR_PG_{40000 + i}"
        elif kind == "vendor":
            tok = f"Kestrel-{i}x"
        elif kind == "release":
            tok = f"rel-v6.2.{i}"
        elif kind == "pod":
            tok = f"pod-eu3-auth-{i:04d}"
        elif kind == "flag":
            tok = f"ff_wal_tier_{i:04d}"
        elif kind == "cert":
            tok = f"cert-99a{i:04d}"
        elif kind == "cve":
            tok = f"CVE-2026-{1000 + i:04d}"
        elif kind == "shard":
            tok = f"shard-ap1-{i:04d}"
        else:
            tok = f"INC-{8000 + i}"

        phrase = phrases[(i // n_clusters) % len(phrases)]
        domain = domains[c_idx % len(domains)]
        vec = topic_centroids[c_idx] + 0.04 * rng.standard_normal(dim).astype(np.float32)
        vec /= max(float(np.linalg.norm(vec)), 1e-9)
        vectors[i] = vec
        ids.append(f"mem_{i:05d}")
        tokens.append(tok)
        texts.append(f"{phrase} {domain}: reference {tok} verified active.")
        metadatas.append({"category": tag, "domain": domain, "exact_token": tok})

    target_indices = np.linspace(0, n_docs - 1, num=n_q + warmup, dtype=int)
    # Keep index 0 (`sk-stg-0041`) inside the measured set, not warmup
    target_indices = np.roll(target_indices, warmup)
    q_vectors = np.zeros((len(target_indices), dim), dtype=np.float32)
    q_texts: List[str] = []
    q_targets: List[str] = []
    for pos, doc_idx in enumerate(target_indices):
        c_idx = int(doc_idx) % n_clusters
        domain = domains[c_idx % len(domains)]
        qv = topic_centroids[c_idx] + 0.05 * rng.standard_normal(dim).astype(np.float32)
        qv /= max(float(np.linalg.norm(qv)), 1e-9)
        q_vectors[pos] = qv
        q_texts.append(f"Find {domain} agent memory mentioning {tokens[int(doc_idx)]}")
        q_targets.append(ids[int(doc_idx)])

    np.save(data_dir / "hybrid_vectors.npy", np.ascontiguousarray(vectors, dtype=np.float32))
    np.save(data_dir / "hybrid_q_vectors.npy", np.ascontiguousarray(q_vectors, dtype=np.float32))
    (data_dir / "hybrid_meta.json").write_text(
        json.dumps(
            {
                "ids": ids,
                "texts": texts,
                "metadatas": metadatas,
                "q_texts": q_texts,
                "q_targets": q_targets,
                "warmup": warmup,
            }
        )
    )


# ---------------------------------------------------------------------------
# Evaluation Loops
# ---------------------------------------------------------------------------

def eval_selectivity(
    query_fn: Callable[[np.ndarray], List[str]],
    queries: np.ndarray,
    truth_sets: List[set],
    warmup: int,
    top_k: int,
) -> Tuple[SelectivityMetrics, List[List[str]]]:
    for i in range(warmup):
        _ = query_fn(queries[i])

    measured_q = queries[warmup:]
    lat_ms: List[float] = []
    hits = 0
    sample_top10: List[List[str]] = []

    for idx, (qv, truth) in enumerate(zip(measured_q, truth_sets)):
        t0 = time.perf_counter()
        pred = query_fn(qv)[:top_k]
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        hits += len(set(pred) & truth)
        if idx < 5:
            sample_top10.append(list(pred))

    mean_ms = float(np.mean(lat_ms))
    metrics = SelectivityMetrics(
        p50_ms=float(np.percentile(lat_ms, 50)),
        p95_ms=float(np.percentile(lat_ms, 95)),
        p99_ms=float(np.percentile(lat_ms, 99)),
        serial_qps=1000.0 / max(mean_ms, 1e-6),
        recall_at_10=hits / max(len(measured_q) * top_k, 1),
    )
    return metrics, sample_top10


def eval_hybrid_queries(
    query_fn: Callable[[np.ndarray, str], List[str]],
    q_vectors: np.ndarray,
    q_texts: List[str],
    q_targets: List[str],
    warmup: int,
) -> Dict[str, float]:
    for i in range(warmup):
        _ = query_fn(q_vectors[i], q_texts[i])

    lat_ms: List[float] = []
    hit1 = 0
    recall5 = 0
    total = len(q_targets) - warmup
    for i in range(warmup, len(q_targets)):
        t0 = time.perf_counter()
        pred = query_fn(q_vectors[i], q_texts[i])[:5]
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        target = q_targets[i]
        if pred and pred[0] == target:
            hit1 += 1
        if target in pred:
            recall5 += 1

    return {
        "hit_at_1": hit1 / max(total, 1),
        "recall_at_5": recall5 / max(total, 1),
        "p50_ms": float(np.percentile(lat_ms, 50)),
        "p95_ms": float(np.percentile(lat_ms, 95)),
    }


# ---------------------------------------------------------------------------
# Subprocess Workers: Workloads A & C
# ---------------------------------------------------------------------------

def worker_sutra_ac_build(data_dir: Path, db_dir: Path, out_json: Path, variant: str) -> None:
    import sutradb
    from sutradb import Collection, Metric

    inp = load_workload_ac_inputs(data_dir)
    vectors = inp["vectors"]
    n_docs, dim = vectors.shape
    top_k = inp["top_k"]
    warmup = inp["warmup"]
    is_bq = variant == "bq"
    snap_path = db_dir / ("bench_bq.sutra" if is_bq else "bench_hnsw.sutra")

    q_unf, gt_unf = inp["q_unf"], inp["gt_unf"]
    q_1pct, gt_1pct = inp["q_1pct"], inp["gt_1pct"]
    q_5pct, gt_5pct = inp["q_5pct"], inp["gt_5pct"]

    col = Collection(snap_path.stem, dimension=dim, metric=Metric.COSINE, storage_path=snap_path)
    # Keep bulk ingest in a single memtable until build_hnsw/enable_bq completes, then save() flushes indexed LSM segment.
    col.set_memtable_max_docs(max(n_docs + 1, 100_000))
    t0 = time.perf_counter()
    col._native.insert_numpy(vectors=vectors, ids=inp["ids"], texts=inp["texts"], metadatas=inp["metadatas"])
    insert_s = time.perf_counter() - t0

    del vectors, inp
    gc.collect()

    build_s = 0.0
    save_s = 0.0
    bq_s = 0.0
    if is_bq:
        t1 = time.perf_counter()
        col.enable_bq()
        bq_s = time.perf_counter() - t1
        t2 = time.perf_counter()
        col.save()
        save_s = time.perf_counter() - t2
        ingest_build_s = insert_s + bq_s
        persisted_total_s = insert_s + bq_s + save_s
        label = "1-Bit BQ (32x Packed Heap + Mmap FP32)"
        note = f"insert_numpy={insert_s:.2f}s, enable_bq={bq_s:.2f}s, save(.lsm)={save_s:.2f}s"
    else:
        t1 = time.perf_counter()
        col.build_hnsw(m=HNSW_M, ef_construction=HNSW_EF_CONSTRUCT, ef_search=HNSW_EF_SEARCH)
        build_s = time.perf_counter() - t1
        t2 = time.perf_counter()
        col.save()
        save_s = time.perf_counter() - t2
        ingest_build_s = insert_s + build_s
        persisted_total_s = insert_s + build_s + save_s
        label = f"HNSW (M={HNSW_M}, ef_c={HNSW_EF_CONSTRUCT}, ef_s={HNSW_EF_SEARCH})"
        note = f"insert_numpy={insert_s:.2f}s, build_hnsw={build_s:.2f}s, save(.lsm)={save_s:.2f}s"

    use_ann = not is_bq
    unf, sample_top10 = eval_selectivity(
        lambda qv: [r.id for r in col.query(vector=qv, top_k=top_k, hybrid=False, use_ann=use_ann)],
        q_unf, gt_unf, warmup, top_k,
    )
    flt1, _ = eval_selectivity(
        lambda qv: [r.id for r in col.query(vector=qv, filter={"tenant_id": "tenant_00"}, top_k=top_k, hybrid=False, use_ann=use_ann)],
        q_1pct, gt_1pct, warmup, top_k,
    )
    flt5, _ = eval_selectivity(
        lambda qv: [r.id for r in col.query(vector=qv, filter={"bucket_20": "b_00"}, top_k=top_k, hybrid=False, use_ann=use_ann)],
        q_5pct, gt_5pct, warmup, top_k,
    )

    st = col.stats()
    vec_ram = float(st.get("vector_memory_mb", 0.0))
    steady_mb = current_rss_mb()
    peak_mb = max(peak_rss_mb(), steady_mb)
    ram_detail = (
        f"{vec_ram:.1f} MiB heap BQ + mmap FP32 ({steady_mb:.1f} MiB steady / {peak_mb:.1f} MiB peak)"
        if is_bq
        else f"{steady_mb:.1f} MiB steady ({peak_mb:.1f} MiB peak)"
    )

    out = {
        "engine": "SutraDB",
        "variant": label,
        "version": sutradb.__version__,
        "transport": "Embedded (In-Process Rust PyO3)",
        "docs": int(n_docs),
        "dim": int(dim),
        "ingest_build_s": ingest_build_s,
        "persisted_total_s": persisted_total_s,
        "throughput_docs_per_s": n_docs / max(ingest_build_s, 1e-6),
        "unfiltered": asdict(unf),
        "filter_1pct": asdict(flt1),
        "filter_5pct": asdict(flt5),
        "steady_rss_mb": steady_mb,
        "peak_rss_mb": peak_mb,
        "server_rss_mb": None,
        "ram_summary": ram_detail,
        "sample_top10": sample_top10,
        "notes": note,
    }
    out_json.write_text(json.dumps(out))


def worker_sutra_ac_cold(data_dir: Path, db_dir: Path, build_json: Path, out_json: Path, variant: str) -> None:
    from sutradb import Collection, Metric

    q_unf = np.load(data_dir / "q_unf.npy")
    truth = json.loads((data_dir / "truth_ac.json").read_text())
    warmup = int(truth["warmup"])
    top_k = int(truth["top_k"])
    dim = q_unf.shape[1]
    is_bq = variant == "bq"
    snap_path = db_dir / ("bench_bq.sutra" if is_bq else "bench_hnsw.sutra")
    expected_top10 = json.loads(build_json.read_text())["sample_top10"]

    t0 = time.perf_counter()
    col = Collection(snap_path.stem, dimension=dim, metric=Metric.COSINE, storage_path=snap_path)
    col.load()
    if is_bq and not col.stats().get("quantized_bq"):
        col.enable_bq()
    open_ms = (time.perf_counter() - t0) * 1000.0

    use_ann = not is_bq
    t_q0 = time.perf_counter()
    first_res = [r.id for r in col.query(vector=q_unf[warmup], top_k=top_k, hybrid=False, use_ann=use_ann)]
    first_q_ms = (time.perf_counter() - t_q0) * 1000.0

    post_samples = [first_res] + [
        [r.id for r in col.query(vector=q_unf[warmup + i], top_k=top_k, hybrid=False, use_ann=use_ann)]
        for i in range(1, 5)
    ]
    out = {
        "cold_open_ms": open_ms,
        "cold_first_query_ms": first_q_ms,
        "cold_total_ms": open_ms + first_q_ms,
        "cold_rss_mb": current_rss_mb(),
        "cold_server_rss_mb": None,
        "cold_parity_exact": post_samples == expected_top10,
        "cold_parity_set": all(set(a) == set(b) for a, b in zip(post_samples, expected_top10)),
    }
    out_json.write_text(json.dumps(out))


def worker_chroma_ac_build(data_dir: Path, db_dir: Path, out_json: Path, batch_size: int) -> None:
    import chromadb
    from chromadb.config import Settings

    inp = load_workload_ac_inputs(data_dir)
    vectors = inp["vectors"]
    n_docs, dim = vectors.shape
    top_k = inp["top_k"]
    warmup = inp["warmup"]

    q_unf, gt_unf = inp["q_unf"], inp["gt_unf"]
    q_1pct, gt_1pct = inp["q_1pct"], inp["gt_1pct"]
    q_5pct, gt_5pct = inp["q_5pct"], inp["gt_5pct"]

    client = chromadb.PersistentClient(path=str(db_dir), settings=Settings(anonymized_telemetry=False))
    col = client.get_or_create_collection(
        "bench",
        metadata={
            "hnsw:space": "cosine",
            "hnsw:M": HNSW_M,
            "hnsw:construction_ef": HNSW_EF_CONSTRUCT,
            "hnsw:search_ef": HNSW_EF_SEARCH,
        },
    )

    t0 = time.perf_counter()
    for s in range(0, n_docs, batch_size):
        e = min(s + batch_size, n_docs)
        col.add(
            ids=inp["ids"][s:e],
            embeddings=vectors[s:e],
            metadatas=inp["metadatas"][s:e],
            documents=inp["texts"][s:e],
        )
    ingest_build_s = time.perf_counter() - t0

    del vectors, inp
    gc.collect()

    unf, sample_top10 = eval_selectivity(
        lambda qv: list(col.query(query_embeddings=qv[None, :], n_results=top_k)["ids"][0]),
        q_unf, gt_unf, warmup, top_k,
    )
    flt1, _ = eval_selectivity(
        lambda qv: list(col.query(query_embeddings=qv[None, :], n_results=top_k, where={"tenant_id": "tenant_00"})["ids"][0]),
        q_1pct, gt_1pct, warmup, top_k,
    )
    flt5, _ = eval_selectivity(
        lambda qv: list(col.query(query_embeddings=qv[None, :], n_results=top_k, where={"bucket_20": "b_00"})["ids"][0]),
        q_5pct, gt_5pct, warmup, top_k,
    )

    steady_mb = current_rss_mb()
    peak_mb = max(peak_rss_mb(), steady_mb)
    out = {
        "engine": "ChromaDB",
        "variant": f"PersistentClient (HNSW M={HNSW_M}, ef_c={HNSW_EF_CONSTRUCT}, ef_s={HNSW_EF_SEARCH})",
        "version": chromadb.__version__,
        "transport": "Embedded (In-Process Rust/SQLite)",
        "docs": int(n_docs),
        "dim": int(dim),
        "ingest_build_s": ingest_build_s,
        "persisted_total_s": ingest_build_s,
        "throughput_docs_per_s": n_docs / max(ingest_build_s, 1e-6),
        "unfiltered": asdict(unf),
        "filter_1pct": asdict(flt1),
        "filter_5pct": asdict(flt5),
        "steady_rss_mb": steady_mb,
        "peak_rss_mb": peak_mb,
        "server_rss_mb": None,
        "ram_summary": f"{steady_mb:.1f} MiB steady ({peak_mb:.1f} MiB peak)",
        "sample_top10": sample_top10,
        "notes": f"batch_size={batch_size}",
    }
    out_json.write_text(json.dumps(out))


def worker_chroma_ac_cold(data_dir: Path, db_dir: Path, build_json: Path, out_json: Path) -> None:
    import chromadb
    from chromadb.config import Settings

    q_unf = np.load(data_dir / "q_unf.npy")
    truth = json.loads((data_dir / "truth_ac.json").read_text())
    warmup = int(truth["warmup"])
    top_k = int(truth["top_k"])
    expected_top10 = json.loads(build_json.read_text())["sample_top10"]

    t0 = time.perf_counter()
    client = chromadb.PersistentClient(path=str(db_dir), settings=Settings(anonymized_telemetry=False))
    col = client.get_collection("bench")
    open_ms = (time.perf_counter() - t0) * 1000.0

    t_q0 = time.perf_counter()
    first_res = list(col.query(query_embeddings=q_unf[warmup][None, :], n_results=top_k)["ids"][0])
    first_q_ms = (time.perf_counter() - t_q0) * 1000.0

    post_samples = [first_res] + [
        list(col.query(query_embeddings=q_unf[warmup + i][None, :], n_results=top_k)["ids"][0])
        for i in range(1, 5)
    ]
    out = {
        "cold_open_ms": open_ms,
        "cold_first_query_ms": first_q_ms,
        "cold_total_ms": open_ms + first_q_ms,
        "cold_rss_mb": current_rss_mb(),
        "cold_server_rss_mb": None,
        "cold_parity_exact": post_samples == expected_top10,
        "cold_parity_set": all(set(a) == set(b) for a, b in zip(post_samples, expected_top10)),
    }
    out_json.write_text(json.dumps(out))


def worker_qdrant_ac_build(
    data_dir: Path,
    out_json: Path,
    http_port: int,
    grpc_port: int,
    batch_size: int,
) -> None:
    from qdrant_client import QdrantClient, models

    inp = load_workload_ac_inputs(data_dir)
    vectors = inp["vectors"]
    n_docs, dim = vectors.shape
    top_k = inp["top_k"]
    warmup = inp["warmup"]

    q_unf, gt_unf = inp["q_unf"], inp["gt_unf"]
    q_1pct, gt_1pct = inp["q_1pct"], inp["gt_1pct"]
    q_5pct, gt_5pct = inp["q_5pct"], inp["gt_5pct"]

    client = QdrantClient(host="127.0.0.1", port=http_port, grpc_port=grpc_port, prefer_grpc=True, timeout=60)
    t0 = time.perf_counter()
    client.create_collection(
        collection_name="bench",
        vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE, on_disk=False),
        hnsw_config=models.HnswConfigDiff(m=HNSW_M, ef_construct=HNSW_EF_CONSTRUCT),
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1000),
    )
    client.create_payload_index("bench", "tenant_id", models.PayloadSchemaType.KEYWORD, wait=True)
    client.create_payload_index("bench", "bucket_20", models.PayloadSchemaType.KEYWORD, wait=True)

    for s in range(0, n_docs, batch_size):
        e = min(s + batch_size, n_docs)
        client.upsert(
            collection_name="bench",
            points=models.Batch(
                ids=list(range(s, e)),
                vectors=vectors[s:e].tolist(),
                payloads=inp["metadatas"][s:e],
            ),
            wait=True,
        )

    del vectors, inp
    gc.collect()

    deadline = time.perf_counter() + 120.0
    while time.perf_counter() < deadline:
        info = client.get_collection("bench")
        if info.status == models.CollectionStatus.GREEN and (info.points_count or 0) == n_docs:
            break
        time.sleep(0.2)
    ingest_build_s = time.perf_counter() - t0

    sp = models.SearchParams(hnsw_ef=HNSW_EF_SEARCH, exact=False)
    flt_1pct_obj = models.Filter(must=[models.FieldCondition(key="tenant_id", match=models.MatchValue(value="tenant_00"))])
    flt_5pct_obj = models.Filter(must=[models.FieldCondition(key="bucket_20", match=models.MatchValue(value="b_00"))])

    def q_unf_fn(qv: np.ndarray) -> List[str]:
        res = client.query_points("bench", query=qv.tolist(), search_params=sp, limit=top_k, with_payload=False)
        return [f"doc_{int(p.id):06d}" for p in res.points]

    def q_flt1_fn(qv: np.ndarray) -> List[str]:
        res = client.query_points("bench", query=qv.tolist(), query_filter=flt_1pct_obj, search_params=sp, limit=top_k, with_payload=False)
        return [f"doc_{int(p.id):06d}" for p in res.points]

    def q_flt5_fn(qv: np.ndarray) -> List[str]:
        res = client.query_points("bench", query=qv.tolist(), query_filter=flt_5pct_obj, search_params=sp, limit=top_k, with_payload=False)
        return [f"doc_{int(p.id):06d}" for p in res.points]

    unf, sample_top10 = eval_selectivity(q_unf_fn, q_unf, gt_unf, warmup, top_k)
    flt1, _ = eval_selectivity(q_flt1_fn, q_1pct, gt_1pct, warmup, top_k)
    flt5, _ = eval_selectivity(q_flt5_fn, q_5pct, gt_5pct, warmup, top_k)

    steady_mb = current_rss_mb()
    peak_mb = max(peak_rss_mb(), steady_mb)
    out = {
        "engine": "Qdrant",
        "variant": f"Docker Server {QDRANT_IMAGE.split(':')[1]} (HNSW M={HNSW_M}, ef_c={HNSW_EF_CONSTRUCT}, ef_s={HNSW_EF_SEARCH})",
        "version": f"server={QDRANT_IMAGE.split(':')[1]}, client={pkg_version('qdrant-client')}",
        "transport": "Client-Server (Docker localhost gRPC)",
        "docs": int(n_docs),
        "dim": int(dim),
        "ingest_build_s": ingest_build_s,
        "persisted_total_s": ingest_build_s,
        "throughput_docs_per_s": n_docs / max(ingest_build_s, 1e-6),
        "unfiltered": asdict(unf),
        "filter_1pct": asdict(flt1),
        "filter_5pct": asdict(flt5),
        "steady_rss_mb": steady_mb,
        "peak_rss_mb": peak_mb,
        "sample_top10": sample_top10,
        "notes": f"gRPC prefer_grpc=True, payload keyword indexes on tenant_id & bucket_20, batch={batch_size}",
    }
    out_json.write_text(json.dumps(out))


def worker_qdrant_ac_cold(
    data_dir: Path,
    build_json: Path,
    out_json: Path,
    http_port: int,
    grpc_port: int,
    container_ready_ms: float,
) -> None:
    from qdrant_client import QdrantClient, models

    q_unf = np.load(data_dir / "q_unf.npy")
    truth = json.loads((data_dir / "truth_ac.json").read_text())
    warmup = int(truth["warmup"])
    top_k = int(truth["top_k"])
    expected_top10 = json.loads(build_json.read_text())["sample_top10"]
    sp = models.SearchParams(hnsw_ef=HNSW_EF_SEARCH, exact=False)

    t_client = time.perf_counter()
    client = QdrantClient(host="127.0.0.1", port=http_port, grpc_port=grpc_port, prefer_grpc=True, timeout=60)
    connect_ms = (time.perf_counter() - t_client) * 1000.0

    t_q0 = time.perf_counter()
    res0 = client.query_points("bench", query=q_unf[warmup].tolist(), search_params=sp, limit=top_k, with_payload=False)
    first_q_ms = (time.perf_counter() - t_q0) * 1000.0
    first_res = [f"doc_{int(p.id):06d}" for p in res0.points]

    post_samples = [first_res]
    for i in range(1, 5):
        res = client.query_points("bench", query=q_unf[warmup + i].tolist(), search_params=sp, limit=top_k, with_payload=False)
        post_samples.append([f"doc_{int(p.id):06d}" for p in res.points])

    open_ms = container_ready_ms + connect_ms
    out = {
        "cold_open_ms": open_ms,
        "cold_first_query_ms": first_q_ms,
        "cold_total_ms": open_ms + first_q_ms,
        "cold_rss_mb": current_rss_mb(),
        "cold_parity_exact": post_samples == expected_top10,
        "cold_parity_set": all(set(a) == set(b) for a, b in zip(post_samples, expected_top10)),
    }
    out_json.write_text(json.dumps(out))


# ---------------------------------------------------------------------------
# Subprocess Workers: Workload B (Agent Memory Hybrid Retrieval)
# ---------------------------------------------------------------------------

def worker_hybrid_sutra(data_dir: Path, db_dir: Path, out_json: Path, mode_key: str) -> None:
    from sutradb import Collection, Metric

    vectors = np.load(data_dir / "hybrid_vectors.npy")
    q_vectors = np.load(data_dir / "hybrid_q_vectors.npy")
    meta = json.loads((data_dir / "hybrid_meta.json").read_text())

    col = Collection("agent_mem", dimension=vectors.shape[1], metric=Metric.COSINE, storage_path=db_dir / "agent_mem.sutra")
    col._native.insert_numpy(vectors=vectors, ids=meta["ids"], texts=meta["texts"], metadatas=meta["metadatas"])
    col.build_hnsw(m=HNSW_M, ef_construction=HNSW_EF_CONSTRUCT, ef_search=HNSW_EF_SEARCH)

    def q_fn(qv: np.ndarray, qtext: str) -> List[str]:
        if mode_key == "hybrid_alpha":
            hits = col.query(vector=qv, text=qtext, top_k=5, hybrid=True, alpha=0.25, use_ann=True)
        elif mode_key == "hybrid_default":
            hits = col.query(vector=qv, text=qtext, top_k=5, hybrid=True, dense_weight=1.0, bm25_weight=1.0, use_ann=True)
        else:
            hits = col.query(vector=qv, top_k=5, hybrid=False, use_ann=True)
        return [h.id for h in hits]

    labels = {
        "hybrid_alpha": ("Native Hybrid (BM25 + Vector RRF, alpha=0.25)", "Native BM25 + RRF k=60 (exact-ID tuned alpha=0.25)"),
        "hybrid_default": ("Native Hybrid (BM25 + Vector RRF, 1.0/1.0)", "Native BM25 + RRF k=60 (equal default weights)"),
        "dense": ("Dense-Only (HNSW)", "Dense HNSW ablation (hybrid=False)"),
    }
    mode_label, note = labels[mode_key]
    res = eval_hybrid_queries(q_fn, q_vectors, meta["q_texts"], meta["q_targets"], int(meta["warmup"]))
    out = {
        "engine": "SutraDB",
        "mode": mode_label,
        "transport": "Embedded (In-Process Rust PyO3)",
        **res,
        "notes": note,
    }
    out_json.write_text(json.dumps(out))


def worker_hybrid_chroma(data_dir: Path, db_dir: Path, out_json: Path) -> None:
    import chromadb
    from chromadb.config import Settings

    vectors = np.load(data_dir / "hybrid_vectors.npy")
    q_vectors = np.load(data_dir / "hybrid_q_vectors.npy")
    meta = json.loads((data_dir / "hybrid_meta.json").read_text())

    client = chromadb.PersistentClient(path=str(db_dir), settings=Settings(anonymized_telemetry=False))
    col = client.get_or_create_collection(
        "agent_mem",
        metadata={"hnsw:space": "cosine", "hnsw:M": HNSW_M, "hnsw:construction_ef": HNSW_EF_CONSTRUCT, "hnsw:search_ef": HNSW_EF_SEARCH},
    )
    col.add(ids=meta["ids"], embeddings=vectors, metadatas=meta["metadatas"], documents=meta["texts"])

    res = eval_hybrid_queries(
        lambda qv, _: list(col.query(query_embeddings=qv[None, :], n_results=5)["ids"][0]),
        q_vectors, meta["q_texts"], meta["q_targets"], int(meta["warmup"]),
    )
    out = {
        "engine": "ChromaDB",
        "mode": "Dense-Only (Default HNSW)",
        "transport": "Embedded (PersistentClient)",
        **res,
        "notes": "Standard dense vector search (no built-in BM25 RRF fusion)",
    }
    out_json.write_text(json.dumps(out))


def worker_hybrid_qdrant(data_dir: Path, out_json: Path, http_port: int, grpc_port: int) -> None:
    from qdrant_client import QdrantClient, models

    vectors = np.load(data_dir / "hybrid_vectors.npy")
    q_vectors = np.load(data_dir / "hybrid_q_vectors.npy")
    meta = json.loads((data_dir / "hybrid_meta.json").read_text())
    ids = meta["ids"]

    client = QdrantClient(host="127.0.0.1", port=http_port, grpc_port=grpc_port, prefer_grpc=True, timeout=60)
    client.create_collection(
        collection_name="agent_mem",
        vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE, on_disk=False),
        hnsw_config=models.HnswConfigDiff(m=HNSW_M, ef_construct=HNSW_EF_CONSTRUCT),
    )
    client.upsert(
        collection_name="agent_mem",
        points=models.Batch(ids=list(range(len(ids))), vectors=vectors.tolist(), payloads=meta["metadatas"]),
        wait=True,
    )
    deadline = time.perf_counter() + 30.0
    while time.perf_counter() < deadline:
        info = client.get_collection("agent_mem")
        if info.status == models.CollectionStatus.GREEN and (info.points_count or 0) == len(ids):
            break
        time.sleep(0.1)

    sp = models.SearchParams(hnsw_ef=HNSW_EF_SEARCH, exact=False)

    def q_fn(qv: np.ndarray, _: str) -> List[str]:
        res = client.query_points("agent_mem", query=qv.tolist(), search_params=sp, limit=5, with_payload=False)
        return [ids[int(p.id)] for p in res.points]

    res = eval_hybrid_queries(q_fn, q_vectors, meta["q_texts"], meta["q_targets"], int(meta["warmup"]))
    out = {
        "engine": "Qdrant",
        "mode": "Dense-Only (Default HNSW)",
        "transport": "Client-Server (Docker localhost gRPC)",
        **res,
        "notes": "Dense baseline; sparse/BM25 requires client-side SPLADE/FastEmbed vectors",
    }
    out_json.write_text(json.dumps(out))


# ---------------------------------------------------------------------------
# Subprocess Runner & Suite Orchestrator
# ---------------------------------------------------------------------------

def run_worker(worker_name: str, extra_args: List[str]) -> None:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", worker_name] + extra_args
    subprocess.run(cmd, check=True, text=True)


def run_scale_suite(
    scale_name: str,
    cfg: Dict[str, int],
    docker_ok: bool,
    docker_note: str,
) -> Dict[str, Any]:
    tmp_root = Path(tempfile.mkdtemp(prefix=f"sutra_bench_{scale_name}_", dir="/tmp"))
    ac_results: List[WorkloadACResult] = []
    b_results: List[WorkloadBResult] = []
    try:
        data_dir = tmp_root / "dataset"
        data_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[{scale_name}] Generating corpus ({cfg['docs']:,} x {cfg['dim']}d) + exact ground truth...")
        ds_info = generate_workload_ac_corpus(data_dir, cfg)
        generate_workload_b_corpus(data_dir, cfg)

        # 1. SutraDB HNSW & 1-Bit BQ (isolated subprocesses)
        for variant_key in ("hnsw", "bq"):
            db_dir = tmp_root / f"sutra_{variant_key}"
            db_dir.mkdir(parents=True, exist_ok=True)
            b_json = tmp_root / f"sutra_{variant_key}_build.json"
            c_json = tmp_root / f"sutra_{variant_key}_cold.json"
            print(f"[{scale_name}] Running SutraDB ({variant_key}) build + Workload A...")
            run_worker(f"sutra_{variant_key}_build", ["--data-dir", str(data_dir), "--db-dir", str(db_dir), "--out-json", str(b_json)])
            disk_mb = dir_size_mb(db_dir)
            print(f"[{scale_name}] Running SutraDB ({variant_key}) cold restart...")
            run_worker(f"sutra_{variant_key}_cold", ["--data-dir", str(data_dir), "--db-dir", str(db_dir), "--build-json", str(b_json), "--out-json", str(c_json)])
            bd = json.loads(b_json.read_text())
            cd = json.loads(c_json.read_text())
            bd.pop("sample_top10", None)
            ac_results.append(WorkloadACResult(
                scale=scale_name,
                unfiltered=SelectivityMetrics(**bd.pop("unfiltered")),
                filter_1pct=SelectivityMetrics(**bd.pop("filter_1pct")),
                filter_5pct=SelectivityMetrics(**bd.pop("filter_5pct")),
                disk_size_mb=disk_mb,
                **bd,
                **cd,
            ))
            shutil.rmtree(db_dir, ignore_errors=True)

        # 2. ChromaDB PersistentClient (isolated subprocesses)
        chroma_dir = tmp_root / "chroma_db"
        chroma_dir.mkdir(parents=True, exist_ok=True)
        cb_json = tmp_root / "chroma_build.json"
        cc_json = tmp_root / "chroma_cold.json"
        print(f"[{scale_name}] Running ChromaDB PersistentClient build + Workload A...")
        run_worker("chroma_build", ["--data-dir", str(data_dir), "--db-dir", str(chroma_dir), "--out-json", str(cb_json), "--batch-size", str(cfg["batch_size"])])
        chroma_disk = dir_size_mb(chroma_dir)
        print(f"[{scale_name}] Running ChromaDB cold restart...")
        run_worker("chroma_cold", ["--data-dir", str(data_dir), "--db-dir", str(chroma_dir), "--build-json", str(cb_json), "--out-json", str(cc_json)])
        cbd = json.loads(cb_json.read_text())
        ccd = json.loads(cc_json.read_text())
        cbd.pop("sample_top10", None)
        ac_results.append(WorkloadACResult(
            scale=scale_name,
            unfiltered=SelectivityMetrics(**cbd.pop("unfiltered")),
            filter_1pct=SelectivityMetrics(**cbd.pop("filter_1pct")),
            filter_5pct=SelectivityMetrics(**cbd.pop("filter_5pct")),
            disk_size_mb=chroma_disk,
            **cbd,
            **ccd,
        ))
        shutil.rmtree(chroma_dir, ignore_errors=True)

        # 3. Workload B (SutraDB Hybrid alpha=0.25, Hybrid default, SutraDB Dense, ChromaDB Dense)
        for w_name in ("hybrid_sutra_alpha", "hybrid_sutra_default", "hybrid_sutra_dense"):
            h_dir = tmp_root / f"hb_{w_name}"
            h_dir.mkdir(parents=True, exist_ok=True)
            h_json = tmp_root / f"hb_{w_name}.json"
            run_worker(w_name, ["--data-dir", str(data_dir), "--db-dir", str(h_dir), "--out-json", str(h_json)])
            b_results.append(WorkloadBResult(scale=scale_name, hybrid_docs=cfg["hybrid_docs"], hybrid_queries=cfg["hybrid_queries"], **json.loads(h_json.read_text())))
            shutil.rmtree(h_dir, ignore_errors=True)

        hb_c_dir = tmp_root / "hb_chroma"
        hb_c_dir.mkdir(parents=True, exist_ok=True)
        hb_c_json = tmp_root / "hb_chroma.json"
        run_worker("hybrid_chroma", ["--data-dir", str(data_dir), "--db-dir", str(hb_c_dir), "--out-json", str(hb_c_json)])
        b_results.append(WorkloadBResult(scale=scale_name, hybrid_docs=cfg["hybrid_docs"], hybrid_queries=cfg["hybrid_queries"], **json.loads(hb_c_json.read_text())))
        shutil.rmtree(hb_c_dir, ignore_errors=True)

        # 4. Qdrant Real Docker Server (if Docker available)
        if docker_ok:
            q_storage = tmp_root / "qdrant_storage"
            cname = f"sutradb_bench_qdrant_{os.getpid()}_{scale_name}"
            http_p, grpc_p = find_free_ports()
            try:
                print(f"[{scale_name}] Starting {QDRANT_IMAGE} Docker server on localhost:{http_p}/{grpc_p}...")
                start_qdrant_container(cname, q_storage, http_p, grpc_p)
                qb_json = tmp_root / "qdrant_build.json"
                qc_json = tmp_root / "qdrant_cold.json"
                run_worker("qdrant_build", ["--data-dir", str(data_dir), "--out-json", str(qb_json), "--http-port", str(http_p), "--grpc-port", str(grpc_p), "--batch-size", str(cfg["batch_size"])])
                q_server_rss = measure_container_rss_mb(cname)

                # Workload B Qdrant Dense on same container
                hb_q_json = tmp_root / "hb_qdrant.json"
                run_worker("hybrid_qdrant", ["--data-dir", str(data_dir), "--out-json", str(hb_q_json), "--http-port", str(http_p), "--grpc-port", str(grpc_p)])
                b_results.append(WorkloadBResult(scale=scale_name, hybrid_docs=cfg["hybrid_docs"], hybrid_queries=cfg["hybrid_queries"], **json.loads(hb_q_json.read_text())))

                # Graceful stop, measure persisted storage size via container, cold recreate
                stop_qdrant_container(cname)
                q_disk = measure_container_dir_mb(q_storage)
                print(f"[{scale_name}] Cold-restarting {QDRANT_IMAGE} container from persisted disk...")
                http_p2, grpc_p2 = find_free_ports()
                ready_ms = start_qdrant_container(cname, q_storage, http_p2, grpc_p2)
                run_worker("qdrant_cold", ["--data-dir", str(data_dir), "--build-json", str(qb_json), "--out-json", str(qc_json), "--http-port", str(http_p2), "--grpc-port", str(grpc_p2), "--ready-ms", f"{ready_ms:.3f}"])
                q_cold_server_rss = measure_container_rss_mb(cname)

                qbd = json.loads(qb_json.read_text())
                qcd = json.loads(qc_json.read_text())
                qbd.pop("sample_top10", None)
                srv_str = f"{q_server_rss:.1f}" if q_server_rss is not None else "n/a"
                qbd["ram_summary"] = f"{srv_str} MiB server + {qbd['steady_rss_mb']:.1f} MiB client"
                ac_results.append(WorkloadACResult(
                    scale=scale_name,
                    unfiltered=SelectivityMetrics(**qbd.pop("unfiltered")),
                    filter_1pct=SelectivityMetrics(**qbd.pop("filter_1pct")),
                    filter_5pct=SelectivityMetrics(**qbd.pop("filter_5pct")),
                    disk_size_mb=q_disk,
                    server_rss_mb=q_server_rss,
                    cold_server_rss_mb=q_cold_server_rss,
                    **qbd,
                    **qcd,
                ))
            finally:
                stop_qdrant_container(cname, remove_storage=q_storage)

        return {
            "scale": scale_name,
            "config": cfg,
            "dataset_info": ds_info,
            "qdrant_skipped_reason": None if docker_ok else docker_note,
            "workload_ac": [asdict(r) for r in ac_results],
            "workload_b": [asdict(r) for r in b_results],
        }
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Report Writer (RESULTS.md)
# ---------------------------------------------------------------------------

def render_markdown_report(meta: Dict[str, Any], runs: List[Dict[str, Any]]) -> str:
    v = meta["versions"]
    lines: List[str] = [
        f"# Reproducible Vector & Agent Memory Benchmarks — SutraDB v{v['sutradb-core']} vs. ChromaDB vs. Qdrant",
        "",
        "## Hardware, Versions & Transport Fairness",
        "",
        f"- **Timestamp (UTC):** `{meta['timestamp_utc']}` | **Commit:** `{meta.get('git_commit', 'unknown')}`",
        f"- **Host:** `{meta['cpu_model']}` (`{meta['cpu_count']}` vCPUs), `{meta['ram_total_gib']} GiB` RAM, `{meta['os']}`",
        f"- **SIMD (SutraDB):** `{meta['simd']}` | **Python:** `{meta['python']}` | **Seed:** `{meta['seed']}`",
        f"- **Pinned Packages:** `sutradb-core=={v['sutradb-core']}`, `chromadb=={v['chromadb']}`, `qdrant-client=={v['qdrant-client']}`, `numpy=={v['numpy']}`, `psutil=={v['psutil']}`",
        f"- **Qdrant Server:** `{v['qdrant-server-image']}` Docker container on `localhost` (`prefer_grpc=True`, keyword payload indexes enabled)",
        f"- **Matched HNSW Settings:** Cosine distance, `M={meta['hnsw']['M']}`, `ef_construction={meta['hnsw']['ef_construction']}`, `ef_search={meta['hnsw']['ef_search']}`",
        "- **Transport Note:** SutraDB and ChromaDB execute in-process (`Embedded`), while Qdrant runs over `localhost` gRPC (`Client-Server`), which incurs ~0.3–1.0 ms loopback RPC overhead per request vs. embedded calls. Every engine runs in a separate Python subprocess for isolated RSS measurement.",
        "",
    ]

    for run in runs:
        sc = run["scale"]
        cfg = run["config"]
        ds = run["dataset_info"]
        lines.extend([
            f"---",
            "",
            f"## Scale Preset: `{sc}` (`{cfg['docs']:,} × {cfg['dim']}d`, Raw FP32 = `{ds['raw_f32_mb']:.1f} MiB`)",
            "",
        ])
        if run.get("qdrant_skipped_reason"):
            lines.append(f"> **Qdrant Skipped:** {run['qdrant_skipped_reason']}\n")

        lines.extend([
            "### Workload A — Selective Metadata Filtering (`Unfiltered`, `1%`, `5%`)",
            "",
            f"Evaluated on `{cfg['queries']}` timed queries per bucket (`{cfg['warmup']}` warmup queries excluded) against exact brute-force NumPy FP32 ground truth (`top_k={cfg['top_k']}`).",
            "",
            "| Engine & Variant | Transport | Unfiltered P50 / P95 / P99 (ms) | Unfiltered Recall@10 | 1%-Filtered P50 / P95 / P99 (ms) | 1%-Filtered Recall@10 | 5%-Filtered P50 / P95 / P99 (ms) | 5%-Filtered Recall@10 |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in run["workload_ac"]:
            u = r["unfiltered"]
            f1 = r["filter_1pct"]
            f5 = r["filter_5pct"]
            lines.append(
                f"| **{r['engine']}** ({r['variant']}) | {r['transport']} | "
                f"{u['p50_ms']:.3f} / {u['p95_ms']:.3f} / {u['p99_ms']:.3f} | {u['recall_at_10']*100:.2f}% | "
                f"{f1['p50_ms']:.3f} / {f1['p95_ms']:.3f} / {f1['p99_ms']:.3f} | {f1['recall_at_10']*100:.2f}% | "
                f"{f5['p50_ms']:.3f} / {f5['p95_ms']:.3f} / {f5['p99_ms']:.3f} | {f5['recall_at_10']*100:.2f}% |"
            )

        lines.extend([
            "",
            "### Workload B — Agent Memory Hybrid Retrieval (`Exact Tokens + Semantic`)",
            "",
            f"Evaluated on `{cfg['hybrid_docs']:,}` clustered agent memories (`384d`, `{cfg['hybrid_queries']}` natural-language queries with exact identifiers such as `sk-stg-0041`, error codes, and release tags; `{cfg['hybrid_warmup']}` warmup excluded).",
            "",
            "| Engine | Mode | Transport | Hit@1 | Recall@5 | P50 (ms) | P95 (ms) | Notes |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
        ])
        for hb in run["workload_b"]:
            lines.append(
                f"| **{hb['engine']}** | {hb['mode']} | {hb['transport']} | "
                f"{hb['hit_at_1']*100:.1f}% | {hb['recall_at_5']*100:.1f}% | "
                f"{hb['p50_ms']:.3f} | {hb['p95_ms']:.3f} | {hb['notes']} |"
            )

        lines.extend([
            "",
            "### Workload C — Memory Footprint, Disk Size & Cold Restart",
            "",
            "| Engine & Variant | Ingest+Build (s) | Steady / Peak RSS (MiB) | Server Container RSS (MiB) | Disk Size (MiB) | Cold Open + 1st Query (ms) | Cold RSS (MiB) | Cold Parity |",
            "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | :---: |",
        ])
        for r in run["workload_ac"]:
            srv = f"{r['server_rss_mb']:.1f} (cold: {r['cold_server_rss_mb']:.1f})" if r.get("server_rss_mb") is not None else "n/a (embedded)"
            parity = "PASS (exact)" if r["cold_parity_exact"] else ("PASS (set)" if r["cold_parity_set"] else "DIFF")
            lines.append(
                f"| **{r['engine']}** ({r['variant']}) | {r['ingest_build_s']:.2f} | "
                f"{r['ram_summary']} | {srv} | {r['disk_size_mb']:.1f} | "
                f"{r['cold_total_ms']:.1f} ({r['cold_open_ms']:.1f} + {r['cold_first_query_ms']:.1f}) | "
                f"{r['cold_rss_mb']:.1f} | {parity} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def dispatch_worker(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    if args.worker in ("sutra_hnsw_build", "sutra_bq_build"):
        worker_sutra_ac_build(data_dir, Path(args.db_dir), Path(args.out_json), "bq" if "bq" in args.worker else "hnsw")
    elif args.worker in ("sutra_hnsw_cold", "sutra_bq_cold"):
        worker_sutra_ac_cold(data_dir, Path(args.db_dir), Path(args.build_json), Path(args.out_json), "bq" if "bq" in args.worker else "hnsw")
    elif args.worker == "chroma_build":
        worker_chroma_ac_build(data_dir, Path(args.db_dir), Path(args.out_json), args.batch_size)
    elif args.worker == "chroma_cold":
        worker_chroma_ac_cold(data_dir, Path(args.db_dir), Path(args.build_json), Path(args.out_json))
    elif args.worker == "qdrant_build":
        worker_qdrant_ac_build(data_dir, Path(args.out_json), args.http_port, args.grpc_port, args.batch_size)
    elif args.worker == "qdrant_cold":
        worker_qdrant_ac_cold(data_dir, Path(args.build_json), Path(args.out_json), args.http_port, args.grpc_port, args.ready_ms)
    elif args.worker == "hybrid_sutra_alpha":
        worker_hybrid_sutra(data_dir, Path(args.db_dir), Path(args.out_json), mode_key="hybrid_alpha")
    elif args.worker == "hybrid_sutra_default":
        worker_hybrid_sutra(data_dir, Path(args.db_dir), Path(args.out_json), mode_key="hybrid_default")
    elif args.worker == "hybrid_sutra_dense":
        worker_hybrid_sutra(data_dir, Path(args.db_dir), Path(args.out_json), mode_key="dense")
    elif args.worker == "hybrid_chroma":
        worker_hybrid_chroma(data_dir, Path(args.db_dir), Path(args.out_json))
    elif args.worker == "hybrid_qdrant":
        worker_hybrid_qdrant(data_dir, Path(args.out_json), args.http_port, args.grpc_port)
    else:
        raise ValueError(f"Unknown worker: {args.worker}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible SutraDB vs ChromaDB vs Qdrant Benchmark Suite")
    parser.add_argument("--scale", choices=("quick", "full", "both"), default="full")
    parser.add_argument("--skip-qdrant", action="store_true", help="Skip Qdrant Docker server even if Docker is available")
    parser.add_argument("--report", type=str, default=str(Path(__file__).resolve().parent / "RESULTS.md"))
    parser.add_argument("--json-out", type=str, default=str(Path(__file__).resolve().parent / "results.json"))

    # Internal subprocess worker flags
    parser.add_argument("--worker", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default="")
    parser.add_argument("--db-dir", type=str, default="")
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--build-json", type=str, default="")
    parser.add_argument("--batch-size", type=int, default=2500)
    parser.add_argument("--http-port", type=int, default=6333)
    parser.add_argument("--grpc-port", type=int, default=6334)
    parser.add_argument("--ready-ms", type=float, default=0.0)

    args = parser.parse_args()
    if args.worker:
        dispatch_worker(args)
        return

    meta = collect_host_metadata()
    if args.skip_qdrant:
        docker_ok, docker_note = False, "Skipped via --skip-qdrant CLI flag"
    else:
        docker_ok, docker_info = check_docker_ready()
        docker_note = f"Docker daemon active ({docker_info})" if docker_ok else docker_info

    scales = ["quick", "full"] if args.scale == "both" else [args.scale]
    runs = [run_scale_suite(sc, SCALE_PRESETS[sc], docker_ok, docker_note) for sc in scales]

    json_path = Path(args.json_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps({"metadata": meta, "runs": runs}, indent=2) + "\n")

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_markdown_report(meta, runs))

    print(f"\nBenchmark complete!\n  JSON: {json_path}\n  Markdown: {report_path}")


if __name__ == "__main__":
    main()
