"""
Tests for 1-Bit Binary Quantization (BQ) and Two-Stage Search in SutraDB.
"""

import pytest
import numpy as np
from sutradb import Collection, Document, Metric
from sutradb.quantization import BQVector


def test_bq_quantization_and_hamming():
    # 6-dim vector
    v1 = np.array([1.0, -1.0, 0.5, -0.2, 0.0, 2.0], dtype=np.float32)
    v2 = np.array([1.0, -1.0, 0.5, -0.2, 0.0, 2.0], dtype=np.float32)
    v3 = np.array([-1.0, 1.0, -0.5, 0.2, -0.1, -2.0], dtype=np.float32)

    bq1 = BQVector.quantize(v1)
    bq2 = BQVector.quantize(v2)
    bq3 = BQVector.quantize(v3)

    assert bq1.hamming_distance(bq2) == 0
    assert pytest.approx(bq1.cosine_similarity(bq2)) == 1.0

    assert bq1.hamming_distance(bq3) == 6
    assert pytest.approx(bq1.cosine_similarity(bq3)) == -1.0


def test_bq_high_dimension_compression():
    dim = 1536
    v = np.random.randn(dim).astype(np.float32)
    bq = BQVector.quantize(v)

    # 1536 float32 = 6144 bytes
    # 1536 bits = 24 words of 64-bit = 192 bytes -> exactly 32x reduction!
    assert len(bq.bits) == 24
    assert bq.dimension == 1536


def test_bq_two_stage_collection_search():
    dim = 64
    col = Collection(name="bq_test_col", dimension=dim, metric=Metric.COSINE)

    # Insert 100 documents
    docs = []
    np.random.seed(42)
    for i in range(100):
        vec = np.random.randn(dim).astype(np.float32)
        vec /= np.linalg.norm(vec)
        docs.append(Document(id=f"doc_{i}", vector=vec, text=f"doc {i}", metadata={"idx": i}))

    col.insert(docs)
    col.enable_bq()

    assert col._bq_enabled is True
    assert len(col._bq_vectors) == 100

    # Query with target close to doc_0
    target_vec = col.vectors[0].copy()
    results = col.query(vector=target_vec, top_k=5)

    assert len(results) > 0
    assert results[0].id == "doc_0"
    assert pytest.approx(results[0].score, abs=1e-3) == 1.0

    stats = col.stats()
    assert stats["quantized_bq"] is True


def test_quantized_hnsw_sq8_and_bq_with_rerank_and_cold_load(tmp_path):
    rng = np.random.default_rng(77)
    dim = 64
    n = 160
    centroids = rng.normal(size=(8, dim)).astype(np.float32)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    vecs = np.vstack([centroids[i % 8] + (0.4 / np.sqrt(dim)) * rng.uniform(-1, 1, size=dim) for i in range(n)]).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    for quant in ("sq8", "bq"):
        p = str(tmp_path / f"py_{quant}.sutra")
        col = Collection(name=f"py_{quant}", dimension=dim, metric=Metric.COSINE, storage_path=p)
        col.insert([Document(id=f"d_{i}", vector=vecs[i], text=f"item {i}") for i in range(n)])
        hnsw_info = col.build_hnsw(m=16, ef_construction=100, ef_search=64, quantization=quant)
        assert hnsw_info["quantization"] == quant
        col.save()
        st = col.stats()
        assert st["vectors_evicted"] is True

        q = vecs[0]
        hits = col.query(vector=q, top_k=5, hybrid=False, use_ann=True, rerank_k=80)
        assert len(hits) == 5
        assert hits[0].id == "d_0"

        reloaded = Collection(name=f"py_{quant}", dimension=dim, metric=Metric.COSINE, storage_path=p)
        assert reloaded.load() == n
        assert reloaded.stats()["vectors_evicted"] is True
        assert reloaded.stats()["hnsw"]["quantization"] == quant
        hits2 = reloaded.query(vector=q, top_k=5, hybrid=False, use_ann=True, rerank_k=80)
        assert [h.id for h in hits2] == [h.id for h in hits]
