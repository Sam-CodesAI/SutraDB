"""
Tests for persistence, binary serialization, and Write-Ahead Log (WAL).
"""

from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
from sutradb.core import SutraDB, Collection, Document
from sutradb.storage import BinaryStorage, WriteAheadLog


def test_binary_storage_roundtrip(tmp_path: Path):
    sutra_file = tmp_path / "test_snapshot.sutra"
    vectors = np.random.randn(50, 16).astype(np.float32)
    documents = [
        {"id": f"doc_{i}", "text": f"Sample document text {i}", "metadata": {"idx": i}}
        for i in range(50)
    ]

    bytes_written = BinaryStorage.write(sutra_file, vectors, documents, metric="cosine")
    assert bytes_written > 0
    assert sutra_file.exists()

    loaded_vectors, loaded_docs, metric = BinaryStorage.read(sutra_file)
    assert np.allclose(vectors, loaded_vectors)
    assert len(loaded_docs) == 50
    assert loaded_docs[0]["id"] == "doc_0"
    assert metric == "cosine"


def test_collection_save_and_load(tmp_path: Path):
    save_file = tmp_path / "my_col.sutra"
    col = Collection(name="my_col", dimension=8, metric="cosine", storage_path=save_file)

    for i in range(10):
        col.insert(Document(
            id=f"item_{i}",
            vector=np.random.randn(8).astype(np.float32),
            text=f"Item number {i}",
            metadata={"num": i}
        ))

    col.save()
    assert save_file.exists()

    # Load into a fresh collection
    col2 = Collection(name="my_col", dimension=8, storage_path=save_file)
    col2.load()

    assert col2.count() == 10
    doc = col2.get("item_5")
    assert doc is not None
    assert doc.metadata["num"] == 5


def test_wal_durability(tmp_path: Path):
    db_dir = tmp_path / "wal_db"
    db = SutraDB(persist_directory=db_dir)
    col = db.create_collection("audit_logs", dimension=4, enable_wal=True)

    col.insert([
        Document(id="wal_1", vector=[1, 0, 0, 0], text="First crash test"),
        Document(id="wal_2", vector=[0, 1, 0, 0], text="Second crash test"),
    ])

    # Simulate sudden crash by initializing new SutraDB without calling save()
    db_restarted = SutraDB(persist_directory=db_dir)
    col_recovered = db_restarted.get_collection("audit_logs")

    assert col_recovered.count() == 2
    assert col_recovered.get("wal_1") is not None
    assert col_recovered.get("wal_2") is not None


def test_snapshot_plus_wal_reload(tmp_path: Path):
    db_dir = tmp_path / "combined_db"
    db = SutraDB(persist_directory=db_dir)
    col = db.create_collection("products", dimension=16, enable_wal=True)

    # 1. Insert 5 items and take clean snapshot
    base_docs = [
        Document(id=f"base_{i}", vector=np.random.randn(16).astype(np.float32), text=f"Base item {i}")
        for i in range(5)
    ]
    col.insert(base_docs)
    col.save()

    # 2. Insert 2 more items logged only to WAL (no save)
    wal_docs = [
        Document(id=f"wal_{i}", vector=np.random.randn(16).astype(np.float32), text=f"WAL item {i}")
        for i in range(2)
    ]
    col.insert(wal_docs)

    # 3. Restart DB and reload collection
    db_reloaded = SutraDB(persist_directory=db_dir)
    col_reloaded = db_reloaded.get_collection("products")

    # Should have all 7 items and correct dimension 16
    assert col_reloaded.dimension == 16
    assert col_reloaded.count() == 7
    assert col_reloaded.get("base_0") is not None
    assert col_reloaded.get("wal_1") is not None


def test_default_auto_wal_recovers_on_subprocess_exit_without_save(tmp_path: Path):
    """Disk-backed collections enable WAL by default and survive exit without calling save()."""
    db_dir = tmp_path / "auto_wal_db"
    script = f"""
import numpy as np
from sutradb.core import SutraDB, Document

db = SutraDB(persist_directory={str(db_dir)!r})
col = db.create_collection("auto_wal_col", dimension=8)
assert col.stats()["enable_wal"] is True

col_off = db.create_collection("explicit_off", dimension=8, enable_wal=False)
assert col_off.stats()["enable_wal"] is False

docs = [
    Document(
        id=f"doc_{{i}}",
        vector=np.array([1.0 if j == (i % 8) else 0.0 for j in range(8)], dtype=np.float32),
        text=f"auto wal entry {{i}}",
        metadata={{"idx": i}},
    )
    for i in range(15)
]
assert col.insert(docs) == 15
# Exit deliberately without calling col.save()
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0

    db_reopened = SutraDB(persist_directory=db_dir)
    col_reopened = db_reopened.get_collection("auto_wal_col")
    assert col_reopened.stats()["enable_wal"] is True
    assert col_reopened.count() == 15
    assert col_reopened.get("doc_0") is not None
    assert col_reopened.get("doc_14") is not None


def test_chunked_large_batch_insert_over_5k_docs():
    """Single-call insert of >5,000 docs chunks internally in 2,048-doc slices without OOM."""
    n = 5_500
    dim = 16
    rng = np.random.default_rng(123)
    vecs = rng.normal(size=(n, dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    docs = [
        {"id": f"chunk_{i}", "text": f"batch item {i}", "metadata": {"idx": i}}
        for i in range(n)
    ]

    col = Collection("chunked_5500", dimension=dim, metric="cosine")
    assert col.insert(docs, vectors=vecs) == n
    assert col.count() == n

    hits = col.query(vector=vecs[-1], top_k=3, hybrid=False)
    assert hits[0].id == f"chunk_{n - 1}"

    # Also exercise NativeCollection.insert directly with >2,048 documents
    col_direct = Collection("chunked_native_direct", dimension=dim, metric="cosine")
    small_n = 2_500
    assert col_direct._native.insert(docs[:small_n], vecs[:small_n].tolist()) == small_n
    assert col_direct.count() == small_n
