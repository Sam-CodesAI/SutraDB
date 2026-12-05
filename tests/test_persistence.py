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


def test_chunked_insert_atomicity_on_chunk1_failure(tmp_path: Path):
    """Errors in chunk > 0 (>2,048 docs) must NOT partially commit chunk 0 to RAM or WAL."""
    from sutradb import NativeCollection

    dim = 4
    db_path = tmp_path / "atomic_chunk_col.sutra"
    col = Collection("atomic_chunk_col", dimension=dim, metric="cosine", storage_path=db_path, enable_wal=True)
    col.insert(Document(id="base_0", vector=[1.0, 0.0, 0.0, 0.0], text="base"))
    wal_len_before = len(col.wal.replay())

    def make_docs(n: int):
        return [
            Document(
                id=f"c_{i}",
                vector=[1.0, 0.0, 0.0, 0.0],
                text=f"doc {i}",
                metadata={"i": i},
            )
            for i in range(n)
        ]

    # 1. Dimension mismatch at index 2060 (chunk 1)
    bad_dim_docs = make_docs(2100)
    bad_dim_docs[2060].vector = [1.0, 0.0]
    with pytest.raises(ValueError, match="dimension mismatch"):
        col.insert(bad_dim_docs)
    assert col.count() == 1
    assert col.get("c_0") is None
    assert len(col.wal.replay()) == wal_len_before

    # 2. Non-finite float in chunk 1 (external vectors matrix)
    bad_vecs = np.ones((2100, dim), dtype=np.float32)
    bad_vecs[2060, 1] = np.nan
    clean_docs = [{"id": f"v_{i}", "text": f"doc {i}", "metadata": {}} for i in range(2100)]
    with pytest.raises(ValueError, match="non-finite"):
        col.insert(clean_docs, vectors=bad_vecs)
    assert col.count() == 1
    assert col.get("v_0") is None
    assert len(col.wal.replay()) == wal_len_before

    # 3. Bad sparse_vector key in chunk 1
    bad_sp_docs = make_docs(2100)
    bad_sp_docs[2060].sparse_vector = {-1: 1.0}
    with pytest.raises(ValueError, match="sparse_vector"):
        col.insert(bad_sp_docs)
    assert col.count() == 1
    assert col.get("c_0") is None

    # 4. Bad colbert_tokens (NaN + wrong dim) in chunk 1
    bad_cb_docs = make_docs(2100)
    bad_cb_docs[2060].colbert_tokens = [[1.0, float("inf"), 0.0, 0.0]]
    with pytest.raises(ValueError):
        col.insert(bad_cb_docs)
    assert col.count() == 1
    assert col.get("c_0") is None

    # 5. NativeCollection.insert directly with >2,048 docs and chunk 1 dimension mismatch / empty id
    nat = NativeCollection("nat_chunk_atomic", dim, "cosine", str(tmp_path / "nat_atomic.sutra"), True)
    nat.insert([{"id": "base", "text": "base", "metadata": {}}], [[1.0, 0.0, 0.0, 0.0]])
    nat_docs = [{"id": f"nd_{i}", "text": "ok", "metadata": {}} for i in range(2100)]
    nat_vecs = [[1.0, 0.0, 0.0, 0.0] for _ in range(2100)]
    nat_vecs[2060] = [1.0, 0.0]
    with pytest.raises(ValueError):
        nat.insert(nat_docs, nat_vecs)
    assert nat.count() == 1
    assert nat.get("nd_0") is None

    # 6. NativeCollection.insert_numpy directly with >2,048 docs and chunk 1 sparse/colbert/length failure
    good_np = np.ones((2100, dim), dtype=np.float32)
    ids = [f"np_{i}" for i in range(2100)]
    texts = ["ok" for _ in range(2100)]
    bad_sparse_list = [None] * 2100
    bad_sparse_list[2060] = {-5: 1.0}
    with pytest.raises(ValueError):
        nat.insert_numpy(good_np, ids, texts, sparse_vectors=bad_sparse_list)
    assert nat.count() == 1
    assert nat.get("np_0") is None

    bad_cb_list = [None] * 2100
    bad_cb_list[2060] = [[1.0, 2.0]]
    with pytest.raises(ValueError):
        nat.insert_numpy(good_np, ids, texts, colbert_tokens=bad_cb_list)
    assert nat.count() == 1
    assert nat.get("np_0") is None

    # Optional list length mismatch in insert_numpy
    with pytest.raises(ValueError, match="Batch length mismatch"):
        nat.insert_numpy(np.ones((2, dim), dtype=np.float32), ["a", "b"], ["t1", "t2"], metadatas=[{"x": 1}])
    assert nat.count() == 1
    col.wal.close()


def test_noncontiguous_fortran_strided_numpy_and_generators_and_empty_batch():
    """Supports Fortran/strided NumPy views, tuples/generators, and empty batches safely."""
    from sutradb import NativeCollection

    dim = 4
    col = Collection("seq_stride_col", dimension=dim, metric="cosine")

    # Empty batch
    assert col.insert([]) == 0
    assert col.insert([], vectors=np.empty((0, dim), dtype=np.float32)) == 0
    with pytest.raises(ValueError):
        col.insert([], vectors=np.ones((2, dim), dtype=np.float32))

    # Tuple and generator iterables
    tup_docs = tuple(Document(id=f"t_{i}", vector=[1.0, 0.0, 0.0, 0.0], text="tup") for i in range(3))
    assert col.insert(tup_docs) == 3
    gen_docs = (Document(id=f"g_{i}", vector=[0.0, 1.0, 0.0, 0.0], text="gen") for i in range(4))
    assert col.insert(gen_docs) == 7

    # Fortran-order & non-contiguous strided >2,048 array
    n = 2100
    base = np.arange(n * 2 * dim, dtype=np.float32).reshape(n * 2, dim)
    strided = base[::2]
    assert not strided.flags["C_CONTIGUOUS"]
    f_arr = np.asfortranarray(strided)
    assert f_arr.flags["F_CONTIGUOUS"] and not f_arr.flags["C_CONTIGUOUS"]

    f_docs = [{"id": f"f_{i}", "text": "fortran"} for i in range(n)]
    assert col.insert(f_docs, vectors=f_arr) == 7 + n
    assert np.allclose(col.get("f_10").vector, f_arr[10] / np.linalg.norm(f_arr[10]), atol=1e-5)

    # Direct NativeCollection.insert_numpy with Fortran-order array
    nat = NativeCollection("nat_fortran", dim, "euclidean")
    assert nat.insert_numpy(f_arr[:10], [f"nf_{i}" for i in range(10)], ["f"] * 10) == 10
    assert np.allclose(nat.get("nf_3")["vector"], f_arr[3], atol=1e-5)


def test_sutradb_reopen_wal_after_save_lsm_and_drop_cleanup(tmp_path: Path):
    """Reopened SutraDB collections keep WAL active across saves/flushes and drop_collection removes .lsm/.idx."""
    db_dir = tmp_path / "reopen_wal_db"
    db1 = SutraDB(persist_directory=db_dir)
    c1 = db1.create_collection("kb", dimension=4, metric="cosine", enable_wal=True)
    c1.insert([Document(id="d1", vector=[1.0, 0.0, 0.0, 0.0], text="first")])
    c1.save()
    c1.wal.close()

    # Reopen saved collection + WAL, insert d2 WITHOUT calling save(), then restart
    db2 = SutraDB(persist_directory=db_dir)
    c2 = db2.get_collection("kb")
    assert c2.stats()["enable_wal"] is True
    c2.insert([Document(id="d2", vector=[0.0, 1.0, 0.0, 0.0], text="second")])
    c2.wal.close()

    db3 = SutraDB(persist_directory=db_dir)
    c3 = db3.get_collection("kb")
    assert c3.count() == 2
    assert c3.get("d1") is not None
    assert c3.get("d2") is not None

    # Flush to LSM segments, verify Collection.load() works without .sutra suffix, then drop_collection cleans .lsm + .idx
    assert c3.flush() is True
    c3.insert([Document(id="d3", vector=[0.0, 0.0, 1.0, 0.0], text="wal tail")])
    c3.wal.close()

    col_direct = Collection("kb", dimension=4, storage_path=db_dir / "kb")
    assert col_direct.load() >= 2
    if col_direct.wal:
        col_direct.wal.close()

    db4 = SutraDB(persist_directory=db_dir)
    c4 = db4.get_collection("kb")
    assert c4.count() == 3
    assert c4.get("d3") is not None
    assert db4.drop_collection("kb") is True
    assert db4.list_collections() == []
    assert not (db_dir / "kb.lsm").exists()
    assert not (db_dir / "kb.sutra.idx").exists()
    assert not (db_dir / "kb.sutra").exists()
    assert not (db_dir / "kb.wal").exists()

    # Explicit enable_wal=False must stay False across save + get_collection
    c_off = db4.create_collection("no_wal_col", dimension=4, enable_wal=False)
    c_off.insert([Document(id="x1", vector=[1.0, 0.0, 0.0, 0.0], text="no wal")])
    c_off.save()
    db5 = SutraDB(persist_directory=db_dir)
    c_off_reopened = db5.get_collection("no_wal_col")
    assert c_off_reopened.stats()["enable_wal"] is False
    assert not (db_dir / "no_wal_col.wal").exists()


def test_wal_close_before_exit_and_finalizer_shutdown(tmp_path: Path):
    """Calling wal.close() before interpreter exit must sync WAL and not error during weakref finalizer shutdown."""
    db_dir = tmp_path / "exit_close_wal"
    script = f"""
from sutradb.core import SutraDB, Document
db = SutraDB(persist_directory={str(db_dir)!r})
col = db.create_collection("graceful", dimension=4, enable_wal=True)
col.insert([Document(id="g1", vector=[1.0, 0.0, 0.0, 0.0], text="synced on close")])
col.wal.close()
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert proc.returncode == 0
    assert proc.stderr == ""

    db2 = SutraDB(persist_directory=db_dir)
    rec = db2.get_collection("graceful")
    assert rec.count() == 1
    assert rec.get("g1") is not None
    rec.wal.close()
