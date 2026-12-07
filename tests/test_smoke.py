"""Lean SutraDB Python smoke test covering core PyO3 import, query/time-decay, and close."""

from datetime import datetime, timezone
from pathlib import Path

from sutradb import _sutradb
from sutradb import Document, SutraDB


def test_smoke_embedded_lifecycle_and_time_decay(tmp_path: Path):
    assert hasattr(_sutradb, "__name__")
    db_dir = str(tmp_path / "smoke_db")
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    with SutraDB(persist_directory=db_dir) as db:
        with db.create_collection("smoke", dimension=4, metric="cosine", enable_wal=True) as col:
            col.insert(
                [
                    Document(
                        id="old_exact",
                        vector=[1.0, 0.0, 0.0, 0.0],
                        text="archival vector release",
                        metadata={"published_at": "2024-01-01T00:00:00Z"},
                    ),
                    Document(
                        id="fresh_close",
                        vector=[0.95, 0.31, 0.0, 0.0],
                        text="fresh vector release",
                        metadata={"published_at": now_iso},
                    ),
                ]
            )
            hits = col.query(
                vector=[1.0, 0.0, 0.0, 0.0],
                top_k=2,
                hybrid=False,
                time_decay={
                    "field": "published_at",
                    "scale_seconds": 86400.0,
                    "curve": "exponential",
                    "weight": 0.9,
                },
            )
            assert hits[0].id == "fresh_close"
            col.close()

    with SutraDB(persist_directory=db_dir) as reopened:
        rec = reopened.get_collection("smoke")
        assert rec.count() == 2
        assert rec.get("fresh_close") is not None
