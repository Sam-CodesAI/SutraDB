"""Lean SutraDB Python smoke test covering core PyO3 import, query/time-decay, and close."""

from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import threading

import pytest

from sutradb import _sutradb
from sutradb import Document, Embedder, SutraDB
from sutradb.embeddings import deterministic_local_embed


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


def test_embedder_local_and_auto_resolution(monkeypatch):
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(env_name, raising=False)

    auto_local = Embedder()
    assert auto_local.provider == "local"
    assert auto_local.dimension == 384

    vec1 = auto_local.embed("SutraDB agent memory sk-stg-0041")
    vec2 = auto_local.embed("SutraDB agent memory sk-stg-0041")
    assert len(vec1) == 384
    assert vec1 == vec2
    assert vec1 == deterministic_local_embed("SutraDB agent memory sk-stg-0041", 384)
    norm = math.sqrt(sum(v * v for v in vec1))
    assert abs(norm - 1.0) < 1e-5

    batch = auto_local.embed_batch(["alpha", "beta"])
    assert len(batch) == 2
    assert auto_local(["alpha", "beta"]) == batch
    assert auto_local.embed_batch([]) == []

    monkeypatch.setenv("OPENAI_API_KEY", "dummy-openai-key")
    assert Embedder().provider == "openai"

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gemini-key")
    assert Embedder().provider == "gemini"


def test_embedder_mock_http_gemini_and_openai():
    captured = []

    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length else "{}"
            body = json.loads(raw)
            captured.append(
                (self.path, {k.lower(): v for k, v in self.headers.items()}, body)
            )

            if self.path == "/v1beta/models/gemini-embedding-001:embedContent":
                payload = {"embedding": {"values": [0.6, 0.8, 0.0, 0.0]}}
                status = 200
            elif self.path == "/v1beta/models/gemini-embedding-001:batchEmbedContents":
                payload = {
                    "embeddings": [
                        {"values": [1.0, 0.0, 0.0, 0.0]},
                        {"values": [0.0, 1.0, 0.0, 0.0]},
                    ]
                }
                status = 200
            elif self.path == "/v1/embeddings":
                payload = {
                    "data": [
                        {"index": 1, "embedding": [0.0, 1.0, 0.0]},
                        {"index": 0, "embedding": [1.0, 0.0, 0.0]},
                    ]
                }
                status = 200
            elif self.path == "/err/v1/embeddings":
                payload = {"error": {"message": "invalid key dummy-secret-token-xyz"}}
                status = 401
            else:
                payload = {"error": "not found"}
                status = 404

            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        gemini = Embedder(
            provider="gemini",
            api_key="gem-dummy-secret",
            dimension=4,
            base_url=f"http://127.0.0.1:{port}/v1beta",
        )
        g_single = gemini.embed("hello")
        assert g_single == pytest.approx([0.6, 0.8, 0.0, 0.0])
        g_batch = gemini.embed_batch(["one", "two"])
        assert len(g_batch) == 2
        assert g_batch[0] == pytest.approx([1.0, 0.0, 0.0, 0.0])
        assert g_batch[1] == pytest.approx([0.0, 1.0, 0.0, 0.0])

        openai = Embedder(
            provider="openai",
            api_key="oa-dummy-secret",
            dimension=3,
            base_url=f"http://127.0.0.1:{port}/v1",
        )
        o_batch = openai.embed_batch(["first", "second"])
        assert len(o_batch) == 2
        assert o_batch[0] == pytest.approx([1.0, 0.0, 0.0])
        assert o_batch[1] == pytest.approx([0.0, 1.0, 0.0])

        assert captured[0][1].get("x-goog-api-key") == "gem-dummy-secret"
        assert captured[0][2]["outputDimensionality"] == 4
        assert captured[1][2]["requests"][0]["outputDimensionality"] == 4
        assert captured[2][1].get("authorization") == "Bearer oa-dummy-secret"
        assert captured[2][2]["dimensions"] == 3

        failing = Embedder(
            provider="openai",
            api_key="dummy-secret-token-xyz",
            base_url=f"http://127.0.0.1:{port}/err/v1",
        )
        with pytest.raises(RuntimeError) as exc_info:
            failing.embed("fail")
        assert "dummy-secret-token-xyz" not in str(exc_info.value)
    finally:
        server.shutdown()
        server.server_close()


def test_llamaindex_filter_operators_and_range_merge():
    from types import SimpleNamespace
    from sutradb.integrations.llamaindex import SutraDBLlamaIndexVectorStore

    captured = {}

    class _FakeCol:
        def query(self, **kwargs):
            captured.clear()
            captured.update(kwargs)
            return []

    store = SutraDBLlamaIndexVectorStore.__new__(SutraDBLlamaIndexVectorStore)
    store.collection = _FakeCol()
    store.default_namespace = None

    filters = SimpleNamespace(
        filters=[
            SimpleNamespace(key="status", value=["draft", "archived"], operator="nin"),
            SimpleNamespace(key="env", value="staging", operator="not_in"),
            SimpleNamespace(key="owner", value="bot", operator="!="),
            SimpleNamespace(key="tier", value="free", operator="ne"),
            SimpleNamespace(key="tags", value="urgent", operator="contains"),
            SimpleNamespace(key="region", value=["us", "eu"], operator="in"),
            SimpleNamespace(key="year", value=2022, operator=">="),
            SimpleNamespace(key="year", value=2026, operator="<="),
            SimpleNamespace(key="kind", value="memo", operator="=="),
        ]
    )
    q = SimpleNamespace(
        mode=None,
        similarity_top_k=5,
        query_embedding=[0.1, 0.2],
        query_str=None,
        alpha=None,
        namespace=None,
        filters=filters,
    )
    store.query(q)
    assert captured["filter"] == {
        "status": {"$nin": ["draft", "archived"]},
        "env": {"$nin": ["staging"]},
        "owner": {"$ne": "bot"},
        "tier": {"$ne": "free"},
        "tags": {"$contains": "urgent"},
        "region": {"$in": ["us", "eu"]},
        "year": {"$gte": 2022, "$lte": 2026},
        "kind": "memo",
    }


def test_client_delete_single_str_wraps_as_list():
    from sutradb.client import SutraClient

    calls = []

    class _StubClient(SutraClient):
        def _request(self, method, path, json_body=None, params=None):
            calls.append((method, path, json_body))
            return {"deleted": 1}

    client = _StubClient(base_url="http://127.0.0.1:8765")
    client.delete("notes", "doc-123")
    client.delete("notes", ["a", "b"])
    assert calls[0] == ("DELETE", "/collections/notes/documents", {"ids": ["doc-123"]})
    assert calls[1] == ("DELETE", "/collections/notes/documents", {"ids": ["a", "b"]})


def test_filter_regex_validation_path():
    from sutradb import filters as f

    assert hasattr(f._re_const, "MAX_REPEAT")
    assert callable(f._re_parser.parse)

    pat = f._compile_safe_regex(r"^svc-[a-z]+-\d+$")
    assert pat is not None
    assert pat.search("svc-auth-42") is not None
    assert pat.search("bad") is None

    assert f._compile_safe_regex(r"[unclosed") is None

    with pytest.raises(ValueError, match="Unsafe regex"):
        f._compile_safe_regex(r"(a+)+$")

