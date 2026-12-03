"""
Tests for SutraDB embedded HTTP micro-server.
"""

import json
import threading
import time
from urllib.request import Request, urlopen
import pytest
from sutradb.server import run_server, HTTPServer, SutraHTTPHandler
from sutradb.core import SutraDB


@pytest.fixture(scope="module")
def server_url(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("server_db")
    db = SutraDB(persist_directory=data_dir)
    SutraHTTPHandler.db = db

    # Pick an ephemeral port
    port = 8912
    httpd = HTTPServer(("127.0.0.1", port), SutraHTTPHandler)
    server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    server_thread.start()

    time.sleep(0.1)
    url = f"http://127.0.0.1:{port}"
    yield url
    httpd.shutdown()
    httpd.server_close()


def test_server_health_and_lifecycle(server_url):
    # 1. Health check
    req = Request(f"{server_url}/health")
    with urlopen(req) as resp:
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
        assert data["status"] == "healthy"
        from sutradb import __version__
        assert data["version"] == __version__

    # 2. Create collection
    create_body = json.dumps({"name": "articles", "dimension": 3, "metric": "cosine"}).encode("utf-8")
    req = Request(f"{server_url}/collections", data=create_body, headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req) as resp:
        assert resp.status == 201
        res = json.loads(resp.read().decode("utf-8"))
        assert res["stats"]["name"] == "articles"

    # 3. Insert documents
    docs = [
        {"id": "art_1", "vector": [1.0, 0.0, 0.0], "text": "Deep Learning with PyTorch", "metadata": {"lang": "python"}},
        {"id": "art_2", "vector": [0.0, 1.0, 0.0], "text": "Kernel development with Rust", "metadata": {"lang": "rust"}}
    ]
    insert_body = json.dumps({"documents": docs}).encode("utf-8")
    req = Request(f"{server_url}/collections/articles/insert", data=insert_body, headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req) as resp:
        assert resp.status == 200
        res = json.loads(resp.read().decode("utf-8"))
        assert res["inserted"] == 2

    # 4. Query collection
    query_body = json.dumps({
        "vector": [1.0, 0.0, 0.0],
        "text": "PyTorch",
        "filter": {"lang": "python"},
        "top_k": 2
    }).encode("utf-8")
    req = Request(f"{server_url}/collections/articles/query", data=query_body, headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req) as resp:
        assert resp.status == 200
        res = json.loads(resp.read().decode("utf-8"))
        assert res["count"] == 1
        assert res["results"][0]["id"] == "art_1"

    # 5. Get Stats
    req = Request(f"{server_url}/collections/articles/stats")
    with urlopen(req) as resp:
        assert resp.status == 200
        stats = json.loads(resp.read().decode("utf-8"))
        assert stats["count"] == 2


def test_fastapi_rbac_percent_encoding_security_headers_and_metrics_isolation(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from sutradb.server import create_app

    rbac = json.dumps({
        "ro-key": {"role": "read", "collections": ["pub_*"]},
        "adm-key": {"role": "admin", "collections": ["*"]},
    })
    monkeypatch.setenv("SUTRA_RBAC_CONFIG", rbac)
    monkeypatch.delenv("SUTRA_API_KEY", raising=False)

    db = SutraDB(persist_directory=tmp_path / "rbac_db")
    pub = db.create_collection("pub_docs", dimension=3)
    priv = db.create_collection("priv_secret", dimension=3)
    pub.insert([{"id": "p1", "vector": [1.0, 0.0, 0.0], "text": "public text"}])
    priv.insert([{"id": "s1", "vector": [0.0, 1.0, 0.0], "text": "secret text"}])

    client = TestClient(create_app(data_dir=str(tmp_path / "rbac_db"), db=db))

    # Percent-encoded /compact segment must NOT bypass admin role check
    bypass = client.post("/collections/pub_docs/%63ompact", headers={"X-API-Key": "ro-key"})
    assert bypass.status_code == 403
    assert bypass.headers["x-content-type-options"] == "nosniff"
    assert bypass.headers["x-frame-options"] == "DENY"
    assert bypass.headers["referrer-policy"] == "no-referrer"

    # /ui includes CSP header
    ui_res = client.get("/ui")
    assert ui_res.status_code == 200
    assert "content-security-policy" in {k.lower() for k in ui_res.headers}

    # Unauthenticated /health hides private collections
    h_unauth = client.get("/health")
    assert h_unauth.status_code == 200
    assert h_unauth.json()["collections"] == []

    # Scoped /metrics hides priv_secret from ro-key
    m_ro = client.get("/metrics", headers={"Authorization": "Bearer ro-key"})
    assert m_ro.status_code == 200
    assert "pub_docs" in m_ro.text
    assert "priv_secret" not in m_ro.text

    # Negative Content-Length rejected cleanly
    neg = client.post("/collections", json={"name": "x", "dimension": 3}, headers={"X-API-Key": "adm-key", "Content-Length": "-5"})
    assert neg.status_code in (400, 403, 422)


def test_playground_handler_traversal_and_bounds(tmp_path):
    from playground.app import PlaygroundHandler
    from urllib.error import HTTPError

    class DummyCol:
        documents = []
        def stats(self):
            return {"name": "dummy", "count": 0}
        def count(self):
            return 0

    PlaygroundHandler.collection = DummyCol()
    srv = HTTPServer(("127.0.0.1", 0), PlaygroundHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # Prefix-sibling traversal check
        try:
            with urlopen(f"http://127.0.0.1:{port}/../app.py"):
                pytest.fail("Expected HTTP error")
        except HTTPError as err:
            assert err.code in (403, 404)

        # Invalid top_k rejected cleanly
        req = Request(
            f"http://127.0.0.1:{port}/api/search",
            data=json.dumps({"text": "hello", "top_k": 50000}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(req):
                pytest.fail("Expected 400 error")
        except HTTPError as err:
            assert err.code == 400
    finally:
        srv.shutdown()
        srv.server_close()
