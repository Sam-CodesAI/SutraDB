"""
Tests for the interactive `sutra>` CLI shell in local embedded mode and
against a live HTTP server with API key authentication.
"""

from __future__ import annotations

import socket
import threading
import time

import httpx
import pytest
import uvicorn

from sutradb.cli import _split_statements, main, parse_command
from sutradb.core import Document, SutraDB
from sutradb.server import create_app


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_cli_command_parsing_variants():
    assert parse_command("show collections;") == {"op": "show_collections"}
    assert parse_command("use my_col") == {"op": "use", "name": "my_col"}
    assert parse_command("create collection kb dim 128 metric l2") == {
        "op": "create_collection",
        "name": "kb",
        "dimension": 128,
        "metric": "euclidean",
    }
    assert parse_command(
        'search "rust vector" where {"tier": "prod", "score": {"$gte": 5}} top 3;'
    ) == {
        "op": "search",
        "query": "rust vector",
        "filter": {"tier": "prod", "score": {"$gte": 5}},
        "top_k": 3,
    }
    assert parse_command("SEARCH 'hello; world' TOP 2") == {
        "op": "search",
        "query": "hello; world",
        "filter": None,
        "top_k": 2,
    }

    stmts = _split_statements('USE docs; SEARCH "a;b" WHERE {"k": "v;1"} TOP 2; STATS')
    assert stmts == ['USE docs', 'SEARCH "a;b" WHERE {"k": "v;1"} TOP 2', 'STATS']

    with pytest.raises(ValueError, match="Unknown command"):
        parse_command("INVALID COMMAND")
    with pytest.raises(ValueError, match="Syntax"):
        parse_command("CREATE COLLECTION bad")


def test_cli_local_embedded_oneshot_and_repl(tmp_path, capsys, monkeypatch):
    data_dir = tmp_path / "cli_local"
    db = SutraDB(persist_directory=str(data_dir))
    col = db.create_collection("docs", dimension=4, metric="cosine", enable_wal=True)
    col.insert([
        Document(
            id="d1",
            vector=[1.0, 0.0, 0.0, 0.0],
            text="rust vector database with roaring bitmaps",
            metadata={"tier": "prod", "rank": 1},
        ),
        Document(
            id="d2",
            vector=[0.0, 1.0, 0.0, 0.0],
            text="rust storage wal durability",
            metadata={"tier": "staging", "rank": 2},
        ),
        Document(
            id="d3",
            vector=[0.0, 0.0, 1.0, 0.0],
            text="tombstoned doc",
            metadata={"tier": "prod"},
        ),
    ])
    col.delete(["d3"])
    col.save()
    col.wal.close()

    # One-shot SHOW COLLECTIONS, USE, STATS, GET, SEARCH WHERE TOP, BUILD HNSW, ENABLE BQ, COMPACT, SAVE
    rc = main([
        "--path",
        str(data_dir),
        "-e",
        (
            "SHOW COLLECTIONS; "
            "USE docs; "
            "STATS; "
            "GET d1; "
            'SEARCH "rust" WHERE {"tier": "prod"} TOP 5; '
            "BUILD HNSW; "
            "COMPACT; "
            "SAVE; "
            "ENABLE BQ"
        ),
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "docs" in out
    assert "Switched to collection 'docs'" in out
    assert "vector database with roaring bitmaps" in out
    assert "d1" in out
    assert "d2" not in out  # filtered out by tier == prod
    assert "HNSW built on 'docs'" in out
    assert "Compacted 'docs'" in out
    assert "Saved 'docs'" in out
    assert "1-Bit BQ enabled on 'docs'" in out

    # CREATE COLLECTION + DROP COLLECTION across fresh CLI invocations
    assert main(["--path", str(data_dir), "-e", "CREATE COLLECTION temp_kb DIM 8 METRIC dot"]) == 0
    assert main(["--path", str(data_dir), "-e", "SHOW COLLECTIONS"]) == 0
    assert "temp_kb" in capsys.readouterr().out
    assert main(["--path", str(data_dir), "-e", "DROP COLLECTION temp_kb"]) == 0
    assert "Dropped collection 'temp_kb'" in capsys.readouterr().out

    # Interactive REPL loop (HELP + USE + STATS + EXIT)
    inputs = iter(["HELP", "USE docs", "STATS", "EXIT"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
    assert main(["--path", str(data_dir)]) == 0
    repl_out = capsys.readouterr().out
    assert "SHOW COLLECTIONS" in repl_out
    assert "Switched to collection 'docs'" in repl_out
    assert "Bye." in repl_out


def test_cli_remote_server_mode_with_auth(tmp_path, capsys, monkeypatch):
    data_dir = tmp_path / "cli_remote"
    db = SutraDB(persist_directory=str(data_dir))
    col = db.create_collection("remote_kb", dimension=4, metric="cosine", enable_wal=True)
    col.insert([
        Document(
            id="r1",
            vector=[1.0, 0.0, 0.0, 0.0],
            text="embedded rust server hybrid retrieval",
            metadata={"env": "prod"},
        ),
        Document(
            id="r2",
            vector=[0.0, 1.0, 0.0, 0.0],
            text="other staging note",
            metadata={"env": "dev"},
        ),
    ])
    col.save()

    monkeypatch.setenv("SUTRA_API_KEY", "cli-secret-token")
    app = create_app(data_dir=str(data_dir), db=db)

    port = _find_free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(50):
            try:
                if httpx.get(f"{base_url}/health", timeout=0.5).status_code == 200:
                    break
            except Exception:
                time.sleep(0.05)

        # Wrong key rejected cleanly with non-zero exit code
        bad_rc = main(["--url", base_url, "--api-key", "wrong-key", "-e", "SHOW COLLECTIONS"])
        assert bad_rc == 1
        assert "401" in capsys.readouterr().err

        # Valid key executes full workflow over live HTTP server
        ok_rc = main([
            "--url",
            base_url,
            "--api-key",
            "cli-secret-token",
            "-e",
            (
                "SHOW COLLECTIONS; "
                "USE remote_kb; "
                "STATS; "
                "GET r1; "
                'SEARCH "hybrid retrieval" WHERE {"env": "prod"} TOP 3; '
                "BUILD HNSW; "
                "ENABLE SQ8; "
                "COMPACT; "
                "SAVE"
            ),
        ])
        assert ok_rc == 0
        out = capsys.readouterr().out
        assert "remote_kb" in out
        assert "r1" in out
        assert "r2" not in out
        assert "HNSW built on 'remote_kb'" in out
        assert "SQ8 quantization enabled on 'remote_kb'" in out
        assert "Compacted 'remote_kb'" in out
        assert "Saved 'remote_kb'" in out
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)
        for c in db.collections.values():
            if c.wal is not None:
                c.wal.close()


def test_cli_word_boundary_parser_and_startup_error_handling(tmp_path, capsys):
    from sutradb.cli import parse_command, main

    with pytest.raises(ValueError, match="Unexpected token"):
        parse_command('SEARCH "hello world" TOPIC 5')

    with pytest.raises(ValueError, match="Unexpected token"):
        parse_command('SEARCH "hello world" WHEREISH {"a": 1}')

    rc = main(["--path", str(tmp_path / "cli_missing"), "--collection", "nonexistent_col", "-e", "SHOW COLLECTIONS"])
    assert rc == 1
    assert "Error:" in capsys.readouterr().err
