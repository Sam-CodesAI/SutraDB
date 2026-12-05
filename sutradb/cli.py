"""
Interactive `sutra>` CLI shell for SutraDB supporting both embedded local
`.sutra` directories and remote `sutradb-server` HTTP endpoints.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote

import httpx

from sutradb import __version__
from sutradb.core import (
    SutraDB,
    require_url_path_segment,
    validate_collection_name,
    validate_http_url,
)

try:
    import readline  # noqa: F401
except ImportError:
    readline = None  # type: ignore[assignment]


_METRIC_ALIASES = {
    "cosine": "cosine",
    "dot": "dot_product",
    "dot_product": "dot_product",
    "l2": "euclidean",
    "euclidean": "euclidean",
}

HELP_TEXT = """SutraDB Interactive Shell Commands (case-insensitive):
  SHOW COLLECTIONS                                        List all collections
  USE <collection>                                        Select active collection
  CREATE COLLECTION <name> DIM <dim> [METRIC cosine|dot|l2]
                                                          Create a collection
  DROP COLLECTION <name>                                  Delete a collection
  STATS                                                   Show active collection stats
  GET <doc_id>                                            Fetch document by ID
  SEARCH "<query_text>" [WHERE <json_filter>] [TOP <k>]   Hybrid / BM25 filtered search
  BUILD HNSW                                              Build HNSW graph index
  ENABLE BQ                                               Enable 1-bit Binary Quantization
  ENABLE SQ8                                              Enable 8-bit Scalar Quantization
  COMPACT                                                 Purge tombstones & compact index
  SAVE                                                    Persist snapshot to disk
  HELP                                                    Show this command reference
  EXIT | QUIT                                             Exit shell
"""


def format_ascii_table(headers: Sequence[str], rows: Sequence[Sequence[Any]], max_col_width: int = 48) -> str:
    """Formats rows into a compact MySQL-style ASCII table."""
    str_headers = [str(h) for h in headers]
    str_rows: List[List[str]] = []
    for row in rows:
        formatted_row: List[str] = []
        for cell in row:
            s = str(cell) if cell is not None else "NULL"
            s = s.replace("\n", " ").replace("\r", " ")
            if len(s) > max_col_width:
                s = s[: max_col_width - 3] + "..."
            formatted_row.append(s)
        str_rows.append(formatted_row)

    widths = [len(h) for h in str_headers]
    for r in str_rows:
        for i, cell in enumerate(r):
            if i < len(widths) and len(cell) > widths[i]:
                widths[i] = len(cell)

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(str_headers)) + " |"
    lines = [sep, header_line, sep]
    for r in str_rows:
        padded = [
            (r[i] if i < len(r) else "").ljust(widths[i])
            for i in range(len(widths))
        ]
        lines.append("| " + " | ".join(padded) + " |")
    lines.append(sep)
    return "\n".join(lines)


def _split_statements(script: str) -> List[str]:
    """Splits semicolon-delimited commands while preserving semicolons inside quotes/JSON."""
    stmts: List[str] = []
    buf: List[str] = []
    in_quote: Optional[str] = None
    escape = False
    brace_depth = 0

    for ch in script:
        if escape:
            buf.append(ch)
            escape = False
            continue
        if in_quote is not None:
            buf.append(ch)
            if ch == "\\":
                escape = True
            elif ch == in_quote:
                in_quote = None
            continue

        if ch in ('"', "'"):
            in_quote = ch
            buf.append(ch)
        elif ch == "{":
            brace_depth += 1
            buf.append(ch)
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
            buf.append(ch)
        elif ch == ";" and brace_depth == 0:
            stmt = "".join(buf).strip()
            if stmt:
                stmts.append(stmt)
            buf.clear()
        else:
            buf.append(ch)

    tail = "".join(buf).strip()
    if tail:
        stmts.append(tail)
    return stmts


def _parse_quoted_or_word(s: str) -> Tuple[str, str]:
    s = s.lstrip()
    if not s:
        raise ValueError("Expected argument")
    quote_char = s[0]
    if quote_char in ('"', "'"):
        out: List[str] = []
        i = 1
        escape = False
        while i < len(s):
            ch = s[i]
            if escape:
                out.append(ch)
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == quote_char:
                return "".join(out), s[i + 1 :].strip()
            else:
                out.append(ch)
            i += 1
        raise ValueError("Unterminated quoted string")

    m = re.match(r"^(\S+)(.*)$", s, flags=re.DOTALL)
    assert m is not None
    return m.group(1), m.group(2).strip()


def _reject_nonfinite_json(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant '{token}' is not allowed in WHERE filter")


def _parse_search_command(rest: str) -> Dict[str, Any]:
    query_text, rem = _parse_quoted_or_word(rest)
    where_filter: Optional[Dict[str, Any]] = None
    top_k = 10

    while rem:
        rem = rem.lstrip()
        if re.match(r"^WHERE(?:\s|(?=\{))", rem, flags=re.IGNORECASE):
            after_kw = rem[5:].lstrip()
            if not after_kw:
                raise ValueError("Expected JSON filter object after WHERE")
            decoder = json.JSONDecoder(parse_constant=_reject_nonfinite_json)
            parsed_obj, end_idx = decoder.raw_decode(after_kw)
            if not isinstance(parsed_obj, dict):
                raise ValueError("WHERE clause must be a JSON object")
            where_filter = parsed_obj
            rem = after_kw[end_idx:].strip()
        elif re.match(r"^TOP(?:\s|$)", rem, flags=re.IGNORECASE):
            after_kw = rem[3:].lstrip()
            m = re.match(r"^(\d+)(.*)$", after_kw, flags=re.DOTALL)
            if not m:
                raise ValueError("Expected positive integer after TOP")
            top_k = int(m.group(1))
            if top_k <= 0:
                raise ValueError("TOP value must be >= 1")
            rem = m.group(2).strip()
        else:
            raise ValueError(f"Unexpected token in SEARCH command: '{rem}'")

    return {
        "op": "search",
        "query": query_text,
        "filter": where_filter,
        "top_k": top_k,
    }


def parse_command(raw: str) -> Dict[str, Any]:
    """Parses a single `sutra>` command string into a structured operation dictionary."""
    cmd = raw.strip()
    if cmd.endswith(";"):
        cmd = cmd[:-1].strip()
    if not cmd:
        return {"op": "noop"}

    upper = cmd.upper()
    if upper in ("HELP", "?", "\\H"):
        return {"op": "help"}
    if upper in ("EXIT", "QUIT", "\\Q"):
        return {"op": "exit"}
    if upper == "SHOW COLLECTIONS":
        return {"op": "show_collections"}
    if upper == "STATS":
        return {"op": "stats"}
    if upper == "BUILD HNSW":
        return {"op": "build_hnsw"}
    if upper == "ENABLE BQ":
        return {"op": "enable_bq"}
    if upper == "ENABLE SQ8":
        return {"op": "enable_sq8"}
    if upper == "COMPACT":
        return {"op": "compact"}
    if upper == "SAVE":
        return {"op": "save"}

    if upper.startswith("USE "):
        name, rem = _parse_quoted_or_word(cmd[4:])
        if rem:
            raise ValueError(f"Unexpected trailing arguments in USE: '{rem}'")
        validate_collection_name(name)
        return {"op": "use", "name": name}

    if upper.startswith("GET "):
        doc_id, rem = _parse_quoted_or_word(cmd[4:])
        if rem:
            raise ValueError(f"Unexpected trailing arguments in GET: '{rem}'")
        require_url_path_segment(doc_id, "doc_id")
        return {"op": "get", "doc_id": doc_id}

    if upper.startswith("DROP COLLECTION "):
        name, rem = _parse_quoted_or_word(cmd[len("DROP COLLECTION ") :])
        if rem:
            raise ValueError(f"Unexpected trailing arguments in DROP COLLECTION: '{rem}'")
        validate_collection_name(name)
        return {"op": "drop_collection", "name": name}

    if upper.startswith("CREATE COLLECTION "):
        body = cmd[len("CREATE COLLECTION ") :].strip()
        m = re.match(
            r"^(?P<name>\S+)\s+DIM\s+(?P<dim>\d+)(?:\s+METRIC\s+(?P<metric>\S+))?\s*$",
            body,
            flags=re.IGNORECASE,
        )
        if not m:
            raise ValueError(
                "Syntax: CREATE COLLECTION <name> DIM <dim> [METRIC cosine|dot|l2]"
            )
        name = m.group("name")
        validate_collection_name(name)
        dim = int(m.group("dim"))
        if dim <= 0:
            raise ValueError("DIM must be a positive integer")
        metric_raw = (m.group("metric") or "cosine").lower()
        if metric_raw not in _METRIC_ALIASES:
            raise ValueError(f"Unsupported metric '{metric_raw}'. Use cosine, dot, or l2.")
        return {
            "op": "create_collection",
            "name": name,
            "dimension": dim,
            "metric": _METRIC_ALIASES[metric_raw],
        }

    if upper.startswith("SEARCH "):
        return _parse_search_command(cmd[len("SEARCH ") :])

    raise ValueError(f"Unknown command: '{cmd}'. Type HELP for available commands.")


@dataclass
class _CommandOutput:
    text: str
    should_exit: bool = False


class _LocalBackend:
    def __init__(self, path: str):
        p = Path(path)
        if p.exists() and not p.is_dir():
            raise ValueError(f"Local storage path '{path}' exists and is not a directory")
        p.mkdir(parents=True, exist_ok=True)
        self.db = SutraDB(persist_directory=path)
        self.path = path

    def show_collections(self) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for name in self.db.list_collections():
            try:
                col = self.db.get_collection(name)
                rows.append(col.stats())
            except Exception as exc:
                rows.append({"name": name, "error": str(exc)})
        return rows

    def use_collection(self, name: str) -> Dict[str, Any]:
        col = self.db.get_collection(name)
        return col.stats()

    def create_collection(self, name: str, dimension: int, metric: str) -> Dict[str, Any]:
        col = self.db.create_collection(name, dimension=dimension, metric=metric, enable_wal=True)
        col.save()
        return col.stats()

    def drop_collection(self, name: str) -> bool:
        return self.db.drop_collection(name)

    def stats(self, name: str) -> Dict[str, Any]:
        return self.db.get_collection(name).stats()

    def get_doc(self, name: str, doc_id: str) -> Optional[Dict[str, Any]]:
        doc = self.db.get_collection(name).get(doc_id)
        if doc is None:
            return None
        return doc.to_dict(include_vector=True)

    def search(
        self,
        name: str,
        query: str,
        where_filter: Optional[Dict[str, Any]],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        col = self.db.get_collection(name)
        results = col.query(text=query, filter=where_filter, top_k=top_k, hybrid=True)
        return [r.to_dict() for r in results]

    def build_hnsw(self, name: str) -> str:
        col = self.db.get_collection(name)
        cfg = col.build_hnsw()
        return f"HNSW built on '{name}' (m={cfg['m']}, ef_construction={cfg['ef_construction']}, ef_search={cfg['ef_search']})."

    def enable_bq(self, name: str) -> str:
        col = self.db.get_collection(name)
        col.enable_bq()
        return f"1-Bit BQ enabled on '{name}'."

    def enable_sq8(self, name: str) -> str:
        col = self.db.get_collection(name)
        col.enable_sq8()
        return f"SQ8 quantization enabled on '{name}'."

    def compact(self, name: str) -> str:
        col = self.db.get_collection(name)
        purged = col.compact()
        return f"Compacted '{name}' ({purged} tombstoned docs removed)."

    def save(self, name: str) -> str:
        col = self.db.get_collection(name)
        nbytes = col.save()
        return f"Saved '{name}' ({nbytes:,} bytes)."

    def close(self) -> None:
        for col in self.db.collections.values():
            if col.wal is not None:
                col.wal.close()


class _RemoteBackend:
    def __init__(self, url: str, api_key: Optional[str] = None, client: Optional[httpx.Client] = None):
        self.url = validate_http_url(url, label="server URL")
        headers: Dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._owns_client = client is None
        self.client = client or httpx.Client(
            base_url=self.url,
            headers=headers,
            timeout=30.0,
            follow_redirects=False,
        )

    def _request(self, method: str, path: str, **kwargs: Any) -> Dict[str, Any]:
        resp = self.client.request(method, path, **kwargs)
        if resp.status_code >= 400:
            try:
                err_data = resp.json()
                detail = err_data.get("detail") or err_data.get("error") or resp.text
            except Exception:
                detail = resp.text
            raise RuntimeError(f"HTTP {resp.status_code}: {detail}")
        if not resp.content:
            return {}
        return resp.json()

    def show_collections(self) -> List[Dict[str, Any]]:
        data = self._request("GET", "/collections")
        return list(data.get("collections", []))

    def use_collection(self, name: str) -> Dict[str, Any]:
        return self._request("GET", f"/collections/{quote(name, safe='')}/stats")

    def create_collection(self, name: str, dimension: int, metric: str) -> Dict[str, Any]:
        data = self._request(
            "POST",
            "/collections",
            json={"name": name, "dimension": dimension, "metric": metric, "enable_wal": True},
        )
        return data.get("stats", {"name": name, "dimension": dimension, "metric": metric})

    def drop_collection(self, name: str) -> bool:
        self._request("DELETE", f"/collections/{quote(name, safe='')}")
        return True

    def stats(self, name: str) -> Dict[str, Any]:
        return self._request("GET", f"/collections/{quote(name, safe='')}/stats")

    def get_doc(self, name: str, doc_id: str) -> Optional[Dict[str, Any]]:
        col_seg = validate_collection_name(name)
        doc_seg = require_url_path_segment(doc_id, "doc_id")
        try:
            return self._request(
                "GET",
                f"/collections/{quote(col_seg, safe='')}/documents/{doc_seg}",
            )
        except RuntimeError as exc:
            if "HTTP 404" in str(exc):
                return None
            raise

    def search(
        self,
        name: str,
        query: str,
        where_filter: Optional[Dict[str, Any]],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        payload: Dict[str, Any] = {"text": query, "top_k": top_k, "hybrid": True}
        if where_filter is not None:
            payload["filter"] = where_filter
        data = self._request("POST", f"/collections/{quote(name, safe='')}/query", json=payload)
        return list(data.get("results", []))

    def build_hnsw(self, name: str) -> str:
        self._request("POST", f"/collections/{quote(name, safe='')}/hnsw", json={})
        return f"HNSW built on '{name}'."

    def enable_bq(self, name: str) -> str:
        self._request("POST", f"/collections/{quote(name, safe='')}/bq")
        return f"1-Bit BQ enabled on '{name}'."

    def enable_sq8(self, name: str) -> str:
        self._request("POST", f"/collections/{quote(name, safe='')}/sq8")
        return f"SQ8 quantization enabled on '{name}'."

    def compact(self, name: str) -> str:
        self._request("POST", f"/collections/{quote(name, safe='')}/compact")
        return f"Compacted '{name}'."

    def save(self, name: str) -> str:
        data = self._request("POST", f"/collections/{quote(name, safe='')}/save")
        nbytes = data.get("bytes", 0)
        return f"Saved '{name}' ({nbytes:,} bytes)."

    def close(self) -> None:
        if self._owns_client:
            self.client.close()


class SutraShell:
    """Executes parsed `sutra>` commands against either local or remote backend."""

    def __init__(self, backend: Any, active_collection: Optional[str] = None):
        self.backend = backend
        self.active_collection = active_collection

    @property
    def prompt(self) -> str:
        if self.active_collection:
            return f"sutra ({self.active_collection})> "
        return "sutra> "

    def _require_active(self) -> str:
        if not self.active_collection:
            raise ValueError("No active collection selected. Run `USE <collection>` first.")
        return self.active_collection

    def execute_one(self, raw_cmd: str) -> _CommandOutput:
        parsed = parse_command(raw_cmd)
        op = parsed["op"]

        if op == "noop":
            return _CommandOutput("")
        if op == "help":
            return _CommandOutput(HELP_TEXT.rstrip())
        if op == "exit":
            return _CommandOutput("Bye.", should_exit=True)

        if op == "show_collections":
            cols = self.backend.show_collections()
            if not cols:
                return _CommandOutput("(0 collections)")
            rows = []
            for st in cols:
                quant = (
                    "PQ"
                    if st.get("quantized_pq")
                    else ("BQ" if st.get("quantized_bq") else ("SQ8" if st.get("quantized_sq8") else "FP32"))
                )
                rows.append([
                    st.get("name"),
                    st.get("count", 0),
                    st.get("dimension", 0),
                    st.get("metric", ""),
                    "yes" if st.get("has_hnsw") else "no",
                    quant,
                    "on" if st.get("enable_wal") else "off",
                ])
            return _CommandOutput(
                format_ascii_table(
                    ["Collection", "Docs", "Dim", "Metric", "HNSW", "Quant", "WAL"],
                    rows,
                )
            )

        if op == "use":
            name = parsed["name"]
            st = self.backend.use_collection(name)
            self.active_collection = name
            return _CommandOutput(
                f"Switched to collection '{name}' ({st.get('count', 0)} docs, {st.get('dimension', 0)}d, {st.get('metric', '')})."
            )

        if op == "create_collection":
            st = self.backend.create_collection(
                parsed["name"], parsed["dimension"], parsed["metric"]
            )
            return _CommandOutput(
                f"Created collection '{parsed['name']}' (dim={st.get('dimension', parsed['dimension'])}, metric={st.get('metric', parsed['metric'])})."
            )

        if op == "drop_collection":
            name = parsed["name"]
            dropped = self.backend.drop_collection(name)
            if self.active_collection == name:
                self.active_collection = None
            if not dropped:
                raise KeyError(f"Collection '{name}' not found.")
            return _CommandOutput(f"Dropped collection '{name}'.")

        if op == "stats":
            name = self._require_active()
            st = self.backend.stats(name)
            ordered_keys = [
                "name",
                "count",
                "total_records",
                "tombstones",
                "dimension",
                "metric",
                "enable_wal",
                "has_hnsw",
                "has_ivf",
                "quantized_sq8",
                "quantized_bq",
                "quantized_pq",
                "vector_memory_mb",
                "vector_mmap_bytes",
                "lazy_documents",
                "simd_level",
            ]
            rows = []
            seen = set()
            for k in ordered_keys:
                if k in st:
                    rows.append([k, st[k]])
                    seen.add(k)
            for k in sorted(st.keys()):
                if k not in seen:
                    val = json.dumps(st[k]) if isinstance(st[k], (dict, list)) else st[k]
                    rows.append([k, val])
            return _CommandOutput(format_ascii_table(["Metric", "Value"], rows, max_col_width=64))

        if op == "get":
            name = self._require_active()
            doc = self.backend.get_doc(name, parsed["doc_id"])
            if doc is None:
                return _CommandOutput(f"Document '{parsed['doc_id']}' not found in '{name}'.")
            rows = [
                ["id", doc.get("id")],
                ["namespace", doc.get("namespace")],
                ["text", doc.get("text")],
                ["metadata", json.dumps(doc.get("metadata", {}))],
            ]
            if doc.get("vector") is not None:
                vec = doc["vector"]
                preview = f"[{', '.join(f'{x:.4f}' for x in vec[:6])}{', ...' if len(vec) > 6 else ''}] (len={len(vec)})"
                rows.append(["vector", preview])
            return _CommandOutput(format_ascii_table(["Field", "Value"], rows, max_col_width=72))

        if op == "search":
            name = self._require_active()
            hits = self.backend.search(name, parsed["query"], parsed["filter"], parsed["top_k"])
            if not hits:
                return _CommandOutput("(0 results)")
            rows = []
            for rank, hit in enumerate(hits, start=1):
                score = hit.get("score")
                score_str = f"{float(score):.4f}" if isinstance(score, (int, float)) else str(score)
                rows.append([
                    rank,
                    hit.get("id"),
                    score_str,
                    hit.get("namespace") or "default",
                    hit.get("text", ""),
                    json.dumps(hit.get("metadata", {})),
                ])
            return _CommandOutput(
                format_ascii_table(["Rank", "ID", "Score", "Namespace", "Text", "Metadata"], rows)
            )

        if op == "build_hnsw":
            return _CommandOutput(self.backend.build_hnsw(self._require_active()))
        if op == "enable_bq":
            return _CommandOutput(self.backend.enable_bq(self._require_active()))
        if op == "enable_sq8":
            return _CommandOutput(self.backend.enable_sq8(self._require_active()))
        if op == "compact":
            return _CommandOutput(self.backend.compact(self._require_active()))
        if op == "save":
            return _CommandOutput(self.backend.save(self._require_active()))

        raise ValueError(f"Unsupported operation: {op}")

    def run_script(self, script: str, out: Any = None) -> int:
        stream = out or sys.stdout
        for stmt in _split_statements(script):
            res = self.execute_one(stmt)
            if res.text:
                print(res.text, file=stream)
            if res.should_exit:
                return 0
        return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sutra",
        description=f"SutraDB v{__version__} Interactive CLI Shell (`sutra>`)",
    )
    parser.add_argument(
        "--path",
        type=str,
        default=None,
        help="Local SutraDB persist directory for embedded mode (default: ./sutra_data)",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Remote sutradb-server HTTP URL (e.g. http://127.0.0.1:8765)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.environ.get("SUTRA_API_KEY"),
        help="Bearer API key for remote sutradb-server (defaults to $SUTRA_API_KEY)",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="Initial collection to USE automatically",
    )
    parser.add_argument(
        "-e",
        "--execute",
        type=str,
        default=None,
        help="Execute command(s) non-interactively and exit",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.path and args.url:
        print("Error: Specify either --path (local) or --url (remote), not both.", file=sys.stderr)
        return 2

    backend: Any = None
    try:
        if args.url:
            backend = _RemoteBackend(args.url, api_key=args.api_key)
            target_label = backend.url
        else:
            path = args.path or "./sutra_data"
            backend = _LocalBackend(path)
            target_label = str(Path(path).resolve())

        shell = SutraShell(backend)
        if args.collection:
            validate_collection_name(args.collection)
            st = backend.use_collection(args.collection)
            shell.active_collection = args.collection
            if not args.execute:
                print(
                    f"Switched to collection '{args.collection}' ({st.get('count', 0)} docs, {st.get('dimension', 0)}d, {st.get('metric', '')})."
                )

        if args.execute is not None:
            return shell.run_script(args.execute)

        print(f"SutraDB v{__version__} Shell ({target_label})")
        print("Type HELP for commands, EXIT or QUIT to leave.")
        while True:
            try:
                line = input(shell.prompt)
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                print()
                continue

            if not line.strip():
                continue
            try:
                for stmt in _split_statements(line):
                    res = shell.execute_one(stmt)
                    if res.text:
                        print(res.text)
                    if res.should_exit:
                        return 0
            except Exception as exc:
                print(f"Error: {exc}", file=sys.stderr)
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if backend is not None:
            backend.close()


if __name__ == "__main__":
    raise SystemExit(main())
