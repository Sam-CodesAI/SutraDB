"""
Production Python client SDK for SutraDB.
Provides synchronous SutraClient HTTP interface with connection pooling,
SSRF/URL validation, path escaping, finite-float enforcement, and clean error reporting.
"""

import json
import math
from typing import Any, Dict, List, Optional, Sequence, Union
import httpx

from sutradb.core import require_url_path_segment, validate_http_url


class SutraClientError(Exception):
    """Base exception for SutraDB client errors."""

    def __init__(self, message: str, status: Optional[int] = None, body: Any = None):
        super().__init__(message)
        self.status = status
        self.body = body


def _normalize_json_value(value: Any) -> Any:
    """Converts numpy arrays/scalars/Documents into strict JSON-safe primitives, rejecting NaN/Inf."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SutraClientError("Payload contains non-finite float (NaN or Inf)")
        return value
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _normalize_json_value(value.to_dict(include_vector=True))
    if hasattr(value, "tolist") and callable(value.tolist):
        return _normalize_json_value(value.tolist())
    if hasattr(value, "item") and callable(value.item):
        return _normalize_json_value(value.item())
    if isinstance(value, dict):
        return {str(k): _normalize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_json_value(v) for v in value]
    raise SutraClientError(f"Unsupported non-JSON value type in payload: {type(value).__name__}")


def _seg(value: str, label: str) -> str:
    try:
        return require_url_path_segment(value, label)
    except ValueError as exc:
        raise SutraClientError(str(exc)) from exc


class SutraClient:
    """Synchronous HTTP client for SutraDB server."""

    def __init__(
        self,
        base_url: str = "http://localhost:8765",
        timeout: float = 30.0,
        api_key: Optional[str] = None,
    ):
        try:
            self.base_url = validate_http_url(base_url, label="base_url")
        except ValueError as exc:
            raise SutraClientError(str(exc)) from exc
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(float(timeout)) or float(timeout) <= 0:
            raise SutraClientError(f"timeout must be a positive finite number, got {timeout!r}")
        headers = {}
        if api_key is not None:
            if not isinstance(api_key, str):
                raise SutraClientError("api_key must be a string")
            if any(ch in api_key for ch in ("\r", "\n", "\x00")):
                raise SutraClientError("api_key contains control or newline characters")
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=float(timeout),
            headers=headers,
            follow_redirects=False,
        )

    def _request(self, method: str, path: str, json_body: Any = None) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {}
        if json_body is not None:
            normalized = _normalize_json_value(json_body)
            kwargs["content"] = json.dumps(normalized, allow_nan=False).encode("utf-8")
            kwargs["headers"] = {"Content-Type": "application/json"}
        try:
            resp = self._client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise SutraClientError(f"Request failed: {exc}") from exc

        if resp.status_code >= 400:
            parsed_body: Any = resp.text
            detail: Any = resp.text
            try:
                err_data = resp.json()
                parsed_body = err_data
                if isinstance(err_data, dict):
                    detail = err_data.get("detail") or err_data.get("error") or err_data.get("message") or resp.text
            except ValueError:
                pass
            raise SutraClientError(
                f"HTTP {resp.status_code}: {detail}",
                status=resp.status_code,
                body=parsed_body,
            )
        if not resp.content:
            return {}
        return resp.json()

    def health(self) -> Dict[str, Any]:
        return self._request("GET", "/health")

    def list_collections(self) -> List[Dict[str, Any]]:
        return self._request("GET", "/collections").get("collections", [])

    def create_collection(
        self,
        name: str,
        dimension: int,
        metric: str = "cosine",
        enable_wal: bool = True,
    ) -> Dict[str, Any]:
        _seg(name, "collection")
        return self._request(
            "POST",
            "/collections",
            json_body={
                "name": name,
                "dimension": dimension,
                "metric": metric,
                "enable_wal": enable_wal,
            },
        )

    def stats(self, collection_name: str) -> Dict[str, Any]:
        return self._request("GET", f"/collections/{_seg(collection_name, 'collection')}/stats")

    def drop_collection(self, name: str) -> Dict[str, Any]:
        return self._request("DELETE", f"/collections/{_seg(name, 'collection')}")

    def insert(self, collection_name: str, documents: Sequence[Any]) -> Dict[str, Any]:
        return self._request(
            "POST",
            f"/collections/{_seg(collection_name, 'collection')}/documents",
            json_body={"documents": list(documents)},
        )

    def upsert(
        self,
        collection_name: str,
        documents: Sequence[Any],
        *,
        ttl_secs: Optional[int] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"documents": list(documents)}
        if ttl_secs is not None:
            payload["ttl_secs"] = int(ttl_secs)
        return self._request(
            "POST",
            f"/collections/{_seg(collection_name, 'collection')}/upsert",
            json_body=payload,
        )

    def get(
        self,
        collection_name: str,
        doc_id: str,
        *,
        namespace: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        from urllib.parse import urlencode

        suffix = f"?{urlencode({'namespace': namespace})}" if namespace is not None else ""
        try:
            return self._request(
                "GET",
                f"/collections/{_seg(collection_name, 'collection')}/documents/{_seg(doc_id, 'doc_id')}{suffix}",
            )
        except SutraClientError as exc:
            if exc.status == 404:
                return None
            raise

    def list_documents(
        self,
        collection_name: str,
        limit: int = 50,
        offset: int = 0,
        *,
        namespace: Optional[str] = None,
    ) -> Dict[str, Any]:
        from urllib.parse import urlencode

        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 10000:
            raise SutraClientError(f"limit must be an integer between 1 and 10000, got {limit!r}")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise SutraClientError(f"offset must be a non-negative integer, got {offset!r}")
        params: Dict[str, Any] = {"limit": limit, "offset": offset}
        if namespace is not None:
            params["namespace"] = namespace
        return self._request(
            "GET",
            f"/collections/{_seg(collection_name, 'collection')}/documents?{urlencode(params)}",
        )

    def update_metadata(self, collection_name: str, doc_id: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        return self._request(
            "PATCH",
            f"/collections/{_seg(collection_name, 'collection')}/documents/{_seg(doc_id, 'doc_id')}/metadata",
            json_body={"metadata": metadata},
        )

    def delete(
        self,
        collection_name: str,
        ids: Union[str, Sequence[str]],
        *,
        namespace: Optional[str] = None,
    ) -> Dict[str, Any]:
        id_list = [ids] if isinstance(ids, str) else list(ids)
        payload: Dict[str, Any] = {"ids": id_list}
        if namespace is not None:
            payload["namespace"] = namespace
        return self._request(
            "DELETE",
            f"/collections/{_seg(collection_name, 'collection')}/documents",
            json_body=payload,
        )

    def query(
        self,
        collection_name: str,
        vector: Optional[Sequence[float]] = None,
        text: Optional[str] = None,
        filter: Optional[Dict[str, Any]] = None,
        namespace: Optional[str] = None,
        top_k: int = 10,
        hybrid: bool = True,
        use_ann: Optional[bool] = None,
        rerank_k: Optional[int] = None,
        alpha: Optional[float] = None,
        rrf_constant: Optional[int] = None,
        sparse_vector: Optional[Dict[Union[int, str], float]] = None,
        colbert_tokens: Optional[Sequence[Sequence[float]]] = None,
        dense_weight: Optional[float] = None,
        bm25_weight: Optional[float] = None,
        sparse_weight: Optional[float] = None,
        colbert_weight: Optional[float] = None,
        time_decay: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        payload: Dict[str, Any] = {
            "top_k": top_k,
            "hybrid": hybrid,
        }
        if vector is not None:
            payload["vector"] = vector
        if text is not None:
            payload["text"] = text
        if filter is not None:
            payload["filter"] = filter
        if namespace is not None:
            payload["namespace"] = namespace
        if use_ann is not None:
            payload["use_ann"] = use_ann
        if rerank_k is not None:
            payload["rerank_k"] = rerank_k
        if alpha is not None:
            payload["alpha"] = alpha
        if rrf_constant is not None:
            payload["rrf_constant"] = rrf_constant
        if sparse_vector is not None:
            payload["sparse_vector"] = {str(k): v for k, v in sparse_vector.items()}
        if colbert_tokens is not None:
            payload["colbert_tokens"] = colbert_tokens
        if dense_weight is not None:
            payload["dense_weight"] = dense_weight
        if bm25_weight is not None:
            payload["bm25_weight"] = bm25_weight
        if sparse_weight is not None:
            payload["sparse_weight"] = sparse_weight
        if colbert_weight is not None:
            payload["colbert_weight"] = colbert_weight
        if time_decay is not None:
            payload["time_decay"] = time_decay
        return self._request(
            "POST",
            f"/collections/{_seg(collection_name, 'collection')}/query",
            json_body=payload,
        ).get("results", [])

    def batch_query(
        self,
        collection_name: str,
        queries: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        return self._request(
            "POST",
            f"/collections/{_seg(collection_name, 'collection')}/batch_query",
            json_body={"queries": list(queries)},
        ).get("responses", [])

    def enable_bq(self, collection_name: str) -> Dict[str, Any]:
        return self._request("POST", f"/collections/{_seg(collection_name, 'collection')}/bq", json_body={})

    def enable_sq8(self, collection_name: str) -> Dict[str, Any]:
        return self._request("POST", f"/collections/{_seg(collection_name, 'collection')}/sq8")

    def train_pq(
        self,
        collection_name: str,
        m: Optional[int] = None,
        max_samples: Optional[int] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        if m is not None:
            payload["m"] = m
        if max_samples is not None:
            payload["max_samples"] = max_samples
        return self._request(
            "POST",
            f"/collections/{_seg(collection_name, 'collection')}/pq/train",
            json_body=payload,
        )

    def enable_pq(self, collection_name: str) -> Dict[str, Any]:
        return self._request("POST", f"/collections/{_seg(collection_name, 'collection')}/pq", json_body={})

    def compact(self, collection_name: str) -> Dict[str, Any]:
        return self._request("POST", f"/collections/{_seg(collection_name, 'collection')}/compact", json_body={})

    def save(self, collection_name: str) -> Dict[str, Any]:
        return self._request("POST", f"/collections/{_seg(collection_name, 'collection')}/save", json_body={})

    def build_hnsw(self, collection_name: str, m: int = 16, ef_construction: int = 64, ef_search: int = 32) -> Dict[str, Any]:
        return self._request(
            "POST",
            f"/collections/{_seg(collection_name, 'collection')}/hnsw",
            json_body={"m": m, "ef_construction": ef_construction, "ef_search": ef_search},
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
