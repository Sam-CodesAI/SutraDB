"""
Automated Embedding Pipelines & Providers for SutraDB.
Provides unified zero-friction embedding generation across Dense, Sparse (SPLADE),
and Multi-Vector (ColBERT) representations.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
import hashlib
import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Union
import urllib.error
import urllib.request
import numpy as np


class EmbeddingFunction(ABC):
    """
    Abstract Base Class for all SutraDB embedding providers.
    Implements callable interface and standard LangChain / LlamaIndex compatible methods.
    """
    dimension: int = 384

    @abstractmethod
    def __call__(self, texts: List[str]) -> List[List[float]]:
        """Encodes a list of raw text strings into dense vector embeddings."""
        pass

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """LangChain standard document batch embedding interface."""
        return self(texts)

    def embed_query(self, text: str) -> List[float]:
        """LangChain standard single query embedding interface."""
        return self([text])[0]


class DefaultEmbeddingFunction(EmbeddingFunction):
    """
    High-speed, deterministic, zero-dependency embedding generator.
    Produces unit-sphere normalized 384-dimensional dense vectors using sub-token
    feature hashing and multi-probe projection.
    
    Requires zero external API keys or heavy packages, enabling instant local quickstarts
    and offline / air-gapped CI/CD.
    """

    def __init__(self, dimension: int = 384, seed: int = 42):
        if isinstance(dimension, bool) or int(dimension) <= 0:
            raise ValueError(f"Embedding dimension must be > 0, got {dimension!r}")
        self.dimension = int(dimension)
        self.seed = seed

    def __call__(self, texts: List[str]) -> List[List[float]]:
        results: List[List[float]] = []
        for text in texts:
            vec = np.zeros(self.dimension, dtype=np.float32)
            tokens = text.lower().strip().split()
            if not tokens:
                vec[0] = 1.0
                results.append(vec.tolist())
                continue

            for tok in tokens:
                # Deterministic SHA-256 token digest
                h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16)
                # Multi-probe projection across 4 coordinates
                for p in range(4):
                    idx = (h + p * 31 + self.seed) % self.dimension
                    sign = 1.0 if ((h >> (p * 4)) & 1) == 1 else -1.0
                    weight = 1.0 / (1.0 + p * 0.5)
                    vec[idx] += sign * weight

            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                vec /= norm
            else:
                vec[0] = 1.0
            results.append(vec.tolist())
        return results

    def encode_sparse(self, texts: List[str]) -> List[Dict[int, float]]:
        """Generates pseudo-lexical sparse weights matching token vocabulary bins."""
        results: List[Dict[int, float]] = []
        for text in texts:
            sp: Dict[int, float] = {}
            tokens = text.lower().strip().split()
            for tok in tokens:
                h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16)
                idx = h % 30000
                sp[idx] = sp.get(idx, 0.0) + 1.0
            results.append(sp)
        return results

    def encode_colbert(self, texts: List[str]) -> List[List[List[float]]]:
        """Generates multi-vector token embeddings for ColBERT late interaction."""
        results: List[List[List[float]]] = []
        for text in texts:
            tokens = text.lower().strip().split()
            tok_vecs: List[List[float]] = []
            for tok in tokens[:32]:
                v = np.zeros(self.dimension, dtype=np.float32)
                h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16)
                for p in range(4):
                    idx = (h + p * 31 + self.seed) % self.dimension
                    sign = 1.0 if ((h >> (p * 4)) & 1) == 1 else -1.0
                    v[idx] += sign
                norm = float(np.linalg.norm(v))
                if norm > 1e-12:
                    v /= norm
                else:
                    v[0] = 1.0
                tok_vecs.append(v.tolist())

            if not tok_vecs:
                v = np.zeros(self.dimension, dtype=np.float32)
                v[0] = 1.0
                tok_vecs.append(v.tolist())
            results.append(tok_vecs)
        return results


class OpenAIEmbeddingFunction(EmbeddingFunction):
    """
    OpenAI embedding provider using lightweight HTTPX client.
    Works seamlessly without needing the official 'openai' package installed.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "text-embedding-3-small",
        dimension: Optional[int] = None,
        base_url: str = "https://api.openai.com/v1"
    ):
        from sutradb.core import validate_http_url

        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.model_name = model_name
        self.base_url = validate_http_url(base_url, label="OpenAI base_url")

        if dimension:
            self.dimension = int(dimension)
        elif "text-embedding-3-large" in model_name:
            self.dimension = 3072
        else:
            self.dimension = 1536

    def __call__(self, texts: List[str]) -> List[List[float]]:
        import httpx

        if not self.api_key:
            raise ValueError(
                "OpenAI API key must be passed via api_key or OPENAI_API_KEY environment variable"
            )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload: Dict[str, Any] = {
            "input": texts,
            "model": self.model_name,
        }
        if "text-embedding-3" in self.model_name and self.dimension:
            payload["dimensions"] = self.dimension

        with httpx.Client(timeout=60.0) as client:
            resp = client.post(f"{self.base_url}/embeddings", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        sorted_items = sorted(data["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in sorted_items]


class FastEmbedFunction(EmbeddingFunction):
    """
    Local ONNX embedding provider using FastEmbed.
    Supports dense vectors and optional neural sparse SPLADE representations.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        enable_sparse: bool = False,
        sparse_model_name: str = "prithivida/Splade_PP_en_v1"
    ):
        try:
            from fastembed import TextEmbedding
        except ImportError as err:
            raise ImportError(
                "fastembed is required for FastEmbedFunction. Install it with: pip install fastembed"
            ) from err

        self.model = TextEmbedding(model_name=model_name)
        self.model_name = model_name
        self.enable_sparse = enable_sparse
        self.sparse_model = None

        if "bge-small" in model_name or "MiniLM" in model_name:
            self.dimension = 384
        elif "bge-base" in model_name:
            self.dimension = 768
        elif "bge-large" in model_name:
            self.dimension = 1024
        else:
            self.dimension = 384

        if enable_sparse:
            from fastembed import SparseTextEmbedding
            self.sparse_model = SparseTextEmbedding(model_name=sparse_model_name)

    def __call__(self, texts: List[str]) -> List[List[float]]:
        generator = self.model.embed(texts)
        return [vec.tolist() for vec in generator]

    def encode_sparse(self, texts: List[str]) -> List[Dict[int, float]]:
        if not self.sparse_model:
            return [{} for _ in texts]
        generator = self.sparse_model.embed(texts)
        results: List[Dict[int, float]] = []
        for sparse_vec in generator:
            sp = {int(idx): float(val) for idx, val in zip(sparse_vec.indices, sparse_vec.values)}
            results.append(sp)
        return results


class HuggingFaceEmbeddingFunction(EmbeddingFunction):
    """
    SentenceTransformers local embedding provider.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: Optional[str] = None):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as err:
            raise ImportError(
                "sentence-transformers is required for HuggingFaceEmbeddingFunction. Install with: pip install sentence-transformers"
            ) from err

        self.model = SentenceTransformer(model_name, device=device)
        self.dimension = int(self.model.get_sentence_embedding_dimension())

    def __call__(self, texts: List[str]) -> List[List[float]]:
        embeddings = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return embeddings.tolist()


_SAFE_TOKEN_RE = re.compile(r"[^a-z0-9_.\-\s]+")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"Redirects are disallowed for embedding requests (HTTP {code})",
            headers,
            fp,
        )


def _fnv1a32_utf16(text: str, seed: int) -> int:
    h = (0x811C9DC5 ^ seed) & 0xFFFFFFFF
    raw = text.encode("utf-16-le")
    for i in range(0, len(raw), 2):
        code_unit = raw[i] | (raw[i + 1] << 8)
        h ^= code_unit
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def _project_feature(vec: List[float], feat: str, base_weight: float, dim: int) -> None:
    h1 = _fnv1a32_utf16(feat, 42)
    h2 = _fnv1a32_utf16(feat, 0x9E3779B9)
    odd_h2 = h2 | 1
    for probe in range(4):
        idx = ((h1 + ((probe * odd_h2) & 0xFFFFFFFF)) & 0xFFFFFFFF) % dim
        sign = 1.0 if ((h2 >> probe) & 1) == 1 else -1.0
        weight = base_weight / (1.0 + probe * 0.5)
        vec[idx] += sign * weight


def l2_normalize(vec: Sequence[float]) -> List[float]:
    """L2-normalizes a finite numeric vector, returning unit basis [1, 0, ...] for near-zero norms."""
    if not vec:
        raise ValueError("Embedding vector cannot be empty")
    nums: List[float] = []
    norm_sq = 0.0
    for v in vec:
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError("Embedding contains non-finite float value (NaN or Inf)")
        nums.append(fv)
        norm_sq += fv * fv
    if norm_sq <= 1e-24:
        out = [0.0] * len(nums)
        out[0] = 1.0
        return out
    inv = 1.0 / math.sqrt(norm_sq)
    return [v * inv for v in nums]


def deterministic_local_embed(text: str, dimension: int = 384) -> List[float]:
    """
    Zero-dependency deterministic L2-normalized embedding matching sutradb-core Node and sutradb-mcp.
    Uses normalized word tokens + 3-char subword n-grams projected via signed multi-probe FNV-1a.
    """
    if isinstance(dimension, bool) or int(dimension) <= 0:
        raise ValueError(f"Embedding dimension must be > 0, got {dimension!r}")
    if not isinstance(text, str):
        raise TypeError(f"Expected text to be str, got {type(text).__name__}")
    dim = int(dimension)
    vec = [0.0] * dim
    normalized = _SAFE_TOKEN_RE.sub(" ", text.lower()).strip()
    if not normalized:
        vec[0] = 1.0
        return vec

    for tok in normalized.split():
        _project_feature(vec, f"w:{tok}", 1.0, dim)
        if len(tok) >= 3:
            padded = f"^{tok}$"
            for i in range(len(padded) - 2):
                _project_feature(vec, f"g:{padded[i : i + 3]}", 0.45, dim)
    return l2_normalize(vec)


class Embedder(EmbeddingFunction):
    """
    Lightweight, zero-extra-dependency 1-line embedding helper with Python <-> Node parity.

    Supports ``"auto"`` (GEMINI_API_KEY -> OPENAI_API_KEY -> local fallback), ``"gemini"``,
    ``"openai"``, and ``"local"`` using only the Python standard library.
    """

    def __init__(
        self,
        provider: str = "auto",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        dimension: Optional[int] = None,
        *,
        base_url: Optional[str] = None,
        timeout: float = 20.0,
    ):
        from sutradb.core import validate_http_url

        if not isinstance(provider, str):
            raise TypeError(f"provider must be a string, got {type(provider).__name__}")
        raw_provider = provider.strip().lower()
        if raw_provider == "fallback":
            raw_provider = "local"
        if raw_provider not in ("auto", "gemini", "openai", "local"):
            raise ValueError(
                f"Invalid provider {provider!r}: expected 'auto', 'gemini', 'openai', or 'local'"
            )

        if dimension is not None and (isinstance(dimension, bool) or int(dimension) <= 0):
            raise ValueError(f"dimension must be a positive integer, got {dimension!r}")
        if isinstance(timeout, bool) or not math.isfinite(float(timeout)) or float(timeout) <= 0:
            raise ValueError(f"timeout must be a positive finite number, got {timeout!r}")

        explicit_key = api_key.strip() if isinstance(api_key, str) else ""
        if api_key is not None and not isinstance(api_key, str):
            raise TypeError("api_key must be a string or None")
        if explicit_key and any(ch in explicit_key for ch in ("\r", "\n", "\x00")):
            raise ValueError("api_key contains control or newline characters")

        gemini_env_key = os.environ.get("GEMINI_API_KEY", "").strip()
        openai_env_key = os.environ.get("OPENAI_API_KEY", "").strip()
        model_hint = model.strip() if isinstance(model, str) and model.strip() else ""

        if raw_provider == "auto":
            if explicit_key:
                if "text-embedding" in model_hint or (
                    not model_hint and explicit_key.startswith("sk-")
                ):
                    resolved = "openai"
                else:
                    resolved = "gemini"
            elif gemini_env_key:
                resolved = "gemini"
            elif openai_env_key:
                resolved = "openai"
            else:
                resolved = "local"
        else:
            resolved = raw_provider

        self.provider = resolved
        self.timeout = float(timeout)
        self._opener = urllib.request.build_opener(_NoRedirectHandler())

        if resolved == "gemini":
            key = explicit_key or gemini_env_key
            if not key:
                raise ValueError(
                    "Gemini API key required: pass api_key=... or set GEMINI_API_KEY"
                )
            self._api_key = key
            self.model = model_hint or "gemini-embedding-001"
            self.dimension = int(dimension) if dimension is not None else 768
            raw_base = base_url or "https://generativelanguage.googleapis.com/v1beta"
            self.base_url = validate_http_url(raw_base, label="Gemini base_url")
        elif resolved == "openai":
            key = explicit_key or openai_env_key
            if not key:
                raise ValueError(
                    "OpenAI API key required: pass api_key=... or set OPENAI_API_KEY"
                )
            self._api_key = key
            self.model = model_hint or "text-embedding-3-small"
            if dimension is not None:
                self.dimension = int(dimension)
            elif "text-embedding-3-large" in self.model:
                self.dimension = 3072
            else:
                self.dimension = 1536
            raw_base = base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
            self.base_url = validate_http_url(raw_base, label="OpenAI base_url")
        else:
            self._api_key = ""
            self.model = model_hint or "sutradb-deterministic-bm25-hash-v1"
            self.dimension = int(dimension) if dimension is not None else 384
            self.base_url = ""

    def __repr__(self) -> str:
        return (
            f"Embedder(provider={self.provider!r}, model={self.model!r}, "
            f"dimension={self.dimension})"
        )

    def _redact(self, msg: str) -> str:
        if self._api_key:
            return msg.replace(self._api_key, "[REDACTED]")
        return msg

    def _post_json(
        self, url: str, payload: Dict[str, Any], headers: Dict[str, str], label: str
    ) -> Dict[str, Any]:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(
                f"{label} embeddings HTTP {exc.code}: {self._redact(err_body)}"
            ) from None
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"{label} embeddings request failed: {self._redact(str(exc.reason))}"
            ) from None

    def embed(self, text: str) -> List[float]:
        """Embeds a single string into an L2-normalized vector matching self.dimension."""
        if not isinstance(text, str):
            raise TypeError(f"Expected text to be str, got {type(text).__name__}")
        if self.provider == "local":
            return deterministic_local_embed(text, self.dimension)
        if self.provider == "gemini":
            short_model = self.model[7:] if self.model.startswith("models/") else self.model
            full_model = f"models/{short_model}"
            payload: Dict[str, Any] = {
                "model": full_model,
                "content": {"parts": [{"text": text}]},
            }
            if "gemini-embedding" in self.model:
                payload["outputDimensionality"] = self.dimension
            data = self._post_json(
                f"{self.base_url}/{full_model}:embedContent",
                payload,
                {
                    "Content-Type": "application/json",
                    "x-goog-api-key": self._api_key,
                },
                "Gemini",
            )
            values = (data.get("embedding") or {}).get("values")
            if not isinstance(values, list) or len(values) != self.dimension:
                got = len(values) if isinstance(values, list) else 0
                raise RuntimeError(
                    f"Gemini returned {got} dimensions, expected {self.dimension}"
                )
            return l2_normalize(values)
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        """Embeds a sequence of strings into L2-normalized vectors matching self.dimension."""
        text_list = list(texts)
        if not text_list:
            return []
        for idx, t in enumerate(text_list):
            if not isinstance(t, str):
                raise TypeError(f"Expected texts[{idx}] to be str, got {type(t).__name__}")

        if self.provider == "local":
            return [deterministic_local_embed(t, self.dimension) for t in text_list]

        if self.provider == "gemini":
            if len(text_list) == 1:
                return [self.embed(text_list[0])]
            short_model = self.model[7:] if self.model.startswith("models/") else self.model
            full_model = f"models/{short_model}"
            out: List[List[float]] = []
            for start in range(0, len(text_list), 100):
                chunk = text_list[start : start + 100]
                requests_payload = []
                for t in chunk:
                    entry: Dict[str, Any] = {
                        "model": full_model,
                        "content": {"parts": [{"text": t}]},
                    }
                    if "gemini-embedding" in self.model:
                        entry["outputDimensionality"] = self.dimension
                    requests_payload.append(entry)
                data = self._post_json(
                    f"{self.base_url}/{full_model}:batchEmbedContents",
                    {"requests": requests_payload},
                    {
                        "Content-Type": "application/json",
                        "x-goog-api-key": self._api_key,
                    },
                    "Gemini",
                )
                embs = data.get("embeddings")
                if not isinstance(embs, list) or len(embs) != len(chunk):
                    raise RuntimeError(
                        f"Gemini batchEmbedContents returned {len(embs) if isinstance(embs, list) else 0} items, expected {len(chunk)}"
                    )
                for item in embs:
                    values = (item or {}).get("values") if isinstance(item, dict) else None
                    if not isinstance(values, list) or len(values) != self.dimension:
                        got = len(values) if isinstance(values, list) else 0
                        raise RuntimeError(
                            f"Gemini returned {got} dimensions, expected {self.dimension}"
                        )
                    out.append(l2_normalize(values))
            return out

        payload: Dict[str, Any] = {"input": text_list, "model": self.model}
        if "text-embedding-3" in self.model:
            payload["dimensions"] = self.dimension
        data = self._post_json(
            f"{self.base_url}/embeddings",
            payload,
            {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            "OpenAI",
        )
        items = data.get("data")
        if not isinstance(items, list) or len(items) != len(text_list):
            raise RuntimeError(
                f"OpenAI returned {len(items) if isinstance(items, list) else 0} embeddings, expected {len(text_list)}"
            )
        sorted_items = sorted(items, key=lambda x: x["index"])
        out = []
        for item in sorted_items:
            values = item.get("embedding") if isinstance(item, dict) else None
            if not isinstance(values, list) or len(values) != self.dimension:
                got = len(values) if isinstance(values, list) else 0
                raise RuntimeError(
                    f"OpenAI returned {got} dimensions, expected {self.dimension}"
                )
            out.append(l2_normalize(values))
        return out

    def __call__(self, texts: List[str]) -> List[List[float]]:
        return self.embed_batch(texts)
