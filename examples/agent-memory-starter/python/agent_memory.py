"""Minimal 2026-2027 AI Agent Memory starter for SutraDB v6.2+.

Works out of the box at $0 with zero external LLM keys (embedded sutradb-core +
BM25/hybrid fallback vectors), or switches automatically to SutraDB Cloud when
SUTRA_URL and SUTRA_API_KEY are set. Optional GEMINI_API_KEY or OPENAI_API_KEY
enables neural dense embeddings without changing any retrieval logic.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.request
from typing import Any, Dict, List, Tuple

from sutradb import Document, SutraClient, SutraDB

EMBEDDING_DIM = 384
COLLECTION_BASE = "agent_memory"
RECENCY_HALF_LIFE_DAYS = 7.0


def l2_normalize(vec: List[float]) -> List[float]:
    """Normalize a vector to unit L2 length with a safe non-zero fallback."""
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        out = [0.0] * len(vec)
        out[0] = 1.0
        return out
    return [v / norm for v in vec]


def _fnv1a_32(text: str) -> int:
    h = 0x811C9DC5
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def local_fallback_embed(text: str, dim: int = EMBEDDING_DIM) -> List[float]:
    """Zero-cost deterministic feature-hash embedding for $0 local execution."""
    vec = [0.0] * dim
    tokens = re.findall(r"[a-z0-9_-]+", text.lower())
    for tok in tokens:
        for term, weight in [(tok, 2.0), *( (part, 1.0) for part in re.split(r"[-_]+", tok) if part and part != tok )]:
            h = _fnv1a_32(term)
            vec[(h >> 1) % dim] += weight if (h & 1) == 0 else -weight
        if len(tok) >= 3:
            for i in range(len(tok) - 2):
                h = _fnv1a_32(tok[i : i + 3])
                vec[(h >> 1) % dim] += 0.4 if (h & 1) == 0 else -0.4
    return l2_normalize(vec)


def _post_json(url: str, payload: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_embedder() -> Tuple[str, Any]:
    """Select Gemini, OpenAI, or $0 local fallback embedding provider."""
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if gemini_key:
        def embed_gemini(text: str) -> List[float]:
            data = _post_json(
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent",
                {
                    "model": "models/gemini-embedding-001",
                    "outputDimensionality": EMBEDDING_DIM,
                    "content": {"parts": [{"text": text}]},
                },
                {"x-goog-api-key": gemini_key},
            )
            return l2_normalize([float(x) for x in data["embedding"]["values"]])

        return "gemini-embedding-001", embed_gemini

    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if openai_key:
        def embed_openai(text: str) -> List[float]:
            data = _post_json(
                "https://api.openai.com/v1/embeddings",
                {"model": "text-embedding-3-small", "input": text, "dimensions": EMBEDDING_DIM},
                {"Authorization": f"Bearer {openai_key}"},
            )
            return l2_normalize([float(x) for x in data["data"][0]["embedding"]])

        return "openai/text-embedding-3-small", embed_openai

    return "local-fallback ($0, zero external API keys)", local_fallback_embed


def build_sample_memories(now_s: int) -> List[Dict[str, Any]]:
    """Construct 5 memories testing exact IDs, rare proper nouns, and recency."""
    day = 86_400
    return [
        {
            "id": "mem-staging-token",
            "text": "Staging gateway API token rotated to sk-stg-0041 for eu-west canary verification.",
            "metadata": {"kind": "incident", "env": "staging", "created_at": now_s - 3 * day},
        },
        {
            "id": "mem-vendor-kestrel",
            "text": "Signed failover SLA with Kestrel-9x telemetry partner TalosGrid in Zurich.",
            "metadata": {"kind": "architecture", "vendor": "TalosGrid", "created_at": now_s - 10 * day},
        },
        {
            "id": "mem-pref-stale",
            "text": "User formatting preference: always send daily standup summaries in verbose Markdown tables.",
            "metadata": {"kind": "preference", "created_at": now_s - 45 * day},
        },
        {
            "id": "mem-pref-latest",
            "text": "User formatting preference update: send daily standup summaries as 3 concise bullet points in Slack.",
            "metadata": {"kind": "preference", "created_at": now_s - 3600},
        },
        {
            "id": "mem-db-policy",
            "text": "Production PostgreSQL migrations must use CREATE INDEX CONCURRENTLY with zero blocking DDL.",
            "metadata": {"kind": "policy", "created_at": now_s - 2 * day},
        },
    ]


def open_memory_backend():
    """Return (mode_label, collection_name, upsert_fn, query_fn, close_fn)."""
    sutra_url = os.environ.get("SUTRA_URL", "").strip().rstrip("/")
    sutra_key = os.environ.get("SUTRA_API_KEY", "").strip()
    namespace = os.environ.get("SUTRA_NAMESPACE", "").strip().rstrip("_")
    collection_name = f"{namespace}_{COLLECTION_BASE}" if namespace else COLLECTION_BASE

    if sutra_url and sutra_key:
        if not sutra_url.startswith(("https://", "http://")):
            raise ValueError("SUTRA_URL must start with https:// or http://")
        client = SutraClient(base_url=sutra_url, api_key=sutra_key)
        try:
            client.stats(collection_name)
        except Exception as exc:
            if getattr(exc, "status_code", None) == 404 or "404" in str(exc):
                client.create_collection(
                    collection_name,
                    dimension=EMBEDDING_DIM,
                    metric="cosine",
                    enable_wal=True,
                )
            else:
                client.close()
                raise

        def upsert_cloud(records: List[Dict[str, Any]]) -> None:
            client.upsert(collection_name, records)

        def query_cloud(**kwargs: Any) -> List[Dict[str, Any]]:
            return client.query(collection_name, **kwargs)

        return f"cloud ({sutra_url})", collection_name, upsert_cloud, query_cloud, client.close

    data_dir = os.environ.get("SUTRA_DATA_DIR", "./sutra_agent_memory")
    db = SutraDB(persist_directory=data_dir)
    col = db.get_or_create_collection(
        collection_name,
        dimension=EMBEDDING_DIM,
        metric="cosine",
        enable_wal=True,
    )

    def upsert_local(records: List[Dict[str, Any]]) -> None:
        docs = [
            Document(id=r["id"], vector=r["vector"], text=r["text"], metadata=r["metadata"])
            for r in records
        ]
        col.upsert(docs)
        col.flush()

    def query_local(**kwargs: Any) -> List[Dict[str, Any]]:
        hits = col.query(**kwargs)
        return [
            {
                "id": h.id,
                "score": h.score,
                "dense_score": h.dense_score,
                "bm25_score": h.bm25_score,
                "text": h.text,
                "metadata": h.metadata,
            }
            for h in hits
        ]

    return f"local ({data_dir})", collection_name, upsert_local, query_local, db.close


def print_hits(title: str, hits: List[Dict[str, Any]], now_s: int) -> None:
    print(f"\n=== {title} ===")
    for rank, hit in enumerate(hits, start=1):
        meta = hit.get("metadata") or {}
        created_at = int(meta.get("created_at") or now_s)
        age_days = max(0.0, (now_s - created_at) / 86_400)
        dense = float(hit.get("dense_score") or 0.0)
        bm25 = float(hit.get("bm25_score") or 0.0)
        print(
            f"  #{rank} [{hit['id']}] score={hit['score']:.4f} "
            f"(dense={dense:.4f}, bm25={bm25:.4f}, age={age_days:.1f}d)"
        )
        print(f"      {hit['text']}")


def main() -> None:
    now_s = int(time.time())
    provider_name, embed = get_embedder()
    has_neural_embeddings = not provider_name.startswith("local-fallback")
    dense_weight = 1.0 if has_neural_embeddings else 0.35
    bm25_weight = 1.0

    mode_label, collection_name, upsert_fn, query_fn, close_fn = open_memory_backend()
    try:
        print(f"SutraDB Agent Memory | mode={mode_label} | collection={collection_name}")
        print(f"Embeddings: {provider_name}")

        records = [
            {
                "id": mem["id"],
                "vector": embed(mem["text"]),
                "text": mem["text"],
                "metadata": mem["metadata"],
            }
            for mem in build_sample_memories(now_s)
        ]
        upsert_fn(records)
        print(f"Stored {len(records)} agent memories.")

        exact_query = "Which gateway canary environment uses token sk-stg-0041?"
        hits_a = query_fn(
            vector=embed(exact_query),
            text=exact_query,
            top_k=2,
            hybrid=True,
            dense_weight=dense_weight,
            bm25_weight=bm25_weight,
        )
        print_hits("Query A: Hybrid BM25 + Vector (Exact Identifier sk-stg-0041)", hits_a, now_s)

        pref_query = "user formatting preference for daily standup summaries"
        hits_b = query_fn(
            vector=embed(pref_query),
            text=pref_query,
            top_k=3,
            hybrid=True,
            dense_weight=dense_weight,
            bm25_weight=bm25_weight,
            time_decay={
                "field": "created_at",
                "scale_seconds": RECENCY_HALF_LIFE_DAYS * 86_400,
                "curve": "exponential",
                "weight": 0.75,
            },
        )
        print_hits("Query B: Time-Decay RRF (7d Half-Life Ranks Latest Preference #1)", hits_b, now_s)
    finally:
        close_fn()


if __name__ == "__main__":
    main()
