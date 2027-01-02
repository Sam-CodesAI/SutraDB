"""Minimal 2026-2027 AI Agent Memory starter for SutraDB v6.2+.

Works out of the box at $0 with zero external LLM keys (embedded sutradb-core +
BM25/hybrid fallback vectors), or switches automatically to SutraDB Cloud when
SUTRA_URL and SUTRA_API_KEY are set. Optional GEMINI_API_KEY or OPENAI_API_KEY
enables neural dense embeddings without changing any retrieval logic.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Tuple

from sutradb import Document, Embedder, SutraClient, SutraDB

EMBEDDING_DIM = 384
COLLECTION_BASE = "agent_memory"
RECENCY_HALF_LIFE_DAYS = 7.0


def get_embedder() -> Tuple[str, Any]:
    """Select Gemini, OpenAI, or $0 local fallback via canonical sutradb.Embedder."""
    embedder = Embedder(provider="auto", dimension=EMBEDDING_DIM)
    if embedder.provider == "local":
        return "local-fallback ($0, zero external API keys)", embedder.embed
    return embedder.model, embedder.embed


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
            if getattr(exc, "status", None) == 404:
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
