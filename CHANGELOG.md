# Changelog

All notable changes to SutraDB (`sutradb-core`, `sutradb-server`, and `sutradb-mcp`) are documented in this file.

## [v6.3.0] — 2026-12-18

### Performance & Search
- **61× 5%-Filtered HNSW Speedup (`43c7fe2`):** Eliminated the latency cliff on mid-selectivity (`5%`) metadata filters via Roaring-indexed SIMD pre-filter cutoff tuning and selectivity-scaled `ef_search`.

### 2027 Agent Memory Core
- **Native TTL (`expires_at` / `ttl_secs`):** Support numeric Unix epoch `expires_at` metadata and `ttl_secs` on `upsert` across Rust core, Python/Node bindings, and HTTP `/collections/{name}/upsert`. Expired records are excluded at $O(1)$/`RoaringBitmap` query time (HNSW, exact pre-filter, BM25, Sparse, ColBERT) and reclaimed automatically during compaction (`should_auto_compact` / `compact`).
- **Atomic Memory Superseding (`supersedes_id` / `logical_key`):** Atomically tombstone/retire stale records by ID or namespace-scoped `logical_key` on `upsert` while netting retired records against `max_docs` quotas and enforcing `403` cross-tenant protections.
- **Short-Lived Per-Agent Keys (`agent_id` / `expires_in_secs`):** Extended `/admin/keys` and `ApiKeyPolicy` with `agent_id` labels, `expires_in_secs` / `expires_at_epoch_s` TTL options, fail-closed `401` enforcement on expiration, `RequestAudit` logging, and backward-compatible `keys.json` persistence.
- **`sutradb-mcp` v0.2.0:** Wired `ttl_secs`, `supersedes_id`, `logical_key`, and a new `correct` tool across `LocalMemoryStore` and `CloudMemoryStore` (requiring `sutradb-core` `^6.3.0`).

### Cloud Durability & Object Storage
- **Backblaze B2 S3 Compatibility (`644c40d`):** Added `conditional_writes` (`SUTRA_R2_CONDITIONAL_WRITES`, defaulting `false` for `backblazeb2.com` endpoints) and single-retry fallback on HTTP `501 NotImplemented` while keeping strict CAS (`412`) enabled for Cloudflare R2 and standard S3.
- **RBAC `__meta/keys.json` Sync & Auto-Restore (`2578c77`):** Sync dynamic hashed keys to `<prefix>/__meta/keys.json` on key creation/revocation and auto-restore missing local `keys.json` when `SUTRA_R2_AUTO_RESTORE=true`.

## [v6.2.0] — Earlier
- Multi-tenant LRU `CollectionPool`, fail-closed SHA-256 RBAC, binary `SWB2` WAL encoding, time-decay RRF, Cloudflare R2 manifest CAS & cold hydration, and SutraDB Cloud dashboard.
