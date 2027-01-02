# Changelog

All notable changes to SutraDB (`sutradb-core`, `sutradb-server`, and `sutradb-mcp`) are documented in this file.

## [v6.4.0] — 2027-01-02

### Core Engine Performance & Correctness
- **O(1) `memtable_active_count()`:** Replaced per-call `O(N)` tombstone scans with a maintained counter updated across inserts, idempotent deletes, flushes, and reloads.
- **Zero-Alloc ASCII Stemmer:** Fast-pathed ASCII tokens on `&str` byte slices with `Cow<str>` to eliminate per-token `Vec<char>` allocations while preserving identical output.
- **True Sparse WAND & Duplicate Coalescing:** Moved negative/non-finite weight checks to insert/delete time so WAND pruning runs with `O(1)` overhead on clean indexes; coalesced duplicate sparse vector indices in `SparseVector::try_new`.
- **HNSW Layer-0 Connectivity & Safety:** Applied `m0` Layer-0 outgoing edge cap during insertion/batch build, aligned AVX-512F `detect_simd_capabilities()` with runtime dispatch, and guarded `PQ` deserialization/search against `k == 0`.
- **TTL & Compaction Consistency:** Excluded expired TTL records consistently in `get_document_by_id`, `get_vector_by_id`, `count()`, and `find_active_ids_by_logical_key` (respecting `exact` and poisoned locks); acquired `CompactionFlightGuard` before spawning background compaction threads.
- **R2/B2 Hardening:** Enforced HTTPS-only object-storage endpoints (loopback HTTP allowed for tests), disabled redirects (`Policy::none()`), and advanced `remote_etag` properly when post-ACK local generation increments.

### Server, Auth & Security Hardening
- **HTTP Bridge & Pool:** Weighted `TokenBucket` batch rate limiting, `MAX_BATCH_DOCS` cap on batch `DELETE`, bounded `MetricsRegistry::tenant_queries` (`1024` + `"_other"` overflow), `0o600` temp file perms before atomic rename and fail-loud handling on corrupt `keys.json`, atomic `u64` dirty/synced generation counters for R2 key sync, serialized `remove_collection` and `rotate_wal()`, and graceful shutdown/flush even when gRPC returns `Err`.
- **CI & Packaging:** Added `cloud-r2` unit tests to Linux CI, excluded dashboard/packages/docs/assets/scripts from crates.io tarballs, narrowed root `.gitignore` (`lib/` → `/lib/`), and updated `serde`/`pin-project-lite` plus `minimatch`/`@isaacs/nonrecursive-glob-match` (0 known audit vulnerabilities across JS lockfiles).

### `sutradb-mcp@0.3.0` & SDK Parity
- **New MCP Read Tools:** Added `list_memories` (paginated active memory listing without requiring a query) and `get_memory` (lookup by `id` or `logical_key`).
- **MCP Fixes:** Closed `SUTRA_ALLOW_CORRECT=0` bypass on `remember({ id: "<existing_id>" })`, rejected whitespace-only `id`, returned JSON-RPC `-32602` on invalid params, and measured `cli.ts` stdin buffer limit in UTF-8 bytes with line resync.
- **Python & Node SDKs:** Added CR/LF/NUL API-key validation, missing `namespace` parameters, `batch_query`/`train_pq`/`enable_pq` helpers in Python, `self.db.close()` in `sutradb/cli.py`, fixed `health()` return type in `bindings/node/client.d.ts`, and reused `Embedder()`/`createEmbedder()` in starter examples.

### SutraDB Cloud Control Plane
- **Security & Atomic Guards:** Added same-origin CSRF checks (`assertSameOrigin`) on mutating `/api/*` routes, required `SUPABASE_SERVICE_ROLE_KEY` before upstream key deletion, bounded `query-lab` payload inputs, made `github_username` read-only for non-owners in Account settings, and added atomic `pg_advisory_xact_lock` caps in Supabase (`guard_api_key_insert` Hobby max 2 active keys, `guard_upgrade_request_insert` max 3 pending).
- **UI & Tactile Micro-Interactions:** Cleaned up unused legacy amber CSS tokens, upgraded `CopyButton` with spring `Copy`→`Check` morph, added accessible `HoldToConfirmButton` for destructive actions (Delete Collection / Revoke Key), and added `ProgressActionButton` spring loading states (Create Collection, Run Query, Mint Key, Backup) — all honoring `prefers-reduced-motion`.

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
