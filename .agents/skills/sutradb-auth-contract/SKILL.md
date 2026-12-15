---
name: sutradb-auth-contract
description: >-
  Use when modifying API authentication, SHA-256 RBAC policies, tenant_namespace
  isolation, rate/doc/collection quotas, CORS, or HTTP/gRPC endpoints in src/grpc/auth.rs,
  src/grpc/http_bridge.rs, src/grpc/service.rs, or src/bin/server.rs.
---

# SutraDB Auth, Tenant Isolation & HTTP Bridge Contract

Security, isolation, quota, and routing invariants for `sutradb-server`.

## Fail-Closed Hashed RBAC (`src/grpc/auth.rs`)
- Store **only** `key_id`, safe `key_prefix` (`sk_sutra_...`), and FIPS SHA-256 `key_hash: [u8; 32]`.
- `ApiKeyPolicy` `Debug` redacts `key_hash` as `[REDACTED]`; raw `api_key` is returned once on `POST /admin/keys` and never stored.
- Match hashes via `constant_time_eq` across every policy (no early return on mismatch) and check `now_epoch_secs() >= expires_at`.
- Bootstrap sources (`AuthConfig::from_env` + `AuthRegistry::new`):
  - `SUTRA_API_KEY` (admin, `from_env_source = true`)
  - `SUTRA_RBAC_CONFIG` JSON
  - Disk `<data_dir>/keys.json` (`0600` perms, `PersistedKeysFile`)
- `src/bin/server.rs` enables `service.set_fail_closed(true)` on non-loopback binds with zero keys unless `--allow-insecure-no-auth` or `SUTRA_ALLOW_INSECURE_NO_AUTH=true`.

## Header Priority, Roles & Isolation
- `extract_token_from_http_headers` reads `authorization: Bearer <token>` first, then `x-api-key`.
- Clients and Next.js proxies must send **only** `Authorization: Bearer <token>`.
- `Role` ordering: `Read` (`1`) < `Write` (`2`) < `Admin` (`3`).
- `authorize_cluster_admin` requires `role == Role::Admin && tenant_namespace.is_none()`.
- Tenant dashboard keys (`role: "admin"`, `tenant_namespace: Some(...)`, `prefixes: ["<ns>_"]`) manage their own collections while `/admin/*` returns `403`.
- `enforce_namespace_http` / `enforce_namespace_grpc` force `tenant_namespace` across inserts, upserts, queries, gets, lists, updates, and deletes (`403` on mismatch).
- `allows_collection` validates `collections` / `prefixes` across HTTP and gRPC endpoints (including `BatchDistances`).

## Quotas, Status Codes & Transport Limits
| Condition | Status | Contract |
| :--- | :--- | :--- |
| Unrecognized `$` op, filter depth > 32, bad JSON | `400 Bad Request` | Mapped from `SutraError::InvalidQuery` |
| Missing/invalid/expired key or fail-closed mode | `401 Unauthorized` | `/health` stays public with zero count leaks |
| Wrong role, prefix, namespace, quota, or `/admin/*` | `403 Forbidden` | Enforces `max_docs` & `max_collections` |
| Token-bucket `max_qps` exhausted | `429 Too Many Requests` | Returns `Retry-After` header |

- Bridge limits (`src/grpc/http_bridge.rs`, `src/grpc/service.rs`):
  - HTTP connection semaphore: `SUTRA_MAX_CONNECTIONS` (default `256`)
  - HTTP max payload: `MAX_PAYLOAD_SIZE = 10 MiB`; batch query cap: `MAX_BATCH_QUERIES = 1000` (bounded concurrency)
  - gRPC max encode/decode frame size: `GRPC_MAX_MESSAGE_BYTES = 16 MiB`
- `SUTRA_CORS_ORIGINS` disables wildcard `*` by default when `requires_auth()` is true and rejects CR/LF headers.
- Every response includes `X-Request-Id` and writes one-line structured JSON logs (`ts`, `req_id`, `key_id`, `tenant`, `method`, `path`, `status`, `latency_ms`).

## Exact HTTP Bridge Routes (`src/grpc/http_bridge.rs`)
- **Public**: `GET /`, `GET /health` (`{"status":"ok"}`), `GET /ui`, `GET /dashboard`
- **Cluster-Admin Only (`/admin/*`)**:
  - `POST /admin/keys` (`role`, `tenant_namespace`, `prefixes`, `collections`, `max_qps`, `max_docs`, `max_collections`, `expires_at`/`ttl_secs` -> `201`)
  - `GET /admin/keys` (returns secret-free `PublicKeyView` entries)
  - `DELETE /admin/keys/{key_id}` (`200` or `404`)
  - `GET /admin/usage` (zero-wake per-tenant totals + `r2_enabled`, `r2_synced_lsn`, `r2_collections`)
  - `POST /admin/backup/{name}` / `POST /admin/restore/{name}` (`cloud-r2`)
- **Collections & Documents**:
  - `GET /collections` (catalog-backed), `POST /collections` (`enable_wal` defaults `true`), `DELETE /collections/{name}`
  - `GET /collections/{name}/stats`, `GET /collections/{name}/documents[/{id}]`, `GET /collections/{name}/sample`
  - `POST /collections/{name}/{insert,documents,upsert}`
  - `PATCH /collections/{name}/documents/{id}/metadata`, `DELETE /collections/{name}/documents[/{id}]`
  - `POST /collections/{name}/query`, `POST /collections/{name}/batch_query`
  - `POST /collections/{name}/{hnsw,sq8,bq,pq/train,pq,save,compact}`, `GET /ui/stats`, `GET /metrics`
- Query contract: omitted `use_ann` defaults to `None`; explicit `0.0` weights stay `0.0`; `time_decay` takes `field`, `scale_seconds`, `origin_epoch_s`, `curve`, `weight`.
- Filter operators (`src/filter/mod.rs`): `$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte`, `$in`, `$nin`, `$contains`, `$all`, `$size`, `$exists`, `$regex`, `$geo_within`, `$geo_box`, `$and`, `$or`, `$not` (max nesting `32`).

## Anti-Rationalization & Verification
| Excuse | Required Reality |
| :--- | :--- |
| "Tenant `role: admin` keys should call `/admin/*`." | Only cluster-admin (`tenant_namespace: None`) may call `/admin/*`. |
| "Return `false` for unknown `$op` filters." | Typos like `$gteq` must return `400` `InvalidQuery`, never silent empty hits. |
| "Acquire all resident leases to serve `/admin/usage`." | `/admin/usage`, `/collections`, and `/metrics` must stay zero-wake via catalog hints. |

```bash
CARGO_INCREMENTAL=0 cargo test --lib --no-default-features --features cloud-r2 grpc::
./scripts/check_live_prod.sh
```

## Never Do
- **Never** leak collection counts or key metadata on `GET /health` or unauthenticated responses.
- **Never** return raw `sk_sutra_*` secrets outside the single `POST /admin/keys` `201` response.
- **Never** skip `TokenBucket` rate limiting, `allows_collection`, or `constant_time_eq`.
