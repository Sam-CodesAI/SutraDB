# SutraDB Repository Engineering Guardrails

Always-on repository rules for `Sam-CodesAI/SutraDB` (v6.3.x Rust engine, gRPC/HTTP bridge, Python/Node SDKs, `sutradb-mcp@0.2.1`, and Next.js Cloud Control Plane).

## 1. Read Before Editing
- Inspect exact structs, Cargo feature flags, HTTP routes, and database schemas before changing code; never invent symbols or API fields.
- Canonical sources of truth:
  - Build & features: `Cargo.toml`, `pyproject.toml`, `bindings/node/package.json`, `Dockerfile.cloud`
  - Storage & durability: `src/storage/{manifest.rs,wal.rs,segment.rs,r2_sync.rs}` and `src/collection.rs`
  - Server & security: `src/bin/server.rs`, `src/grpc/{auth.rs,pool.rs,service.rs,http_bridge.rs}`
  - Cloud dashboard & DB: `cloud-dashboard/supabase/schema.sql`, `cloud-dashboard/src/lib/sutradb.ts`, `cloud-dashboard/src/app/api/`
  - Benchmarks & ops: `benches/compare_chroma.py`, `scripts/check_live_prod.sh`, `scripts/check_r2_recovery.sh`

## 2. Zero Secret Exposure
- **NEVER** print, echo, log, commit, or write raw values for `SUTRA_API_KEY`, `SUTRADB_ADMIN_KEY`, `SUTRA_R2_ACCESS_KEY_ID`, `SUTRA_R2_SECRET_ACCESS_KEY`, `VERCEL_TOKEN`, `SUPABASE_ACCESS_TOKEN`, `GITHUB_TOKEN`, or DB passwords into source files, markdown, terminal stdout, or commit diffs.
- Never place server admin keys under `NEXT_PUBLIC_*`. Only metadata (`key_id`, `key_prefix`, `role`) is persisted in Supabase `public.api_keys` or returned by `GET /admin/keys`.
- Only commit `.env.example`; keep `.env*` secret files ignored by git.

## 3. Mandatory Pre-Commit Verification Gates
- **Rust server / `cloud-r2` engine changes** (never wait for remote Render CI to discover compile errors):
  ```bash
  CARGO_INCREMENTAL=0 cargo check --no-default-features --bin sutradb-server --features cloud-r2
  CARGO_INCREMENTAL=0 cargo clippy --no-default-features --features cloud-r2 --all-targets -- -D warnings
  CARGO_INCREMENTAL=0 cargo clippy --no-default-features --bin sutradb-server -- -D warnings
  CARGO_INCREMENTAL=0 cargo test --lib --no-default-features --features cloud-r2
  CARGO_INCREMENTAL=0 cargo test --lib
  ```
- **Cloud dashboard (`cloud-dashboard/`) changes**:
  ```bash
  cd cloud-dashboard && pnpm exec tsc --noEmit && pnpm run lint && npm run build
  ```
- **SDK / Python / Node changes**: verify updated signatures against `sutradb/client.py`, `bindings/node/client.js`, and `src/grpc/http_bridge.rs`.
- **Node N-API runtime note**: `sutradb-core` Node N-API prebuilds target glibc (`linux-*-gnu`), so use `node:22-slim` — never `node:22-alpine` (`musl`) — for any `sutradb-mcp` container.

## 4. Lean Testing & Live Smoke Discipline
- Do **not** add bloated, slow, or duplicate test files. Write focused invariant tests next to the module (`#[cfg(test)] mod tests`) or use `./scripts/check_live_prod.sh` and `./scripts/check_r2_recovery.sh`.
- Avoid process-wide `std::env::set_var` races in parallel Rust unit tests; inject config via `*_with` lookup closures or mock HTTP listeners.
- Always clean up canary keys and collections in `try ... finally` blocks after live checks.

## 5. Local-to-Cloud API Parity
- Preserve parity across embedded `sutradb-core` (Rust/PyO3/N-API), HTTP bridge (`sutradb-server`), `sutradb/client.py`, `bindings/node/client.js`, and MCP adapters:
  - `POST /collections` defaults `enable_wal` to `true`; `POST /collections/{name}/query` defaults `use_ann` to `None` (auto-routes to HNSW when present) and respects explicit `0.0` modality weights.
  - Strict metadata filter validation returns `400 Bad Request` (`InvalidQuery`) for unrecognized `$` operators or recursion depth > 32.
  - Tenants send **only** `Authorization: Bearer <key>` and namespace every collection under `${tenant_namespace}_`.

## 6. Specialized Repo Skills (`.agents/skills/`)
Load the matching skill before non-trivial work in that domain:
- `sutradb-rust-engine` — LSM v6, `SWB2` WAL, tombstones, `CollectionPool`, R2/B2 sync & `__meta/keys.json`
- `sutradb-auth-contract` — hashed RBAC, tenant isolation, HTTP bridge routes, error/quota contracts
- `sutradb-cloud-ui` — Next.js App Router, Obsidian+Amber theme, Supabase RLS, proxy API routes
- `sutradb-mcp-sdk` — MCP `stdio`/HTTP servers, `remember`/`recall`/`forget` tools, SDK parity
- `sutradb-benchmarks` — isolated subprocess benchmarks, P50/P99/Recall@10, ChromaDB fairness
- `sutradb-live-ops` — `Dockerfile.cloud`, Render + B2 env setup, Vercel CLI, smoke verification
