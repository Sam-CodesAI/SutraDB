---
name: sutradb-live-ops
description: >-
  Use when configuring Dockerfile.cloud, deploying sutradb-server to Render with Backblaze
  B2 or Cloudflare R2, updating cloud-dashboard Vercel env vars/deployments, or running
  end-to-end live production smoke and backup recovery checks.
---

# SutraDB Cloud Live Ops & Deployment

Operational runbook for `Dockerfile.cloud`, Render Web Service, Backblaze B2 / Cloudflare R2, Vercel CLI, and live checks.

## `Dockerfile.cloud` & Engine Runtime
- **Builder stage** (`rust:1-slim-bookworm` + `pkg-config`, `libssl-dev`, `protobuf-compiler`):
  - Compiles `cargo build --release --no-default-features --features cloud-r2 --bin sutradb-server` and runs `strip`.
- **Runtime stage** (`debian:bookworm-slim` + `ca-certificates`, `curl`):
  - Runs as non-root `USER 10001:10001`, sets `ENV PORT=8765`, `SUTRA_DATA_DIR=/tmp/sutra-data`, and `HEALTHCHECK` on `GET /health` (`{"status":"ok"}`).
- **Entrypoint**:
  - Binds gRPC to `127.0.0.1:50051` and HTTP bridge to `"0.0.0.0:${PORT:-8765}"` with `--data-dir "${SUTRA_DATA_DIR:-/tmp/sutra-data}"`.
  - Build locally before deploy when touching `Dockerfile.cloud` or Rust features:
    ```bash
    CARGO_INCREMENTAL=0 cargo check --no-default-features --bin sutradb-server --features cloud-r2
    ```

## Render + Backblaze B2 / R2 Environment Checklist
| Variable | Scope | Default / Notes |
| :--- | :--- | :--- |
| `SUTRA_API_KEY` | Required (Auth) | Cluster-admin secret set in Render dashboard |
| `SUTRA_DATA_DIR` | Required | `/tmp/sutra-data` on Render container |
| `SUTRA_R2_ENDPOINT` | Required (Sync) | Endpoints containing `backblazeb2.com` auto-set `conditional_writes=false` |
| `SUTRA_R2_BUCKET` | Required (Sync) | Bucket name for segments, rotated WALs, and `__meta/keys.json` |
| `SUTRA_R2_PREFIX` | Optional | Key prefix (`<prefix>/...`; empty uses bucket root) |
| `SUTRA_R2_ACCESS_KEY_ID` | Required (Sync) | S3-compatible key ID set in Render UI (never commit) |
| `SUTRA_R2_SECRET_ACCESS_KEY` | Required (Sync) | S3-compatible secret key set in Render UI (never commit) |
| `SUTRA_R2_REGION` | Optional | `auto` for R2; exact bucket region for Backblaze B2 |
| `SUTRA_R2_AUTO_RESTORE` | Optional | Set `true` so empty boot restores collections + `__meta/keys.json` |
| `SUTRA_R2_CONDITIONAL_WRITES` | Optional | Explicit `true`/`false` override for `If-Match`/`If-None-Match` |
| `SUTRA_MAX_RESIDENT_COLLECTIONS` | Tuning | Default `64` LRU resident collections |
| `SUTRA_IDLE_TTL_SECS`, `SUTRA_MAX_CONNECTIONS` | Tuning | Defaults: `300` idle TTL, `256` max HTTP connections |

## Vercel CLI Deployment (`cloud-dashboard/`)
- Inspect existing env vars before editing: `npx vercel env ls --environment production` (invoke cached native `vc` binary directly if `npx` hangs on prompts).
- Remove conflicting entries (`vercel env rm <NAME> production -y`) before re-adding, or overwrite in place with `--force`, piping secrets via stdin so secrets never appear in command args or logs:
  ```bash
  printf '%s' "$SECRET_VAL" | npx vercel env add SUTRADB_ADMIN_KEY --environment production --force --yes --sensitive
  printf '%s' "https://sutradb.onrender.com" | npx vercel env add SUTRADB_ADMIN_URL --environment production --force --yes --no-sensitive
  printf '%s' "https://sutradb.onrender.com" | npx vercel env add NEXT_PUBLIC_SUTRADB_PUBLIC_URL --environment production --force --yes --no-sensitive
  cd cloud-dashboard && npx vercel --prod --yes
  ```
- Updating any `NEXT_PUBLIC_*` variable requires a fresh `vercel --prod` build to bake into client JS.
- Verify live alias routes immediately after deploy:
  - `GET https://sutradb-cloud.vercel.app/` -> `HTTP 200`
  - `GET https://sutradb-cloud.vercel.app/login` -> `HTTP 200`
  - `GET https://sutradb-cloud.vercel.app/api/usage` (unauthenticated) -> `HTTP 401`

## Local & Live Verification Runbooks
- **Local 6-point check**: `./scripts/check_live_prod.sh` (`GET /health` `200`, `401` unauthenticated, cross-tenant `403`, `/query` + `X-Request-Id`, `400` bad filter, `429` + `Retry-After`, `/admin/usage`, `/metrics`, full cleanup).
- **Local R2 wipe-and-restore**: `./scripts/check_r2_recovery.sh` (backups 10 docs + 2 deletes, wipes `data_dir`, restarts with `SUTRA_R2_AUTO_RESTORE=true`, verifies 8 docs + 0 resurrected deletes).
- **Live Render end-to-end check** (read `ADMIN_KEY` from env or hidden prompt; wrap canary ops in `try/finally`):
  1. Verify `GET /health` (`200`, allow brief cold-boot retry on free tier) and `GET /admin/usage` (`200`, `r2_enabled: true`).
  2. Mint temporary tenant key (`t_smoketest`), create `t_smoketest_demo`, upsert 2 docs, run `POST /collections/t_smoketest_demo/query`, and trigger `POST /admin/backup/t_smoketest_demo` (`200`).
  3. Always `DELETE /collections/t_smoketest_demo` and `DELETE /admin/keys/{key_id}` inside `finally`, then re-check `/admin/usage` returns `total_collections: 0` and `total_docs: 0`.
- **Container & Ephemeral Storage Notes**:
  - Render injects `PORT` dynamically and wipes `/tmp/sutra-data` on every deploy or spin-down restart.
  - Set `SUTRA_R2_AUTO_RESTORE=true` so boot restores `<prefix>/__meta/keys.json` and cold `<prefix>/*/MANIFEST.json` collections automatically.
  - Wait for Render cold starts cleanly (retry `/health` up to 3 attempts with 5s spacing before failing smoke checks).
- **Failure Triage**:
  - If Render backup returns `501 NotImplemented`: confirm `SUTRA_R2_ENDPOINT` contains `backblazeb2.com` or set `SUTRA_R2_CONDITIONAL_WRITES=false`, and verify Render rebuilt past commit `644c40d`.
  - If ephemeral `/tmp/sutra-data` wipes tenant keys on restart: verify `SUTRA_R2_AUTO_RESTORE=true` and confirm `<prefix>/__meta/keys.json` exists in object storage (commit `2578c77+`).
  - If Vercel SSO returns `302` on preview URLs: verify traffic against the aliased production domain `https://sutradb-cloud.vercel.app`.
  - If Vercel CLI `env rm` prompts or fails in automation: pass `--force` on `vercel env add` or check `vercel env ls --environment production` for duplicates.

## Anti-Rationalization Table
| Excuse | Required Reality |
| :--- | :--- |
| "Echo `$KEY` once to verify env loading." | Never echo, log, or embed secrets in commands or output; print redacted booleans/HTTP codes only. |
| "I updated `NEXT_PUBLIC_SUTRADB_PUBLIC_URL`; done." | `NEXT_PUBLIC_*` values inline at build time; re-run `vercel --prod --yes`. |
| "Canary cleanup isn't needed if backup failed." | Always run `DELETE` collection + key revocation inside `try/finally`. |
| "Push Rust edits without local `cloud-r2` build." | Broken crates waste minutes of Render Docker builds; always pass `cargo check` first. |

## Never Do
- **Never** print, echo, log, or commit `SUTRA_API_KEY`, `SUTRADB_ADMIN_KEY`, `SUTRA_R2_*`, `VERCEL_TOKEN`, or `SUPABASE_ACCESS_TOKEN`.
- **Never** leave duplicate Vercel environment variables across types or environments.
- **Never** finish a live smoke check with leftover `t_smoketest_*` collections or unrevoked canary keys.
- **Never** declare Render backup recovery working without confirming `r2_enabled: true`, `POST /admin/backup/{col}` `200`, and clean post-test counts.
