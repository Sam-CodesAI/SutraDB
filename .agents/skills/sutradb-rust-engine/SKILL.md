---
name: sutradb-rust-engine
description: >-
  Use when modifying Rust storage internals, LSM segments, SWB2 WAL, tombstones,
  CollectionPool LRU eviction, cloud-r2/Backblaze B2 object sync, or __meta/keys.json
  startup recovery in Cargo.toml, src/collection.rs, src/storage/, or src/grpc/pool.rs.
---

# SutraDB Rust Storage & Cloud-R2 Engine

Authoritative invariants for `src/collection.rs`, `src/storage/`, and `src/grpc/pool.rs`.

## Cargo Features & Build Verification
- `Cargo.toml` defines `default = ["python"]` (`pyo3` + `numpy`) and `cloud-r2 = ["dep:reqwest", "dep:hmac", "dep:sha2"]`.
- Server builds **omit PyO3** (`--no-default-features`) and enable `cloud-r2`.
- Keep unit tests parallel-safe: use `from_env_with(|k| ...)` lookup closures and localhost `std::net::TcpListener` mocks instead of mutating process env vars.
- Required verification sequence before committing any Rust engine change:
  ```bash
  CARGO_INCREMENTAL=0 cargo check --no-default-features --bin sutradb-server --features cloud-r2
  CARGO_INCREMENTAL=0 cargo clippy --no-default-features --features cloud-r2 --all-targets -- -D warnings
  CARGO_INCREMENTAL=0 cargo clippy --no-default-features --bin sutradb-server -- -D warnings
  CARGO_INCREMENTAL=0 cargo test --lib --no-default-features --features cloud-r2
  CARGO_INCREMENTAL=0 cargo test --lib
  ./scripts/check_r2_recovery.sh
  ```

## Storage Artifacts & Formats
| Artifact / Object Key | Module | Invariant |
| :--- | :--- | :--- |
| `<col>.lsm/MANIFEST.json` | `storage/manifest.rs` | `LSM_FORMAT_VERSION = 6`; monotonic `generation` via `bump_generation()` |
| `segments/seg_NNNNNN/segment.sutra` | `storage/segment.rs` | Immutable dense/text/meta storage verified with `sutra_crc32` |
| `segments/seg_NNNNNN/segment.sutra.idx` | `storage/index_file.rs` | Persisted HNSW, BM25, and Roaring indexes (`idx_crc32`) |
| `segments/seg_NNNNNN/tombstones_vNNNN.rb` | `storage/segment.rs` | `[4B "STRB"][4B crc32][RoaringBitmap]`; immutable per version |
| `<col>.lsm/wal/wal_NNNNNN.swb2` | `storage/wal.rs` | Rotated `SWB2` binary WAL (`WAL_ROTATE_BYTES = 16 MiB`) |
| `<prefix>/__meta/keys.json` | `storage/r2_sync.rs` | Dynamic hashed RBAC backup (`__meta/keys.json` if empty prefix) |

## LSM Compaction, WAL & CollectionPool
- Always add new `CollectionManifest` fields with `#[serde(default)]` to preserve backward compatibility.
- Keep legacy unversioned `tombstones.rb` readable on load, upgrading cleanly on next mutation.
- On delete/overwrite: write and `fsync` `tombstones_v<N+1>.rb`, commit `MANIFEST.json`, and unlink old local tombstones only after R2 ACK.
- `NativeCollection::should_auto_compact()` triggers when `sealed_segments.len() >= 8` or sealed tombstones exceed `25%`, guarded by an atomic `Drop` guard.
- Superseded compacted segments enter `pending_gc_segments` (`DEFAULT_R2_GC_GRACE_SECS = 300`, env `SUTRA_R2_GC_GRACE_SECS`) before remote GC.
- Encode inserts via `BinaryWalDoc` LE `f32` slices + `CompactWalMeta` (`SWB2`), bypassing `serde_json::Value::Array` float DOM allocation.
- `WriteAheadLog::drop` flushes `BufWriter` and calls `sync_data()`.
- Startup recovery reads `MANIFEST.json` / metadata first and replays WAL at most once; `infer_dimension_from_wal` reads only the first valid record.
- Track `wal_pending_records` atomically (`O(1)` `/metrics`) and check `self.documents.len()` alongside active count in `will_auto_flush`.
- Disk cleanup invariants (`src/collection.rs`, `src/grpc/pool.rs`):
  - `collection_artifact_files_to_unlink` covers `.sutra`, `.sutra.idx`, `.sutra.idx.tmp`, `.wal`, `.meta.json`, `.lock`, plus `.lsm/` directory.
  - Only delete superseded legacy `.sutra`/`.sutra.idx` after atomic `migrate_legacy_snapshot_to_segment` commits `MANIFEST.json`.
- `CollectionPool` (`src/grpc/pool.rs`):
  - Cold boot scans disk metadata only (zero open WALs, mmaps, or HNSW graphs).
  - Defaults: `SUTRA_MAX_RESIDENT_COLLECTIONS=64` and `SUTRA_IDLE_TTL_SECS=300`.
  - Acquires `CollectionLease` pins (`active_pins`) under per-collection load locks and advisory OS `flock`.
  - Evicts idle collections only when `active_pins == 0` and compaction is idle, flushing memtable, calling `WAL::sync_data()`, dropping mmaps, and pruning `MetricsRegistry::query_histograms`.

## Object Storage (`cloud-r2`), Backblaze B2 & `__meta/keys.json`
- Env vars (`R2Config::from_env` in `src/storage/r2_sync.rs`):
  - Required: `SUTRA_R2_ENDPOINT`, `SUTRA_R2_BUCKET`, `SUTRA_R2_ACCESS_KEY_ID`, `SUTRA_R2_SECRET_ACCESS_KEY`
  - Optional: `SUTRA_R2_PREFIX`, `SUTRA_R2_REGION` (`auto`), `SUTRA_R2_AUTO_RESTORE`, `SUTRA_R2_SYNC_INTERVAL_SECS` (`5`), `SUTRA_R2_CONDITIONAL_WRITES`
- `conditional_writes` defaults to `false` when `endpoint` contains `backblazeb2.com` (case-insensitive), `true` otherwise.
- `R2Client::put_object` omits `If-Match`/`If-None-Match` when disabled and retries once with `PutCondition::None` on HTTP `501 NotImplemented`, while keeping `412` strict CAS (`R2Error::PreconditionFailed`).
- Upload order (`sync_collection_from_dir`):
  1. Upload `segment.sutra`, `segment.sutra.idx`, and active `tombstones_vNNNN.rb` first (skip if `head_object` confirms present).
  2. Upload rotated `wal/wal_*.swb2` files next.
  3. Re-check local `manifest.generation` and upload `MANIFEST.json` **last**.
  4. Prune local rotated WALs only when `w_max <= flushed_lsn && w_max <= remote_synced_lsn`, then update memory via `refresh_collection_r2_ack`.
- Keys sync: `POST /admin/keys` and `DELETE /admin/keys/{key_id}` serialize uploads of `<prefix>/__meta/keys.json` via `r2_keys_sync_lock` and set `r2_keys_dirty` for background retry in `spawn_r2_sync_worker_with_auth`.
- Startup auto-restore: `hydrate_r2_catalog_if_empty` calls `restore_r2_keys_if_missing` when `SUTRA_R2_AUTO_RESTORE=true` and local `<data_dir>/keys.json` does not exist.

## Anti-Rationalization Table
| Excuse | Required Reality |
| :--- | :--- |
| "`cargo check` with default features is enough." | Default skips `cloud-r2`; always check `--no-default-features --features cloud-r2`. |
| "I can overwrite `tombstones.rb` in place." | In-place writes tear on crash and break R2 immutability; always version `tombstones_vNNNN.rb`. |
| "Upload `MANIFEST.json` in parallel with segments." | Uploading manifest early strands cold restores with dangling segment pointers. |
| "Mutate `std::env::set_var` in unit tests." | Rust runs unit tests in parallel; use `from_env_with` closures and mock `TcpListener`. |

## Never Do
- **Never** mutate `tombstones.rb` in place or unlink un-synced rotated WALs when R2 is enabled.
- **Never** hold `NativeCollection` write locks across async R2 HTTP calls or bypass `r2_keys_sync_lock`.
- **Never** overwrite an existing local `<data_dir>/keys.json` during startup auto-restore.
- **Never** scan full WALs on `/metrics` or replay WALs twice during startup open.
