---
name: sutradb-mcp-sdk
description: >-
  Use when implementing or updating MCP servers (stdio or Streamable HTTP), agent memory
  tools (remember, recall, forget), or Python/Node.js SDK parity in sutradb/client.py,
  bindings/node/client.js, sutradb/integrations/, or cloud-dashboard/src/lib/agentSkill.ts.
---

# SutraDB MCP & Cross-SDK Parity

Standards for SutraDB agent tooling, MCP servers (`stdio` + Streamable HTTP), and Python/Node SDK parity.

## MCP Transport & Security Invariants
- **Strict `stdio` JSON-RPC Framing**:
  - Reserve `stdout` exclusively for JSON-RPC frames when serving MCP over `stdio`.
  - Write all diagnostics, warnings, startup messages, and errors strictly to `stderr` (`sys.stderr`, `console.error`, `eprintln!`).
- **Streamable HTTP Transport**:
  - Send **only** `Authorization: Bearer <key>` upstream (never duplicate `X-API-Key`).
  - Enforce bounded HTTP timeouts and propagate `X-Request-Id` in logs and surfaced errors.
- **Minimal Dependencies**:
  - Keep MCP server and adapter packages lean with zero heavyweight framework dependencies.
  - Reuse `sutradb/client.py` (`httpx`), `bindings/node/client.js` (native `fetch`), or stdlib JSON-RPC framing.
  - Sync agent setup templates in `cloud-dashboard/src/components/IntegrationsClient.tsx` and `cloud-dashboard/src/lib/agentSkill.ts`.
- **SSRF & Input Validation**:
  - Block metadata/link-local targets (`169.254.*`, `fe80:*`, `metadata.google.internal`, `fd00:ec2::254`, embedded credentials) matching `validate_http_url` (`sutradb/core.py`) and `validateBaseUrl` (`bindings/node/client.js`).
  - URL-escape collection and document IDs; reject `NaN`/`Inf` floats before serializing JSON.

## Agent Memory Tool Contract (`remember` / `recall` / `forget`)
- Enforce `${tenant_namespace}_` collection prefixing on every tool before dispatching `/collections/{name}/...`.
- **`remember`**:
  - Inputs: `collection`, optional `id`, finite `vector` array matching dimension, `text`, optional `metadata` (include ISO-8601 UTC `created_at` when recency decay is enabled).
  - Routes to `POST /collections/{name}/upsert` (or embedded `Collection.upsert`).
- **`recall`**:
  - Inputs: `collection`, any signal (`vector`, `text`, `sparse_vector`, `colbert_tokens`), `top_k`, `hybrid` (`true`), `alpha`, `rrf_constant`, `use_ann` (`None`/omitted), `rerank_k`, `filter` (depth <= `32`), `time_decay` (`{field, scale_seconds, origin_epoch_s, curve, weight}`).
  - Routes to `POST /collections/{name}/query`; propagates `400` `InvalidQuery` and `429` `Retry-After` cleanly.
- **`forget`**:
  - Inputs: `collection`, `ids` (`list[str]`).
  - Routes to `DELETE /collections/{name}/documents` (or embedded `Collection.delete`) and returns deleted count.

## Cross-SDK Parity Matrix (`sutradb-core` ↔ Cloud HTTP)
| Capability | Python (`sutradb/client.py`, `core.py`) | Node.js (`bindings/node/client.js`, `src/lib.rs`) | HTTP Bridge (`http_bridge.rs`) |
| :--- | :--- | :--- | :--- |
| WAL default | `enable_wal=True` | `enableWal: true` | `enable_wal` defaults `true` |
| ANN auto-route | `use_ann=None` | `useAnn` omitted / `null` | `use_ann` defaults `None` |
| Explicit `0.0` weights | Preserved (`>= 0.0`) | Preserved (`>= 0`) | Never coerced to `1.0` |
| Hybrid + Time-Decay | `rerank_k`, `alpha`, `rrf_constant`, `time_decay` | `rerankK`, `alpha`, `rrfConstant`, `timeDecay` | Supported on `/query` |
| Quantization / compaction | `enable_bq`, `enable_sq8`, `compact`, `save` | `enableBq`, `enableSq8`, `compact`, `save` | Supported on `/collections/{name}/*` |
| Resource lifecycle | `.close()`, `__enter__`/`__exit__` | `close()`, `flushWal()`, `[Symbol.dispose]()` | Graceful flush on shutdown |

- **Filters & Date/Int Parity** (`src/filter/mod.rs`, `sutradb/filters.py`):
  - Preserve full 64-bit `i64` integer precision (`> 2^53`) rather than coercing integers through `f64`.
  - Support RFC 3339 / ISO-8601 strings (`YYYY-MM-DD`, `...Z`, `±HH:MM`) in range comparisons (`$gt`, `$gte`, `$lt`, `$lte`).
  - Reject unrecognized `$` operators and nesting depth > `32` with `400` / `SutraClientError`.
- **Integrations & FastAPI Safety**:
  - Maintain adapter parity in `sutradb/integrations/langchain.py` and `sutradb/integrations/llamaindex.py`.
  - Run blocking PyO3 FFI calls (`insert_documents`, `delete_documents_batch`, `upsert_documents`) in `sutradb/server.py` inside `await asyncio.to_thread(...)`.
  - Ensure `PyNativeCollection` (`src/py_api.rs`), `Collection` (`sutradb/core.py`), and Node N-API (`bindings/node/src/lib.rs`, `native.d.ts`) close/flush idempotently on double-`.close()`.
  - Configure MCP clients via environment variables only (`SUTRADB_URL`, `SUTRADB_API_KEY`, `SUTRADB_WORKSPACE_ID`), never hardcoded keys in templates.
  - Propagate structured HTTP status (`400`, `401`, `403`, `429`) via `SutraClientError` (`sutradb/client.py`, `bindings/node/client.js`).
  - Keep `cloud-dashboard/src/lib/agentSkill.ts` and `cloud-dashboard/src/components/IntegrationsClient.tsx` aligned whenever MCP or SDK signatures evolve.
  - Keep TypeScript declarations (`bindings/node/client.d.ts`, `index.d.ts`, `native.d.ts`) synced with `client.js` and `bindings/node/src/lib.rs`.

## Anti-Rationalization & Verification
| Excuse | Required Reality |
| :--- | :--- |
| "`print('MCP ready')` helps debug `stdio` startup." | Writing to `stdout` breaks JSON-RPC framing for Cursor and Claude Desktop; use `stderr`. |
| "Default `use_ann=False` in client for safety." | Overriding `None` with `false` disables server HNSW routing on all indexed collections. |
| "Skip explicit `0.0` modality weights as falsy." | `if not weight:` bugs coerce `0.0` to `1.0`; always check `is not None` / `!= null`. |
| "Cast all JSON metadata numbers to `float()`." | Values `> 2^53` (Snowflake IDs) lose precision in `f64`; keep `i64` ordering exact. |

- Run Python smoke suite (`tests/test_smoke.py`), rebuild Node N-API (`bindings/node`), and verify `node --test test/sutradb.test.mjs`:
  ```bash
  .venv/bin/python -m pytest -q tests/test_smoke.py
  cd bindings/node && npm run build && node --test test/sutradb.test.mjs
  ```

## Never Do
- **Never** write debug output or banners to `stdout` in `stdio` MCP mode.
- **Never** coerce `0.0` weights to `1.0` or default `use_ann` to `false`.
- **Never** serialize non-finite `NaN`/`Inf` numbers or unescaped path segments.
- **Never** commit raw `sk_sutra_...` secrets inside `agentSkill.ts` or MCP config examples.
