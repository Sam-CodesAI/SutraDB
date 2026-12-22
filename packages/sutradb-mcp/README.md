# sutradb-mcp

[![Sam-CodesAI/SutraDB MCP server](https://glama.ai/mcp/servers/Sam-CodesAI/SutraDB/badges/score.svg)](https://glama.ai/mcp/servers/Sam-CodesAI/SutraDB)

Model Context Protocol (`stdio`) memory server (`sutradb-mcp@0.2.2`) for **SutraDB** — persistent **Hybrid Vector + BM25 + Time-Decay RRF** agent memory powered by `sutradb-core@^6.3.0`.

- **Zero-Cost Local Mode (default):** Runs in-process via embedded `sutradb-core` (Rust + N-API), persisting memories to `SUTRA_DATA_DIR` (defaults to `~/.sutradb/mcp-memory`). Zero Docker, zero API keys, and zero external DB required.
- **SutraDB Cloud Mode:** Set `SUTRA_URL` + `SUTRA_API_KEY` (and optional `SUTRA_NAMESPACE`) to switch seamlessly to your multi-tenant SutraDB Cloud workspace with Backblaze B2 / Cloudflare R2 durability.
- **Zero-Friction Embeddings:** Uses `GEMINI_API_KEY` (`gemini-embedding-001`) or `OPENAI_API_KEY` (`text-embedding-3-small`) when present, or runs 100% offline with BM25 + deterministic feature-hashing vectors when no embedding key is configured.

---

## Tools Exposed

| Tool | Description |
| :--- | :--- |
| `remember` | Stores `text`, optional `id`, `tags`, `metadata`, `collection` (`agent_memory`), optional `ttl_secs` (`expires_at`), `supersedes_id`, and `logical_key`, auto-stamping `created_at` epoch seconds. |
| `recall` | Hybrid Dense + BM25 RRF search (`query`, `top_k`, optional `filter`, `recency_half_life_days` via native `time_decay`). |
| `correct` | Atomically supersedes an outdated memory by `supersedes_id` or `logical_key` (with optional `ttl_secs`, `reason`, and `source` audit fields). **Guardrail:** agents should only invoke `correct` when the user explicitly states a fact, rule, or preference changed. |
| `forget` | Deletes a memory by `id` from the collection. |
| `memory_status` | Reports active mode (`local` or `cloud`), resolved collection name, dimension, embedding provider, `allow_correct` flag, and document count. |

### Native Memory Lifecycle (`ttl_secs`, `supersedes_id`, `logical_key`)

- **Short-term / Ephemeral Memory (`ttl_secs`):** Pass `"ttl_secs": 3600` to `remember` to automatically expire scratchpad notes after 1 hour (`expires_at` enforced on query and reclaimed on compaction).
- **Atomic Correction (`correct` / `supersedes_id` / `logical_key`):** Pass `"logical_key": "deploy_branch"` or `"supersedes_id": "<old_id>"` to `correct` (or `remember`) so updated preferences replace prior records atomically. On `correct`, only overwrite memories when the user explicitly states the fact/rule/preference changed; optionally pass `reason` (short explanation) and `source` (`"user_explicit"` or `"agent_inferred"`) for auditability. Set `SUTRA_ALLOW_CORRECT=0` (or `false`) to disable agent-initiated `correct` writes completely.

---

## Claude Desktop (`claude_desktop_config.json`)

- **macOS:** `~/Library/Application Support/Claude/claude_desktop_config.json`
- **Windows:** `%APPDATA%\Claude\claude_desktop_config.json`

### Local `$0` Mode (Zero Keys Required)

```json
{
  "mcpServers": {
    "sutradb-memory": {
      "command": "npx",
      "args": ["-y", "sutradb-mcp"],
      "env": {
        "SUTRA_DATA_DIR": "~/.sutradb/mcp-memory"
      }
    }
  }
}
```

### SutraDB Cloud Mode

```json
{
  "mcpServers": {
    "sutradb-memory": {
      "command": "npx",
      "args": ["-y", "sutradb-mcp"],
      "env": {
        "SUTRA_URL": "https://sutradb.onrender.com",
        "SUTRA_API_KEY": "sk_sutra_your_api_key",
        "SUTRA_NAMESPACE": "t_your_workspace"
      }
    }
  }
}
```

---

## Cursor (`~/.cursor/mcp.json` or `.cursor/mcp.json`)

### Local `$0` Mode

```json
{
  "mcpServers": {
    "sutradb": {
      "command": "npx",
      "args": ["-y", "sutradb-mcp"]
    }
  }
}
```

### SutraDB Cloud Mode (with Optional Gemini / OpenAI Embeddings)

```json
{
  "mcpServers": {
    "sutradb": {
      "command": "npx",
      "args": ["-y", "sutradb-mcp"],
      "env": {
        "SUTRA_URL": "https://sutradb.onrender.com",
        "SUTRA_API_KEY": "sk_sutra_your_api_key",
        "SUTRA_NAMESPACE": "t_your_workspace",
        "GEMINI_API_KEY": "your_optional_gemini_api_key"
      }
    }
  }
}
```

---

## Windsurf (`~/.codeium/windsurf/mcp_config.json`)

### Local `$0` Mode

```json
{
  "mcpServers": {
    "sutradb": {
      "command": "npx",
      "args": ["-y", "sutradb-mcp"],
      "env": {
        "SUTRA_DATA_DIR": "~/.sutradb/mcp-memory"
      }
    }
  }
}
```

### SutraDB Cloud Mode

```json
{
  "mcpServers": {
    "sutradb": {
      "command": "npx",
      "args": ["-y", "sutradb-mcp"],
      "env": {
        "SUTRA_URL": "https://sutradb.onrender.com",
        "SUTRA_API_KEY": "sk_sutra_your_api_key",
        "SUTRA_NAMESPACE": "t_your_workspace",
        "OPENAI_API_KEY": "your_optional_openai_api_key"
      }
    }
  }
}
```

---

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `SUTRA_DATA_DIR` | `~/.sutradb/mcp-memory` | Local embedded persistence directory (Local mode). |
| `SUTRA_URL` | — | SutraDB Server URL; enables Cloud mode when paired with `SUTRA_API_KEY`. |
| `SUTRA_API_KEY` | — | `sk_sutra_...` Bearer token sent via `Authorization: Bearer`. |
| `SUTRA_NAMESPACE` | — | Automatically prefixes collection names (`<namespace>_<collection>`) in Cloud mode. |
| `SUTRA_COLLECTION` | `agent_memory` | Default collection name when `collection` tool parameter is omitted. |
| `GEMINI_API_KEY` | — | Optional Gemini dense embeddings (`gemini-embedding-001`, 768d default). |
| `OPENAI_API_KEY` | — | Optional OpenAI dense embeddings (`text-embedding-3-small`, 1536d default). |
| `SUTRA_EMBEDDING_PROVIDER` | Auto | Force `gemini`, `openai`, or `fallback`. |
| `SUTRA_EMBEDDING_DIM` | `384` / `768` / `1536` | Override embedding output dimensionality. |
| `SUTRA_EMBEDDING_MODEL` | Provider default | Override Gemini or OpenAI embedding model ID. |
| `SUTRA_ALLOW_CORRECT` | `1` | Set `0` or `false` to disable the `correct` tool and instruct agents to ask the user to update memories manually instead of overwriting them. |
| `SUTRADB_MCP_DEBUG` | `0` | Set `1` for diagnostic logs on `stderr` (`stdout` remains strict JSON-RPC). |

---

## Glama MCP Directory & Inspector

You can view [sutradb-mcp on Glama](https://glama.ai/mcp/servers) (listing [`Sam-CodesAI/SutraDB`](https://glama.ai/mcp/servers/Sam-CodesAI/SutraDB)) to:

- Browse the exposed `remember`, `recall`, `correct`, `forget`, and `memory_status` tools and check its inspection score.
- Test the server interactively using [Glama MCP Inspector](https://glama.ai/mcp/inspector).
