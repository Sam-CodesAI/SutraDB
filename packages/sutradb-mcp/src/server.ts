import * as fs from "fs";
import * as path from "path";
import type {
  CorrectInput,
  CorrectionSource,
  ForgetInput,
  GetMemoryInput,
  ListMemoriesInput,
  MemoryStore,
  RecallInput,
  RememberInput,
} from "./store";

const SUPPORTED_PROTOCOL_VERSIONS = ["2025-06-18", "2025-03-26", "2024-11-05"];
const FALLBACK_PROTOCOL_VERSION = "2024-11-05";

export type JsonRpcId = string | number | null;

export interface JsonRpcRequest {
  jsonrpc: "2.0";
  id?: JsonRpcId;
  method: string;
  params?: unknown;
}

export interface JsonRpcResponse {
  jsonrpc: "2.0";
  id: JsonRpcId;
  result?: unknown;
  error?: {
    code: number;
    message: string;
    data?: unknown;
  };
}

export interface McpToolDefinition {
  name: string;
  description: string;
  inputSchema: {
    type: "object";
    properties: Record<string, unknown>;
    required?: string[];
    additionalProperties?: boolean;
  };
}

function readPackageVersion(): string {
  try {
    const pkgPath = path.resolve(__dirname, "..", "package.json");
    const parsed = JSON.parse(fs.readFileSync(pkgPath, "utf8")) as { version?: unknown };
    if (typeof parsed.version === "string" && parsed.version.trim()) {
      return parsed.version.trim();
    }
  } catch {
    // Fallback if package.json isn't adjacent in a custom bundle.
  }
  return "0.3.0";
}

export const MCP_TOOLS: McpToolDefinition[] = [
  {
    name: "remember",
    description:
      "Persist a memory in SutraDB with dense + BM25 hybrid indexing and automatic created_at epoch timestamp.",
    inputSchema: {
      type: "object",
      additionalProperties: false,
      required: ["text"],
      properties: {
        text: {
          type: "string",
          description: "Memory text content to embed, index with BM25, and store.",
        },
        id: {
          type: "string",
          description: "Optional deterministic memory ID (defaults to a random UUID).",
        },
        tags: {
          type: "array",
          items: { type: "string" },
          description: "Optional string tags stored inside metadata.tags for filtering.",
        },
        metadata: {
          type: "object",
          description: "Optional JSON metadata object associated with the memory.",
        },
        collection: {
          type: "string",
          description: "Target memory collection name (defaults to 'agent_memory').",
        },
        ttl_secs: {
          type: "integer",
          minimum: 0,
          description:
            "Optional TTL in seconds (sets metadata.expires_at = now + ttl_secs); expired memories are excluded from recall and reclaimed on compaction.",
        },
        supersedes_id: {
          type: "string",
          description:
            "Optional existing memory ID to atomically tombstone/retire when persisting this record.",
        },
        logical_key: {
          type: "string",
          description:
            "Optional logical slot key (e.g. 'user_theme'); atomically retires any prior active memory sharing this logical_key.",
        },
      },
    },
  },
  {
    name: "recall",
    description:
      "Search memories using SutraDB hybrid Dense + BM25 RRF fusion with optional metadata filtering and exponential recency decay.",
    inputSchema: {
      type: "object",
      additionalProperties: false,
      required: ["query"],
      properties: {
        query: {
          type: "string",
          description: "Natural language or keyword search query.",
        },
        top_k: {
          type: "integer",
          minimum: 1,
          maximum: 100,
          description: "Maximum number of memories to return (default 5).",
        },
        filter: {
          type: "object",
          description:
            "Optional SutraDB metadata filter (e.g. {\"tags\":{\"$contains\":\"auth\"}} or {\"created_at\":{\"$gte\":1700000000}}).",
        },
        recency_half_life_days: {
          type: "number",
          exclusiveMinimum: 0,
          description:
            "Optional exponential time-decay half-life in days using metadata.created_at via native RRF time_decay.",
        },
        collection: {
          type: "string",
          description: "Collection name to query (defaults to 'agent_memory').",
        },
      },
    },
  },
  {
    name: "correct",
    description:
      "Atomically supersede an outdated or corrected memory by document ID (supersedes_id) or slot key (logical_key) so stale context is retired immediately. SAFETY GUARDRAIL: Only call correct when the user explicitly states a fact, rule, or preference has changed — never overwrite an existing memory based on an agent's own assumption or debugging guess.",
    inputSchema: {
      type: "object",
      additionalProperties: false,
      required: ["text"],
      properties: {
        text: {
          type: "string",
          description: "Corrected memory content to persist and index.",
        },
        supersedes_id: {
          type: "string",
          description: "Existing memory ID to atomically retire (required unless logical_key is provided).",
        },
        logical_key: {
          type: "string",
          description: "Logical memory slot key whose prior record(s) should be retired atomically (required unless supersedes_id is provided).",
        },
        id: {
          type: "string",
          description: "Optional deterministic ID for the replacement memory.",
        },
        ttl_secs: {
          type: "integer",
          minimum: 0,
          description: "Optional TTL in seconds for the replacement memory.",
        },
        tags: {
          type: "array",
          items: { type: "string" },
          description: "Optional replacement string tags stored inside metadata.tags.",
        },
        metadata: {
          type: "object",
          description: "Optional JSON metadata object for the replacement memory.",
        },
        reason: {
          type: "string",
          description: "Optional short audit reason explaining why the memory changed.",
        },
        source: {
          type: "string",
          enum: ["user_explicit", "agent_inferred"],
          description: "Optional audit provenance indicating whether the correction was explicitly stated by the user or inferred by the agent.",
        },
        collection: {
          type: "string",
          description: "Target memory collection name (defaults to 'agent_memory').",
        },
      },
    },
  },
  {
    name: "forget",
    description: "Delete a stored memory by its document ID from a SutraDB collection.",
    inputSchema: {
      type: "object",
      additionalProperties: false,
      required: ["id"],
      properties: {
        id: {
          type: "string",
          description: "Document ID of the memory to delete.",
        },
        collection: {
          type: "string",
          description: "Collection name containing the memory (defaults to 'agent_memory').",
        },
      },
    },
  },
  {
    name: "list_memories",
    description:
      "List active (non-expired) memories in a SutraDB collection without requiring a semantic query, with optional namespace filter and pagination.",
    inputSchema: {
      type: "object",
      additionalProperties: false,
      properties: {
        namespace: {
          type: "string",
          description: "Optional tenant/document namespace filter.",
        },
        limit: {
          type: "integer",
          minimum: 1,
          maximum: 100,
          description: "Maximum number of memories to return (default 20, max 100).",
        },
        offset: {
          type: "integer",
          minimum: 0,
          description: "Number of active memories to skip for pagination (default 0).",
        },
        collection: {
          type: "string",
          description: "Collection name to list memories from (defaults to 'agent_memory').",
        },
      },
    },
  },
  {
    name: "get_memory",
    description:
      "Fetch a single active (non-expired) memory by exact document ID ('id') or slot key ('logical_key').",
    inputSchema: {
      type: "object",
      additionalProperties: false,
      properties: {
        id: {
          type: "string",
          description: "Exact document ID of the memory to retrieve.",
        },
        logical_key: {
          type: "string",
          description: "Logical memory slot key whose latest active record should be retrieved.",
        },
        namespace: {
          type: "string",
          description: "Optional document namespace filter.",
        },
        collection: {
          type: "string",
          description: "Collection name containing the memory (defaults to 'agent_memory').",
        },
      },
    },
  },
  {
    name: "memory_status",
    description:
      "Report active SutraDB MCP storage mode (local or cloud), resolved collection name, document count, and allow_correct guardrail state.",
    inputSchema: {
      type: "object",
      additionalProperties: false,
      properties: {
        collection: {
          type: "string",
          description: "Collection name to inspect (defaults to 'agent_memory').",
        },
      },
    },
  },
];

function asObject(value: unknown, label: string): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error(`${label} must be a JSON object`);
  }
  return value as Record<string, unknown>;
}

function asNonEmptyString(value: unknown, label: string): string {
  if (typeof value !== "string" || value.trim().length === 0) {
    throw new Error(`${label} must be a non-empty string`);
  }
  return value;
}

function asOptionalString(value: unknown, label: string): string | undefined {
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "string") {
    throw new Error(`${label} must be a string`);
  }
  return value;
}

function asOptionalNonEmptyString(value: unknown, label: string): string | undefined {
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "string" || value.trim().length === 0) {
    throw new Error(`${label} must be a non-empty string`);
  }
  return value.trim();
}

function parseRememberArgs(raw: unknown): RememberInput {
  const obj = raw === undefined ? {} : asObject(raw, "arguments");
  const text = asNonEmptyString(obj.text, "text");
  const id = asOptionalNonEmptyString(obj.id, "id");
  const collection = asOptionalString(obj.collection, "collection");

  let tags: string[] | undefined;
  if (obj.tags !== undefined && obj.tags !== null) {
    if (!Array.isArray(obj.tags) || !obj.tags.every((t) => typeof t === "string")) {
      throw new Error("tags must be an array of strings");
    }
    tags = obj.tags;
  }

  let metadata: Record<string, unknown> | undefined;
  if (obj.metadata !== undefined && obj.metadata !== null) {
    metadata = asObject(obj.metadata, "metadata");
  }

  let ttlSecs: number | undefined;
  if (obj.ttl_secs !== undefined && obj.ttl_secs !== null) {
    if (
      typeof obj.ttl_secs !== "number" ||
      !Number.isInteger(obj.ttl_secs) ||
      obj.ttl_secs < 0 ||
      obj.ttl_secs > 4_294_967_295
    ) {
      throw new Error("ttl_secs must be an integer between 0 and 4294967295");
    }
    ttlSecs = obj.ttl_secs;
  }

  const supersedesId = asOptionalNonEmptyString(obj.supersedes_id, "supersedes_id");
  const logicalKey = asOptionalNonEmptyString(obj.logical_key, "logical_key");

  return {
    text,
    id,
    tags,
    metadata,
    collection,
    ttl_secs: ttlSecs,
    supersedes_id: supersedesId,
    logical_key: logicalKey,
  };
}

function parseCorrectArgs(raw: unknown): CorrectInput {
  const obj = raw === undefined ? {} : asObject(raw, "arguments");
  const parsed = parseRememberArgs(obj);
  if (!parsed.supersedes_id && !parsed.logical_key) {
    throw new Error("correct requires either 'supersedes_id' or 'logical_key'");
  }
  const reason = asOptionalNonEmptyString(obj.reason, "reason");
  let source: CorrectionSource | undefined;
  if (obj.source !== undefined && obj.source !== null) {
    if (obj.source !== "user_explicit" && obj.source !== "agent_inferred") {
      throw new Error("source must be either 'user_explicit' or 'agent_inferred'");
    }
    source = obj.source;
  }
  return {
    ...parsed,
    reason,
    source,
  };
}

function parseRecallArgs(raw: unknown): RecallInput {
  const obj = raw === undefined ? {} : asObject(raw, "arguments");
  const query = asNonEmptyString(obj.query, "query");
  const collection = asOptionalString(obj.collection, "collection");

  let topK: number | undefined;
  if (obj.top_k !== undefined && obj.top_k !== null) {
    if (
      typeof obj.top_k !== "number" ||
      !Number.isInteger(obj.top_k) ||
      obj.top_k < 1 ||
      obj.top_k > 100
    ) {
      throw new Error("top_k must be an integer between 1 and 100");
    }
    topK = obj.top_k;
  }

  let filter: Record<string, unknown> | undefined;
  if (obj.filter !== undefined && obj.filter !== null) {
    filter = asObject(obj.filter, "filter");
  }

  let recencyHalfLifeDays: number | undefined;
  if (obj.recency_half_life_days !== undefined && obj.recency_half_life_days !== null) {
    if (
      typeof obj.recency_half_life_days !== "number" ||
      !Number.isFinite(obj.recency_half_life_days) ||
      obj.recency_half_life_days <= 0
    ) {
      throw new Error("recency_half_life_days must be a finite number > 0");
    }
    recencyHalfLifeDays = obj.recency_half_life_days;
  }

  return {
    query,
    top_k: topK,
    filter,
    recency_half_life_days: recencyHalfLifeDays,
    collection,
  };
}

function parseForgetArgs(raw: unknown): ForgetInput {
  const obj = raw === undefined ? {} : asObject(raw, "arguments");
  const id = asNonEmptyString(obj.id, "id").trim();
  const collection = asOptionalString(obj.collection, "collection");
  return { id, collection };
}

function parseListMemoriesArgs(raw: unknown): ListMemoriesInput {
  if (raw === undefined || raw === null) return {};
  const obj = asObject(raw, "arguments");
  const namespace = asOptionalNonEmptyString(obj.namespace, "namespace");
  const collection = asOptionalString(obj.collection, "collection");

  let limit: number | undefined;
  if (obj.limit !== undefined && obj.limit !== null) {
    if (
      typeof obj.limit !== "number" ||
      !Number.isInteger(obj.limit) ||
      obj.limit < 1 ||
      obj.limit > 100
    ) {
      throw new Error("limit must be an integer between 1 and 100");
    }
    limit = obj.limit;
  }

  let offset: number | undefined;
  if (obj.offset !== undefined && obj.offset !== null) {
    if (typeof obj.offset !== "number" || !Number.isInteger(obj.offset) || obj.offset < 0) {
      throw new Error("offset must be a non-negative integer");
    }
    offset = obj.offset;
  }

  return { namespace, limit, offset, collection };
}

function parseGetMemoryArgs(raw: unknown): GetMemoryInput {
  const obj = raw === undefined ? {} : asObject(raw, "arguments");
  const id = asOptionalNonEmptyString(obj.id, "id");
  const logicalKey = asOptionalNonEmptyString(obj.logical_key, "logical_key");
  if (!id && !logicalKey) {
    throw new Error("get_memory requires either 'id' or 'logical_key'");
  }
  const namespace = asOptionalNonEmptyString(obj.namespace, "namespace");
  const collection = asOptionalString(obj.collection, "collection");
  return { id, logical_key: logicalKey, namespace, collection };
}

function parseStatusArgs(raw: unknown): string | undefined {
  if (raw === undefined || raw === null) return undefined;
  const obj = asObject(raw, "arguments");
  return asOptionalString(obj.collection, "collection");
}

function toolSuccess(payload: unknown) {
  return {
    content: [
      {
        type: "text",
        text: JSON.stringify(payload, null, 2),
      },
    ],
    isError: false,
  };
}

function toolFailure(message: string) {
  return {
    content: [
      {
        type: "text",
        text: message,
      },
    ],
    isError: true,
  };
}

export class SutraMcpServer {
  private readonly store: MemoryStore;
  private readonly version: string;

  constructor(store: MemoryStore) {
    this.store = store;
    this.version = readPackageVersion();
  }

  async handleRawMessage(raw: unknown): Promise<JsonRpcResponse | null> {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
      return {
        jsonrpc: "2.0",
        id: null,
        error: { code: -32600, message: "Invalid Request: expected JSON object" },
      };
    }

    const msg = raw as Record<string, unknown>;
    const hasId = Object.prototype.hasOwnProperty.call(msg, "id") && msg.id !== undefined;
    const id: JsonRpcId =
      typeof msg.id === "string" || typeof msg.id === "number" || msg.id === null ? msg.id : null;

    if (msg.jsonrpc !== "2.0" || typeof msg.method !== "string" || !msg.method) {
      if (!hasId) return null;
      return {
        jsonrpc: "2.0",
        id,
        error: { code: -32600, message: "Invalid Request: expected jsonrpc '2.0' and method" },
      };
    }

    // Notifications carry no id and must never emit a response on stdout.
    if (!hasId) {
      return null;
    }

    try {
      const result = await this.dispatchMethod(msg.method, msg.params);
      return { jsonrpc: "2.0", id, result };
    } catch (err) {
      if (err instanceof RpcMethodError) {
        return {
          jsonrpc: "2.0",
          id,
          error: { code: err.code, message: err.message },
        };
      }
      const message = err instanceof Error ? err.message : String(err);
      return {
        jsonrpc: "2.0",
        id,
        error: { code: -32603, message },
      };
    }
  }

  private async dispatchMethod(method: string, params: unknown): Promise<unknown> {
    switch (method) {
      case "initialize": {
        const reqParams =
          params && typeof params === "object" && !Array.isArray(params)
            ? (params as Record<string, unknown>)
            : {};
        const requestedVer =
          typeof reqParams.protocolVersion === "string" ? reqParams.protocolVersion : "";
        const protocolVersion = SUPPORTED_PROTOCOL_VERSIONS.includes(requestedVer)
          ? requestedVer
          : FALLBACK_PROTOCOL_VERSION;

        return {
          protocolVersion,
          capabilities: {
            tools: { listChanged: false },
          },
          serverInfo: {
            name: "sutradb-mcp",
            version: this.version,
          },
        };
      }

      case "ping":
        return {};

      case "tools/list":
        return { tools: MCP_TOOLS };

      case "tools/call": {
        let callParams: Record<string, unknown>;
        try {
          callParams = asObject(params, "params");
        } catch (err) {
          throw new RpcMethodError(
            -32602,
            `Invalid params: ${err instanceof Error ? err.message : String(err)}`
          );
        }
        if (typeof callParams.name !== "string" || !callParams.name.trim()) {
          throw new RpcMethodError(-32602, "Invalid params: 'name' must be a non-empty string");
        }
        return this.executeTool(callParams.name, callParams.arguments);
      }

      default:
        throw new RpcMethodError(-32601, `Method not found: ${method}`);
    }
  }

  private async executeTool(name: string, args: unknown): Promise<unknown> {
    switch (name) {
      case "remember": {
        try {
          const parsed = parseRememberArgs(args);
          const out = await this.store.remember(parsed);
          return toolSuccess(out);
        } catch (err) {
          return toolFailure(err instanceof Error ? err.message : String(err));
        }
      }

      case "recall": {
        try {
          const parsed = parseRecallArgs(args);
          const out = await this.store.recall(parsed);
          return toolSuccess(out);
        } catch (err) {
          return toolFailure(err instanceof Error ? err.message : String(err));
        }
      }

      case "correct": {
        try {
          const parsed = parseCorrectArgs(args);
          const out = await this.store.correct(parsed);
          return toolSuccess(out);
        } catch (err) {
          return toolFailure(err instanceof Error ? err.message : String(err));
        }
      }

      case "forget": {
        try {
          const parsed = parseForgetArgs(args);
          const out = await this.store.forget(parsed);
          return toolSuccess(out);
        } catch (err) {
          return toolFailure(err instanceof Error ? err.message : String(err));
        }
      }

      case "list_memories": {
        try {
          const parsed = parseListMemoriesArgs(args);
          const out = await this.store.listMemories(parsed);
          return toolSuccess(out);
        } catch (err) {
          return toolFailure(err instanceof Error ? err.message : String(err));
        }
      }

      case "get_memory": {
        try {
          const parsed = parseGetMemoryArgs(args);
          const out = await this.store.getMemory(parsed);
          return toolSuccess(out);
        } catch (err) {
          return toolFailure(err instanceof Error ? err.message : String(err));
        }
      }

      case "memory_status": {
        try {
          const col = parseStatusArgs(args);
          const out = await this.store.memoryStatus(col);
          return toolSuccess(out);
        } catch (err) {
          return toolFailure(err instanceof Error ? err.message : String(err));
        }
      }

      default:
        throw new RpcMethodError(-32602, `Unknown tool: ${name}`);
    }
  }
}

class RpcMethodError extends Error {
  readonly code: number;

  constructor(code: number, message: string) {
    super(message);
    this.code = code;
  }
}
