import * as os from "os";
import * as path from "path";

export type StorageMode = "local" | "cloud";
export type EmbeddingProviderKind = "gemini" | "openai" | "fallback";

export interface EmbeddingConfig {
  provider: EmbeddingProviderKind;
  apiKey?: string;
  model: string;
  dimension: number;
  openaiBaseUrl: string;
}

export interface McpConfig {
  mode: StorageMode;
  dataDir: string;
  sutraUrl?: string;
  sutraApiKey?: string;
  namespace?: string;
  defaultCollection: string;
  embedding: EmbeddingConfig;
  debug: boolean;
  allowCorrect: boolean;
}

export const DEFAULT_COLLECTION = "agent_memory";
const COLLECTION_NAME_RE = /^[a-zA-Z0-9_-]{1,128}$/;

const BLOCKED_SSRF_HOSTS = new Set([
  "metadata.google.internal",
  "metadata.goog",
  "169.254.169.254",
  "169.254.170.2",
]);

export function expandHomeDir(rawPath: string): string {
  const trimmed = rawPath.trim();
  if (trimmed === "~") {
    return os.homedir();
  }
  if (trimmed.startsWith("~/") || trimmed.startsWith("~\\")) {
    return path.join(os.homedir(), trimmed.slice(2));
  }
  return trimmed;
}

export function validateSafeHttpUrl(rawUrl: string, label: string): string {
  const trimmed = rawUrl.trim().replace(/\/+$/, "");
  if (!trimmed || /[\x00-\x1f\x7f\s]/.test(trimmed)) {
    throw new Error(`Invalid ${label}: contains empty value, whitespace, or control chars`);
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error(`Invalid ${label}: malformed URL`);
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error(`Invalid ${label}: expected http: or https:`);
  }
  if (parsed.username || parsed.password || parsed.search || parsed.hash) {
    throw new Error(`Invalid ${label}: credentials, query, and hash are disallowed`);
  }
  const host = parsed.hostname.replace(/^\[|\]$/g, "").replace(/\.+$/, "").toLowerCase();
  if (
    !host ||
    BLOCKED_SSRF_HOSTS.has(host) ||
    host.startsWith("169.254.") ||
    host.startsWith("fe80:") ||
    host === "fd00:ec2::254" ||
    host.startsWith("::ffff:a9fe:") ||
    host.startsWith("::ffff:169.254.")
  ) {
    throw new Error(`Blocked ${label} host '${host}': cloud metadata or link-local IP disallowed`);
  }
  return trimmed;
}

function parsePositiveIntEnv(raw: string | undefined, name: string): number | undefined {
  if (!raw || !raw.trim()) return undefined;
  const parsed = Number(raw.trim());
  if (!Number.isInteger(parsed) || parsed <= 0) {
    throw new Error(`Invalid ${name}: expected positive integer`);
  }
  return parsed;
}

function assertSafeHeaderValue(value: string, name: string): string {
  if (/[\r\n\x00]/.test(value)) {
    throw new Error(`Invalid ${name}: contains control or newline characters`);
  }
  return value;
}

export function resolveEmbeddingConfig(env: NodeJS.ProcessEnv = process.env): EmbeddingConfig {
  const geminiKey = assertSafeHeaderValue(env.GEMINI_API_KEY?.trim() || "", "GEMINI_API_KEY");
  const openaiKey = assertSafeHeaderValue(env.OPENAI_API_KEY?.trim() || "", "OPENAI_API_KEY");
  const forcedProvider = env.SUTRA_EMBEDDING_PROVIDER?.trim().toLowerCase();
  const explicitDim = parsePositiveIntEnv(env.SUTRA_EMBEDDING_DIM, "SUTRA_EMBEDDING_DIM");
  const explicitModel = env.SUTRA_EMBEDDING_MODEL?.trim() || "";
  const openaiBaseRaw = env.OPENAI_BASE_URL?.trim() || "https://api.openai.com/v1";
  const openaiBaseUrl = validateSafeHttpUrl(openaiBaseRaw, "OPENAI_BASE_URL");

  let provider: EmbeddingProviderKind;
  if (forcedProvider === "gemini" || forcedProvider === "openai" || forcedProvider === "fallback") {
    provider = forcedProvider;
  } else if (forcedProvider) {
    throw new Error(
      `Invalid SUTRA_EMBEDDING_PROVIDER '${forcedProvider}': expected 'gemini', 'openai', or 'fallback'`
    );
  } else if (geminiKey) {
    provider = "gemini";
  } else if (openaiKey) {
    provider = "openai";
  } else {
    provider = "fallback";
  }

  if (provider === "gemini") {
    if (!geminiKey) {
      throw new Error("GEMINI_API_KEY is required when SUTRA_EMBEDDING_PROVIDER=gemini");
    }
    return {
      provider: "gemini",
      apiKey: geminiKey,
      model: explicitModel || "gemini-embedding-001",
      dimension: explicitDim ?? 768,
      openaiBaseUrl,
    };
  }

  if (provider === "openai") {
    if (!openaiKey) {
      throw new Error("OPENAI_API_KEY is required when SUTRA_EMBEDDING_PROVIDER=openai");
    }
    const model = explicitModel || "text-embedding-3-small";
    const defaultDim = model.includes("text-embedding-3-large") ? 3072 : 1536;
    return {
      provider: "openai",
      apiKey: openaiKey,
      model,
      dimension: explicitDim ?? defaultDim,
      openaiBaseUrl,
    };
  }

  return {
    provider: "fallback",
    model: "sutradb-deterministic-bm25-hash-v1",
    dimension: explicitDim ?? 384,
    openaiBaseUrl,
  };
}

function parseAllowCorrectEnv(raw: string | undefined): boolean {
  const normalized = raw?.trim().toLowerCase();
  if (!normalized || normalized === "1" || normalized === "true") {
    return true;
  }
  if (normalized === "0" || normalized === "false") {
    return false;
  }
  throw new Error(
    `Invalid SUTRA_ALLOW_CORRECT '${raw}': expected '1', 'true', '0', or 'false'`
  );
}

export function resolveConfig(env: NodeJS.ProcessEnv = process.env): McpConfig {
  const rawUrl = env.SUTRA_URL?.trim() || "";
  const rawKey = env.SUTRA_API_KEY?.trim() || "";

  if ((rawUrl && !rawKey) || (!rawUrl && rawKey)) {
    throw new Error("Cloud mode requires both SUTRA_URL and SUTRA_API_KEY to be set");
  }
  if (rawKey) {
    assertSafeHeaderValue(rawKey, "SUTRA_API_KEY");
  }

  const mode: StorageMode = rawUrl && rawKey ? "cloud" : "local";
  const sutraUrl = mode === "cloud" ? validateSafeHttpUrl(rawUrl, "SUTRA_URL") : undefined;
  const rawDataDir = env.SUTRA_DATA_DIR?.trim() || "";
  const dataDir = rawDataDir
    ? path.resolve(expandHomeDir(rawDataDir))
    : path.join(os.homedir(), ".sutradb", "mcp-memory");
  const namespace = env.SUTRA_NAMESPACE?.trim() || undefined;
  const defaultColRaw = env.SUTRA_COLLECTION?.trim() || DEFAULT_COLLECTION;
  if (!COLLECTION_NAME_RE.test(defaultColRaw)) {
    throw new Error(`Invalid SUTRA_COLLECTION '${defaultColRaw}'`);
  }

  return {
    mode,
    dataDir,
    sutraUrl,
    sutraApiKey: rawKey || undefined,
    namespace,
    defaultCollection: defaultColRaw,
    embedding: resolveEmbeddingConfig(env),
    debug: env.SUTRADB_MCP_DEBUG === "1" || env.SUTRADB_MCP_DEBUG === "true",
    allowCorrect: parseAllowCorrectEnv(env.SUTRA_ALLOW_CORRECT),
  };
}

export function resolveCollectionName(
  requested: string | undefined,
  mode: StorageMode,
  namespace?: string,
  defaultCol: string = DEFAULT_COLLECTION
): string {
  const base = (requested === undefined ? defaultCol : requested).trim();
  if (!base) {
    throw new Error("collection name cannot be empty");
  }
  if (base === "." || base === ".." || base.includes("/") || base.includes("\\") || base.includes("\0")) {
    throw new Error("collection name contains disallowed path characters");
  }

  let resolved = base;
  if (mode === "cloud" && namespace) {
    const cleanNs = namespace.replace(/_+$/, "");
    if (!cleanNs || !COLLECTION_NAME_RE.test(cleanNs)) {
      throw new Error("Invalid SUTRA_NAMESPACE: must start with alphanumeric and avoid path chars");
    }
    const prefix = `${cleanNs}_`;
    if (!resolved.startsWith(prefix)) {
      resolved = `${prefix}${resolved}`;
    }
  }

  if (resolved.length > 128 || !COLLECTION_NAME_RE.test(resolved)) {
    throw new Error(
      `Invalid collection name '${resolved}': must match ^[a-zA-Z0-9_-]{1,128}$`
    );
  }
  return resolved;
}

export function stderrLog(debugEnabled: boolean, message: string): void {
  if (debugEnabled) {
    process.stderr.write(`[sutradb-mcp] ${message}\n`);
  }
}
