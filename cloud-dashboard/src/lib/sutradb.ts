const DEFAULT_TIMEOUT_MS = 25_000;
const COLLECTION_SEGMENT_RE = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/;

export interface SutraServerConfig {
  baseUrl: string;
  adminKey: string;
}

export function getSutraServerConfig(): SutraServerConfig {
  const baseUrlRaw = process.env.SUTRADB_ADMIN_URL?.trim() || "http://127.0.0.1:8765";
  const adminKey = process.env.SUTRADB_ADMIN_KEY?.trim() || "";

  if (!adminKey) {
    throw new Error("Server misconfigured: SUTRADB_ADMIN_KEY is not set.");
  }

  return {
    baseUrl: baseUrlRaw.replace(/\/+$/, ""),
    adminKey,
  };
}

export function getSutraPublicUrl(): string {
  const raw = process.env.NEXT_PUBLIC_SUTRADB_PUBLIC_URL?.trim() || "https://api.sutradb.dev";
  return raw.replace(/\/+$/, "");
}

/**
 * Forces collection names to the tenant's `${tenantNamespace}_` prefix and rejects path traversal.
 */
export function resolveTenantCollection(
  tenantNamespace: string,
  collectionInput: string,
): { ok: true; name: string } | { ok: false; error: string } {
  const trimmed = collectionInput.trim();
  if (!trimmed) {
    return { ok: false, error: "Collection suffix is required." };
  }
  if (trimmed.includes("/") || trimmed.includes("\\") || trimmed.includes("..")) {
    return { ok: false, error: "Collection name contains disallowed path characters." };
  }

  const expectedPrefix = `${tenantNamespace}_`;
  const fullName = trimmed.startsWith(expectedPrefix) ? trimmed : `${expectedPrefix}${trimmed}`;

  if (fullName.length <= expectedPrefix.length) {
    return { ok: false, error: "Collection suffix after tenant prefix cannot be empty." };
  }
  if (fullName.length > 128 || !COLLECTION_SEGMENT_RE.test(fullName)) {
    return {
      ok: false,
      error:
        "Collection name must contain only alphanumeric characters, dots, hyphens, or underscores (max 128 chars).",
    };
  }

  return { ok: true, name: fullName };
}

export function deterministicSeedVector(
  dimension: number,
  seedPhase: number,
  biasIndex: number,
): number[] {
  const dim = Math.max(1, Math.min(dimension, 65_536));
  const vec = new Array<number>(dim).fill(0);
  let sumSq = 0;
  for (let i = 0; i < dim; i++) {
    const base =
      Math.sin((i + 1) * (seedPhase + 1) * 0.37) * 0.25 + Math.cos(i * 0.19) * 0.1;
    const peak = i >= biasIndex % dim && i < (biasIndex % dim) + 8 ? 1.0 : 0.0;
    const val = base + peak;
    vec[i] = val;
    sumSq += val * val;
  }
  const norm = Math.sqrt(sumSq) || 1;
  return vec.map((v) => Math.round((v / norm) * 100_000) / 100_000);
}

export interface SutraFetchResult {
  status: number;
  requestId: string | null;
  data: unknown;
}

export async function fetchSutraJson(
  path: string,
  options: {
    method: "GET" | "POST" | "DELETE";
    bearerToken: string;
    body?: unknown;
    timeoutMs?: number;
  },
): Promise<SutraFetchResult> {
  const baseUrlRaw = process.env.SUTRADB_ADMIN_URL?.trim() || "http://127.0.0.1:8765";
  const baseUrl = baseUrlRaw.replace(/\/+$/, "");
  const cleanPath = path.startsWith("/") ? path : `/${path}`;
  const cleanToken = options.bearerToken.trim();

  if (!cleanToken || /[\r\n]/.test(cleanToken)) {
    throw new Error("Invalid Bearer token format.");
  }

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), options.timeoutMs ?? DEFAULT_TIMEOUT_MS);

  try {
    // Send ONLY Authorization: Bearer (never duplicate Authorization + X-API-Key).
    const headers: Record<string, string> = {
      Authorization: `Bearer ${cleanToken}`,
      Accept: "application/json",
    };

    let bodyStr: string | undefined;
    if (options.body !== undefined) {
      headers["Content-Type"] = "application/json";
      bodyStr = JSON.stringify(options.body);
    }

    const res = await fetch(`${baseUrl}${cleanPath}`, {
      method: options.method,
      headers,
      body: bodyStr,
      cache: "no-store",
      signal: controller.signal,
    });

    const requestId = res.headers.get("x-request-id");
    const rawText = await res.text();
    let parsed: unknown = null;
    if (rawText.trim().length > 0) {
      try {
        parsed = JSON.parse(rawText);
      } catch {
        parsed = { raw: rawText };
      }
    }

    return {
      status: res.status,
      requestId,
      data: parsed,
    };
  } finally {
    clearTimeout(timeout);
  }
}
