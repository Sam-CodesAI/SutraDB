import { NextResponse, type NextRequest } from "next/server";
import { assertSameOrigin } from "@/lib/csrf";
import { createServiceRoleClient, requireApiAuth } from "@/lib/supabase/server";
import { fetchSutraJson, getSutraServerConfig } from "@/lib/sutradb";
import type { ApiKeyRole, ApiKeyRow } from "@/lib/types";

const HOBBY_MAX_ACTIVE_KEYS = 2;
const ALLOWED_ROLES = new Set<ApiKeyRole>(["read", "admin"]);
const MAX_EXPIRES_IN_SECS = 315_360_000; // 10 years

interface CreateKeyUpstreamBody {
  api_key?: string;
  key_id?: string;
  key_prefix?: string;
  agent_id?: string | null;
  expires_at?: number | null;
  error?: string;
  detail?: string;
}

interface AdminKeyMetadataEntry {
  key_id?: string;
  agent_id?: string | null;
  expires_at?: number | null;
}

export async function GET(request: NextRequest) {
  const gate = await requireApiAuth();
  if (!gate.ok) {
    return gate.response;
  }
  const { auth } = gate;

  const { supabase, user } = auth;
  const { data, error } = await supabase
    .from("api_keys")
    .select("*")
    .eq("user_id", user.id)
    .order("created_at", { ascending: false });

  if (error) {
    return NextResponse.json({ error: error.message }, { status: 500 });
  }

  const rows = (data ?? []) as ApiKeyRow[];
  const wantEnrich = request.nextUrl.searchParams.get("enrich") === "1";
  if (!wantEnrich || rows.length === 0) {
    return NextResponse.json({ keys: rows }, { status: 200 });
  }

  // Non-blocking optional engine metadata hydration (agent_id, expires_at)
  const metadataByKeyId: Record<
    string,
    { agent_id: string | null; expires_at: number | null }
  > = {};
  try {
    const adminKey = getSutraServerConfig().adminKey;
    const ownedIds = new Set(rows.map((r) => r.sutra_key_id));
    const upstream = await fetchSutraJson("/admin/keys", {
      method: "GET",
      bearerToken: adminKey,
      timeoutMs: 8_000,
    });
    if (upstream.status === 200 && upstream.data && typeof upstream.data === "object") {
      const list = (upstream.data as { keys?: AdminKeyMetadataEntry[] }).keys;
      if (Array.isArray(list)) {
        for (const item of list) {
          if (typeof item.key_id === "string" && ownedIds.has(item.key_id)) {
            metadataByKeyId[item.key_id] = {
              agent_id: typeof item.agent_id === "string" ? item.agent_id : null,
              expires_at: typeof item.expires_at === "number" ? item.expires_at : null,
            };
          }
        }
      }
    }
  } catch {
    // Fail soft when engine is standby/offline
  }

  const enriched = rows.map((row) => {
    const meta = metadataByKeyId[row.sutra_key_id];
    return meta
      ? { ...row, agent_id: meta.agent_id, expires_at: meta.expires_at }
      : row;
  });

  return NextResponse.json({ keys: enriched, metadataByKeyId }, { status: 200 });
}

export async function POST(request: NextRequest) {
  const csrfErr = assertSameOrigin(request);
  if (csrfErr) {
    return csrfErr;
  }
  const gate = await requireApiAuth();
  if (!gate.ok) {
    return gate.response;
  }
  const { auth } = gate;

  const { supabase, user, profile } = auth;

  let body: {
    name?: unknown;
    role?: unknown;
    agent_id?: unknown;
    expires_in_secs?: unknown;
  } = {};
  try {
    body = (await request.json()) as {
      name?: unknown;
      role?: unknown;
      agent_id?: unknown;
      expires_in_secs?: unknown;
    };
  } catch {
    body = {};
  }

  const rawName = typeof body.name === "string" ? body.name.trim() : "";
  if (rawName.length > 64) {
    return NextResponse.json(
      { error: "Key name must be at most 64 characters." },
      { status: 400 },
    );
  }
  const keyName = rawName || "Default API Key";

  let keyRole: ApiKeyRole = "admin";
  if (body.role !== undefined && body.role !== null) {
    if (typeof body.role !== "string" || !ALLOWED_ROLES.has(body.role as ApiKeyRole)) {
      return NextResponse.json(
        { error: "Invalid key role: expected 'read' or 'admin'." },
        { status: 400 },
      );
    }
    keyRole = body.role as ApiKeyRole;
  }

  let agentId: string | undefined;
  if (body.agent_id !== undefined && body.agent_id !== null) {
    if (typeof body.agent_id !== "string") {
      return NextResponse.json(
        { error: "'agent_id' must be a string." },
        { status: 400 },
      );
    }
    const trimmedAgent = body.agent_id.trim();
    if (trimmedAgent.length > 0) {
      if (trimmedAgent.length > 64 || /[\x00-\x1f\x7f]/.test(trimmedAgent)) {
        return NextResponse.json(
          { error: "'agent_id' must be at most 64 printable characters." },
          { status: 400 },
        );
      }
      agentId = trimmedAgent;
    }
  }

  let expiresInSecs: number | undefined;
  if (body.expires_in_secs !== undefined && body.expires_in_secs !== null && body.expires_in_secs !== "") {
    const parsedTtl =
      typeof body.expires_in_secs === "number"
        ? body.expires_in_secs
        : Number(body.expires_in_secs);
    if (
      !Number.isInteger(parsedTtl) ||
      parsedTtl < 1 ||
      parsedTtl > MAX_EXPIRES_IN_SECS
    ) {
      return NextResponse.json(
        { error: "'expires_in_secs' must be an integer >= 1 (max 10 years)." },
        { status: 400 },
      );
    }
    expiresInSecs = parsedTtl;
  }

  const { count, error: countError } = await supabase
    .from("api_keys")
    .select("id", { count: "exact", head: true })
    .eq("user_id", user.id)
    .is("revoked_at", null);

  if (countError) {
    return NextResponse.json({ error: countError.message }, { status: 500 });
  }

  const activeCount = count ?? 0;
  if (profile.tier === "hobby" && activeCount >= HOBBY_MAX_ACTIVE_KEYS) {
    return NextResponse.json(
      {
        error: `Hobby tier allows at most ${HOBBY_MAX_ACTIVE_KEYS} active API keys. Revoke an existing key or upgrade to Pro.`,
      },
      { status: 403 },
    );
  }

  let sutraConfig;
  try {
    sutraConfig = getSutraServerConfig();
  } catch (err) {
    return NextResponse.json(
      { error: err instanceof Error ? err.message : "Server configuration error" },
      { status: 500 },
    );
  }

  const upstreamBody: Record<string, unknown> = {
    role: keyRole,
    tenant_namespace: profile.tenant_namespace,
    prefixes: [`${profile.tenant_namespace}_`],
    max_qps: profile.max_qps,
    max_docs: profile.max_docs,
    max_collections: profile.max_collections,
  };
  if (agentId) {
    upstreamBody.agent_id = agentId;
  }
  if (expiresInSecs !== undefined) {
    upstreamBody.expires_in_secs = expiresInSecs;
  }

  let upstream;
  try {
    upstream = await fetchSutraJson("/admin/keys", {
      method: "POST",
      bearerToken: sutraConfig.adminKey,
      body: upstreamBody,
    });
  } catch (err) {
    return NextResponse.json(
      {
        error:
          err instanceof Error
            ? `Failed to contact SutraDB engine: ${err.message}`
            : "Failed to contact SutraDB engine",
      },
      { status: 502 },
    );
  }

  const minted = upstream.data as CreateKeyUpstreamBody | null;
  if (
    upstream.status < 200 ||
    upstream.status >= 300 ||
    !minted?.api_key ||
    !minted?.key_id ||
    !minted?.key_prefix
  ) {
    return NextResponse.json(
      {
        error:
          minted?.error ||
          minted?.detail ||
          `Failed to mint API key on engine (HTTP ${upstream.status})`,
      },
      { status: upstream.status >= 400 ? upstream.status : 502 },
    );
  }

  // Keep Supabase columns backward-compatible with v6.2 schema; agent_id & expires_at live on engine
  // Use service_role client once SUPABASE_SERVICE_ROLE_KEY is set (direct client writes are revoked by schema.sql)
  const writeDb = createServiceRoleClient() ?? supabase;
  const { data: insertedRow, error: insertError } = await writeDb
    .from("api_keys")
    .insert({
      user_id: user.id,
      sutra_key_id: minted.key_id,
      key_prefix: minted.key_prefix,
      name: keyName,
      role: keyRole,
    })
    .select("*")
    .single();

  if (insertError || !insertedRow) {
    // Compensating rollback so an untracked key is not left live on sutradb-server
    try {
      await fetchSutraJson(`/admin/keys/${encodeURIComponent(minted.key_id)}`, {
        method: "DELETE",
        bearerToken: sutraConfig.adminKey,
      });
    } catch {
      // Best-effort cleanup
    }
    const errMsg =
      insertError?.code === "42501"
        ? "Server requires SUPABASE_SERVICE_ROLE_KEY to persist API key metadata."
        : insertError?.message || "Failed to persist API key metadata in Supabase";
    return NextResponse.json({ error: errMsg }, { status: 500 });
  }

  const computedExpiresAt =
    typeof minted.expires_at === "number"
      ? minted.expires_at
      : expiresInSecs !== undefined
        ? Math.floor(Date.now() / 1000) + expiresInSecs
        : null;

  const keyWithMeta: ApiKeyRow = {
    ...(insertedRow as ApiKeyRow),
    agent_id: minted.agent_id ?? agentId ?? null,
    expires_at: computedExpiresAt,
  };

  return NextResponse.json(
    {
      key: keyWithMeta,
      api_key: minted.api_key,
    },
    { status: 201 },
  );
}
