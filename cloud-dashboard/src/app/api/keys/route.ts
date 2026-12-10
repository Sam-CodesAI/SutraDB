import { NextResponse, type NextRequest } from "next/server";
import { getAuthenticatedProfile } from "@/lib/supabase/server";
import { fetchSutraJson, getSutraServerConfig } from "@/lib/sutradb";
import type { ApiKeyRole, ApiKeyRow } from "@/lib/types";

const HOBBY_MAX_ACTIVE_KEYS = 2;
const ALLOWED_ROLES = new Set<ApiKeyRole>(["read", "admin"]);

interface CreateKeyUpstreamBody {
  api_key?: string;
  key_id?: string;
  key_prefix?: string;
  error?: string;
  detail?: string;
}

export async function GET() {
  const auth = await getAuthenticatedProfile();
  if (!auth) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const { supabase, user } = auth;
  const { data, error } = await supabase
    .from("api_keys")
    .select("*")
    .eq("user_id", user.id)
    .order("created_at", { ascending: false });

  if (error) {
    return NextResponse.json({ error: error.message }, { status: 500 });
  }

  return NextResponse.json({ keys: (data ?? []) as ApiKeyRow[] }, { status: 200 });
}

export async function POST(request: NextRequest) {
  const auth = await getAuthenticatedProfile();
  if (!auth) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const { supabase, user, profile } = auth;

  let body: { name?: unknown; role?: unknown } = {};
  try {
    body = (await request.json()) as { name?: unknown; role?: unknown };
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

  let upstream;
  try {
    upstream = await fetchSutraJson("/admin/keys", {
      method: "POST",
      bearerToken: sutraConfig.adminKey,
      body: {
        role: keyRole,
        tenant_namespace: profile.tenant_namespace,
        prefixes: [`${profile.tenant_namespace}_`],
        max_qps: profile.max_qps,
        max_docs: profile.max_docs,
        max_collections: profile.max_collections,
      },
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

  const { data: insertedRow, error: insertError } = await supabase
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
    return NextResponse.json(
      { error: insertError?.message || "Failed to persist API key metadata in Supabase" },
      { status: 500 },
    );
  }

  return NextResponse.json(
    {
      key: insertedRow as ApiKeyRow,
      api_key: minted.api_key,
    },
    { status: 201 },
  );
}
