import { NextResponse, type NextRequest } from "next/server";
import { assertSameOrigin } from "@/lib/csrf";
import { createServiceRoleClient, requireApiAuth } from "@/lib/supabase/server";
import { fetchSutraJson, getSutraServerConfig } from "@/lib/sutradb";
import type { ApiKeyRow } from "@/lib/types";

export async function DELETE(
  request: NextRequest,
  context: { params: Promise<{ id: string }> },
) {
  const csrfErr = assertSameOrigin(request);
  if (csrfErr) {
    return csrfErr;
  }
  const gate = await requireApiAuth();
  if (!gate.ok) {
    return gate.response;
  }
  const { auth } = gate;

  const { id } = await context.params;
  if (!id || id.length > 128) {
    return NextResponse.json({ error: "Invalid key ID" }, { status: 400 });
  }

  const writeDb = createServiceRoleClient();
  if (!writeDb) {
    return NextResponse.json(
      { error: "Server requires SUPABASE_SERVICE_ROLE_KEY to revoke API keys safely." },
      { status: 503 },
    );
  }

  const { supabase, user } = auth;

  const { data: existingKey, error: lookupError } = await supabase
    .from("api_keys")
    .select("*")
    .eq("id", id)
    .eq("user_id", user.id)
    .maybeSingle();

  if (lookupError) {
    return NextResponse.json({ error: lookupError.message }, { status: 500 });
  }
  if (!existingKey) {
    return NextResponse.json({ error: "API key not found" }, { status: 404 });
  }

  const keyRow = existingKey as ApiKeyRow;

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
    upstream = await fetchSutraJson(
      `/admin/keys/${encodeURIComponent(keyRow.sutra_key_id)}`,
      {
        method: "DELETE",
        bearerToken: sutraConfig.adminKey,
      },
    );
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

  // Both 200 (revoked now) and 404 (already gone) guarantee key is inactive on engine
  if (upstream.status !== 200 && upstream.status !== 404) {
    const errObj = upstream.data as { error?: string; detail?: string } | null;
    return NextResponse.json(
      {
        error:
          errObj?.error ||
          errObj?.detail ||
          `Failed to revoke key on SutraDB engine (HTTP ${upstream.status})`,
      },
      { status: upstream.status >= 400 ? upstream.status : 502 },
    );
  }

  const revokedAt = keyRow.revoked_at ?? new Date().toISOString();
  const { data: updatedRow, error: updateError } = await writeDb
    .from("api_keys")
    .update({ revoked_at: revokedAt })
    .eq("id", keyRow.id)
    .eq("user_id", user.id)
    .select("*")
    .single();

  if (updateError) {
    const errMsg =
      updateError.code === "42501"
        ? "Server requires SUPABASE_SERVICE_ROLE_KEY to update API key metadata."
        : updateError.message;
    return NextResponse.json({ error: errMsg }, { status: 500 });
  }

  return NextResponse.json(
    {
      deleted: true,
      key: updatedRow as ApiKeyRow,
    },
    { status: 200 },
  );
}
