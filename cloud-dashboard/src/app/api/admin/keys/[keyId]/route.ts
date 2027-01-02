import { NextResponse, type NextRequest } from "next/server";
import { isAdminUser } from "@/lib/admin";
import { assertSameOrigin } from "@/lib/csrf";
import { safeDecodeURIComponent } from "@/lib/safeRedirect";
import { createServiceRoleClient, requireApiAuth } from "@/lib/supabase/server";
import { fetchSutraJson, getSutraServerConfig } from "@/lib/sutradb";

export async function DELETE(
  request: NextRequest,
  context: { params: Promise<{ keyId: string }> },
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
  if (!isAdminUser(auth.user)) {
    return NextResponse.json({ error: "Forbidden: owner admin access required" }, { status: 403 });
  }

  const { keyId } = await context.params;
  const decodedRaw = safeDecodeURIComponent(keyId);
  if (decodedRaw === null) {
    return NextResponse.json({ error: "Malformed key_id encoding." }, { status: 400 });
  }
  const decodedKeyId = decodedRaw.trim();
  if (!decodedKeyId || decodedKeyId.length > 128 || /[\r\n/\\]/.test(decodedKeyId)) {
    return NextResponse.json({ error: "Invalid key_id parameter." }, { status: 400 });
  }

  const db = createServiceRoleClient();
  if (!db) {
    return NextResponse.json(
      { error: "Server requires SUPABASE_SERVICE_ROLE_KEY to revoke cluster keys safely." },
      { status: 503 },
    );
  }

  let adminKey = "";
  try {
    adminKey = getSutraServerConfig().adminKey;
  } catch (err) {
    return NextResponse.json(
      {
        error:
          err instanceof Error
            ? err.message
            : "SUTRADB_ADMIN_KEY is not configured yet.",
      },
      { status: 503 },
    );
  }

  try {
    const upstream = await fetchSutraJson(
      `/admin/keys/${encodeURIComponent(decodedKeyId)}`,
      {
        method: "DELETE",
        bearerToken: adminKey,
      },
    );

    if (upstream.status !== 200 && upstream.status !== 404) {
      const errObj = upstream.data as { error?: string; detail?: string } | null;
      return NextResponse.json(
        {
          error:
            errObj?.error ||
            errObj?.detail ||
            `Failed to revoke cluster key (HTTP ${upstream.status})`,
        },
        { status: upstream.status >= 400 ? upstream.status : 502 },
      );
    }

    // All api_keys mutations require service_role (direct authenticated UPDATE is revoked)
    const { error: dbError } = await db
      .from("api_keys")
      .update({ revoked_at: new Date().toISOString() })
      .eq("sutra_key_id", decodedKeyId)
      .is("revoked_at", null);

    if (dbError) {
      return NextResponse.json(
        {
          error: `Cluster key revoked on engine, but failed to mark revoked in database: ${dbError.message}`,
          key_id: decodedKeyId,
        },
        { status: 500 },
      );
    }

    return NextResponse.json(
      { deleted: true, key_id: decodedKeyId },
      { status: 200 },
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
}
