import { NextResponse, type NextRequest } from "next/server";
import { isAdminUser } from "@/lib/admin";
import { getAuthenticatedProfile } from "@/lib/supabase/server";
import { fetchSutraJson, getSutraServerConfig } from "@/lib/sutradb";

export async function DELETE(
  _request: NextRequest,
  context: { params: Promise<{ keyId: string }> },
) {
  const auth = await getAuthenticatedProfile();
  if (!auth) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }
  if (!isAdminUser(auth.user, auth.profile)) {
    return NextResponse.json({ error: "Forbidden: owner admin access required" }, { status: 403 });
  }

  const { keyId } = await context.params;
  const decodedKeyId = decodeURIComponent(keyId).trim();
  if (!decodedKeyId || decodedKeyId.length > 128 || /[\r\n/\\]/.test(decodedKeyId)) {
    return NextResponse.json({ error: "Invalid key_id parameter." }, { status: 400 });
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

    // Best-effort sync in Supabase metadata table if present
    await auth.supabase
      .from("api_keys")
      .update({ revoked_at: new Date().toISOString() })
      .eq("sutra_key_id", decodedKeyId)
      .is("revoked_at", null);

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
