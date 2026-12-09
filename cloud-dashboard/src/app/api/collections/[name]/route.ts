import { NextResponse, type NextRequest } from "next/server";
import { getAuthenticatedProfile } from "@/lib/supabase/server";
import { fetchSutraJson, getSutraServerConfig } from "@/lib/sutradb";

const SAFE_NAME_RE = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/;

export async function DELETE(
  _request: NextRequest,
  context: { params: Promise<{ name: string }> },
) {
  const auth = await getAuthenticatedProfile();
  if (!auth) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const { profile } = auth;
  const { name } = await context.params;
  const decodedName = decodeURIComponent(name).trim();

  if (!SAFE_NAME_RE.test(decodedName) || decodedName.includes("..")) {
    return NextResponse.json({ error: "Invalid collection name." }, { status: 400 });
  }

  const requiredPrefix = `${profile.tenant_namespace}_`;
  if (!decodedName.startsWith(requiredPrefix)) {
    return NextResponse.json(
      {
        error: `Forbidden: collection must belong to tenant prefix '${requiredPrefix}'.`,
      },
      { status: 403 },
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
      `/collections/${encodeURIComponent(decodedName)}`,
      {
        method: "DELETE",
        bearerToken: adminKey,
      },
    );

    const data = upstream.data as {
      message?: string;
      error?: string;
      detail?: string;
    } | null;

    if (upstream.status < 200 || upstream.status >= 300) {
      return NextResponse.json(
        {
          error:
            data?.error ||
            data?.detail ||
            `Failed to drop collection (HTTP ${upstream.status})`,
        },
        { status: upstream.status >= 400 ? upstream.status : 502 },
      );
    }

    return NextResponse.json(
      {
        deleted: true,
        collection: decodedName,
        message: data?.message || `Collection '${decodedName}' dropped`,
      },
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
