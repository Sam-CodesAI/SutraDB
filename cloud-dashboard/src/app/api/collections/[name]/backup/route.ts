import { NextResponse, type NextRequest } from "next/server";
import { assertSameOrigin } from "@/lib/csrf";
import { safeDecodeURIComponent } from "@/lib/safeRedirect";
import { requireApiAuth } from "@/lib/supabase/server";
import { fetchSutraJson, getSutraServerConfig } from "@/lib/sutradb";

const SAFE_NAME_RE = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/;

export async function POST(
  request: NextRequest,
  context: { params: Promise<{ name: string }> },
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

  const { profile } = auth;
  const { name } = await context.params;
  const decodedRaw = safeDecodeURIComponent(name);
  if (decodedRaw === null) {
    return NextResponse.json({ error: "Malformed collection name encoding." }, { status: 400 });
  }
  const decodedName = decodedRaw.trim();

  if (!SAFE_NAME_RE.test(decodedName) || decodedName.includes("..")) {
    return NextResponse.json({ error: "Invalid collection name." }, { status: 400 });
  }

  const requiredPrefix = `${profile.tenant_namespace}_`;
  if (!decodedName.startsWith(requiredPrefix) || decodedName.length <= requiredPrefix.length) {
    return NextResponse.json(
      {
        error: `Forbidden: collection must belong to workspace prefix '${requiredPrefix}'.`,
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
          err instanceof Error ? err.message : "SUTRADB_ADMIN_KEY is not configured yet.",
      },
      { status: 503 },
    );
  }

  try {
    const upstream = await fetchSutraJson(
      `/admin/backup/${encodeURIComponent(decodedName)}`,
      {
        method: "POST",
        bearerToken: adminKey,
        timeoutMs: 25_000,
      },
    );

    const data = upstream.data as {
      collection?: string;
      generation?: number;
      synced_lsn?: number;
      objects_uploaded?: number;
      etag?: string | null;
      error?: string;
      detail?: string;
    } | null;

    if (upstream.status < 200 || upstream.status >= 300) {
      return NextResponse.json(
        {
          error:
            data?.error ||
            data?.detail ||
            `R2 backup failed (HTTP ${upstream.status})`,
        },
        { status: upstream.status >= 400 ? upstream.status : 502 },
      );
    }

    return NextResponse.json(
      {
        collection: data?.collection ?? decodedName,
        generation: Number(data?.generation ?? 0),
        synced_lsn: Number(data?.synced_lsn ?? 0),
        objects_uploaded: Number(data?.objects_uploaded ?? 0),
        etag: data?.etag ?? null,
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
