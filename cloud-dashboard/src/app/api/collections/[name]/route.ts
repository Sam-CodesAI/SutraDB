import { NextResponse, type NextRequest } from "next/server";
import { assertSameOrigin } from "@/lib/csrf";
import { safeDecodeURIComponent } from "@/lib/safeRedirect";
import { requireApiAuth } from "@/lib/supabase/server";
import { fetchSutraJson, getSutraServerConfig } from "@/lib/sutradb";
import type { CollectionDetailResponse } from "@/lib/types";

const SAFE_NAME_RE = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/;

function validateTenantCollectionAccess(
  tenantNamespace: string,
  rawName: string,
): { ok: true; name: string } | { ok: false; status: number; error: string } {
  const decodedRaw = safeDecodeURIComponent(rawName);
  if (decodedRaw === null) {
    return { ok: false, status: 400, error: "Malformed collection name encoding." };
  }
  const decodedName = decodedRaw.trim();
  if (!SAFE_NAME_RE.test(decodedName) || decodedName.includes("..")) {
    return { ok: false, status: 400, error: "Invalid collection name." };
  }
  const requiredPrefix = `${tenantNamespace}_`;
  if (!decodedName.startsWith(requiredPrefix) || decodedName.length <= requiredPrefix.length) {
    return {
      ok: false,
      status: 403,
      error: `Forbidden: collection must belong to workspace prefix '${requiredPrefix}'.`,
    };
  }
  return { ok: true, name: decodedName };
}

export async function GET(
  _request: NextRequest,
  context: { params: Promise<{ name: string }> },
) {
  const gate = await requireApiAuth();
  if (!gate.ok) {
    return gate.response;
  }
  const { auth } = gate;

  const { name } = await context.params;
  const check = validateTenantCollectionAccess(auth.profile.tenant_namespace, name);
  if (!check.ok) {
    return NextResponse.json({ error: check.error }, { status: check.status });
  }
  const colName = check.name;

  let adminKey = "";
  try {
    adminKey = getSutraServerConfig().adminKey;
  } catch (err) {
    const standby: CollectionDetailResponse = {
      collection: {
        name: colName,
        count: 0,
        dimension: 0,
        metric: "cosine",
        enable_wal: true,
        disk_bytes: 0,
        resident: false,
        r2_enabled: false,
        generation: 0,
        r2_synced_lsn: 0,
        r2_last_sync_ts: 0,
      },
      engine_online: false,
      engine_standby: true,
      engine_error: err instanceof Error ? err.message : "SUTRADB_ADMIN_KEY is not configured.",
    };
    return NextResponse.json(standby, { status: 200 });
  }

  try {
    const [colsRes, statsRes, usageRes] = await Promise.all([
      fetchSutraJson("/collections", { method: "GET", bearerToken: adminKey }),
      fetchSutraJson(`/collections/${encodeURIComponent(colName)}/stats`, {
        method: "GET",
        bearerToken: adminKey,
      }),
      fetchSutraJson("/admin/usage", { method: "GET", bearerToken: adminKey }),
    ]);

    if (statsRes.status === 404) {
      return NextResponse.json({ error: `Collection '${colName}' not found.` }, { status: 404 });
    }

    if (statsRes.status !== 200 || typeof statsRes.data !== "object" || statsRes.data === null) {
      const errData = statsRes.data as { error?: string; detail?: string } | null;
      return NextResponse.json(
        {
          error:
            errData?.error || errData?.detail || `Engine returned HTTP ${statsRes.status}`,
        },
        { status: statsRes.status >= 400 ? statsRes.status : 502 },
      );
    }

    const stats = statsRes.data as Record<string, unknown>;
    const colsList =
      colsRes.status === 200 && Array.isArray((colsRes.data as { collections?: unknown[] } | null)?.collections)
        ? ((colsRes.data as { collections: Array<Record<string, unknown>> }).collections)
        : [];
    const colMeta = colsList.find((c) => c.name === colName);

    const usageData = (usageRes.data ?? {}) as {
      r2_enabled?: boolean;
      r2_collections?: Array<Record<string, unknown>>;
    };
    const r2Match = Array.isArray(usageData.r2_collections)
      ? usageData.r2_collections.find((r) => r.collection === colName)
      : undefined;

    const payload: CollectionDetailResponse = {
      collection: {
        name: colName,
        count: Number(stats.count ?? colMeta?.count ?? 0),
        dimension: Number(stats.dimension ?? colMeta?.dimension ?? 0),
        metric: String(stats.metric ?? colMeta?.metric ?? "cosine"),
        enable_wal: Boolean(stats.enable_wal ?? colMeta?.enable_wal ?? true),
        disk_bytes: Number(colMeta?.disk_bytes ?? stats.disk_bytes ?? 0),
        resident: Boolean(colMeta?.resident ?? true),
        has_hnsw: typeof stats.has_hnsw === "boolean" ? stats.has_hnsw : Boolean(colMeta?.has_hnsw),
        quantization:
          typeof stats.quantization === "string"
            ? stats.quantization
            : typeof colMeta?.quantization === "string"
              ? colMeta.quantization
              : undefined,
        wal_records:
          typeof stats.wal_records === "number" ? stats.wal_records : undefined,
        is_dirty: typeof stats.is_dirty === "boolean" ? stats.is_dirty : undefined,
        r2_enabled: Boolean(usageData.r2_enabled ?? false),
        generation: Number(r2Match?.generation ?? 0),
        r2_synced_lsn: Number(r2Match?.r2_synced_lsn ?? 0),
        r2_last_sync_ts: Number(r2Match?.r2_last_sync_ts ?? 0),
      },
      engine_online: true,
      engine_standby: false,
    };

    return NextResponse.json(payload, { status: 200 });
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

export async function DELETE(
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

  const { name } = await context.params;
  const check = validateTenantCollectionAccess(auth.profile.tenant_namespace, name);
  if (!check.ok) {
    return NextResponse.json({ error: check.error }, { status: check.status });
  }
  const decodedName = check.name;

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
