import { NextResponse, type NextRequest } from "next/server";
import { assertSameOrigin } from "@/lib/csrf";
import { requireApiAuth } from "@/lib/supabase/server";
import {
  fetchSutraJson,
  getSutraServerConfig,
  resolveTenantCollection,
} from "@/lib/sutradb";
import type { CollectionsListResponse, CollectionSummary } from "@/lib/types";

const ALLOWED_METRICS = new Set(["cosine", "dot", "euclidean"]);

function normalizeCollections(raw: unknown, prefix: string): CollectionSummary[] {
  if (!Array.isArray(raw)) return [];
  return raw
    .filter(
      (item): item is Record<string, unknown> =>
        typeof item === "object" &&
        item !== null &&
        typeof (item as Record<string, unknown>).name === "string" &&
        ((item as Record<string, unknown>).name as string).startsWith(prefix),
    )
    .map((item) => ({
      name: String(item.name),
      count: Number(item.count ?? 0),
      dimension: Number(item.dimension ?? 0),
      metric: String(item.metric ?? "cosine"),
      enable_wal: Boolean(item.enable_wal ?? true),
      disk_bytes: Number(item.disk_bytes ?? 0),
      resident: Boolean(item.resident ?? false),
      has_hnsw: typeof item.has_hnsw === "boolean" ? item.has_hnsw : undefined,
      quantization:
        typeof item.quantization === "string" ? item.quantization : undefined,
      wal_records:
        typeof item.wal_records === "number" ? item.wal_records : undefined,
      is_dirty: typeof item.is_dirty === "boolean" ? item.is_dirty : undefined,
    }));
}

export async function GET() {
  const gate = await requireApiAuth();
  if (!gate.ok) {
    return gate.response;
  }
  const { auth } = gate;

  const { profile } = auth;
  const prefix = `${profile.tenant_namespace}_`;

  let adminKey = "";
  try {
    adminKey = getSutraServerConfig().adminKey;
  } catch {
    const standby: CollectionsListResponse = {
      collections: [],
      engine_online: false,
      engine_standby: true,
    };
    return NextResponse.json(standby, { status: 200 });
  }

  try {
    const upstream = await fetchSutraJson("/collections", {
      method: "GET",
      bearerToken: adminKey,
    });

    if (upstream.status !== 200 || typeof upstream.data !== "object" || upstream.data === null) {
      const errObj = upstream.data as { error?: string; detail?: string } | null;
      const standby: CollectionsListResponse = {
        collections: [],
        engine_online: false,
        engine_standby: true,
        engine_error:
          errObj?.error || errObj?.detail || `Engine returned HTTP ${upstream.status}`,
      };
      return NextResponse.json(standby, { status: 200 });
    }

    const body = upstream.data as { collections?: unknown };
    const collections = normalizeCollections(body.collections, prefix);

    const payload: CollectionsListResponse = {
      collections,
      engine_online: true,
      engine_standby: false,
    };
    return NextResponse.json(payload, { status: 200 });
  } catch (err) {
    const standby: CollectionsListResponse = {
      collections: [],
      engine_online: false,
      engine_standby: true,
      engine_error: err instanceof Error ? err.message : "Failed to reach SutraDB engine",
    };
    return NextResponse.json(standby, { status: 200 });
  }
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

  const { profile } = auth;
  const prefix = `${profile.tenant_namespace}_`;

  let body: { suffix?: unknown; dimension?: unknown; metric?: unknown };
  try {
    body = (await request.json()) as {
      suffix?: unknown;
      dimension?: unknown;
      metric?: unknown;
    };
  } catch {
    return NextResponse.json({ error: "Invalid JSON request body." }, { status: 400 });
  }

  const suffix = typeof body.suffix === "string" ? body.suffix : "";
  const resolved = resolveTenantCollection(profile.tenant_namespace, suffix);
  if (!resolved.ok) {
    return NextResponse.json({ error: resolved.error }, { status: 400 });
  }

  const dim = typeof body.dimension === "number" ? body.dimension : NaN;
  if (!Number.isInteger(dim) || dim < 1 || dim > 65_536) {
    return NextResponse.json(
      { error: "Dimension must be an integer between 1 and 65536." },
      { status: 400 },
    );
  }

  const metricRaw =
    typeof body.metric === "string" ? body.metric.trim().toLowerCase() : "cosine";
  if (!ALLOWED_METRICS.has(metricRaw)) {
    return NextResponse.json(
      { error: "Metric must be one of: cosine, dot, euclidean." },
      { status: 400 },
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
    const listUpstream = await fetchSutraJson("/collections", {
      method: "GET",
      bearerToken: adminKey,
    });
    if (
      listUpstream.status !== 200 ||
      typeof listUpstream.data !== "object" ||
      listUpstream.data === null
    ) {
      const errObj = listUpstream.data as { error?: string; detail?: string } | null;
      return NextResponse.json(
        {
          error:
            errObj?.error ||
            errObj?.detail ||
            `Unable to verify collection quota (engine returned HTTP ${listUpstream.status}).`,
        },
        { status: listUpstream.status === 503 ? 503 : 502 },
      );
    }

    const existing = normalizeCollections(
      (listUpstream.data as { collections?: unknown }).collections,
      prefix,
    );
    if (existing.length >= profile.max_collections) {
      return NextResponse.json(
        {
          error: `Collection quota reached (${existing.length}/${profile.max_collections}). Delete an existing collection or upgrade your plan.`,
        },
        { status: 403 },
      );
    }

    const createUpstream = await fetchSutraJson("/collections", {
      method: "POST",
      bearerToken: adminKey,
      body: {
        name: resolved.name,
        dimension: dim,
        metric: metricRaw,
        enable_wal: true,
      },
    });

    const createData = createUpstream.data as {
      error?: string;
      detail?: string;
      message?: string;
      stats?: CollectionSummary;
    } | null;

    if (createUpstream.status < 200 || createUpstream.status >= 300) {
      return NextResponse.json(
        {
          error:
            createData?.error ||
            createData?.detail ||
            `Failed to create collection (HTTP ${createUpstream.status})`,
        },
        { status: createUpstream.status >= 400 ? createUpstream.status : 502 },
      );
    }

    return NextResponse.json(
      {
        collection: resolved.name,
        message: createData?.message || "Collection created",
        stats: createData?.stats ?? null,
      },
      { status: 201 },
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
