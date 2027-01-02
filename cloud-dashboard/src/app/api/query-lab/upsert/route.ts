import { NextResponse, type NextRequest } from "next/server";
import { assertSameOrigin } from "@/lib/csrf";
import { requireApiAuth } from "@/lib/supabase/server";
import {
  deterministicSeedVector,
  fetchSutraJson,
  resolveTenantCollection,
} from "@/lib/sutradb";

interface QuickUpsertInput {
  apiKey?: unknown;
  collectionSuffix?: unknown;
  id?: unknown;
  text?: unknown;
  ttl_secs?: unknown;
  logical_key?: unknown;
  supersedes_id?: unknown;
}

const MAX_TEXT_LENGTH = 32_768;
const MAX_ID_LENGTH = 128;
const MAX_TTL_SECS = 315_360_000; // 10 years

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

  let body: QuickUpsertInput;
  try {
    body = (await request.json()) as QuickUpsertInput;
  } catch {
    return NextResponse.json({ error: "Invalid JSON request body." }, { status: 400 });
  }

  const apiKey = typeof body.apiKey === "string" ? body.apiKey.trim() : "";
  if (!apiKey || /[\r\n]/.test(apiKey)) {
    return NextResponse.json(
      { error: "Paste your sk_sutra_... API key first." },
      { status: 400 },
    );
  }

  const suffix =
    typeof body.collectionSuffix === "string" && body.collectionSuffix.trim()
      ? body.collectionSuffix.trim()
      : "docs";
  const resolved = resolveTenantCollection(auth.profile.tenant_namespace, suffix);
  if (!resolved.ok) {
    return NextResponse.json({ error: resolved.error }, { status: 400 });
  }

  const text = typeof body.text === "string" ? body.text.trim() : "";
  if (!text) {
    return NextResponse.json({ error: "Document 'text' is required." }, { status: 400 });
  }
  if (text.length > MAX_TEXT_LENGTH) {
    return NextResponse.json(
      { error: `'text' must be at most ${MAX_TEXT_LENGTH} characters.` },
      { status: 400 },
    );
  }

  const docId =
    typeof body.id === "string" && body.id.trim()
      ? body.id.trim()
      : `mem_${Date.now()}`;
  if (docId.length > MAX_ID_LENGTH) {
    return NextResponse.json(
      { error: `'id' must be at most ${MAX_ID_LENGTH} characters.` },
      { status: 400 },
    );
  }

  let ttlSecs: number | undefined;
  if (body.ttl_secs !== undefined && body.ttl_secs !== null && body.ttl_secs !== "") {
    const parsed =
      typeof body.ttl_secs === "number" ? body.ttl_secs : Number(body.ttl_secs);
    if (!Number.isInteger(parsed) || parsed < 0 || parsed > MAX_TTL_SECS) {
      return NextResponse.json(
        { error: `'ttl_secs' must be an integer between 0 and ${MAX_TTL_SECS}.` },
        { status: 400 },
      );
    }
    ttlSecs = parsed;
  }

  const logicalKey =
    typeof body.logical_key === "string" && body.logical_key.trim()
      ? body.logical_key.trim()
      : undefined;
  if (logicalKey && logicalKey.length > MAX_ID_LENGTH) {
    return NextResponse.json(
      { error: `'logical_key' must be at most ${MAX_ID_LENGTH} characters.` },
      { status: 400 },
    );
  }
  const supersedesId =
    typeof body.supersedes_id === "string" && body.supersedes_id.trim()
      ? body.supersedes_id.trim()
      : undefined;
  if (supersedesId && supersedesId.length > MAX_ID_LENGTH) {
    return NextResponse.json(
      { error: `'supersedes_id' must be at most ${MAX_ID_LENGTH} characters.` },
      { status: 400 },
    );
  }

  try {
    const statsRes = await fetchSutraJson(
      `/collections/${encodeURIComponent(resolved.name)}/stats`,
      { method: "GET", bearerToken: apiKey },
    );
    if (statsRes.status < 200 || statsRes.status >= 300) {
      const errObj = statsRes.data as { error?: string; detail?: string } | null;
      return NextResponse.json(
        {
          error:
            errObj?.error ||
            errObj?.detail ||
            `Collection '${resolved.name}' unavailable (HTTP ${statsRes.status}). Seed or create it first.`,
        },
        { status: statsRes.status >= 400 ? statsRes.status : 502 },
      );
    }

    const stats = (statsRes.data ?? {}) as { dimension?: unknown };
    const dimension =
      typeof stats.dimension === "number" && stats.dimension >= 1
        ? stats.dimension
        : 128;

    const doc: Record<string, unknown> = {
      id: docId,
      vector: deterministicSeedVector(dimension, text.length % 17, 4),
      text,
      metadata: {
        source: "query-lab-upsert",
        created_at: new Date().toISOString(),
      },
    };
    if (ttlSecs !== undefined) doc.ttl_secs = ttlSecs;
    if (logicalKey) doc.logical_key = logicalKey;
    if (supersedesId) doc.supersedes_id = supersedesId;

    const upsertRes = await fetchSutraJson(
      `/collections/${encodeURIComponent(resolved.name)}/upsert`,
      {
        method: "POST",
        bearerToken: apiKey,
        body: { documents: [doc] },
      },
    );

    const upsertBody = (upsertRes.data ?? {}) as {
      error?: string;
      detail?: string;
      upserted?: number;
      total_count?: number;
    };
    if (upsertRes.status < 200 || upsertRes.status >= 300) {
      return NextResponse.json(
        {
          error:
            upsertBody.error ||
            upsertBody.detail ||
            `Upsert failed (HTTP ${upsertRes.status})`,
        },
        { status: upsertRes.status >= 400 ? upsertRes.status : 502 },
      );
    }

    return NextResponse.json(
      {
        collection: resolved.name,
        id: docId,
        ttl_secs: ttlSecs ?? null,
        logical_key: logicalKey ?? null,
        supersedes_id: supersedesId ?? null,
        upserted: upsertBody.upserted ?? 1,
        total_count: upsertBody.total_count ?? null,
      },
      { status: 200 },
    );
  } catch (err) {
    return NextResponse.json(
      {
        error:
          err instanceof Error
            ? `Failed to upsert document: ${err.message}`
            : "Failed to upsert document",
      },
      { status: 502 },
    );
  }
}
