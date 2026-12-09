import { NextResponse, type NextRequest } from "next/server";
import { getAuthenticatedProfile } from "@/lib/supabase/server";
import { fetchSutraJson, resolveTenantCollection } from "@/lib/sutradb";

const SEED_DIMENSION = 128;

function deterministicNormalizedVector(seedPhase: number, biasIndex: number): number[] {
  const vec = new Array<number>(SEED_DIMENSION).fill(0);
  let sumSq = 0;
  for (let i = 0; i < SEED_DIMENSION; i++) {
    const base = Math.sin((i + 1) * (seedPhase + 1) * 0.37) * 0.25 + Math.cos(i * 0.19) * 0.1;
    const peak = i >= biasIndex && i < biasIndex + 8 ? 1.0 : 0.0;
    const val = base + peak;
    vec[i] = val;
    sumSq += val * val;
  }
  const norm = Math.sqrt(sumSq) || 1;
  return vec.map((v) => Math.round((v / norm) * 100_000) / 100_000);
}

function isoHoursAgo(hours: number): string {
  return new Date(Date.now() - hours * 3600 * 1000).toISOString();
}

export async function POST(request: NextRequest) {
  const auth = await getAuthenticatedProfile();
  if (!auth) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const { profile } = auth;

  let body: { apiKey?: unknown; collectionSuffix?: unknown };
  try {
    body = (await request.json()) as { apiKey?: unknown; collectionSuffix?: unknown };
  } catch {
    return NextResponse.json({ error: "Invalid JSON request body." }, { status: 400 });
  }

  const apiKey = typeof body.apiKey === "string" ? body.apiKey.trim() : "";
  if (!apiKey || /[\r\n]/.test(apiKey)) {
    return NextResponse.json(
      { error: "Paste your sk_sutra_... API key before creating & seeding a collection." },
      { status: 400 },
    );
  }

  const suffix =
    typeof body.collectionSuffix === "string" && body.collectionSuffix.trim()
      ? body.collectionSuffix.trim()
      : "docs";
  const resolved = resolveTenantCollection(profile.tenant_namespace, suffix);
  if (!resolved.ok) {
    return NextResponse.json({ error: resolved.error }, { status: 400 });
  }

  try {
    const createRes = await fetchSutraJson("/collections", {
      method: "POST",
      bearerToken: apiKey,
      body: {
        name: resolved.name,
        dimension: SEED_DIMENSION,
        metric: "cosine",
        enable_wal: true,
      },
    });

    if (
      createRes.status !== 200 &&
      createRes.status !== 201 &&
      createRes.status !== 409
    ) {
      const errObj = createRes.data as { error?: string; detail?: string } | null;
      return NextResponse.json(
        {
          error:
            errObj?.error ||
            errObj?.detail ||
            `Failed to create collection (HTTP ${createRes.status})`,
        },
        { status: createRes.status >= 400 ? createRes.status : 502 },
      );
    }

    const sampleDocs = [
      {
        id: "doc_bq_hnsw_1",
        vector: deterministicNormalizedVector(1, 0),
        text: "SutraDB BQ-HNSW compresses 1536-dimensional embeddings 32x using 1-bit binary quantization and SIMD Hamming search for 0.18ms filtered retrieval.",
        metadata: {
          topic: "quantization",
          tier: "core",
          created_at: isoHoursAgo(2),
        },
      },
      {
        id: "doc_time_decay_2",
        vector: deterministicNormalizedVector(2, 4),
        text: "Hybrid Time-Decay RRF blends dense ANN rank, BM25 lexical score, and exponential or gaussian recency curves cleanly in one query.",
        metadata: {
          topic: "ranking",
          tier: "hybrid",
          created_at: isoHoursAgo(12),
        },
      },
      {
        id: "doc_r2_cas_3",
        vector: deterministicNormalizedVector(3, 16),
        text: "Cloudflare R2 durability writes immutable versioned CRC32 tombstones, rotated SWB2 WAL segments, and manifest conditional CAS checks.",
        metadata: {
          topic: "durability",
          tier: "cloud-r2",
          created_at: isoHoursAgo(24 * 7),
        },
      },
      {
        id: "doc_roaring_dates_4",
        vector: deterministicNormalizedVector(4, 32),
        text: "Secondary RoaringBitmap B-tree indexes evaluate ISO-8601 RFC-3339 date ranges and full 64-bit Snowflake integer filters before graph traversal.",
        metadata: {
          topic: "filtering",
          tier: "index",
          created_at: isoHoursAgo(24 * 25),
        },
      },
      {
        id: "doc_lru_pool_5",
        vector: deterministicNormalizedVector(5, 48),
        text: "Pin-counted LRU CollectionPool opens zero WALs at startup, enforces OS flock locks, and hibernates idle tenant graphs under RAM caps.",
        metadata: {
          topic: "multi-tenancy",
          tier: "storage",
          created_at: isoHoursAgo(24 * 60),
        },
      },
    ];

    const insertRes = await fetchSutraJson(
      `/collections/${encodeURIComponent(resolved.name)}/insert`,
      {
        method: "POST",
        bearerToken: apiKey,
        body: { documents: sampleDocs },
      },
    );

    if (insertRes.status < 200 || insertRes.status >= 300) {
      const errObj = insertRes.data as { error?: string; detail?: string } | null;
      return NextResponse.json(
        {
          error:
            errObj?.error ||
            errObj?.detail ||
            `Failed to insert sample docs (HTTP ${insertRes.status})`,
        },
        { status: insertRes.status >= 400 ? insertRes.status : 502 },
      );
    }

    const insertData = insertRes.data as { inserted?: number; total_count?: number } | null;

    return NextResponse.json(
      {
        collection: resolved.name,
        created: createRes.status === 201,
        inserted: insertData?.inserted ?? sampleDocs.length,
        total_count: insertData?.total_count ?? sampleDocs.length,
        query_vector: sampleDocs[1].vector,
      },
      { status: 200 },
    );
  } catch (err) {
    return NextResponse.json(
      {
        error:
          err instanceof Error
            ? `Failed to seed sample collection: ${err.message}`
            : "Failed to seed sample collection",
      },
      { status: 502 },
    );
  }
}
