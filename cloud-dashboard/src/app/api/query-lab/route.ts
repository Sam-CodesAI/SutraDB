import { NextResponse, type NextRequest } from "next/server";
import { assertSameOrigin } from "@/lib/csrf";
import { requireApiAuth } from "@/lib/supabase/server";
import { fetchSutraJson, resolveTenantCollection } from "@/lib/sutradb";
import type { QueryLabTimeDecay } from "@/lib/types";

interface QueryLabInput {
  apiKey?: unknown;
  collectionSuffix?: unknown;
  text?: unknown;
  vector?: unknown;
  top_k?: unknown;
  hybrid?: unknown;
  filter?: unknown;
  time_decay?: unknown;
}

const VALID_CURVES = new Set(["exponential", "linear", "gaussian", "exp", "lin", "gauss"]);
const MAX_TEXT_LENGTH = 32_768;
const MAX_VECTOR_LENGTH = 4_096;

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

  let body: QueryLabInput;
  try {
    body = (await request.json()) as QueryLabInput;
  } catch {
    return NextResponse.json({ error: "Invalid JSON request body." }, { status: 400 });
  }

  const apiKey = typeof body.apiKey === "string" ? body.apiKey.trim() : "";
  if (!apiKey || /[\r\n]/.test(apiKey)) {
    return NextResponse.json(
      { error: "Please provide a valid sk_sutra_... API key." },
      { status: 400 },
    );
  }

  const collectionSuffix =
    typeof body.collectionSuffix === "string" ? body.collectionSuffix : "";
  const resolvedCol = resolveTenantCollection(profile.tenant_namespace, collectionSuffix);
  if (!resolvedCol.ok) {
    return NextResponse.json({ error: resolvedCol.error }, { status: 400 });
  }

  const text = typeof body.text === "string" ? body.text.trim() : "";
  if (text.length > MAX_TEXT_LENGTH) {
    return NextResponse.json(
      { error: `'text' must be at most ${MAX_TEXT_LENGTH} characters.` },
      { status: 400 },
    );
  }

  let vector: number[] | undefined;
  if (body.vector !== undefined && body.vector !== null) {
    if (!Array.isArray(body.vector) || body.vector.length === 0) {
      return NextResponse.json(
        { error: "'vector' must be a non-empty array of finite numbers." },
        { status: 400 },
      );
    }
    if (body.vector.length > MAX_VECTOR_LENGTH) {
      return NextResponse.json(
        { error: `'vector' supports at most ${MAX_VECTOR_LENGTH} dimensions.` },
        { status: 400 },
      );
    }
    const nums: number[] = [];
    for (const item of body.vector) {
      if (typeof item !== "number" || !Number.isFinite(item)) {
        return NextResponse.json(
          { error: "'vector' must contain only finite numbers." },
          { status: 400 },
        );
      }
      nums.push(item);
    }
    vector = nums;
  }

  if (!text && !vector) {
    return NextResponse.json(
      { error: "Provide at least a text query or a dense vector array." },
      { status: 400 },
    );
  }

  let topK = 10;
  if (body.top_k !== undefined && body.top_k !== null) {
    if (
      typeof body.top_k !== "number" ||
      !Number.isInteger(body.top_k) ||
      body.top_k < 1 ||
      body.top_k > 10_000
    ) {
      return NextResponse.json(
        { error: "'top_k' must be an integer between 1 and 10000." },
        { status: 400 },
      );
    }
    topK = body.top_k;
  }

  const hybrid = typeof body.hybrid === "boolean" ? body.hybrid : true;

  let filter: Record<string, unknown> | undefined;
  if (body.filter !== undefined && body.filter !== null) {
    if (typeof body.filter !== "object" || Array.isArray(body.filter)) {
      return NextResponse.json(
        { error: "'filter' must be a JSON object." },
        { status: 400 },
      );
    }
    filter = body.filter as Record<string, unknown>;
  }

  let timeDecay: QueryLabTimeDecay | undefined;
  if (body.time_decay !== undefined && body.time_decay !== null) {
    if (typeof body.time_decay !== "object" || Array.isArray(body.time_decay)) {
      return NextResponse.json(
        { error: "'time_decay' must be a JSON object." },
        { status: 400 },
      );
    }
    const td = body.time_decay as Record<string, unknown>;
    const field = typeof td.field === "string" ? td.field.trim() : "";
    const scaleSeconds = typeof td.scale_seconds === "number" ? td.scale_seconds : NaN;
    const curveRaw = typeof td.curve === "string" ? td.curve.trim().toLowerCase() : "exponential";
    const weight = typeof td.weight === "number" ? td.weight : 1.0;

    if (!field) {
      return NextResponse.json(
        { error: "'time_decay.field' must be a non-empty string." },
        { status: 400 },
      );
    }
    if (!Number.isFinite(scaleSeconds) || scaleSeconds <= 0) {
      return NextResponse.json(
        { error: "'time_decay.scale_seconds' must be > 0." },
        { status: 400 },
      );
    }
    if (!VALID_CURVES.has(curveRaw)) {
      return NextResponse.json(
        { error: "'time_decay.curve' must be exponential, linear, or gaussian." },
        { status: 400 },
      );
    }
    if (!Number.isFinite(weight) || weight < 0 || weight > 1) {
      return NextResponse.json(
        { error: "'time_decay.weight' must be between 0.0 and 1.0." },
        { status: 400 },
      );
    }
    const normalizedCurve =
      curveRaw === "exp"
        ? "exponential"
        : curveRaw === "lin"
          ? "linear"
          : curveRaw === "gauss"
            ? "gaussian"
            : (curveRaw as QueryLabTimeDecay["curve"]);

    timeDecay = {
      field,
      scale_seconds: scaleSeconds,
      curve: normalizedCurve,
      weight,
    };
  }

  const upstreamPayload: Record<string, unknown> = {
    top_k: topK,
    hybrid,
  };
  if (text) {
    upstreamPayload.text = text;
  }
  if (vector) {
    upstreamPayload.vector = vector;
  }
  if (filter) {
    upstreamPayload.filter = filter;
  }
  if (timeDecay) {
    upstreamPayload.time_decay = timeDecay;
  }

  try {
    const upstream = await fetchSutraJson(
      `/collections/${encodeURIComponent(resolvedCol.name)}/query`,
      {
        method: "POST",
        bearerToken: apiKey,
        body: upstreamPayload,
      },
    );

    const headers = new Headers();
    headers.set("X-Sutra-Collection", resolvedCol.name);
    if (upstream.requestId) {
      headers.set("X-Request-Id", upstream.requestId);
    }

    return NextResponse.json(
      upstream.data ?? { error: `Empty response (HTTP ${upstream.status})` },
      {
        status: upstream.status,
        headers,
      },
    );
  } catch (err) {
    return NextResponse.json(
      {
        error:
          err instanceof Error
            ? `Failed to execute query against SutraDB engine: ${err.message}`
            : "Failed to reach SutraDB engine",
      },
      { status: 502 },
    );
  }
}
