import type { EmbeddingConfig, EmbeddingProviderKind } from "./config";

export interface TextEmbedder {
  readonly provider: EmbeddingProviderKind;
  readonly model: string;
  readonly dimension: number;
  readonly supportsCustomDimension: boolean;
  embed(text: string, targetDimension?: number): Promise<number[]>;
}

const EMBED_TIMEOUT_MS = 20_000;

function fnv1a32(input: string, seed: number): number {
  let h = (0x811c9dc5 ^ seed) >>> 0;
  for (let i = 0; i < input.length; i++) {
    h ^= input.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}

export function l2Normalize(vec: number[]): number[] {
  let normSq = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = vec[i];
    if (!Number.isFinite(v)) {
      throw new Error("Embedding contains non-finite float value");
    }
    normSq += v * v;
  }
  if (vec.length === 0) {
    throw new Error("Embedding vector cannot be empty");
  }
  if (normSq <= 1e-24) {
    const fallback = new Array<number>(vec.length).fill(0);
    fallback[0] = 1.0;
    return fallback;
  }
  const inv = 1.0 / Math.sqrt(normSq);
  return vec.map((v) => v * inv);
}

/**
 * Deterministic zero-dependency feature-hash embedder matching word tokens + 3-char subword
 * n-grams across multi-probe signed coordinates. Used out-of-the-box when no API key is set.
 */
export function deterministicFallbackEmbed(text: string, dimension: number): number[] {
  if (!Number.isInteger(dimension) || dimension <= 0) {
    throw new Error(`Invalid embedding dimension: ${dimension}`);
  }
  const vec = new Array<number>(dimension).fill(0);
  const normalized = text.toLowerCase().replace(/[^a-z0-9_.\-\s]+/g, " ").trim();
  if (!normalized) {
    vec[0] = 1.0;
    return vec;
  }

  const tokens = normalized.split(/\s+/).filter(Boolean);
  for (const tok of tokens) {
    projectFeature(vec, `w:${tok}`, 1.0, dimension);
    if (tok.length >= 3) {
      const padded = `^${tok}$`;
      for (let i = 0; i <= padded.length - 3; i++) {
        projectFeature(vec, `g:${padded.slice(i, i + 3)}`, 0.45, dimension);
      }
    }
  }
  return l2Normalize(vec);
}

function projectFeature(vec: number[], feat: string, baseWeight: number, dim: number): void {
  const h1 = fnv1a32(feat, 42);
  const h2 = fnv1a32(feat, 0x9e3779b9);
  for (let probe = 0; probe < 4; probe++) {
    const idx = ((h1 + Math.imul(probe, h2 | 1)) >>> 0) % dim;
    const sign = ((h2 >>> probe) & 1) === 1 ? 1.0 : -1.0;
    const weight = baseWeight / (1.0 + probe * 0.5);
    vec[idx] += sign * weight;
  }
}

async function fetchJsonWithTimeout(
  url: string,
  init: RequestInit,
  providerLabel: string,
  secretToRedact: string
): Promise<unknown> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), EMBED_TIMEOUT_MS);
  try {
    const res = await fetch(url, {
      ...init,
      signal: controller.signal,
      redirect: "error",
    });
    const text = await res.text();
    if (!res.ok) {
      const sanitized = text.split(secretToRedact).join("[REDACTED]").slice(0, 300);
      throw new Error(`${providerLabel} embeddings HTTP ${res.status}: ${sanitized}`);
    }
    return JSON.parse(text) as unknown;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    throw new Error(msg.split(secretToRedact).join("[REDACTED]"));
  } finally {
    clearTimeout(timer);
  }
}

export function createTextEmbedder(config: EmbeddingConfig): TextEmbedder {
  if (config.provider === "gemini" && config.apiKey) {
    const apiKey = config.apiKey;
    const model = config.model;
    const defaultDim = config.dimension;
    const supportsCustomDimension = model.includes("gemini-embedding");

    return {
      provider: "gemini",
      model,
      dimension: defaultDim,
      supportsCustomDimension,
      async embed(text: string, targetDimension?: number): Promise<number[]> {
        const dim = targetDimension ?? defaultDim;
        const shortModel = model.replace(/^models\//, "");
        const fullModel = `models/${shortModel}`;
        const endpoint = `https://generativelanguage.googleapis.com/v1beta/${fullModel}:embedContent`;
        const payload: Record<string, unknown> = {
          model: fullModel,
          content: { parts: [{ text }] },
        };
        if (supportsCustomDimension) {
          payload.outputDimensionality = dim;
        }
        const data = (await fetchJsonWithTimeout(
          endpoint,
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "x-goog-api-key": apiKey,
            },
            body: JSON.stringify(payload),
          },
          "Gemini",
          apiKey
        )) as { embedding?: { values?: unknown } };

        const values = data?.embedding?.values;
        if (!Array.isArray(values) || values.length === 0) {
          throw new Error("Gemini embedContent response missing embedding.values");
        }
        const nums = values.map((v) => Number(v));
        if (nums.length !== dim) {
          throw new Error(
            `Gemini returned ${nums.length} dimensions, expected ${dim} for collection`
          );
        }
        return l2Normalize(nums);
      },
    };
  }

  if (config.provider === "openai" && config.apiKey) {
    const apiKey = config.apiKey;
    const model = config.model;
    const defaultDim = config.dimension;
    const baseUrl = config.openaiBaseUrl;
    const supportsCustomDimension = model.startsWith("text-embedding-3");

    return {
      provider: "openai",
      model,
      dimension: defaultDim,
      supportsCustomDimension,
      async embed(text: string, targetDimension?: number): Promise<number[]> {
        const dim = targetDimension ?? defaultDim;
        const payload: Record<string, unknown> = {
          input: text,
          model,
        };
        if (supportsCustomDimension) {
          payload.dimensions = dim;
        }
        const data = (await fetchJsonWithTimeout(
          `${baseUrl}/embeddings`,
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              Authorization: `Bearer ${apiKey}`,
            },
            body: JSON.stringify(payload),
          },
          "OpenAI",
          apiKey
        )) as { data?: Array<{ embedding?: unknown }> };

        const values = data?.data?.[0]?.embedding;
        if (!Array.isArray(values) || values.length === 0) {
          throw new Error("OpenAI embeddings response missing data[0].embedding");
        }
        const nums = values.map((v) => Number(v));
        if (nums.length !== dim) {
          throw new Error(
            `OpenAI returned ${nums.length} dimensions, expected ${dim} for collection`
          );
        }
        return l2Normalize(nums);
      },
    };
  }

  return {
    provider: "fallback",
    model: config.model,
    dimension: config.dimension,
    supportsCustomDimension: true,
    async embed(text: string, targetDimension?: number): Promise<number[]> {
      return deterministicFallbackEmbed(text, targetDimension ?? config.dimension);
    },
  };
}
