"use strict";

const DEFAULT_TIMEOUT_MS = 20_000;
const BLOCKED_METADATA_HOSTS = new Set([
  "metadata.google.internal",
  "metadata.goog",
  "169.254.169.254",
  "169.254.170.2",
]);

function validateEmbedderBaseUrl(rawUrl, label) {
  if (typeof rawUrl !== "string" || rawUrl.trim().length === 0) {
    throw new Error(`Invalid ${label}: expected a non-empty URL string`);
  }
  const normalized = rawUrl.trim().replace(/\/+$/, "");
  if (/[\x00-\x1f\x7f\s]/.test(normalized)) {
    throw new Error(`Invalid ${label}: contains whitespace or control characters`);
  }
  let parsed;
  try {
    parsed = new URL(normalized);
  } catch {
    throw new Error(`Invalid ${label}: malformed URL`);
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error(`Invalid ${label}: expected http: or https:`);
  }
  if (parsed.username || parsed.password || parsed.search || parsed.hash) {
    throw new Error(`Invalid ${label}: credentials, query, and hash are disallowed`);
  }
  const host = parsed.hostname.replace(/^\[|\]$/g, "").replace(/\.+$/, "").toLowerCase();
  if (
    !host ||
    BLOCKED_METADATA_HOSTS.has(host) ||
    host.startsWith("169.254.") ||
    host.startsWith("fe80:") ||
    host === "fd00:ec2::254" ||
    host.startsWith("::ffff:a9fe:") ||
    host.startsWith("::ffff:169.254.")
  ) {
    throw new Error(`Blocked ${label} host '${host}': cloud metadata or link-local IP disallowed`);
  }
  return normalized;
}

function fnv1a32(input, seed) {
  let h = (0x811c9dc5 ^ seed) >>> 0;
  for (let i = 0; i < input.length; i++) {
    h ^= input.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}

function projectFeature(vec, feat, baseWeight, dim) {
  const h1 = fnv1a32(feat, 42);
  const h2 = fnv1a32(feat, 0x9e3779b9);
  const oddH2 = h2 | 1;
  for (let probe = 0; probe < 4; probe++) {
    const idx = ((h1 + Math.imul(probe, oddH2)) >>> 0) % dim;
    const sign = ((h2 >>> probe) & 1) === 1 ? 1.0 : -1.0;
    const weight = baseWeight / (1.0 + probe * 0.5);
    vec[idx] += sign * weight;
  }
}

function l2Normalize(vec) {
  if (!Array.isArray(vec) || vec.length === 0) {
    throw new Error("Embedding vector cannot be empty");
  }
  let normSq = 0;
  const nums = new Array(vec.length);
  for (let i = 0; i < vec.length; i++) {
    const v = Number(vec[i]);
    if (!Number.isFinite(v)) {
      throw new Error("Embedding contains non-finite float value (NaN or Inf)");
    }
    nums[i] = v;
    normSq += v * v;
  }
  if (normSq <= 1e-24) {
    const out = new Array(nums.length).fill(0);
    out[0] = 1.0;
    return out;
  }
  const inv = 1.0 / Math.sqrt(normSq);
  return nums.map((v) => v * inv);
}

function deterministicLocalEmbed(text, dimension = 384) {
  if (typeof text !== "string") {
    throw new TypeError(`Expected text to be a string, got ${typeof text}`);
  }
  if (!Number.isInteger(dimension) || dimension <= 0) {
    throw new Error(`Invalid embedding dimension: ${dimension}`);
  }
  const vec = new Array(dimension).fill(0);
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

async function fetchJsonWithTimeout(fetchImpl, url, init, label, secretToRedact, timeoutMs) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetchImpl(url, {
      ...init,
      signal: controller.signal,
      redirect: "error",
    });
    const raw = await res.text();
    if (!res.ok) {
      const safe = secretToRedact ? raw.split(secretToRedact).join("[REDACTED]") : raw;
      throw new Error(`${label} embeddings HTTP ${res.status}: ${safe.slice(0, 300)}`);
    }
    return JSON.parse(raw);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    const safe = secretToRedact ? msg.split(secretToRedact).join("[REDACTED]") : msg;
    throw new Error(safe);
  } finally {
    clearTimeout(timer);
  }
}

function createEmbedder(options = {}) {
  if (!options || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("createEmbedder options must be an object");
  }
  const rawProvider = String(options.provider ?? "auto").trim().toLowerCase();
  const normalizedProvider = rawProvider === "fallback" ? "local" : rawProvider;
  if (!["auto", "gemini", "openai", "local"].includes(normalizedProvider)) {
    throw new Error(
      `Invalid provider '${options.provider}': expected 'auto', 'gemini', 'openai', or 'local'`
    );
  }

  if (
    options.dimension !== undefined &&
    options.dimension !== null &&
    (!Number.isInteger(options.dimension) || options.dimension <= 0)
  ) {
    throw new Error(`dimension must be a positive integer, got ${options.dimension}`);
  }

  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
    throw new Error(`timeoutMs must be a positive finite number, got ${timeoutMs}`);
  }

  const env = typeof process !== "undefined" && process.env ? process.env : {};
  const explicitKey =
    options.apiKey !== undefined && options.apiKey !== null ? String(options.apiKey).trim() : "";
  if (explicitKey && /[\r\n\x00]/.test(explicitKey)) {
    throw new Error("apiKey contains control or newline characters");
  }

  const geminiEnvKey = (env.GEMINI_API_KEY || "").trim();
  const openaiEnvKey = (env.OPENAI_API_KEY || "").trim();
  const modelHint =
    options.model !== undefined && options.model !== null ? String(options.model).trim() : "";

  let resolved = normalizedProvider;
  if (resolved === "auto") {
    if (explicitKey) {
      if (modelHint.includes("text-embedding") || (!modelHint && explicitKey.startsWith("sk-"))) {
        resolved = "openai";
      } else {
        resolved = "gemini";
      }
    } else if (geminiEnvKey) {
      resolved = "gemini";
    } else if (openaiEnvKey) {
      resolved = "openai";
    } else {
      resolved = "local";
    }
  }

  const fetchImpl = options.fetch || globalThis.fetch;
  if (resolved !== "local" && typeof fetchImpl !== "function") {
    throw new Error("global fetch is unavailable (Node 18+ required for remote embeddings)");
  }

  if (resolved === "gemini") {
    const apiKey = explicitKey || geminiEnvKey;
    if (!apiKey) {
      throw new Error("Gemini API key required: pass apiKey or set GEMINI_API_KEY");
    }
    const model = modelHint || "gemini-embedding-001";
    const dimension = options.dimension ?? 768;
    const baseUrl = validateEmbedderBaseUrl(
      options.baseUrl || "https://generativelanguage.googleapis.com/v1beta",
      "Gemini baseUrl"
    );
    const shortModel = model.startsWith("models/") ? model.slice(7) : model;
    const fullModel = `models/${shortModel}`;
    const supportsCustomDim = model.includes("gemini-embedding");

    async function embed(text) {
      if (typeof text !== "string") {
        throw new TypeError(`Expected text to be a string, got ${typeof text}`);
      }
      const payload = {
        model: fullModel,
        content: { parts: [{ text }] },
      };
      if (supportsCustomDim) {
        payload.outputDimensionality = dimension;
      }
      const data = await fetchJsonWithTimeout(
        fetchImpl,
        `${baseUrl}/${fullModel}:embedContent`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "x-goog-api-key": apiKey,
          },
          body: JSON.stringify(payload),
        },
        "Gemini",
        apiKey,
        timeoutMs
      );
      const values = data?.embedding?.values;
      if (!Array.isArray(values) || values.length !== dimension) {
        const got = Array.isArray(values) ? values.length : 0;
        throw new Error(`Gemini returned ${got} dimensions, expected ${dimension}`);
      }
      return l2Normalize(values);
    }

    async function embedBatch(texts) {
      if (!Array.isArray(texts)) {
        throw new TypeError("embedBatch expects an array of strings");
      }
      if (texts.length === 0) return [];
      for (let i = 0; i < texts.length; i++) {
        if (typeof texts[i] !== "string") {
          throw new TypeError(`Expected texts[${i}] to be a string, got ${typeof texts[i]}`);
        }
      }
      if (texts.length === 1) {
        return [await embed(texts[0])];
      }
      const out = [];
      for (let start = 0; start < texts.length; start += 100) {
        const chunk = texts.slice(start, start + 100);
        const requests = chunk.map((text) => {
          const entry = {
            model: fullModel,
            content: { parts: [{ text }] },
          };
          if (supportsCustomDim) {
            entry.outputDimensionality = dimension;
          }
          return entry;
        });
        const data = await fetchJsonWithTimeout(
          fetchImpl,
          `${baseUrl}/${fullModel}:batchEmbedContents`,
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "x-goog-api-key": apiKey,
            },
            body: JSON.stringify({ requests }),
          },
          "Gemini",
          apiKey,
          timeoutMs
        );
        const embs = data?.embeddings;
        if (!Array.isArray(embs) || embs.length !== chunk.length) {
          const got = Array.isArray(embs) ? embs.length : 0;
          throw new Error(
            `Gemini batchEmbedContents returned ${got} items, expected ${chunk.length}`
          );
        }
        for (const item of embs) {
          const values = item?.values;
          if (!Array.isArray(values) || values.length !== dimension) {
            const got = Array.isArray(values) ? values.length : 0;
            throw new Error(`Gemini returned ${got} dimensions, expected ${dimension}`);
          }
          out.push(l2Normalize(values));
        }
      }
      return out;
    }

    return { provider: "gemini", model, dimension, embed, embedBatch };
  }

  if (resolved === "openai") {
    const apiKey = explicitKey || openaiEnvKey;
    if (!apiKey) {
      throw new Error("OpenAI API key required: pass apiKey or set OPENAI_API_KEY");
    }
    const model = modelHint || "text-embedding-3-small";
    const defaultDim = model.includes("text-embedding-3-large") ? 3072 : 1536;
    const dimension = options.dimension ?? defaultDim;
    const baseUrl = validateEmbedderBaseUrl(
      options.baseUrl || env.OPENAI_BASE_URL || "https://api.openai.com/v1",
      "OpenAI baseUrl"
    );
    const supportsCustomDim = model.startsWith("text-embedding-3");

    async function embedBatch(texts) {
      if (!Array.isArray(texts)) {
        throw new TypeError("embedBatch expects an array of strings");
      }
      if (texts.length === 0) return [];
      for (let i = 0; i < texts.length; i++) {
        if (typeof texts[i] !== "string") {
          throw new TypeError(`Expected texts[${i}] to be a string, got ${typeof texts[i]}`);
        }
      }
      const payload = { input: texts, model };
      if (supportsCustomDim) {
        payload.dimensions = dimension;
      }
      const data = await fetchJsonWithTimeout(
        fetchImpl,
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
        apiKey,
        timeoutMs
      );
      const items = data?.data;
      if (!Array.isArray(items) || items.length !== texts.length) {
        const got = Array.isArray(items) ? items.length : 0;
        throw new Error(`OpenAI returned ${got} embeddings, expected ${texts.length}`);
      }
      const sorted = [...items].sort((a, b) => a.index - b.index);
      return sorted.map((item) => {
        const values = item?.embedding;
        if (!Array.isArray(values) || values.length !== dimension) {
          const got = Array.isArray(values) ? values.length : 0;
          throw new Error(`OpenAI returned ${got} dimensions, expected ${dimension}`);
        }
        return l2Normalize(values);
      });
    }

    async function embed(text) {
      if (typeof text !== "string") {
        throw new TypeError(`Expected text to be a string, got ${typeof text}`);
      }
      const out = await embedBatch([text]);
      return out[0];
    }

    return { provider: "openai", model, dimension, embed, embedBatch };
  }

  const model = modelHint || "sutradb-deterministic-bm25-hash-v1";
  const dimension = options.dimension ?? 384;
  return {
    provider: "local",
    model,
    dimension,
    async embed(text) {
      return deterministicLocalEmbed(text, dimension);
    },
    async embedBatch(texts) {
      if (!Array.isArray(texts)) {
        throw new TypeError("embedBatch expects an array of strings");
      }
      return texts.map((t) => deterministicLocalEmbed(t, dimension));
    },
  };
}

module.exports = {
  createEmbedder,
  deterministicLocalEmbed,
  l2Normalize,
};
