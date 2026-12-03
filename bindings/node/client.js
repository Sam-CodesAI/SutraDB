"use strict";

class SutraClientError extends Error {
  constructor(message, status, body) {
    super(message);
    this.name = "SutraClientError";
    this.status = status;
    this.body = body;
  }
}

function normalizeVector(vec) {
  if (vec == null) return undefined;
  return Array.isArray(vec) ? vec : Array.from(vec);
}

function normalizeDocument(doc) {
  const out = {
    vector: normalizeVector(doc.vector),
    text: doc.text ?? "",
    metadata: doc.metadata ?? {},
  };
  if (doc.id !== undefined) out.id = doc.id;
  if (doc.namespace !== undefined) out.namespace = doc.namespace;
  if (doc.sparseVector !== undefined || doc.sparse_vector !== undefined) {
    out.sparse_vector = doc.sparseVector ?? doc.sparse_vector;
  }
  if (doc.colbertTokens !== undefined || doc.colbert_tokens !== undefined) {
    out.colbert_tokens = doc.colbertTokens ?? doc.colbert_tokens;
  }
  return out;
}

function requirePathSegment(value, label) {
  if (typeof value !== "string" || value.trim().length === 0) {
    throw new SutraClientError(`${label} must be a non-empty string`);
  }
  return encodeURIComponent(value);
}

class SutraClient {
  constructor(optionsOrUrl = "http://localhost:8765") {
    const opts =
      typeof optionsOrUrl === "string"
        ? { baseUrl: optionsOrUrl }
        : optionsOrUrl || {};
    const rawBaseUrl = (opts.baseUrl || "http://localhost:8765").replace(/\/+$/, "");
    let parsedUrl;
    try {
      parsedUrl = new URL(rawBaseUrl);
    } catch {
      throw new SutraClientError(`Invalid SutraDB baseUrl: ${rawBaseUrl}`);
    }
    if (parsedUrl.protocol !== "http:" && parsedUrl.protocol !== "https:") {
      throw new SutraClientError(
        `Unsupported baseUrl protocol '${parsedUrl.protocol}'; expected http: or https:`
      );
    }
    this.baseUrl = rawBaseUrl;
    this.apiKey = opts.apiKey;
    this.timeoutMs = typeof opts.timeoutMs === "number" ? opts.timeoutMs : 30000;
    this.defaultHeaders = Object.assign({}, opts.headers || {});
    this.fetchImpl = opts.fetch || globalThis.fetch;
    if (typeof this.fetchImpl !== "function") {
      throw new SutraClientError(
        "globalThis.fetch is unavailable; provide Node >=18 or pass options.fetch"
      );
    }
  }

  async _request(method, path, body) {
    const headers = Object.assign({}, this.defaultHeaders);
    if (this.apiKey) {
      headers.Authorization = `Bearer ${this.apiKey}`;
    }
    if (body !== undefined) {
      headers["Content-Type"] = "application/json";
    }

    const controller = new AbortController();
    const timer =
      this.timeoutMs > 0
        ? setTimeout(() => controller.abort(), this.timeoutMs)
        : null;

    try {
      const response = await this.fetchImpl(`${this.baseUrl}${path}`, {
        method,
        headers,
        body: body !== undefined ? JSON.stringify(body) : undefined,
        signal: controller.signal,
      });

      const contentType = response.headers.get("content-type") || "";
      const text = await response.text();
      let parsed = null;
      if (text) {
        if (contentType.includes("application/json")) {
          try {
            parsed = JSON.parse(text);
          } catch {
            parsed = text;
          }
        } else {
          try {
            parsed = JSON.parse(text);
          } catch {
            parsed = text;
          }
        }
      }

      if (!response.ok) {
        const detail =
          (parsed &&
            typeof parsed === "object" &&
            (parsed.detail || parsed.error || parsed.message)) ||
          (typeof parsed === "string" ? parsed : response.statusText);
        throw new SutraClientError(
          `HTTP ${response.status}: ${detail}`,
          response.status,
          parsed
        );
      }

      return parsed;
    } finally {
      if (timer !== null) clearTimeout(timer);
    }
  }

  async health() {
    return this._request("GET", "/health");
  }

  async listCollections() {
    const data = await this._request("GET", "/collections");
    return (data && data.collections) || [];
  }

  async createCollection(name, dimension = 384, options = {}) {
    return this._request("POST", "/collections", {
      name,
      dimension,
      metric: options.metric ?? "cosine",
      enable_wal: Boolean(options.enableWal),
    });
  }

  async dropCollection(name) {
    return this._request("DELETE", `/collections/${requirePathSegment(name, "collection")}`);
  }

  async stats(collection) {
    return this._request(
      "GET",
      `/collections/${requirePathSegment(collection, "collection")}/stats`
    );
  }

  async insert(collection, documents) {
    return this._request(
      "POST",
      `/collections/${requirePathSegment(collection, "collection")}/insert`,
      { documents: documents.map(normalizeDocument) }
    );
  }

  async upsert(collection, documents) {
    return this._request(
      "POST",
      `/collections/${requirePathSegment(collection, "collection")}/upsert`,
      { documents: documents.map(normalizeDocument) }
    );
  }

  async get(collection, docId) {
    try {
      return await this._request(
        "GET",
        `/collections/${requirePathSegment(collection, "collection")}/documents/${requirePathSegment(
          docId,
          "docId"
        )}`
      );
    } catch (err) {
      if (err instanceof SutraClientError && err.status === 404) {
        return null;
      }
      throw err;
    }
  }

  async listDocuments(collection, options = {}) {
    const params = new URLSearchParams();
    if (options.limit !== undefined) params.set("limit", String(options.limit));
    if (options.offset !== undefined) {
      params.set("offset", String(options.offset));
    }
    const qs = params.toString();
    const suffix = qs ? `?${qs}` : "";
    return this._request(
      "GET",
      `/collections/${requirePathSegment(collection, "collection")}/documents${suffix}`
    );
  }

  async updateMetadata(collection, docId, metadata) {
    return this._request(
      "PATCH",
      `/collections/${requirePathSegment(collection, "collection")}/documents/${requirePathSegment(
        docId,
        "docId"
      )}/metadata`,
      { metadata }
    );
  }

  async delete(collection, ids) {
    const idList = Array.isArray(ids) ? ids : [ids];
    return this._request(
      "DELETE",
      `/collections/${requirePathSegment(collection, "collection")}/documents`,
      { ids: idList }
    );
  }

  async query(collection, options = {}) {
    const payload = {
      top_k: options.topK ?? 10,
      hybrid: options.hybrid ?? true,
      use_ann: options.useAnn ?? false,
    };
    if (options.vector !== undefined) {
      payload.vector = normalizeVector(options.vector);
    }
    if (options.text !== undefined) payload.text = options.text;
    if (options.filter !== undefined) payload.filter = options.filter;
    if (options.namespace !== undefined) payload.namespace = options.namespace;
    if (options.sparseVector !== undefined) {
      payload.sparse_vector = options.sparseVector;
    }
    if (options.colbertTokens !== undefined) {
      payload.colbert_tokens = options.colbertTokens;
    }
    if (options.rrfConstant !== undefined) {
      payload.rrf_constant = options.rrfConstant;
    }
    if (options.denseWeight !== undefined) {
      payload.dense_weight = options.denseWeight;
    }
    if (options.bm25Weight !== undefined) {
      payload.bm25_weight = options.bm25Weight;
    }
    if (options.sparseWeight !== undefined) {
      payload.sparse_weight = options.sparseWeight;
    }
    if (options.colbertWeight !== undefined) {
      payload.colbert_weight = options.colbertWeight;
    }
    if (options.alpha !== undefined) payload.alpha = options.alpha;

    const data = await this._request(
      "POST",
      `/collections/${requirePathSegment(collection, "collection")}/query`,
      payload
    );
    const raw = (data && data.results) || [];
    return raw.map((r) => ({
      id: r.id,
      score: r.score,
      text: r.text,
      denseScore: r.dense_score,
      bm25Score: r.bm25_score,
      sparseScore: r.sparse_score,
      colbertScore: r.colbert_score,
      namespace: r.namespace ?? null,
      metadata: r.metadata ?? {},
    }));
  }

  async buildHnsw(collection, options = {}) {
    return this._request(
      "POST",
      `/collections/${requirePathSegment(collection, "collection")}/hnsw`,
      {
        m: options.m ?? 16,
        ef_construction: options.efConstruction ?? 200,
        ef_search: options.efSearch ?? 64,
      }
    );
  }

  async enableBq(collection) {
    return this._request(
      "POST",
      `/collections/${requirePathSegment(collection, "collection")}/bq`,
      {}
    );
  }

  async enableSq8(collection) {
    return this._request(
      "POST",
      `/collections/${requirePathSegment(collection, "collection")}/sq8`,
      {}
    );
  }

  async trainPq(collection, options = {}) {
    return this._request(
      "POST",
      `/collections/${requirePathSegment(collection, "collection")}/pq/train`,
      {
        m: options.m ?? null,
        max_samples: options.maxSamples ?? null,
      }
    );
  }

  async enablePq(collection) {
    return this._request(
      "POST",
      `/collections/${requirePathSegment(collection, "collection")}/pq`,
      {}
    );
  }

  async compact(collection) {
    return this._request(
      "POST",
      `/collections/${requirePathSegment(collection, "collection")}/compact`,
      {}
    );
  }

  async save(collection) {
    return this._request(
      "POST",
      `/collections/${requirePathSegment(collection, "collection")}/save`,
      {}
    );
  }
}

module.exports = { SutraClient, SutraClientError };
