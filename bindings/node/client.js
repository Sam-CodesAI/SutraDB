"use strict";

class SutraClientError extends Error {
  constructor(message, status, body) {
    super(message);
    this.name = "SutraClientError";
    this.status = status;
    this.body = body;
  }
}

const BLOCKED_METADATA_HOSTS = new Set([
  "metadata.google.internal",
  "metadata.goog",
  "169.254.169.254",
  "169.254.170.2",
]);

function validateBaseUrl(rawBaseUrl) {
  if (typeof rawBaseUrl !== "string" || rawBaseUrl.trim().length === 0) {
    throw new SutraClientError(`Invalid SutraDB baseUrl: ${rawBaseUrl}`);
  }
  const normalized = rawBaseUrl.trim().replace(/\/+$/, "");
  if (/[\x00-\x1f\x7f\s]/.test(normalized)) {
    throw new SutraClientError(`Invalid SutraDB baseUrl: contains whitespace or control characters`);
  }
  let parsedUrl;
  try {
    parsedUrl = new URL(normalized);
  } catch {
    throw new SutraClientError(`Invalid SutraDB baseUrl: ${rawBaseUrl}`);
  }
  if (parsedUrl.protocol !== "http:" && parsedUrl.protocol !== "https:") {
    throw new SutraClientError(
      `Unsupported baseUrl protocol '${parsedUrl.protocol}'; expected http: or https:`
    );
  }
  if (parsedUrl.username || parsedUrl.password) {
    throw new SutraClientError("Invalid SutraDB baseUrl: embedded credentials are not allowed");
  }
  if (parsedUrl.search || parsedUrl.hash) {
    throw new SutraClientError("Invalid SutraDB baseUrl: query or hash is not allowed");
  }
  const host = parsedUrl.hostname.replace(/^\[|\]$/g, "").replace(/\.+$/, "").toLowerCase();
  if (!host) {
    throw new SutraClientError(`Invalid SutraDB baseUrl: missing hostname`);
  }
  if (
    BLOCKED_METADATA_HOSTS.has(host) ||
    host.startsWith("169.254.") ||
    host.startsWith("fe80:") ||
    host === "fd00:ec2::254" ||
    host.startsWith("::ffff:a9fe:") ||
    host.startsWith("::ffff:169.254.")
  ) {
    throw new SutraClientError(
      `Blocked SutraDB baseUrl host '${host}': cloud metadata/link-local endpoint is not allowed`
    );
  }
  return normalized;
}

function assertFiniteVector(arr, label) {
  for (let i = 0; i < arr.length; i++) {
    if (typeof arr[i] !== "number" || !Number.isFinite(arr[i])) {
      throw new SutraClientError(`${label} contains non-finite value at index ${i}`);
    }
  }
}

function normalizeVector(vec, label = "vector") {
  if (vec == null) return undefined;
  const arr = Array.isArray(vec) ? vec : Array.from(vec);
  assertFiniteVector(arr, label);
  return arr;
}

function normalizeSparseVector(sparse) {
  if (sparse == null) return undefined;
  if (typeof sparse !== "object" || Array.isArray(sparse)) {
    throw new SutraClientError("sparseVector must be an object map");
  }
  for (const [k, v] of Object.entries(sparse)) {
    if (typeof v !== "number" || !Number.isFinite(v)) {
      throw new SutraClientError(`sparseVector['${k}'] must be a finite number`);
    }
  }
  return sparse;
}

function normalizeColbertTokens(tokens) {
  if (tokens == null) return undefined;
  if (!Array.isArray(tokens)) {
    throw new SutraClientError("colbertTokens must be an array of vectors");
  }
  return tokens.map((tok, idx) => normalizeVector(tok, `colbertTokens[${idx}]`));
}

function normalizeDocument(doc) {
  if (!doc || typeof doc !== "object") {
    throw new SutraClientError("Document entry must be an object");
  }
  const out = {
    text: doc.text ?? "",
    metadata: doc.metadata ?? {},
  };
  if (doc.vector !== undefined) {
    out.vector = normalizeVector(doc.vector, "vector");
  }
  if (doc.id !== undefined) out.id = doc.id;
  if (doc.namespace !== undefined) out.namespace = doc.namespace;
  const sp = doc.sparseVector ?? doc.sparse_vector;
  if (sp !== undefined) {
    out.sparse_vector = normalizeSparseVector(sp);
  }
  const cb = doc.colbertTokens ?? doc.colbert_tokens;
  if (cb !== undefined) {
    out.colbert_tokens = normalizeColbertTokens(cb);
  }
  const ttl = doc.ttlSecs ?? doc.ttl_secs;
  if (ttl !== undefined && ttl !== null) {
    out.ttl_secs = ttl;
  }
  const sup = doc.supersedesId ?? doc.supersedes_id;
  if (sup !== undefined && sup !== null) {
    out.supersedes_id = sup;
  }
  const lk = doc.logicalKey ?? doc.logical_key;
  if (lk !== undefined && lk !== null) {
    out.logical_key = lk;
  }
  return out;
}

function requirePathSegment(value, label) {
  if (typeof value !== "string" || value.trim().length === 0) {
    throw new SutraClientError(`${label} must be a non-empty string`);
  }
  if (
    value === "." ||
    value === ".." ||
    value.includes("/") ||
    value.includes("\\") ||
    /[\x00-\x1f\x7f]/.test(value)
  ) {
    throw new SutraClientError(`Invalid ${label}: unsafe path characters`);
  }
  return encodeURIComponent(value);
}

class SutraClient {
  constructor(optionsOrUrl = "http://localhost:8765") {
    const opts =
      typeof optionsOrUrl === "string"
        ? { baseUrl: optionsOrUrl }
        : optionsOrUrl || {};
    this.baseUrl = validateBaseUrl(opts.baseUrl ?? "http://localhost:8765");
    if (opts.apiKey !== undefined) {
      if (typeof opts.apiKey !== "string") {
        throw new SutraClientError("apiKey must be a string");
      }
      if (/[\r\n\x00]/.test(opts.apiKey)) {
        throw new SutraClientError("apiKey contains control or newline characters");
      }
    }
    this.apiKey = opts.apiKey;
    if (
      opts.timeoutMs !== undefined &&
      (typeof opts.timeoutMs !== "number" || !Number.isFinite(opts.timeoutMs) || opts.timeoutMs < 0)
    ) {
      throw new SutraClientError(`Invalid timeoutMs: ${opts.timeoutMs}`);
    }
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
        redirect: "error",
      });

      const text = await response.text();
      let parsed = null;
      if (text) {
        try {
          parsed = JSON.parse(text);
        } catch {
          parsed = text;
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
    } catch (err) {
      if (err instanceof SutraClientError) throw err;
      throw new SutraClientError(`Request failed: ${err && err.message ? err.message : String(err)}`);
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
    const opts = options || {};
    requirePathSegment(name, "collection");
    return this._request("POST", "/collections", {
      name,
      dimension,
      metric: opts.metric ?? "cosine",
      enable_wal: opts.enableWal === undefined || opts.enableWal === null ? true : Boolean(opts.enableWal),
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
    if (!Array.isArray(documents)) {
      throw new SutraClientError("documents must be an array");
    }
    return this._request(
      "POST",
      `/collections/${requirePathSegment(collection, "collection")}/insert`,
      { documents: documents.map(normalizeDocument) }
    );
  }

  async upsert(collection, documents, options = {}) {
    if (!Array.isArray(documents)) {
      throw new SutraClientError("documents must be an array");
    }
    const payload = { documents: documents.map(normalizeDocument) };
    const ttl = options?.ttlSecs ?? options?.ttl_secs;
    if (ttl !== undefined && ttl !== null) {
      payload.ttl_secs = ttl;
    }
    return this._request(
      "POST",
      `/collections/${requirePathSegment(collection, "collection")}/upsert`,
      payload
    );
  }

  async get(collection, docId, options = {}) {
    const opts = options || {};
    const params = new URLSearchParams();
    if (opts.namespace !== undefined && opts.namespace !== null) {
      params.set("namespace", String(opts.namespace));
    }
    const qs = params.toString();
    const suffix = qs ? `?${qs}` : "";
    try {
      const doc = await this._request(
        "GET",
        `/collections/${requirePathSegment(collection, "collection")}/documents/${requirePathSegment(
          docId,
          "docId"
        )}${suffix}`
      );
      if (!doc) return null;
      return {
        id: doc.id,
        text: doc.text ?? "",
        namespace: doc.namespace ?? undefined,
        metadata: doc.metadata ?? {},
        vector: doc.vector ?? undefined,
        sparseVector: doc.sparseVector ?? doc.sparse_vector ?? undefined,
        colbertTokens: doc.colbertTokens ?? doc.colbert_tokens ?? undefined,
      };
    } catch (err) {
      if (err instanceof SutraClientError && err.status === 404) {
        return null;
      }
      throw err;
    }
  }

  async listDocuments(collection, options = {}) {
    const opts = options || {};
    const params = new URLSearchParams();
    if (opts.limit !== undefined) params.set("limit", String(opts.limit));
    if (opts.offset !== undefined) {
      params.set("offset", String(opts.offset));
    }
    if (opts.namespace !== undefined && opts.namespace !== null) {
      params.set("namespace", String(opts.namespace));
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

  async delete(collection, ids, options = {}) {
    const idList = Array.isArray(ids) ? ids : [ids];
    const payload = { ids: idList };
    if (options && options.namespace !== undefined && options.namespace !== null) {
      payload.namespace = String(options.namespace);
    }
    return this._request(
      "DELETE",
      `/collections/${requirePathSegment(collection, "collection")}/documents`,
      payload
    );
  }

  async query(collection, options = {}) {
    const opts = options || {};
    for (const [k, v] of [
      ["denseWeight", opts.denseWeight],
      ["bm25Weight", opts.bm25Weight],
      ["sparseWeight", opts.sparseWeight],
      ["colbertWeight", opts.colbertWeight],
      ["alpha", opts.alpha],
    ]) {
      if (v !== undefined && (typeof v !== "number" || !Number.isFinite(v))) {
        throw new SutraClientError(`Query option '${k}' must be a finite number`);
      }
    }

    const payload = {
      top_k: opts.topK ?? 10,
      hybrid: opts.hybrid ?? true,
    };
    if (opts.useAnn !== undefined && opts.useAnn !== null) {
      payload.use_ann = Boolean(opts.useAnn);
    }
    if (opts.vector !== undefined) {
      payload.vector = normalizeVector(opts.vector, "query.vector");
    }
    if (opts.text !== undefined) payload.text = opts.text;
    if (opts.filter !== undefined) payload.filter = opts.filter;
    if (opts.namespace !== undefined) payload.namespace = opts.namespace;
    if (opts.sparseVector !== undefined) {
      payload.sparse_vector = normalizeSparseVector(opts.sparseVector);
    }
    if (opts.colbertTokens !== undefined) {
      payload.colbert_tokens = normalizeColbertTokens(opts.colbertTokens);
    }
    if (opts.rrfConstant !== undefined) {
      payload.rrf_constant = opts.rrfConstant;
    }
    if (opts.denseWeight !== undefined) {
      payload.dense_weight = opts.denseWeight;
    }
    if (opts.bm25Weight !== undefined) {
      payload.bm25_weight = opts.bm25Weight;
    }
    if (opts.sparseWeight !== undefined) {
      payload.sparse_weight = opts.sparseWeight;
    }
    if (opts.colbertWeight !== undefined) {
      payload.colbert_weight = opts.colbertWeight;
    }
    if (opts.alpha !== undefined) payload.alpha = opts.alpha;
    if (opts.rerankK !== undefined) payload.rerank_k = opts.rerankK;
    const rawDecay = opts.timeDecay ?? opts.time_decay;
    if (rawDecay !== undefined && rawDecay !== null) {
      if (typeof rawDecay !== "object" || Array.isArray(rawDecay)) {
        throw new SutraClientError("timeDecay must be an object");
      }
      const td = {
        field: rawDecay.field,
        scale_seconds: rawDecay.scaleSeconds ?? rawDecay.scale_seconds,
      };
      const origin = rawDecay.originEpochS ?? rawDecay.origin_epoch_s;
      if (origin !== undefined && origin !== null) td.origin_epoch_s = origin;
      if (rawDecay.curve !== undefined && rawDecay.curve !== null) td.curve = rawDecay.curve;
      if (rawDecay.weight !== undefined && rawDecay.weight !== null) td.weight = rawDecay.weight;
      payload.time_decay = td;
    }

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
    const opts = options || {};
    return this._request(
      "POST",
      `/collections/${requirePathSegment(collection, "collection")}/hnsw`,
      {
        m: opts.m ?? 16,
        ef_construction: opts.efConstruction ?? 200,
        ef_search: opts.efSearch ?? 64,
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
    const opts = options || {};
    return this._request(
      "POST",
      `/collections/${requirePathSegment(collection, "collection")}/pq/train`,
      {
        m: opts.m ?? null,
        max_samples: opts.maxSamples ?? null,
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
