import * as crypto from "crypto";
import * as fs from "fs";
import * as path from "path";
import type { Collection, SutraClient, SutraDB } from "sutradb-core";
import { McpConfig, StorageMode, resolveCollectionName } from "./config";
import { TextEmbedder, createTextEmbedder } from "./embeddings";

type SutraCoreModule = typeof import("sutradb-core");

function loadSutraCore(): SutraCoreModule {
  const repoNodeBinding = path.resolve(__dirname, "..", "..", "..", "bindings", "node");
  if (
    process.env.SUTRADB_USE_MONOREPO_CORE === "1" &&
    fs.existsSync(path.join(repoNodeBinding, "index.js"))
  ) {
    return require(repoNodeBinding) as SutraCoreModule;
  }
  try {
    return require("sutradb-core") as SutraCoreModule;
  } catch (err) {
    // Allow running straight from packages/sutradb-mcp/dist during monorepo dev.
    if (fs.existsSync(path.join(repoNodeBinding, "index.js"))) {
      return require(repoNodeBinding) as SutraCoreModule;
    }
    throw err;
  }
}

export interface RememberInput {
  text: string;
  id?: string;
  tags?: string[];
  metadata?: Record<string, unknown>;
  collection?: string;
  ttl_secs?: number;
  supersedes_id?: string;
  logical_key?: string;
}

export type CorrectionSource = "user_explicit" | "agent_inferred";

export interface CorrectInput extends RememberInput {
  reason?: string;
  source?: CorrectionSource;
}

export interface RememberResult {
  stored: true;
  id: string;
  collection: string;
  mode: StorageMode;
  embedding_provider: string;
  dimension: number;
  created_at: number;
  expires_at?: number;
  superseded_id?: string;
  logical_key?: string;
  total_count: number;
}

export interface RecallInput {
  query: string;
  top_k?: number;
  filter?: Record<string, unknown>;
  recency_half_life_days?: number;
  collection?: string;
}

export interface RecallHit {
  id: string;
  score: number;
  text: string;
  dense_score?: number;
  bm25_score?: number;
  metadata: Record<string, unknown>;
}

export interface RecallResult {
  count: number;
  collection: string;
  mode: StorageMode;
  embedding_provider: string;
  results: RecallHit[];
}

export interface ForgetInput {
  id: string;
  collection?: string;
}

export interface ForgetResult {
  deleted: number;
  id: string;
  collection: string;
  mode: StorageMode;
}

export interface MemoryRecord {
  id: string;
  text: string;
  metadata: Record<string, unknown>;
  namespace: string | null;
}

export interface ListMemoriesInput {
  namespace?: string;
  limit?: number;
  offset?: number;
  collection?: string;
}

export interface ListMemoriesResult {
  count: number;
  total: number;
  limit: number;
  offset: number;
  collection: string;
  mode: StorageMode;
  memories: MemoryRecord[];
}

export interface GetMemoryInput {
  id?: string;
  logical_key?: string;
  namespace?: string;
  collection?: string;
}

export interface GetMemoryResult {
  found: boolean;
  collection: string;
  mode: StorageMode;
  memory: MemoryRecord | null;
}

export interface MemoryStatusResult {
  mode: StorageMode;
  collection: string;
  exists: boolean;
  count: number;
  dimension: number;
  metric: string;
  embedding_provider: string;
  data_dir?: string;
  sutra_url?: string;
  namespace?: string;
  allow_correct: boolean;
}

export interface MemoryStore {
  remember(input: RememberInput): Promise<RememberResult>;
  correct(input: CorrectInput): Promise<RememberResult>;
  recall(input: RecallInput): Promise<RecallResult>;
  listMemories(input?: ListMemoriesInput): Promise<ListMemoriesResult>;
  getMemory(input: GetMemoryInput): Promise<GetMemoryResult>;
  forget(input: ForgetInput): Promise<ForgetResult>;
  memoryStatus(collection?: string): Promise<MemoryStatusResult>;
  close(): Promise<void>;
}

const DEFAULT_LIST_LIMIT = 20;
const MAX_LIST_LIMIT = 100;
const MAX_LOGICAL_KEY_SCAN = 2000;

function normalizeListPagination(input?: ListMemoriesInput): { limit: number; offset: number } {
  const limit = input?.limit ?? DEFAULT_LIST_LIMIT;
  if (!Number.isInteger(limit) || limit < 1 || limit > MAX_LIST_LIMIT) {
    throw new Error(`limit must be an integer between 1 and ${MAX_LIST_LIMIT}`);
  }
  const offset = input?.offset ?? 0;
  if (!Number.isInteger(offset) || offset < 0) {
    throw new Error("offset must be a non-negative integer");
  }
  return { limit, offset };
}

function resolveExplicitId(rawId?: string): string {
  if (rawId === undefined) {
    return crypto.randomUUID();
  }
  const trimmed = rawId.trim();
  if (!trimmed) {
    throw new Error("id must be a non-empty string");
  }
  return trimmed;
}

function isRecordExpired(metadata: Record<string, unknown>, nowSec: number): boolean {
  const exp = metadata.expires_at;
  return typeof exp === "number" && Number.isFinite(exp) && exp <= nowSec;
}

function recordCreatedAt(metadata: Record<string, unknown>): number {
  const ts = metadata.created_at;
  return typeof ts === "number" && Number.isFinite(ts) ? ts : 0;
}

function toMemoryRecord(raw: {
  id: string;
  text?: string;
  metadata?: unknown;
  namespace?: string | null;
}): MemoryRecord {
  return {
    id: raw.id,
    text: raw.text ?? "",
    metadata:
      raw.metadata && typeof raw.metadata === "object" && !Array.isArray(raw.metadata)
        ? (raw.metadata as Record<string, unknown>)
        : {},
    namespace: typeof raw.namespace === "string" && raw.namespace.length > 0 ? raw.namespace : null,
  };
}

function buildUpsertPayload(
  input: RememberInput,
  vector: number[],
  id: string,
  metadata: Record<string, unknown>
) {
  return {
    id,
    vector,
    text: input.text,
    metadata,
    ...(input.ttl_secs !== undefined ? { ttlSecs: input.ttl_secs } : {}),
    ...(input.supersedes_id !== undefined ? { supersedesId: input.supersedes_id } : {}),
    ...(input.logical_key !== undefined ? { logicalKey: input.logical_key } : {}),
  };
}

function buildRememberResult(
  input: RememberInput,
  params: {
    id: string;
    collection: string;
    mode: StorageMode;
    embeddingProvider: string;
    dimension: number;
    createdAt: number;
    nowSec: number;
    totalCount: number;
  }
): RememberResult {
  const out: RememberResult = {
    stored: true,
    id: params.id,
    collection: params.collection,
    mode: params.mode,
    embedding_provider: params.embeddingProvider,
    dimension: params.dimension,
    created_at: params.createdAt,
    total_count: params.totalCount,
  };
  if (input.ttl_secs !== undefined) {
    out.expires_at = params.nowSec + input.ttl_secs;
  }
  if (input.supersedes_id !== undefined) {
    out.superseded_id = input.supersedes_id;
  }
  if (input.logical_key !== undefined) {
    out.logical_key = input.logical_key;
  }
  return out;
}

function assertCorrectAllowed(allowCorrect: boolean): void {
  if (!allowCorrect) {
    throw new Error(
      "Memory correction is disabled (SUTRA_ALLOW_CORRECT=0). Do not overwrite the existing memory; ask the user to confirm and update it manually instead."
    );
  }
}

function validateCorrectTarget(input: CorrectInput): void {
  if (!input.supersedes_id && !input.logical_key) {
    throw new Error("correct requires either 'supersedes_id' or 'logical_key'");
  }
}

function buildStoredMetadata(
  input: CorrectInput
): { metadata: Record<string, unknown>; createdAt: number } {
  const base: Record<string, unknown> = input.metadata ? { ...input.metadata } : {};
  if (input.tags !== undefined) {
    base.tags = input.tags;
  }
  if (input.reason !== undefined) {
    base.reason = input.reason;
  }
  if (input.source !== undefined) {
    base.source = input.source;
  }
  const existingCreated = base.created_at;
  let createdAt: number;
  if (typeof existingCreated === "number" && Number.isFinite(existingCreated)) {
    createdAt = Math.floor(existingCreated);
  } else {
    createdAt = Math.floor(Date.now() / 1000);
    base.created_at = createdAt;
  }
  return { metadata: base, createdAt };
}

function buildQueryWeights(embedder: TextEmbedder): { denseWeight: number; bm25Weight: number } {
  // In $0 zero-key mode, let native BM25 lead while trigram feature hashing resolves ties.
  return embedder.provider === "fallback"
    ? { denseWeight: 0.35, bm25Weight: 1.0 }
    : { denseWeight: 1.0, bm25Weight: 1.0 };
}

function buildTimeDecayOption(recencyHalfLifeDays?: number) {
  if (recencyHalfLifeDays === undefined) {
    return undefined;
  }
  return {
    field: "created_at",
    scaleSeconds: recencyHalfLifeDays * 86400,
    curve: "exponential",
    weight: 0.65,
  };
}

function isHttp404(err: unknown): boolean {
  return Boolean(err && typeof err === "object" && (err as { status?: unknown }).status === 404);
}

function isHttp409(err: unknown): boolean {
  return Boolean(err && typeof err === "object" && (err as { status?: unknown }).status === 409);
}

class LocalMemoryStore implements MemoryStore {
  private readonly db: SutraDB;
  private readonly config: McpConfig;
  private readonly embedder: TextEmbedder;
  private closed = false;

  constructor(config: McpConfig, embedder: TextEmbedder, core: SutraCoreModule) {
    this.config = config;
    this.embedder = embedder;
    fs.mkdirSync(config.dataDir, { recursive: true });
    this.db = new core.SutraDB(config.dataDir);
  }

  private colName(requested?: string): string {
    return resolveCollectionName(requested, "local", undefined, this.config.defaultCollection);
  }

  private getExistingCollection(name: string): Collection | null {
    const existing = this.db.listCollections();
    if (!existing.includes(name)) {
      return null;
    }
    return this.db.getCollection(name);
  }

  async remember(input: RememberInput): Promise<RememberResult> {
    if (input.supersedes_id !== undefined || input.logical_key !== undefined) {
      assertCorrectAllowed(this.config.allowCorrect);
    }
    const id = resolveExplicitId(input.id);
    const colName = this.colName(input.collection);
    if (!this.config.allowCorrect && input.id !== undefined) {
      const existingCol = this.getExistingCollection(colName);
      if (existingCol && existingCol.get(id) !== null) {
        assertCorrectAllowed(false);
      }
    }
    const col = this.db.getOrCreateCollection(colName, this.embedder.dimension, {
      metric: "cosine",
      enableWal: true,
    });
    const stats = col.stats() as { dimension?: number };
    const colDim = typeof stats?.dimension === "number" ? stats.dimension : this.embedder.dimension;
    const vector = await this.embedder.embed(input.text, colDim);
    const nowSec = Math.floor(Date.now() / 1000);
    const { metadata, createdAt } = buildStoredMetadata(input);

    const totalCount = col.upsert([buildUpsertPayload(input, vector, id, metadata)]);
    col.flushWal();

    return buildRememberResult(input, {
      id,
      collection: colName,
      mode: "local",
      embeddingProvider: this.embedder.provider,
      dimension: colDim,
      createdAt,
      nowSec,
      totalCount,
    });
  }

  async correct(input: CorrectInput): Promise<RememberResult> {
    assertCorrectAllowed(this.config.allowCorrect);
    validateCorrectTarget(input);
    return this.remember(input);
  }

  async listMemories(input?: ListMemoriesInput): Promise<ListMemoriesResult> {
    const { limit, offset } = normalizeListPagination(input);
    const colName = this.colName(input?.collection);
    const col = this.getExistingCollection(colName);
    if (!col) {
      return {
        count: 0,
        total: 0,
        limit,
        offset,
        collection: colName,
        mode: "local",
        memories: [],
      };
    }

    const nowSec = Math.floor(Date.now() / 1000);
    const filterNs = input?.namespace?.trim() || undefined;
    const active: MemoryRecord[] = [];
    for (const raw of col.getAll(false)) {
      const rec = toMemoryRecord(raw);
      if (isRecordExpired(rec.metadata, nowSec)) {
        continue;
      }
      if (filterNs !== undefined && rec.namespace !== filterNs) {
        continue;
      }
      active.push(rec);
    }
    const page = active.slice(offset, offset + limit);
    return {
      count: page.length,
      total: active.length,
      limit,
      offset,
      collection: colName,
      mode: "local",
      memories: page,
    };
  }

  async getMemory(input: GetMemoryInput): Promise<GetMemoryResult> {
    const targetId = input.id !== undefined ? resolveExplicitId(input.id) : undefined;
    const targetLogicalKey = input.logical_key?.trim() || undefined;
    if (!targetId && !targetLogicalKey) {
      throw new Error("get_memory requires either 'id' or 'logical_key'");
    }
    const colName = this.colName(input.collection);
    const col = this.getExistingCollection(colName);
    if (!col) {
      return { found: false, collection: colName, mode: "local", memory: null };
    }
    const nowSec = Math.floor(Date.now() / 1000);
    const filterNs = input.namespace?.trim() || undefined;

    if (targetId) {
      const raw = col.get(targetId);
      if (!raw) {
        return { found: false, collection: colName, mode: "local", memory: null };
      }
      const rec = toMemoryRecord(raw);
      if (isRecordExpired(rec.metadata, nowSec)) {
        return { found: false, collection: colName, mode: "local", memory: null };
      }
      if (filterNs !== undefined && rec.namespace !== filterNs) {
        return { found: false, collection: colName, mode: "local", memory: null };
      }
      return { found: true, collection: colName, mode: "local", memory: rec };
    }

    let best: MemoryRecord | null = null;
    let bestTs = -Infinity;
    for (const raw of col.getAll(false)) {
      const rec = toMemoryRecord(raw);
      if (isRecordExpired(rec.metadata, nowSec)) {
        continue;
      }
      if (filterNs !== undefined && rec.namespace !== filterNs) {
        continue;
      }
      if (rec.metadata.logical_key !== targetLogicalKey) {
        continue;
      }
      const ts = recordCreatedAt(rec.metadata);
      if (best === null || ts >= bestTs) {
        best = rec;
        bestTs = ts;
      }
    }
    return { found: best !== null, collection: colName, mode: "local", memory: best };
  }

  async recall(input: RecallInput): Promise<RecallResult> {
    const colName = this.colName(input.collection);
    const col = this.getExistingCollection(colName);
    if (!col) {
      return {
        count: 0,
        collection: colName,
        mode: "local",
        embedding_provider: this.embedder.provider,
        results: [],
      };
    }

    const stats = col.stats() as { dimension?: number };
    const colDim = typeof stats?.dimension === "number" ? stats.dimension : this.embedder.dimension;
    const vector = await this.embedder.embed(input.query, colDim);
    const { denseWeight, bm25Weight } = buildQueryWeights(this.embedder);
    const timeDecay = buildTimeDecayOption(input.recency_half_life_days);

    const hits = col.query({
      vector,
      text: input.query,
      topK: input.top_k ?? 5,
      hybrid: true,
      denseWeight,
      bm25Weight,
      filter: input.filter,
      timeDecay,
    });

    return {
      count: hits.length,
      collection: colName,
      mode: "local",
      embedding_provider: this.embedder.provider,
      results: hits.map((h) => ({
        id: h.id,
        score: h.score,
        text: h.text,
        dense_score: h.denseScore,
        bm25_score: h.bm25Score,
        metadata: (h.metadata as Record<string, unknown>) ?? {},
      })),
    };
  }

  async forget(input: ForgetInput): Promise<ForgetResult> {
    const colName = this.colName(input.collection);
    const col = this.getExistingCollection(colName);
    if (!col) {
      return { deleted: 0, id: input.id, collection: colName, mode: "local" };
    }
    const deleted = col.delete(input.id);
    col.flushWal();
    return {
      deleted,
      id: input.id,
      collection: colName,
      mode: "local",
    };
  }

  async memoryStatus(collection?: string): Promise<MemoryStatusResult> {
    const colName = this.colName(collection);
    const col = this.getExistingCollection(colName);
    if (!col) {
      return {
        mode: "local",
        collection: colName,
        exists: false,
        count: 0,
        dimension: this.embedder.dimension,
        metric: "cosine",
        embedding_provider: this.embedder.provider,
        data_dir: this.config.dataDir,
        allow_correct: this.config.allowCorrect,
      };
    }
    const st = col.stats() as { count?: number; dimension?: number; metric?: string };
    return {
      mode: "local",
      collection: colName,
      exists: true,
      count: st.count ?? col.count(),
      dimension: st.dimension ?? this.embedder.dimension,
      metric: st.metric ?? "cosine",
      embedding_provider: this.embedder.provider,
      data_dir: this.config.dataDir,
      allow_correct: this.config.allowCorrect,
    };
  }

  async close(): Promise<void> {
    if (!this.closed) {
      this.closed = true;
      this.db.close();
    }
  }
}

class CloudMemoryStore implements MemoryStore {
  private readonly client: SutraClient;
  private readonly config: McpConfig;
  private readonly embedder: TextEmbedder;
  private readonly dimCache = new Map<string, number>();

  constructor(config: McpConfig, embedder: TextEmbedder, core: SutraCoreModule) {
    this.config = config;
    this.embedder = embedder;
    this.client = new core.SutraClient({
      baseUrl: config.sutraUrl,
      apiKey: config.sutraApiKey,
      timeoutMs: 30_000,
    });
  }

  private colName(requested?: string): string {
    return resolveCollectionName(
      requested,
      "cloud",
      this.config.namespace,
      this.config.defaultCollection
    );
  }

  private async getExistingDimension(colName: string): Promise<number | null> {
    const cached = this.dimCache.get(colName);
    if (cached !== undefined) {
      return cached;
    }
    try {
      const st = (await this.client.stats(colName)) as { dimension?: number };
      const dim = typeof st?.dimension === "number" ? st.dimension : this.embedder.dimension;
      this.dimCache.set(colName, dim);
      return dim;
    } catch (err) {
      if (isHttp404(err)) {
        return null;
      }
      throw err;
    }
  }

  private async ensureCollection(colName: string): Promise<number> {
    const existingDim = await this.getExistingDimension(colName);
    if (existingDim !== null) {
      return existingDim;
    }
    try {
      await this.client.createCollection(colName, this.embedder.dimension, {
        metric: "cosine",
        enableWal: true,
      });
      this.dimCache.set(colName, this.embedder.dimension);
      return this.embedder.dimension;
    } catch (err) {
      if (isHttp409(err)) {
        const dim = (await this.getExistingDimension(colName)) ?? this.embedder.dimension;
        return dim;
      }
      throw err;
    }
  }

  async remember(input: RememberInput): Promise<RememberResult> {
    if (input.supersedes_id !== undefined || input.logical_key !== undefined) {
      assertCorrectAllowed(this.config.allowCorrect);
    }
    const id = resolveExplicitId(input.id);
    const colName = this.colName(input.collection);
    const existingDim =
      !this.config.allowCorrect && input.id !== undefined
        ? await this.getExistingDimension(colName)
        : undefined;
    if (!this.config.allowCorrect && input.id !== undefined && existingDim !== null) {
      const existingDoc = await this.client.get(colName, id);
      if (existingDoc !== null) {
        assertCorrectAllowed(false);
      }
    }
    const colDim = existingDim !== undefined && existingDim !== null
      ? existingDim
      : await this.ensureCollection(colName);
    const vector = await this.embedder.embed(input.text, colDim);
    const nowSec = Math.floor(Date.now() / 1000);
    const { metadata, createdAt } = buildStoredMetadata(input);

    const res = await this.client.upsert(colName, [
      buildUpsertPayload(input, vector, id, metadata),
    ]);

    return buildRememberResult(input, {
      id,
      collection: colName,
      mode: "cloud",
      embeddingProvider: this.embedder.provider,
      dimension: colDim,
      createdAt,
      nowSec,
      totalCount: res.total_count,
    });
  }

  async correct(input: CorrectInput): Promise<RememberResult> {
    assertCorrectAllowed(this.config.allowCorrect);
    validateCorrectTarget(input);
    return this.remember(input);
  }

  async listMemories(input?: ListMemoriesInput): Promise<ListMemoriesResult> {
    const { limit, offset } = normalizeListPagination(input);
    const colName = this.colName(input?.collection);
    const filterNs = input?.namespace?.trim() || undefined;
    try {
      const res = await this.client.listDocuments(colName, {
        limit,
        offset,
        ...(filterNs !== undefined ? { namespace: filterNs } : {}),
      });
      const nowSec = Math.floor(Date.now() / 1000);
      const memories: MemoryRecord[] = [];
      for (const doc of res.documents ?? []) {
        const rec = toMemoryRecord(
          doc as { id: string; text?: string; metadata?: unknown; namespace?: string | null }
        );
        if (isRecordExpired(rec.metadata, nowSec)) {
          continue;
        }
        if (filterNs !== undefined && rec.namespace !== filterNs) {
          continue;
        }
        memories.push(rec);
      }
      return {
        count: memories.length,
        total: typeof res.total === "number" ? res.total : memories.length,
        limit: typeof res.limit === "number" ? res.limit : limit,
        offset: typeof res.offset === "number" ? res.offset : offset,
        collection: colName,
        mode: "cloud",
        memories,
      };
    } catch (err) {
      if (isHttp404(err)) {
        return {
          count: 0,
          total: 0,
          limit,
          offset,
          collection: colName,
          mode: "cloud",
          memories: [],
        };
      }
      throw err;
    }
  }

  async getMemory(input: GetMemoryInput): Promise<GetMemoryResult> {
    const targetId = input.id !== undefined ? resolveExplicitId(input.id) : undefined;
    const targetLogicalKey = input.logical_key?.trim() || undefined;
    if (!targetId && !targetLogicalKey) {
      throw new Error("get_memory requires either 'id' or 'logical_key'");
    }
    const colName = this.colName(input.collection);
    const nowSec = Math.floor(Date.now() / 1000);
    const filterNs = input.namespace?.trim() || undefined;

    if (targetId) {
      try {
        const raw = await this.client.get(colName, targetId);
        if (!raw) {
          return { found: false, collection: colName, mode: "cloud", memory: null };
        }
        const rec = toMemoryRecord(raw);
        if (isRecordExpired(rec.metadata, nowSec)) {
          return { found: false, collection: colName, mode: "cloud", memory: null };
        }
        if (filterNs !== undefined && rec.namespace !== filterNs) {
          return { found: false, collection: colName, mode: "cloud", memory: null };
        }
        return { found: true, collection: colName, mode: "cloud", memory: rec };
      } catch (err) {
        if (isHttp404(err)) {
          return { found: false, collection: colName, mode: "cloud", memory: null };
        }
        throw err;
      }
    }

    let best: MemoryRecord | null = null;
    let bestTs = -Infinity;
    let scanOffset = 0;
    const pageSize = MAX_LIST_LIMIT;
    try {
      while (scanOffset < MAX_LOGICAL_KEY_SCAN) {
        const res = await this.client.listDocuments(colName, {
          limit: pageSize,
          offset: scanOffset,
          ...(filterNs !== undefined ? { namespace: filterNs } : {}),
        });
        const docs = res.documents ?? [];
        if (docs.length === 0) break;
        for (const d of docs) {
          const rec = toMemoryRecord(
            d as { id: string; text?: string; metadata?: unknown; namespace?: string | null }
          );
          if (isRecordExpired(rec.metadata, nowSec)) continue;
          if (filterNs !== undefined && rec.namespace !== filterNs) continue;
          if (rec.metadata.logical_key !== targetLogicalKey) continue;
          const ts = recordCreatedAt(rec.metadata);
          if (best === null || ts >= bestTs) {
            best = rec;
            bestTs = ts;
          }
        }
        scanOffset += docs.length;
        if (docs.length < pageSize || (typeof res.total === "number" && scanOffset >= res.total)) {
          break;
        }
      }
      return { found: best !== null, collection: colName, mode: "cloud", memory: best };
    } catch (err) {
      if (isHttp404(err)) {
        return { found: false, collection: colName, mode: "cloud", memory: null };
      }
      throw err;
    }
  }

  async recall(input: RecallInput): Promise<RecallResult> {
    const colName = this.colName(input.collection);
    const colDim = await this.getExistingDimension(colName);
    if (colDim === null) {
      return {
        count: 0,
        collection: colName,
        mode: "cloud",
        embedding_provider: this.embedder.provider,
        results: [],
      };
    }

    const vector = await this.embedder.embed(input.query, colDim);
    const { denseWeight, bm25Weight } = buildQueryWeights(this.embedder);
    const timeDecay = buildTimeDecayOption(input.recency_half_life_days);

    try {
      const hits = await this.client.query(colName, {
        vector,
        text: input.query,
        topK: input.top_k ?? 5,
        hybrid: true,
        denseWeight,
        bm25Weight,
        filter: input.filter,
        timeDecay,
      });

      return {
        count: hits.length,
        collection: colName,
        mode: "cloud",
        embedding_provider: this.embedder.provider,
        results: hits.map((h) => ({
          id: h.id,
          score: h.score,
          text: h.text,
          dense_score: h.denseScore,
          bm25_score: h.bm25Score,
          metadata: (h.metadata as Record<string, unknown>) ?? {},
        })),
      };
    } catch (err) {
      if (isHttp404(err)) {
        this.dimCache.delete(colName);
        return {
          count: 0,
          collection: colName,
          mode: "cloud",
          embedding_provider: this.embedder.provider,
          results: [],
        };
      }
      throw err;
    }
  }

  async forget(input: ForgetInput): Promise<ForgetResult> {
    const colName = this.colName(input.collection);
    try {
      const res = await this.client.delete(colName, input.id);
      return {
        deleted: res.deleted,
        id: input.id,
        collection: colName,
        mode: "cloud",
      };
    } catch (err) {
      if (isHttp404(err)) {
        return {
          deleted: 0,
          id: input.id,
          collection: colName,
          mode: "cloud",
        };
      }
      throw err;
    }
  }

  async memoryStatus(collection?: string): Promise<MemoryStatusResult> {
    const colName = this.colName(collection);
    try {
      const st = (await this.client.stats(colName)) as {
        count?: number;
        dimension?: number;
        metric?: string;
      };
      const dim = typeof st?.dimension === "number" ? st.dimension : this.embedder.dimension;
      this.dimCache.set(colName, dim);
      return {
        mode: "cloud",
        collection: colName,
        exists: true,
        count: st.count ?? 0,
        dimension: dim,
        metric: st.metric ?? "cosine",
        embedding_provider: this.embedder.provider,
        sutra_url: this.config.sutraUrl,
        namespace: this.config.namespace,
        allow_correct: this.config.allowCorrect,
      };
    } catch (err) {
      if (isHttp404(err)) {
        return {
          mode: "cloud",
          collection: colName,
          exists: false,
          count: 0,
          dimension: this.embedder.dimension,
          metric: "cosine",
          embedding_provider: this.embedder.provider,
          sutra_url: this.config.sutraUrl,
          namespace: this.config.namespace,
          allow_correct: this.config.allowCorrect,
        };
      }
      throw err;
    }
  }

  async close(): Promise<void> {
    this.dimCache.clear();
  }
}

export function createMemoryStore(config: McpConfig): MemoryStore {
  const core = loadSutraCore();
  const embedder = createTextEmbedder(config.embedding);
  return config.mode === "cloud"
    ? new CloudMemoryStore(config, embedder, core)
    : new LocalMemoryStore(config, embedder, core);
}
