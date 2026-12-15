import * as crypto from "crypto";
import * as fs from "fs";
import * as path from "path";
import type { Collection, SutraClient, SutraDB } from "sutradb-core";
import { McpConfig, StorageMode, resolveCollectionName } from "./config";
import { TextEmbedder, createTextEmbedder } from "./embeddings";

type SutraCoreModule = typeof import("sutradb-core");

function loadSutraCore(): SutraCoreModule {
  try {
    return require("sutradb-core") as SutraCoreModule;
  } catch (err) {
    // Allow running straight from packages/sutradb-mcp/dist during monorepo dev.
    const repoNodeBinding = path.resolve(__dirname, "..", "..", "..", "bindings", "node");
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
}

export interface RememberResult {
  stored: true;
  id: string;
  collection: string;
  mode: StorageMode;
  embedding_provider: string;
  dimension: number;
  created_at: number;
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
}

export interface MemoryStore {
  remember(input: RememberInput): Promise<RememberResult>;
  recall(input: RecallInput): Promise<RecallResult>;
  forget(input: ForgetInput): Promise<ForgetResult>;
  memoryStatus(collection?: string): Promise<MemoryStatusResult>;
  close(): Promise<void>;
}

function buildStoredMetadata(
  input: RememberInput
): { metadata: Record<string, unknown>; createdAt: number } {
  const base: Record<string, unknown> = input.metadata ? { ...input.metadata } : {};
  if (input.tags !== undefined) {
    base.tags = input.tags;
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
    const colName = this.colName(input.collection);
    const col = this.db.getOrCreateCollection(colName, this.embedder.dimension, {
      metric: "cosine",
      enableWal: true,
    });
    const stats = col.stats() as { dimension?: number };
    const colDim = typeof stats?.dimension === "number" ? stats.dimension : this.embedder.dimension;
    const vector = await this.embedder.embed(input.text, colDim);
    const id = input.id?.trim() || crypto.randomUUID();
    const { metadata, createdAt } = buildStoredMetadata(input);

    const totalCount = col.upsert([
      {
        id,
        vector,
        text: input.text,
        metadata,
      },
    ]);
    col.flushWal();

    return {
      stored: true,
      id,
      collection: colName,
      mode: "local",
      embedding_provider: this.embedder.provider,
      dimension: colDim,
      created_at: createdAt,
      total_count: totalCount,
    };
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
    const colName = this.colName(input.collection);
    const colDim = await this.ensureCollection(colName);
    const vector = await this.embedder.embed(input.text, colDim);
    const id = input.id?.trim() || crypto.randomUUID();
    const { metadata, createdAt } = buildStoredMetadata(input);

    const res = await this.client.upsert(colName, [
      {
        id,
        vector,
        text: input.text,
        metadata,
      },
    ]);

    return {
      stored: true,
      id,
      collection: colName,
      mode: "cloud",
      embedding_provider: this.embedder.provider,
      dimension: colDim,
      created_at: createdAt,
      total_count: res.total_count,
    };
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
