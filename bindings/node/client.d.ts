import type {
  CreateCollectionOptions,
  HnswOptions,
  QueryOptions,
  SearchResult,
  TrainPqOptions,
} from "./native.js";

export type RemoteVector = Float32Array | Array<number>;

export interface RemoteDocumentInput {
  id?: string;
  vector?: RemoteVector;
  text?: string;
  metadata?: Record<string, any>;
  namespace?: string;
  sparseVector?: Record<string, number>;
  colbertTokens?: Array<Array<number>>;
  ttlSecs?: number;
  supersedesId?: string;
  logicalKey?: string;
}

export interface RemoteDocumentRecord {
  id: string;
  text: string;
  namespace?: string;
  metadata: Record<string, any>;
  vector?: RemoteVector;
  sparseVector?: Record<string, number>;
  colbertTokens?: Array<Array<number>>;
}

export interface SutraClientOptions {
  baseUrl?: string;
  apiKey?: string;
  timeoutMs?: number;
  headers?: Record<string, string>;
  fetch?: typeof globalThis.fetch;
}

export interface RemoteQueryOptions extends QueryOptions {
  vector?: RemoteVector;
}

export declare class SutraClientError extends Error {
  status?: number;
  body?: unknown;
  constructor(message: string, status?: number, body?: unknown);
}

export declare class SutraClient {
  baseUrl: string;
  apiKey?: string;
  timeoutMs: number;
  constructor(optionsOrUrl?: string | SutraClientOptions);
  health(): Promise<{
    status: string;
  }>;
  listCollections(): Promise<Array<Record<string, any>>>;
  createCollection(
    name: string,
    dimension?: number,
    options?: Pick<CreateCollectionOptions, "metric" | "enableWal">
  ): Promise<Record<string, any>>;
  dropCollection(name: string): Promise<{ message: string }>;
  stats(collection: string): Promise<Record<string, any>>;
  insert(
    collection: string,
    documents: Array<RemoteDocumentInput>
  ): Promise<{ inserted: number; total_count: number }>;
  upsert(
    collection: string,
    documents: Array<RemoteDocumentInput>,
    options?: { ttlSecs?: number }
  ): Promise<{ upserted: number; total_count: number }>;
  get(
    collection: string,
    docId: string,
    options?: { namespace?: string }
  ): Promise<RemoteDocumentRecord | null>;
  listDocuments(
    collection: string,
    options?: { limit?: number; offset?: number; namespace?: string }
  ): Promise<{
    total: number;
    limit: number;
    offset: number;
    documents: Array<Record<string, any>>;
  }>;
  updateMetadata(
    collection: string,
    docId: string,
    metadata: Record<string, any>
  ): Promise<{ updated: boolean; message: string }>;
  delete(
    collection: string,
    ids: string | Array<string>,
    options?: { namespace?: string }
  ): Promise<{ deleted: number; message: string }>;
  query(collection: string, options: RemoteQueryOptions): Promise<Array<SearchResult>>;
  buildHnsw(
    collection: string,
    options?: HnswOptions
  ): Promise<Record<string, any>>;
  enableBq(collection: string): Promise<Record<string, any>>;
  enableSq8(collection: string): Promise<Record<string, any>>;
  trainPq(
    collection: string,
    options?: TrainPqOptions
  ): Promise<Record<string, any>>;
  enablePq(collection: string): Promise<Record<string, any>>;
  compact(collection: string): Promise<Record<string, any>>;
  save(collection: string): Promise<Record<string, any>>;
}

export default SutraClient;
