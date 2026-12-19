export type EmbedderProvider = "auto" | "gemini" | "openai" | "local";
export type ResolvedEmbedderProvider = "gemini" | "openai" | "local";

export interface CreateEmbedderOptions {
  provider?: EmbedderProvider;
  apiKey?: string;
  model?: string;
  dimension?: number;
  baseUrl?: string;
  timeoutMs?: number;
  fetch?: typeof globalThis.fetch;
}

export interface Embedder {
  readonly provider: ResolvedEmbedderProvider;
  readonly model: string;
  readonly dimension: number;
  embed(text: string): Promise<Array<number>>;
  embedBatch(texts: Array<string>): Promise<Array<Array<number>>>;
}

export declare function l2Normalize(vec: Array<number>): Array<number>;

export declare function deterministicLocalEmbed(text: string, dimension?: number): Array<number>;

export declare function createEmbedder(options?: CreateEmbedderOptions): Embedder;
