export * from "./native.js";
export * from "./client.js";
export * from "./embeddings.js";
export { SutraDB as default } from "./native.js";

declare module "./native.js" {
  interface Collection {
    [Symbol.dispose](): void;
  }
  interface SutraDB {
    [Symbol.dispose](): void;
  }
}
