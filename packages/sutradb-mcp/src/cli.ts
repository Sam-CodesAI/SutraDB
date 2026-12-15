#!/usr/bin/env node

// Reserve stdout exclusively for MCP JSON-RPC 2.0 frames.
console.log = (...args: unknown[]) => {
  console.error(...args);
};

import { resolveConfig, stderrLog } from "./config";
import { JsonRpcResponse, SutraMcpServer } from "./server";
import { createMemoryStore, MemoryStore } from "./store";

function writeJsonRpc(msg: JsonRpcResponse): void {
  process.stdout.write(`${JSON.stringify(msg)}\n`);
}

async function main(): Promise<void> {
  const config = resolveConfig(process.env);
  const store: MemoryStore = createMemoryStore(config);
  const server = new SutraMcpServer(store);

  stderrLog(
    config.debug,
    `started mode=${config.mode} embedder=${config.embedding.provider} defaultCollection=${config.defaultCollection}`
  );

  let buffer = "";
  let queue: Promise<void> = Promise.resolve();
  let shuttingDown = false;

  const shutdown = async (signal?: string): Promise<void> => {
    if (shuttingDown) return;
    shuttingDown = true;
    stderrLog(config.debug, `shutting down (${signal ?? "stdin-eof"})`);
    try {
      await queue;
    } catch {
      // Queue task errors are surfaced via JSON-RPC responses.
    }
    try {
      await store.close();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      process.stderr.write(`[sutradb-mcp] Error closing store: ${msg}\n`);
    }
    process.exit(0);
  };

  process.on("SIGINT", () => {
    void shutdown("SIGINT");
  });
  process.on("SIGTERM", () => {
    void shutdown("SIGTERM");
  });

  const enqueueLine = (rawLine: string): void => {
    const trimmed = rawLine.trim();
    if (!trimmed) return;

    queue = queue.then(async () => {
      let parsed: unknown;
      try {
        parsed = JSON.parse(trimmed);
      } catch {
        writeJsonRpc({
          jsonrpc: "2.0",
          id: null,
          error: { code: -32700, message: "Parse error: invalid JSON" },
        });
        return;
      }

      const response = await server.handleRawMessage(parsed);
      if (response !== null) {
        writeJsonRpc(response);
      }
    });
  };

  process.stdin.setEncoding("utf8");
  process.stdin.on("data", (chunk: string) => {
    buffer += chunk;
    let newlineIdx = buffer.indexOf("\n");
    while (newlineIdx !== -1) {
      const line = buffer.slice(0, newlineIdx);
      buffer = buffer.slice(newlineIdx + 1);
      enqueueLine(line);
      newlineIdx = buffer.indexOf("\n");
    }
  });

  process.stdin.on("end", () => {
    if (buffer.trim().length > 0) {
      enqueueLine(buffer);
      buffer = "";
    }
    void shutdown("stdin-end");
  });
}

main().catch((err) => {
  const msg = err instanceof Error ? err.message : String(err);
  process.stderr.write(`[sutradb-mcp] Fatal startup error: ${msg}\n`);
  process.exit(1);
});
