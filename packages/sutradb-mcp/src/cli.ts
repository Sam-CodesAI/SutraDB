#!/usr/bin/env node

// Reserve stdout exclusively for MCP JSON-RPC 2.0 frames.
console.log = (...args: unknown[]) => {
  console.error(...args);
};
console.info = (...args: unknown[]) => {
  console.error(...args);
};
console.debug = (...args: unknown[]) => {
  console.error(...args);
};

import { resolveConfig, stderrLog } from "./config";
import { JsonRpcResponse, SutraMcpServer } from "./server";
import { createMemoryStore, MemoryStore } from "./store";

const MAX_STDIN_BUFFER_BYTES = 16 * 1024 * 1024;
let stdoutBroken = false;

function writeJsonRpc(msg: JsonRpcResponse): void {
  if (stdoutBroken || process.stdout.destroyed) return;
  try {
    process.stdout.write(`${JSON.stringify(msg)}\n`);
  } catch (err) {
    const code = (err as NodeJS.ErrnoException | null)?.code;
    if (code === "EPIPE" || code === "ERR_STREAM_DESTROYED") {
      stdoutBroken = true;
      return;
    }
    const detail = err instanceof Error ? err.message : String(err);
    process.stderr.write(`[sutradb-mcp] Error writing stdout: ${detail}\n`);
  }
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
  let bufferBytes = 0;
  let discardingOversizedLine = false;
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

  process.stdout.on("error", (err: NodeJS.ErrnoException) => {
    if (err.code === "EPIPE" || err.code === "ERR_STREAM_DESTROYED") {
      stdoutBroken = true;
      void shutdown("stdout-epipe");
      return;
    }
    process.stderr.write(`[sutradb-mcp] stdout error: ${err.message}\n`);
  });

  const enqueueLine = (rawLine: string): void => {
    const trimmed = rawLine.trim();
    if (!trimmed) return;

    queue = queue
      .then(async () => {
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
      })
      .catch((err: unknown) => {
        const msg = err instanceof Error ? err.message : String(err);
        process.stderr.write(`[sutradb-mcp] Request handling error: ${msg}\n`);
        writeJsonRpc({
          jsonrpc: "2.0",
          id: null,
          error: { code: -32603, message: "Internal error" },
        });
      });
  };

  process.stdin.setEncoding("utf8");
  process.stdin.on("data", (chunk: string) => {
    let remaining = chunk;
    while (remaining.length > 0) {
      if (discardingOversizedLine) {
        const nl = remaining.indexOf("\n");
        if (nl === -1) {
          return;
        }
        discardingOversizedLine = false;
        remaining = remaining.slice(nl + 1);
        continue;
      }

      const nl = remaining.indexOf("\n");
      if (nl === -1) {
        const chunkBytes = Buffer.byteLength(remaining, "utf8");
        if (bufferBytes + chunkBytes > MAX_STDIN_BUFFER_BYTES) {
          buffer = "";
          bufferBytes = 0;
          discardingOversizedLine = true;
          writeJsonRpc({
            jsonrpc: "2.0",
            id: null,
            error: { code: -32600, message: "Request exceeds maximum frame size (16 MiB)" },
          });
          return;
        }
        buffer += remaining;
        bufferBytes += chunkBytes;
        return;
      }

      const segment = remaining.slice(0, nl);
      remaining = remaining.slice(nl + 1);
      const segBytes = Buffer.byteLength(segment, "utf8");
      if (bufferBytes + segBytes > MAX_STDIN_BUFFER_BYTES) {
        buffer = "";
        bufferBytes = 0;
        writeJsonRpc({
          jsonrpc: "2.0",
          id: null,
          error: { code: -32600, message: "Request exceeds maximum frame size (16 MiB)" },
        });
        continue;
      }
      const line = buffer + segment;
      buffer = "";
      bufferBytes = 0;
      enqueueLine(line);
    }
  });

  process.stdin.on("end", () => {
    if (!discardingOversizedLine && buffer.trim().length > 0) {
      enqueueLine(buffer);
      buffer = "";
      bufferBytes = 0;
    }
    void shutdown("stdin-end");
  });
}

main().catch((err) => {
  const msg = err instanceof Error ? err.message : String(err);
  process.stderr.write(`[sutradb-mcp] Fatal startup error: ${msg}\n`);
  process.exit(1);
});
