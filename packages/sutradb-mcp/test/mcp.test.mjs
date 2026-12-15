import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

import {
  SutraMcpServer,
  createMemoryStore,
  deterministicFallbackEmbed,
  resolveCollectionName,
  resolveConfig,
} from "../dist/index.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PKG_ROOT = path.resolve(__dirname, "..");
const CLI_PATH = path.join(PKG_ROOT, "dist", "cli.js");

function makeTempDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function createMcpStdioClient(envOverrides = {}) {
  const child = spawn(process.execPath, [CLI_PATH], {
    env: {
      PATH: process.env.PATH || "",
      HOME: process.env.HOME || os.tmpdir(),
      ...envOverrides,
    },
    stdio: ["pipe", "pipe", "pipe"],
  });

  const stderrChunks = [];
  const rawStdoutLines = [];
  const pending = new Map();
  let stdoutBuffer = "";

  child.stderr.setEncoding("utf8");
  child.stderr.on("data", (chunk) => stderrChunks.push(chunk));

  child.stdout.setEncoding("utf8");
  child.stdout.on("data", (chunk) => {
    stdoutBuffer += chunk;
    let idx = stdoutBuffer.indexOf("\n");
    while (idx !== -1) {
      const line = stdoutBuffer.slice(0, idx).trim();
      stdoutBuffer = stdoutBuffer.slice(idx + 1);
      if (line.length > 0) {
        rawStdoutLines.push(line);
        const parsed = JSON.parse(line);
        assert.equal(parsed.jsonrpc, "2.0");
        const entry = pending.get(parsed.id);
        if (entry) {
          pending.delete(parsed.id);
          entry.resolve(parsed);
        }
      }
      idx = stdoutBuffer.indexOf("\n");
    }
  });

  const exitPromise = new Promise((resolve, reject) => {
    child.on("error", reject);
    child.on("close", (code, signal) => resolve({ code, signal }));
  });

  function send(msg) {
    child.stdin.write(`${JSON.stringify(msg)}\n`);
  }

  function request(id, method, params) {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        pending.delete(id);
        reject(new Error(`Timeout waiting for RPC id=${id} method=${method}`));
      }, 15_000);
      pending.set(id, {
        resolve: (val) => {
          clearTimeout(timer);
          resolve(val);
        },
      });
      send({ jsonrpc: "2.0", id, method, params });
    });
  }

  async function close() {
    child.stdin.end();
    const status = await exitPromise;
    assert.equal(stdoutBuffer.trim(), "");
    return {
      ...status,
      rawStdoutLines,
      stderr: stderrChunks.join(""),
    };
  }

  return { send, request, close, rawStdoutLines };
}

test("stdio JSON-RPC smoke lifecycle: initialize -> tools/list -> remember -> recall -> forget -> memory_status + restart durability", async () => {
  const dataDir = makeTempDir("sutradb-mcp-smoke-");
  try {
    const nowSec = Math.floor(Date.now() / 1000);
    const client = createMcpStdioClient({ SUTRA_DATA_DIR: dataDir });

    const init = await client.request(1, "initialize", {
      protocolVersion: "2024-11-05",
      capabilities: {},
      clientInfo: { name: "smoke-harness", version: "1.0.0" },
    });
    assert.equal(init.result.protocolVersion, "2024-11-05");
    assert.equal(init.result.serverInfo.name, "sutradb-mcp");
    assert.ok(init.result.capabilities.tools);

    // Notification must not emit a response.
    client.send({ jsonrpc: "2.0", method: "notifications/initialized" });
    const ping = await client.request(2, "ping", {});
    assert.deepEqual(ping.result, {});

    const list = await client.request(3, "tools/list", {});
    const toolNames = list.result.tools.map((t) => t.name);
    assert.deepEqual(toolNames, ["remember", "recall", "forget", "memory_status"]);

    const r1 = await client.request(4, "tools/call", {
      name: "remember",
      arguments: {
        id: "mem_old_auth",
        text: "API authentication checks SHA-256 key hashes in AuthRegistry",
        tags: ["auth", "legacy"],
        metadata: { component: "auth", created_at: nowSec - 60 * 86400 },
      },
    });
    const r1Data = JSON.parse(r1.result.content[0].text);
    assert.equal(r1Data.stored, true);
    assert.equal(r1Data.mode, "local");
    assert.equal(r1Data.collection, "agent_memory");
    assert.equal(r1Data.embedding_provider, "fallback");
    assert.equal(r1Data.dimension, 384);

    const r2 = await client.request(5, "tools/call", {
      name: "remember",
      arguments: {
        id: "mem_new_auth",
        text: "API authentication enforces Bearer headers and tenant isolation",
        tags: ["auth", "recent"],
        metadata: { component: "auth" },
      },
    });
    const r2Data = JSON.parse(r2.result.content[0].text);
    assert.equal(r2Data.total_count, 2);
    assert.ok(typeof r2Data.created_at === "number" && r2Data.created_at >= nowSec - 5);

    const r3 = await client.request(6, "tools/call", {
      name: "remember",
      arguments: {
        id: "mem_b2",
        text: "Backblaze B2 omits conditional PutObject headers to avoid HTTP 501",
        tags: ["storage", "b2"],
        metadata: { component: "r2" },
      },
    });
    assert.equal(JSON.parse(r3.result.content[0].text).total_count, 3);

    const st1 = await client.request(7, "tools/call", {
      name: "memory_status",
      arguments: {},
    });
    const st1Data = JSON.parse(st1.result.content[0].text);
    assert.equal(st1Data.mode, "local");
    assert.equal(st1Data.exists, true);
    assert.equal(st1Data.count, 3);

    const recB2 = await client.request(8, "tools/call", {
      name: "recall",
      arguments: {
        query: "Backblaze B2 conditional PutObject",
        top_k: 2,
      },
    });
    const recB2Data = JSON.parse(recB2.result.content[0].text);
    assert.equal(recB2Data.results[0].id, "mem_b2");

    // Time-decay recall ranks recent auth memory above 60-day-old auth memory.
    const recAuth = await client.request(9, "tools/call", {
      name: "recall",
      arguments: {
        query: "API authentication",
        top_k: 2,
        filter: { component: "auth" },
        recency_half_life_days: 7,
      },
    });
    const recAuthData = JSON.parse(recAuth.result.content[0].text);
    assert.equal(recAuthData.count, 2);
    assert.equal(recAuthData.results[0].id, "mem_new_auth");
    assert.equal(recAuthData.results[1].id, "mem_old_auth");

    const fg = await client.request(10, "tools/call", {
      name: "forget",
      arguments: { id: "mem_b2" },
    });
    assert.equal(JSON.parse(fg.result.content[0].text).deleted, 1);

    const st2 = await client.request(11, "tools/call", {
      name: "memory_status",
      arguments: {},
    });
    assert.equal(JSON.parse(st2.result.content[0].text).count, 2);

    const closed = await client.close();
    assert.equal(closed.code, 0);
    assert.equal(closed.rawStdoutLines.length, 11);

    // Restart second process against same SUTRA_DATA_DIR to verify WAL durability.
    const client2 = createMcpStdioClient({ SUTRA_DATA_DIR: dataDir });
    await client2.request(1, "initialize", { protocolVersion: "2024-11-05" });
    const stAfter = await client2.request(2, "tools/call", {
      name: "memory_status",
      arguments: {},
    });
    assert.equal(JSON.parse(stAfter.result.content[0].text).count, 2);
    const closed2 = await client2.close();
    assert.equal(closed2.code, 0);
  } finally {
    fs.rmSync(dataDir, { recursive: true, force: true });
  }
});

test("cloud mode parity with SUTRA_NAMESPACE prefixing, time_decay payload, and Bearer-only auth", async () => {
  const calls = [];
  let created = false;
  const docs = new Map();

  const server = http.createServer((req, res) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      const rawBody = Buffer.concat(chunks).toString("utf8");
      const body = rawBody ? JSON.parse(rawBody) : null;
      assert.equal(req.headers.authorization, "Bearer sk_test_cloud_secret");
      assert.equal(req.headers["x-api-key"], undefined);
      calls.push({ method: req.method, url: req.url, body });

      if (req.method === "GET" && req.url === "/collections/t_ws_agent_memory/stats") {
        if (!created) {
          res.writeHead(404, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ detail: "Not found" }));
          return;
        }
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            name: "t_ws_agent_memory",
            dimension: 384,
            metric: "cosine",
            count: docs.size,
          })
        );
        return;
      }

      if (req.method === "POST" && req.url === "/collections") {
        created = true;
        res.writeHead(201, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ message: "Collection created", stats: { dimension: body.dimension } }));
        return;
      }

      if (req.method === "POST" && req.url === "/collections/t_ws_agent_memory/upsert") {
        for (const d of body.documents) docs.set(d.id, d);
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ upserted: body.documents.length, total_count: docs.size }));
        return;
      }

      if (req.method === "POST" && req.url === "/collections/t_ws_agent_memory/query") {
        const hit = Array.from(docs.values())[0];
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            count: hit ? 1 : 0,
            results: hit
              ? [
                  {
                    id: hit.id,
                    score: 0.99,
                    text: hit.text,
                    dense_score: 0.5,
                    bm25_score: 1.2,
                    metadata: hit.metadata,
                  },
                ]
              : [],
          })
        );
        return;
      }

      if (req.method === "DELETE" && req.url === "/collections/t_ws_agent_memory/documents") {
        let deleted = 0;
        for (const id of body.ids) {
          if (docs.delete(id)) deleted += 1;
        }
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ deleted, message: "ok" }));
        return;
      }

      res.writeHead(404);
      res.end();
    });
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  const baseUrl = `http://127.0.0.1:${addr.port}`;

  try {
    const cfg = resolveConfig({
      SUTRA_URL: baseUrl,
      SUTRA_API_KEY: "sk_test_cloud_secret",
      SUTRA_NAMESPACE: "t_ws",
    });
    assert.equal(cfg.mode, "cloud");

    const store = createMemoryStore(cfg);
    const mcp = new SutraMcpServer(store);

    const rem = await mcp.handleRawMessage({
      jsonrpc: "2.0",
      id: 1,
      method: "tools/call",
      params: {
        name: "remember",
        arguments: { id: "c1", text: "Cloud tenant memory", tags: ["cloud"] },
      },
    });
    const remPayload = JSON.parse(rem.result.content[0].text);
    assert.equal(remPayload.mode, "cloud");
    assert.equal(remPayload.collection, "t_ws_agent_memory");

    const rec = await mcp.handleRawMessage({
      jsonrpc: "2.0",
      id: 2,
      method: "tools/call",
      params: {
        name: "recall",
        arguments: { query: "tenant memory", recency_half_life_days: 14 },
      },
    });
    const recPayload = JSON.parse(rec.result.content[0].text);
    assert.equal(recPayload.results[0].id, "c1");

    const queryCall = calls.find((c) => c.url.endsWith("/query"));
    assert.equal(queryCall.body.use_ann, undefined);
    assert.equal(queryCall.body.time_decay.field, "created_at");
    assert.equal(queryCall.body.time_decay.scale_seconds, 14 * 86400);

    const fg = await mcp.handleRawMessage({
      jsonrpc: "2.0",
      id: 3,
      method: "tools/call",
      params: { name: "forget", arguments: { id: "c1" } },
    });
    assert.equal(JSON.parse(fg.result.content[0].text).deleted, 1);

    await store.close();
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
});

test("config validation, SSRF blocks, and deterministic fallback vector invariants", () => {
  assert.throws(() => resolveConfig({ SUTRA_URL: "https://sutradb.onrender.com" }), /both/);
  assert.throws(() => resolveConfig({ SUTRA_API_KEY: "sk_only" }), /both/);
  assert.throws(
    () => resolveConfig({ SUTRA_URL: "http://169.254.169.254", SUTRA_API_KEY: "sk_test" }),
    /Blocked/
  );
  assert.throws(() => resolveCollectionName("../secret", "local"), /disallowed/);

  assert.equal(resolveCollectionName(undefined, "cloud", "t_abc_"), "t_abc_agent_memory");
  assert.equal(resolveCollectionName("t_abc_notes", "cloud", "t_abc"), "t_abc_notes");

  const v = deterministicFallbackEmbed("Hybrid vector search!", 384);
  assert.equal(v.length, 384);
  assert.ok(v.every((x) => Number.isFinite(x)));
  const norm = Math.sqrt(v.reduce((acc, x) => acc + x * x, 0));
  assert.ok(Math.abs(norm - 1.0) < 1e-6);
});
