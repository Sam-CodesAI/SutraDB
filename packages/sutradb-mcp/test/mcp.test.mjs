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
const MONOREPO_NODE_DIR = path.resolve(PKG_ROOT, "..", "..", "bindings", "node");
const HAS_MONOREPO_NODE =
  fs.existsSync(path.join(MONOREPO_NODE_DIR, "index.js")) &&
  fs.readdirSync(MONOREPO_NODE_DIR).some((f) => f.endsWith(".node"));
if (HAS_MONOREPO_NODE && process.env.SUTRADB_USE_MONOREPO_CORE === undefined) {
  process.env.SUTRADB_USE_MONOREPO_CORE = "1";
}

function makeTempDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function createMcpStdioClient(envOverrides = {}) {
  const child = spawn(process.execPath, [CLI_PATH], {
    env: {
      PATH: process.env.PATH || "",
      HOME: process.env.HOME || os.tmpdir(),
      ...(process.env.SUTRADB_USE_MONOREPO_CORE !== undefined
        ? { SUTRADB_USE_MONOREPO_CORE: process.env.SUTRADB_USE_MONOREPO_CORE }
        : {}),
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
    assert.deepEqual(toolNames, [
      "remember",
      "recall",
      "correct",
      "forget",
      "list_memories",
      "get_memory",
      "memory_status",
    ]);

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
    assert.equal(st1Data.allow_correct, true);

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

    // Stage 2B local parity: TTL expiry hides stale session notes and correct supersedes atomically.
    const rTemp = await client.request(10, "tools/call", {
      name: "remember",
      arguments: {
        id: "mem_ephemeral",
        text: "ephemeral scratchpad token xyz123",
        ttl_secs: 0,
      },
    });
    const rTempData = JSON.parse(rTemp.result.content[0].text);
    assert.ok(typeof rTempData.expires_at === "number");

    const recTemp = await client.request(11, "tools/call", {
      name: "recall",
      arguments: { query: "ephemeral scratchpad token xyz123", top_k: 5 },
    });
    const recTempData = JSON.parse(recTemp.result.content[0].text);
    assert.ok(recTempData.results.every((h) => h.id !== "mem_ephemeral"));

    await client.request(12, "tools/call", {
      name: "remember",
      arguments: {
        id: "pref_v1",
        text: "User deployment target is staging-legacy-cluster",
        logical_key: "deploy_target",
      },
    });
    const badCorrect = await client.request(13, "tools/call", {
      name: "correct",
      arguments: { text: "missing target" },
    });
    assert.equal(badCorrect.result.isError, true);

    const cor = await client.request(14, "tools/call", {
      name: "correct",
      arguments: {
        id: "pref_v2",
        text: "User deployment target is production-edge-cluster",
        logical_key: "deploy_target",
        ttl_secs: 3600,
      },
    });
    const corData = JSON.parse(cor.result.content[0].text);
    assert.equal(corData.logical_key, "deploy_target");
    assert.ok(corData.expires_at >= nowSec + 3500);

    const recCor = await client.request(15, "tools/call", {
      name: "recall",
      arguments: { query: "User deployment target cluster", top_k: 5 },
    });
    const recCorData = JSON.parse(recCor.result.content[0].text);
    assert.ok(recCorData.results.some((h) => h.id === "pref_v2"));
    assert.ok(recCorData.results.every((h) => h.id !== "pref_v1"));

    const fg = await client.request(16, "tools/call", {
      name: "forget",
      arguments: { id: "mem_b2" },
    });
    assert.equal(JSON.parse(fg.result.content[0].text).deleted, 1);

    const st2 = await client.request(17, "tools/call", {
      name: "memory_status",
      arguments: {},
    });
    // mem_old_auth, mem_new_auth, mem_ephemeral (not yet compacted), pref_v2 => 4 non-tombstoned slots
    assert.equal(JSON.parse(st2.result.content[0].text).count, 4);

    const closed = await client.close();
    assert.equal(closed.code, 0);
    assert.equal(closed.rawStdoutLines.length, 17);

    // Restart second process against same SUTRA_DATA_DIR to verify WAL durability.
    const client2 = createMcpStdioClient({ SUTRA_DATA_DIR: dataDir });
    await client2.request(1, "initialize", { protocolVersion: "2024-11-05" });
    const stAfter = await client2.request(2, "tools/call", {
      name: "memory_status",
      arguments: {},
    });
    assert.equal(JSON.parse(stAfter.result.content[0].text).count, 4);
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
        for (const d of body.documents) {
          if (d.supersedes_id) docs.delete(d.supersedes_id);
          if (d.logical_key) {
            for (const [k, prev] of docs.entries()) {
              if (k !== d.id && prev.logical_key === d.logical_key) docs.delete(k);
            }
          }
          docs.set(d.id, d);
        }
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
        arguments: {
          id: "c1",
          text: "Cloud tenant memory",
          tags: ["cloud"],
          ttl_secs: 600,
          logical_key: "primary_pref",
        },
      },
    });
    const remPayload = JSON.parse(rem.result.content[0].text);
    assert.equal(remPayload.mode, "cloud");
    assert.equal(remPayload.collection, "t_ws_agent_memory");
    assert.equal(remPayload.logical_key, "primary_pref");
    assert.ok(typeof remPayload.expires_at === "number");

    const corCloud = await mcp.handleRawMessage({
      jsonrpc: "2.0",
      id: 2,
      method: "tools/call",
      params: {
        name: "correct",
        arguments: {
          id: "c2",
          text: "Cloud tenant corrected memory",
          supersedes_id: "c1",
          ttl_secs: 1200,
        },
      },
    });
    const corCloudPayload = JSON.parse(corCloud.result.content[0].text);
    assert.equal(corCloudPayload.superseded_id, "c1");
    assert.equal(corCloudPayload.total_count, 1);

    const upsertCalls = calls.filter((c) => c.url.endsWith("/upsert"));
    assert.equal(upsertCalls[0].body.documents[0].ttl_secs, 600);
    assert.equal(upsertCalls[0].body.documents[0].logical_key, "primary_pref");
    assert.equal(upsertCalls[1].body.documents[0].supersedes_id, "c1");
    assert.equal(upsertCalls[1].body.documents[0].ttl_secs, 1200);

    const rec = await mcp.handleRawMessage({
      jsonrpc: "2.0",
      id: 3,
      method: "tools/call",
      params: {
        name: "recall",
        arguments: { query: "tenant memory", recency_half_life_days: 14 },
      },
    });
    const recPayload = JSON.parse(rec.result.content[0].text);
    assert.equal(recPayload.results[0].id, "c2");

    const queryCall = calls.find((c) => c.url.endsWith("/query"));
    assert.equal(queryCall.body.use_ann, undefined);
    assert.equal(queryCall.body.time_decay.field, "created_at");
    assert.equal(queryCall.body.time_decay.scale_seconds, 14 * 86400);

    const fg = await mcp.handleRawMessage({
      jsonrpc: "2.0",
      id: 4,
      method: "tools/call",
      params: { name: "forget", arguments: { id: "c2" } },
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
  assert.throws(() => resolveCollectionName("bad.name", "local"), /Invalid collection name/);
  assert.throws(
    () => resolveConfig({ GEMINI_API_KEY: "gem\r\nX-Injected: 1" }),
    /control or newline/
  );
  assert.throws(
    () => resolveConfig({ OPENAI_API_KEY: "sk\x00bad" }),
    /control or newline/
  );

  assert.equal(resolveCollectionName(undefined, "cloud", "t_abc_"), "t_abc_agent_memory");
  assert.equal(resolveCollectionName("t_abc_notes", "cloud", "t_abc"), "t_abc_notes");

  assert.equal(resolveConfig({}).allowCorrect, true);
  assert.equal(resolveConfig({ SUTRA_ALLOW_CORRECT: "1" }).allowCorrect, true);
  assert.equal(resolveConfig({ SUTRA_ALLOW_CORRECT: "true" }).allowCorrect, true);
  assert.equal(resolveConfig({ SUTRA_ALLOW_CORRECT: "0" }).allowCorrect, false);
  assert.equal(resolveConfig({ SUTRA_ALLOW_CORRECT: "false" }).allowCorrect, false);
  assert.throws(() => resolveConfig({ SUTRA_ALLOW_CORRECT: "maybe" }), /SUTRA_ALLOW_CORRECT/);

  const v = deterministicFallbackEmbed("Hybrid vector search!", 384);
  assert.equal(v.length, 384);
  assert.ok(v.every((x) => Number.isFinite(x)));
  const norm = Math.sqrt(v.reduce((acc, x) => acc + x * x, 0));
  assert.ok(Math.abs(norm - 1.0) < 1e-6);
});

test("correct safety guardrails: optional reason/source audit metadata and SUTRA_ALLOW_CORRECT=0 kill-switch", async () => {
  const dataDir = makeTempDir("sutradb-mcp-guardrail-");
  try {
    // 1. Default enabled: stores optional reason + source metadata and rejects invalid source
    const client = createMcpStdioClient({ SUTRA_DATA_DIR: dataDir });
    await client.request(1, "initialize", { protocolVersion: "2024-11-05" });

    const list = await client.request(2, "tools/list", {});
    const correctTool = list.result.tools.find((t) => t.name === "correct");
    assert.match(correctTool.description, /explicitly states/i);
    assert.match(correctTool.description, /never overwrite/i);
    assert.deepEqual(correctTool.inputSchema.properties.source.enum, [
      "user_explicit",
      "agent_inferred",
    ]);

    await client.request(3, "tools/call", {
      name: "remember",
      arguments: {
        id: "rule_v1",
        text: "Default package manager is npm",
        logical_key: "pkg_mgr",
      },
    });

    const badSource = await client.request(4, "tools/call", {
      name: "correct",
      arguments: {
        text: "Default package manager is pnpm",
        logical_key: "pkg_mgr",
        source: "hallucinated",
      },
    });
    assert.equal(badSource.result.isError, true);

    const cor = await client.request(5, "tools/call", {
      name: "correct",
      arguments: {
        id: "rule_v2",
        text: "Default package manager is pnpm",
        logical_key: "pkg_mgr",
        reason: "User explicitly switched repo to pnpm",
        source: "user_explicit",
      },
    });
    assert.equal(cor.result.isError, false);

    const rec = await client.request(6, "tools/call", {
      name: "recall",
      arguments: { query: "default package manager", top_k: 5 },
    });
    const recData = JSON.parse(rec.result.content[0].text);
    const v2Hit = recData.results.find((h) => h.id === "rule_v2");
    assert.ok(v2Hit);
    assert.equal(v2Hit.metadata.reason, "User explicitly switched repo to pnpm");
    assert.equal(v2Hit.metadata.source, "user_explicit");
    assert.ok(recData.results.every((h) => h.id !== "rule_v1"));

    assert.equal((await client.close()).code, 0);

    // 2. Kill-switch enabled (SUTRA_ALLOW_CORRECT=0): refuses correct without mutating store
    const lockedClient = createMcpStdioClient({
      SUTRA_DATA_DIR: dataDir,
      SUTRA_ALLOW_CORRECT: "0",
    });
    await lockedClient.request(1, "initialize", { protocolVersion: "2024-11-05" });

    const lockedStatus = await lockedClient.request(2, "tools/call", {
      name: "memory_status",
      arguments: {},
    });
    const lockedStatusData = JSON.parse(lockedStatus.result.content[0].text);
    assert.equal(lockedStatusData.allow_correct, false);
    assert.equal(lockedStatusData.count, 1);

    const blocked = await lockedClient.request(3, "tools/call", {
      name: "correct",
      arguments: {
        id: "rule_v3",
        text: "Default package manager is yarn",
        logical_key: "pkg_mgr",
        reason: "Agent guessed yarn",
        source: "agent_inferred",
      },
    });
    assert.equal(blocked.result.isError, true);
    assert.match(blocked.result.content[0].text, /SUTRA_ALLOW_CORRECT=0/);
    assert.match(blocked.result.content[0].text, /ask the user/i);

    const blockedRememberLogical = await lockedClient.request(4, "tools/call", {
      name: "remember",
      arguments: {
        id: "rule_v4",
        text: "Bypass via logical_key",
        logical_key: "pkg_mgr",
      },
    });
    assert.equal(blockedRememberLogical.result.isError, true);
    assert.match(blockedRememberLogical.result.content[0].text, /SUTRA_ALLOW_CORRECT=0/);

    const blockedRememberSupersedes = await lockedClient.request(5, "tools/call", {
      name: "remember",
      arguments: {
        id: "rule_v5",
        text: "Bypass via supersedes_id",
        supersedes_id: "rule_v2",
      },
    });
    assert.equal(blockedRememberSupersedes.result.isError, true);
    assert.match(blockedRememberSupersedes.result.content[0].text, /SUTRA_ALLOW_CORRECT=0/);

    const afterBlocked = await lockedClient.request(6, "tools/call", {
      name: "recall",
      arguments: { query: "default package manager", top_k: 5 },
    });
    const afterData = JSON.parse(afterBlocked.result.content[0].text);
    assert.equal(afterData.results[0].id, "rule_v2");
    assert.ok(afterData.results.every((h) => !["rule_v3", "rule_v4", "rule_v5"].includes(h.id)));

    assert.equal((await lockedClient.close()).code, 0);

    // 3. Cloud store also rejects remember bypass before issuing any network request
    const lockedCloudCfg = resolveConfig({
      SUTRA_URL: "http://127.0.0.1:9",
      SUTRA_API_KEY: "sk_test_locked",
      SUTRA_ALLOW_CORRECT: "0",
    });
    const lockedCloudStore = createMemoryStore(lockedCloudCfg);
    await assert.rejects(
      () => lockedCloudStore.remember({ text: "bypass cloud logical", logical_key: "pkg_mgr" }),
      /SUTRA_ALLOW_CORRECT=0/
    );
    await assert.rejects(
      () => lockedCloudStore.remember({ text: "bypass cloud supersede", supersedes_id: "rule_v2" }),
      /SUTRA_ALLOW_CORRECT=0/
    );
    await lockedCloudStore.close();
  } finally {
    fs.rmSync(dataDir, { recursive: true, force: true });
  }
});

test("list_memories, get_memory, whitespace id rejection, remember({id}) kill-switch, and -32602 invalid params", async () => {
  const dataDir = makeTempDir("sutradb-mcp-v030-");
  try {
    const cfg = resolveConfig({ SUTRA_DATA_DIR: dataDir });
    const store = createMemoryStore(cfg);
    const mcp = new SutraMcpServer(store);

    // 1. Invalid tools/call params object returns JSON-RPC -32602 instead of -32603.
    const badParams = await mcp.handleRawMessage({
      jsonrpc: "2.0",
      id: 100,
      method: "tools/call",
      params: ["not", "an", "object"],
    });
    assert.equal(badParams.error.code, -32602);

    // 2. Whitespace-only id is rejected instead of silently generating a UUID.
    const wsId = await mcp.handleRawMessage({
      jsonrpc: "2.0",
      id: 101,
      method: "tools/call",
      params: { name: "remember", arguments: { id: "   ", text: "bad id memory" } },
    });
    assert.equal(wsId.result.isError, true);
    assert.match(wsId.result.content[0].text, /id must be a non-empty string/i);
    await assert.rejects(
      () => store.remember({ id: "\t  ", text: "bad id direct" }),
      /id must be a non-empty string/
    );

    // 3. Store active + expired + logical_key memories.
    await store.remember({
      id: "m1",
      text: "First active memory",
      metadata: { category: "note" },
    });
    await store.remember({
      id: "m2",
      text: "Second active memory",
      metadata: { logical_key: "slot_alpha" },
    });
    await store.remember({
      id: "m3",
      text: "Third active memory",
      metadata: { category: "note" },
    });
    await store.remember({
      id: "m_exp",
      text: "Expired memory should stay hidden",
      ttl_secs: 0,
    });

    // 4. list_memories excludes expired docs and respects limit/offset.
    const list1 = await mcp.handleRawMessage({
      jsonrpc: "2.0",
      id: 102,
      method: "tools/call",
      params: { name: "list_memories", arguments: { limit: 2, offset: 0 } },
    });
    const list1Data = JSON.parse(list1.result.content[0].text);
    assert.equal(list1Data.total, 3);
    assert.equal(list1Data.count, 2);
    assert.ok(list1Data.memories.every((m) => m.id !== "m_exp"));

    const list2 = await mcp.handleRawMessage({
      jsonrpc: "2.0",
      id: 103,
      method: "tools/call",
      params: { name: "list_memories", arguments: { limit: 2, offset: 2 } },
    });
    const list2Data = JSON.parse(list2.result.content[0].text);
    assert.equal(list2Data.total, 3);
    assert.equal(list2Data.count, 1);

    // 5. get_memory works by id, by logical_key, and reports found=false for missing/expired.
    const byId = await mcp.handleRawMessage({
      jsonrpc: "2.0",
      id: 104,
      method: "tools/call",
      params: { name: "get_memory", arguments: { id: "m1" } },
    });
    const byIdData = JSON.parse(byId.result.content[0].text);
    assert.equal(byIdData.found, true);
    assert.equal(byIdData.memory.text, "First active memory");

    const byLk = await mcp.handleRawMessage({
      jsonrpc: "2.0",
      id: 105,
      method: "tools/call",
      params: { name: "get_memory", arguments: { logical_key: "slot_alpha" } },
    });
    const byLkData = JSON.parse(byLk.result.content[0].text);
    assert.equal(byLkData.found, true);
    assert.equal(byLkData.memory.id, "m2");

    const missing = await mcp.handleRawMessage({
      jsonrpc: "2.0",
      id: 106,
      method: "tools/call",
      params: { name: "get_memory", arguments: { id: "m_exp" } },
    });
    assert.equal(JSON.parse(missing.result.content[0].text).found, false);

    await store.close();

    // 6. SUTRA_ALLOW_CORRECT=0 blocks remember({ id: "<existing_id>" }) while allowing new IDs.
    const lockedStore = createMemoryStore(
      resolveConfig({ SUTRA_DATA_DIR: dataDir, SUTRA_ALLOW_CORRECT: "0" })
    );
    await assert.rejects(
      () => lockedStore.remember({ id: "m1", text: "Overwrite attempt via id" }),
      /SUTRA_ALLOW_CORRECT=0/
    );
    const createdNew = await lockedStore.remember({ id: "m_brand_new", text: "New ID allowed" });
    assert.equal(createdNew.stored, true);
    assert.equal((await lockedStore.getMemory({ id: "m1" })).memory.text, "First active memory");
    await lockedStore.close();

    // 7. Cloud store also blocks remember({ id: "<existing_id>" }) when SUTRA_ALLOW_CORRECT=0.
    const cloudDocs = new Map([
      ["c_existing", { id: "c_existing", text: "Original cloud doc", metadata: {}, namespace: null }],
    ]);
    const cloudServer = http.createServer((req, res) => {
      if (req.method === "GET" && req.url === "/collections/agent_memory/stats") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ name: "agent_memory", dimension: 384, metric: "cosine", count: cloudDocs.size }));
        return;
      }
      if (req.method === "GET" && req.url === "/collections/agent_memory/documents/c_existing") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify(cloudDocs.get("c_existing")));
        return;
      }
      if (req.method === "GET" && req.url.startsWith("/collections/agent_memory/documents?")) {
        const docsArr = Array.from(cloudDocs.values());
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ total: docsArr.length, limit: 20, offset: 0, documents: docsArr }));
        return;
      }
      res.writeHead(500);
      res.end(JSON.stringify({ error: "unexpected request" }));
    });
    await new Promise((resolve) => cloudServer.listen(0, "127.0.0.1", resolve));
    const port = cloudServer.address().port;
    try {
      const cloudStore = createMemoryStore(
        resolveConfig({
          SUTRA_URL: `http://127.0.0.1:${port}`,
          SUTRA_API_KEY: "sk_test_cloud_v030",
          SUTRA_ALLOW_CORRECT: "0",
        })
      );
      await assert.rejects(
        () => cloudStore.remember({ id: "c_existing", text: "Overwrite cloud doc" }),
        /SUTRA_ALLOW_CORRECT=0/
      );
      const clist = await cloudStore.listMemories({ limit: 10, offset: 0 });
      assert.equal(clist.count, 1);
      assert.equal(clist.memories[0].id, "c_existing");
      const cget = await cloudStore.getMemory({ id: "c_existing" });
      assert.equal(cget.found, true);
      assert.equal(cget.memory.text, "Original cloud doc");
      await cloudStore.close();
    } finally {
      await new Promise((resolve) => cloudServer.close(resolve));
    }
  } finally {
    fs.rmSync(dataDir, { recursive: true, force: true });
  }
});
