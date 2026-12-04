import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

import {
  Collection,
  SutraClient,
  SutraClientError,
  SutraDB,
  detectSimd,
} from "../index.mjs";
import { SutraClient as EdgeSutraClient } from "../client.mjs";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const NODE_ROOT = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(NODE_ROOT, "..", "..");

function makeTempDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      const port = typeof addr === "object" && addr ? addr.port : 0;
      srv.close((err) => (err ? reject(err) : resolve(port)));
    });
  });
}

async function waitForHealth(url, timeoutMs = 15000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`${url}/health`);
      if (res.ok) return;
    } catch {
      // Server still booting.
    }
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error(`Timed out waiting for sutradb-server health at ${url}`);
}

function l2Normalize(arr) {
  let normSq = 0;
  for (let i = 0; i < arr.length; i++) normSq += arr[i] * arr[i];
  const inv = 1.0 / (Math.sqrt(normSq) || 1.0);
  const out = new Float32Array(arr.length);
  for (let i = 0; i < arr.length; i++) out[i] = arr[i] * inv;
  return out;
}

function cosineDot(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

test("embedded zero-copy Float32Array insertBatch, CRUD, and SIMD capability", () => {
  const simd = detectSimd();
  assert.equal(typeof simd, "string");
  assert.ok(simd.length > 0);

  const col = new Collection("inmem_crud", 4, { metric: "cosine" });
  const vectors = new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
  ]);
  const insertedCount = col.insertBatch(
    vectors,
    ["d1", "d2", "d3"],
    ["rust vector engine", "nodejs napi zero copy", "bm25 hybrid ranking"],
    [{ env: "prod", rank: 1 }, { env: "prod", rank: 2 }, { env: "dev", rank: 3 }]
  );
  assert.equal(insertedCount, 3);
  assert.equal(col.count(), 3);

  const fetched = col.get("d2");
  assert.ok(fetched);
  assert.equal(fetched.id, "d2");
  assert.ok(fetched.vector instanceof Float32Array);
  assert.equal(fetched.vector.length, 4);
  assert.equal(fetched.metadata.env, "prod");

  assert.equal(col.updateMetadata("d2", { env: "prod", rank: 99 }), true);
  assert.equal(col.get("d2").metadata.rank, 99);

  // Upsert overwrites cleanly without inflating count.
  const upsertCount = col.upsert([
    {
      id: "d3",
      vector: new Float32Array([0.1, 0.2, 0.95, 0]),
      text: "updated bm25 ranking doc",
      metadata: { env: "prod", rank: 4 },
    },
  ]);
  assert.equal(upsertCount, 3);

  const hits = col.query({
    vector: new Float32Array([1, 0, 0, 0]),
    text: "rust engine",
    filter: { env: "prod" },
    topK: 3,
    hybrid: true,
  });
  assert.equal(hits[0].id, "d1");
  assert.ok(hits.every((h) => h.metadata.env === "prod"));

  assert.equal(col.delete("d3"), 1);
  assert.equal(col.count(), 2);
  assert.equal(col.get("d3"), null);
  assert.equal(col.compact(), 1);
  assert.equal(col.getAll(false).length, 2);
});

test("HNSW unfiltered & 1%-filtered Roaring recall plus 1-Bit BQ", () => {
  const n = 1000;
  const dim = 32;
  const col = new Collection("hnsw_roaring_bq", dim, { metric: "cosine" });

  const flat = new Float32Array(n * dim);
  const vecs = [];
  const ids = [];
  const texts = [];
  const metadatas = [];

  for (let i = 0; i < n; i++) {
    const raw = new Float32Array(dim);
    // Cluster structure across dimensions + deterministic perturbation.
    raw[i % 8] = 1.0;
    raw[(i * 7 + 3) % dim] += 0.35;
    raw[(i * 13 + 5) % dim] += 0.25;
    const unit = l2Normalize(raw);
    flat.set(unit, i * dim);
    vecs.push(unit);
    ids.push(`doc_${i}`);
    texts.push(`vector doc ${i} cluster ${i % 8}`);
    metadatas.push({ tenant_id: `tenant_${String(i % 100).padStart(2, "0")}`, idx: i });
  }

  assert.equal(col.insertBatch(flat, ids, texts, metadatas), n);
  col.buildHnsw({ m: 16, efConstruction: 100, efSearch: 64 });

  const qVec = l2Normalize(
    Float32Array.from({ length: dim }, (_, d) => (d === 0 ? 1.0 : d === 3 ? 0.35 : d === 5 ? 0.25 : 0))
  );

  // Exact ground truth (unfiltered & 1% tenant_00 subset)
  const exactUnfiltered = vecs
    .map((v, i) => ({ id: ids[i], sim: cosineDot(qVec, v) }))
    .sort((a, b) => b.sim - a.sim)
    .slice(0, 5)
    .map((x) => x.id);

  const hnswHits = col.query({
    vector: qVec,
    topK: 5,
    hybrid: false,
    useAnn: true,
  });
  const unfiltSet = new Set(hnswHits.map((h) => h.id));
  const unfiltHitsInTruth = exactUnfiltered.filter((id) => unfiltSet.has(id)).length;
  assert.ok(unfiltHitsInTruth >= 4, `Expected >=4/5 unfiltered HNSW recall, got ${unfiltHitsInTruth}/5`);

  const exactFiltered = vecs
    .map((v, i) => ({ id: ids[i], sim: cosineDot(qVec, v), tenant: metadatas[i].tenant_id }))
    .filter((x) => x.tenant === "tenant_00")
    .sort((a, b) => b.sim - a.sim)
    .slice(0, 5)
    .map((x) => x.id);

  const filteredHits = col.query({
    vector: qVec,
    filter: { tenant_id: "tenant_00" },
    topK: 5,
    hybrid: false,
    useAnn: true,
  });
  assert.deepEqual(
    filteredHits.map((h) => h.id),
    exactFiltered
  );

  col.enableBq();
  const st = col.stats();
  assert.equal(st.quantized_bq, true);
  const bqHits = col.query({
    vector: qVec,
    filter: { tenant_id: "tenant_00" },
    topK: 5,
    hybrid: false,
  });
  assert.equal(bqHits[0].id, exactFiltered[0]);
});

test("cold restart .sutra + .sutra.idx parity via SutraDB", (t) => {
  const dir = makeTempDir("sutradb-node-persist-");
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));

  const db1 = new SutraDB(dir);
  const col1 = db1.createCollection("persist_kb", 8, { metric: "cosine", enableWal: true });
  const vectors = new Float32Array([
    1, 0, 0, 0, 0, 0, 0, 0,
    0, 1, 0, 0, 0, 0, 0, 0,
    0.8, 0.6, 0, 0, 0, 0, 0, 0,
  ]);
  col1.insertBatch(
    vectors,
    ["p1", "p2", "p3"],
    ["alpha signal", "beta signal", "gamma blend"],
    [{ bucket: "a" }, { bucket: "b" }, { bucket: "a" }]
  );
  col1.buildHnsw({ m: 8, efConstruction: 32, efSearch: 16 });
  const bytesWritten = col1.save();
  assert.ok(bytesWritten > 0);
  assert.ok(fs.existsSync(path.join(dir, "persist_kb.sutra")));
  assert.ok(fs.existsSync(path.join(dir, "persist_kb.sutra.idx")));

  const expectedBefore = col1.query({
    vector: new Float32Array([0.9, 0.1, 0, 0, 0, 0, 0, 0]),
    filter: { bucket: "a" },
    topK: 2,
    hybrid: false,
    useAnn: true,
  });

  // Reopen in fresh SutraDB instance
  const db2 = new SutraDB(dir);
  assert.deepEqual(db2.listCollections(), ["persist_kb"]);
  const col2 = db2.getCollection("persist_kb");
  col2.verifyChecksum();
  assert.equal(col2.count(), 3);
  assert.equal(col2.stats().has_hnsw, true);

  const actualAfter = col2.query({
    vector: new Float32Array([0.9, 0.1, 0, 0, 0, 0, 0, 0]),
    filter: { bucket: "a" },
    topK: 2,
    hybrid: false,
    useAnn: true,
  });
  assert.deepEqual(
    actualAfter.map((r) => r.id),
    expectedBefore.map((r) => r.id)
  );

  assert.equal(db2.dropCollection("persist_kb"), true);
  assert.deepEqual(db2.listCollections(), []);
  assert.equal(fs.existsSync(path.join(dir, "persist_kb.sutra")), false);
  assert.equal(fs.existsSync(path.join(dir, "persist_kb.sutra.idx")), false);
});

test("input validation rejects NaN, Inf, wrong dims, and unsafe names", () => {
  const col = new Collection("validation_col", 4, { metric: "cosine" });

  assert.throws(
    () =>
      col.insertBatch(
        new Float32Array([1, Number.NaN, 0, 0]),
        ["bad_nan"],
        ["bad"]
      ),
    /non-finite|NaN/i
  );

  assert.throws(
    () =>
      col.insert([{ id: "bad_inf", vector: new Float32Array([1, Infinity, 0, 0]), text: "x" }]),
    /non-finite|Inf/i
  );

  assert.throws(
    () => col.insertBatch(new Float32Array([1, 0, 0]), ["bad_dim"], ["bad"]),
    /Dimension mismatch/i
  );

  assert.throws(
    () => col.insert([{ id: "bad_vec_len", vector: [1, 0], text: "short" }]),
    /Dimension mismatch/i
  );

  assert.throws(
    () => col.query({ vector: new Float32Array([1, 0]), topK: 5 }),
    /Dimension mismatch/i
  );

  assert.throws(
    () => col.query({ vector: new Float32Array([1, Number.NaN, 0, 0]), topK: 5 }),
    /non-finite/i
  );

  assert.throws(() => new Collection("../escape", 4), /Invalid collection name/i);
});

test("remote SutraClient against live sutradb-server with Bearer auth", async (t) => {
  const releaseBin = path.join(REPO_ROOT, "target", "release", "sutradb-server");
  const debugBin = path.join(REPO_ROOT, "target", "debug", "sutradb-server");
  const binPath = fs.existsSync(releaseBin) ? releaseBin : debugBin;
  assert.ok(
    fs.existsSync(binPath),
    `Expected compiled sutradb-server binary at ${releaseBin} or ${debugBin}`
  );

  const dataDir = makeTempDir("sutradb-node-server-");
  const grpcPort = await getFreePort();
  const httpPort = await getFreePort();
  const apiKey = "node-test-secret-key";

  const proc = spawn(
    binPath,
    [
      "--host",
      "127.0.0.1",
      "--port",
      String(grpcPort),
      "--http-bridge-addr",
      `127.0.0.1:${httpPort}`,
      "--data-dir",
      dataDir,
    ],
    {
      env: { ...process.env, SUTRA_API_KEY: apiKey },
      stdio: ["ignore", "pipe", "pipe"],
    }
  );

  t.after(async () => {
    if (!proc.killed) {
      proc.kill("SIGTERM");
      await new Promise((resolve) => {
        const timer = setTimeout(() => {
          proc.kill("SIGKILL");
          resolve();
        }, 3000);
        proc.once("exit", () => {
          clearTimeout(timer);
          resolve();
        });
      });
    }
    fs.rmSync(dataDir, { recursive: true, force: true });
  });

  const baseUrl = `http://127.0.0.1:${httpPort}`;
  await waitForHealth(baseUrl);

  const unauthClient = new EdgeSutraClient(baseUrl);
  await assert.rejects(
    () => unauthClient.listCollections(),
    (err) => err instanceof SutraClientError && err.status === 401
  );

  const client = new SutraClient({ baseUrl, apiKey });
  const health = await client.health();
  assert.equal(health.status, "healthy");

  await client.createCollection("node_remote", 4, { metric: "cosine", enableWal: true });
  const ins = await client.insert("node_remote", [
    {
      id: "r1",
      vector: new Float32Array([1, 0, 0, 0]),
      text: "remote node client vector",
      metadata: { source: "node" },
    },
    {
      id: "r2",
      vector: new Float32Array([0, 1, 0, 0]),
      text: "secondary remote document",
      metadata: { source: "edge" },
    },
  ]);
  assert.equal(ins.inserted, 2);

  await client.buildHnsw("node_remote", { m: 8, efConstruction: 32, efSearch: 16 });
  const hits = await client.query("node_remote", {
    vector: new Float32Array([1, 0, 0, 0]),
    filter: { source: "node" },
    topK: 2,
    useAnn: true,
  });
  assert.equal(hits.length, 1);
  assert.equal(hits[0].id, "r1");

  const doc = await client.get("node_remote", "r1");
  assert.ok(doc);
  assert.equal(doc.metadata.source, "node");
  await client.updateMetadata("node_remote", "r1", { source: "node", verified: true });
  assert.equal((await client.get("node_remote", "r1")).metadata.verified, true);

  await client.enableBq("node_remote");
  await client.save("node_remote");
  await client.delete("node_remote", "r2");
  await client.compact("node_remote");

  const stats = await client.stats("node_remote");
  assert.equal(stats.count, 1);
  assert.equal(stats.quantized_bq, true);

  await client.dropCollection("node_remote");
  assert.equal(await client.get("node_remote", "r1"), null);
});

test("Security validation: SutraClient rejects unsafe URLs/segments and insertBatch rejects blank IDs", async () => {
  assert.throws(
    () => new SutraClient({ baseUrl: "javascript:alert(1)" }),
    /Unsupported baseUrl protocol/
  );
  assert.throws(() => new SutraClient("not a url"), /Invalid SutraDB baseUrl/);

  const client = new SutraClient("http://127.0.0.1:8765");
  await assert.rejects(() => client.stats(""), /non-empty string/);
  await assert.rejects(() => client.get("valid", "   "), /non-empty string/);

  const db = new SutraDB(null);
  const col = db.createCollection("node_sec", 3);
  assert.throws(
    () => col.insertBatch(new Float32Array([1, 0, 0]), ["   "], ["blank id"]),
    /cannot be empty/
  );
});

test("Quantized HNSW (SQ8 and BQ) with evicted FP32 + rerankK + cold restart parity", (t) => {
  const dir = makeTempDir("sutradb-node-qhnsw-");
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));

  const n = 150;
  const dim = 64;
  const flat = new Float32Array(n * dim);
  const ids = [];
  const texts = [];
  for (let i = 0; i < n; i++) {
    const raw = new Float32Array(dim);
    raw[i % 8] = 1.0;
    raw[(i * 7 + 3) % dim] += 0.2;
    const unit = l2Normalize(raw);
    flat.set(unit, i * dim);
    ids.push(`q_${i}`);
    texts.push(`quantized hnsw doc ${i}`);
  }
  const qVec = flat.slice(0, dim);

  for (const quant of ["sq8", "bq"]) {
    const db1 = new SutraDB(dir);
    const col1 = db1.createCollection(`node_${quant}`, dim, { metric: "cosine" });
    col1.insertBatch(flat, ids, texts);
    col1.buildHnsw({ m: 16, efConstruction: 100, efSearch: 64, quantization: quant });
    col1.save();

    const st1 = col1.stats();
    assert.equal(st1.vectors_evicted, true);
    assert.equal(st1.hnsw.quantization, quant);

    const hits1 = col1.query({ vector: qVec, topK: 5, hybrid: false, useAnn: true, rerankK: 80 });
    assert.equal(hits1.length, 5);
    assert.equal(hits1[0].id, "q_0");

    const db2 = new SutraDB(dir);
    const col2 = db2.getCollection(`node_${quant}`);
    const st2 = col2.stats();
    assert.equal(st2.vectors_evicted, true);
    assert.equal(st2.hnsw.quantization, quant);
    const hits2 = col2.query({ vector: qVec, topK: 5, hybrid: false, useAnn: true, rerankK: 80 });
    assert.deepEqual(
      hits2.map((h) => h.id),
      hits1.map((h) => h.id)
    );
  }
});
