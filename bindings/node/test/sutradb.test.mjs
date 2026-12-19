import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

import { createServer as createMockHttpServer } from "node:http";
import {
  Collection,
  SutraClient,
  SutraClientError,
  SutraDB,
  createEmbedder,
  detectSimd,
  deterministicLocalEmbed,
} from "../index.mjs";
import { SutraClient as EdgeSutraClient } from "../client.mjs";
import { createEmbedder as createEdgeEmbedder } from "../embeddings.mjs";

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
  col1.close();
  db1.close();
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
  col2.close();
  db2.close();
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
  assert.equal(health.status, "ok");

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

    col1.close();
    db1.close();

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
    col2.close();
    db2.close();
  }
});

test("Auto-WAL recovery without save(), auto-ANN query routing, and 5k+ chunked inserts", (t) => {
  const dir = makeTempDir("sutradb-node-ux-");
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));

  // 1. Auto-WAL on disk without calling save() + explicit enableWal: false honored
  {
    const db1 = new SutraDB(dir);
    const col1 = db1.createCollection("node_auto_wal", 8, { metric: "cosine" });
    assert.equal(col1.stats().enable_wal, true);

    const colOff = db1.createCollection("node_wal_off", 8, { enableWal: false });
    assert.equal(colOff.stats().enable_wal, false);

    col1.insertBatch(
      new Float32Array([
        1, 0, 0, 0, 0, 0, 0, 0,
        0, 1, 0, 0, 0, 0, 0, 0,
      ]),
      ["w1", "w2"],
      ["wal durable one", "wal durable two"]
    );
    // Explicitly release handles before reopening (JS GC does not synchronously invoke Rust Drop)
    col1.close();
    colOff.close();
    db1.close();
  }

  {
    const db2 = new SutraDB(dir);
    const recovered = db2.getCollection("node_auto_wal");
    assert.equal(recovered.count(), 2);
    assert.ok(recovered.get("w1"));
    assert.ok(recovered.get("w2"));
    recovered.close();
    db2.close();
  }

  // 2. Chunked 5,500-doc insertBatch + 2,500-doc insert + auto-ANN without useAnn flag
  const memDb = new SutraDB(null);
  const col = memDb.createCollection("node_chunked_ann", 8, { metric: "cosine" });
  assert.equal(col.stats().enable_wal, false);

  const n = 5500;
  const dim = 8;
  const flat = new Float32Array(n * dim);
  const ids = [];
  const texts = [];
  for (let i = 0; i < n; i++) {
    const raw = new Float32Array(dim);
    raw[i % dim] = 1.0;
    raw[(i * 3 + 1) % dim] += (i + 1) * 0.0001;
    const unit = l2Normalize(raw);
    flat.set(unit, i * dim);
    ids.push(`c_${i}`);
    texts.push(`chunked node doc ${i}`);
  }
  assert.equal(col.insertBatch(flat, ids, texts), n);
  assert.equal(col.count(), n);

  col.buildHnsw({ m: 16, efConstruction: 80, efSearch: 64 });
  const qVec = flat.slice((n - 1) * dim, n * dim);
  const autoHits = col.query({ vector: qVec, topK: 5, hybrid: false });
  const annHits = col.query({ vector: qVec, topK: 5, hybrid: false, useAnn: true });
  const exactHits = col.query({ vector: qVec, topK: 5, hybrid: false, useAnn: false });
  assert.deepEqual(
    autoHits.map((h) => h.id),
    annHits.map((h) => h.id)
  );
  assert.equal(exactHits[0].id, `c_${n - 1}`);

  // Also test >2,048 objects via insert()
  const colObj = memDb.createCollection("node_chunk_obj", 4, { metric: "cosine" });
  const objDocs = [];
  for (let i = 0; i < 2500; i++) {
    objDocs.push({
      id: `o_${i}`,
      vector: [1, 0, 0, i * 0.001],
      text: `obj doc ${i}`,
    });
  }
  assert.equal(colObj.insert(objDocs), 2500);
  assert.equal(colObj.count(), 2500);
});

test("Regression: 2048-chunk partial-failure atomicity, Float32Array byteOffset != 0, SutraDB WAL/LSM safety, and SutraClient hardening", async (t) => {
  const dir = makeTempDir("sutradb-node-reg-");
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));

  // 1. Float32Array slice/view with byteOffset != 0 surrounded by NaN sentinels
  const rawBuf = new ArrayBuffer(16 * 4);
  const fullView = new Float32Array(rawBuf);
  fullView.fill(Number.NaN);
  // Write 2 normalized 4D vectors starting at byteOffset = 8 (index 2)
  fullView.set([1, 0, 0, 0, 0, 1, 0, 0], 2);
  const slicedVectors = new Float32Array(rawBuf, 8, 8);
  assert.equal(slicedVectors.byteOffset, 8);

  const subCol = new Collection("byte_offset_col", 4, { metric: "cosine" });
  assert.equal(subCol.insertBatch(slicedVectors, ["bo1", "bo2"], ["first", "second"]), 2);
  assert.deepEqual(Array.from(subCol.get("bo1").vector), [1, 0, 0, 0]);
  assert.deepEqual(Array.from(subCol.get("bo2").vector), [0, 1, 0, 0]);

  const queryView = fullView.subarray(6, 10); // byteOffset = 24
  assert.equal(queryView.byteOffset, 24);
  const qHits = subCol.query({ vector: queryView, topK: 1, hybrid: false });
  assert.equal(qHits[0].id, "bo2");

  assert.equal(subCol.insert([{ id: "bo3", vector: queryView, text: "view in insert" }]), 3);
  assert.deepEqual(Array.from(subCol.get("bo3").vector), [0, 1, 0, 0]);

  // 2. Chunked (>2048) insertBatch and insert partial-failure atomicity
  const db = new SutraDB(dir);
  const atomicCol = db.createCollection("atomic_chunk_node", 4, { metric: "cosine", enableWal: true });
  atomicCol.insert([{ id: "seed", vector: [1, 0, 0, 0], text: "seed" }]);
  assert.equal(atomicCol.count(), 1);

  const n = 2100;
  const flatGood = new Float32Array(n * 4);
  const idsBad = [];
  const textsOk = [];
  for (let i = 0; i < n; i++) {
    flatGood[i * 4] = 1.0;
    idsBad.push(i === 2060 ? "   " : `b_${i}`);
    textsOk.push("ok");
  }
  assert.throws(() => atomicCol.insertBatch(flatGood, idsBad, textsOk), /cannot be empty/);
  assert.equal(atomicCol.count(), 1);
  assert.equal(atomicCol.get("b_0"), null);

  const idsOk = Array.from({ length: n }, (_, i) => `s_${i}`);
  const sparseBad = Array.from({ length: n }, (_, i) => (i === 2060 ? { "-1": 1.0 } : null));
  assert.throws(() => atomicCol.insertBatch(flatGood, idsOk, textsOk, null, null, sparseBad), /out of u32 range/);
  assert.equal(atomicCol.count(), 1);
  assert.equal(atomicCol.get("s_0"), null);

  const cbBad = Array.from({ length: n }, (_, i) => (i === 2060 ? [[1, 2]] : null));
  assert.throws(() => atomicCol.insertBatch(flatGood, idsOk, textsOk, null, null, null, cbBad), /Dimension mismatch/);
  assert.equal(atomicCol.count(), 1);

  // insert() with >2048 docs and chunk 1 wrong dim / whitespace id
  const docInputsBadDim = Array.from({ length: n }, (_, i) => ({
    id: `ins_${i}`,
    vector: i === 2060 ? [1, 0] : [1, 0, 0, 0],
    text: "doc",
  }));
  assert.throws(() => atomicCol.insert(docInputsBadDim), /Dimension mismatch/);
  assert.equal(atomicCol.count(), 1);
  assert.equal(atomicCol.get("ins_0"), null);

  const docInputsBlankId = Array.from({ length: n }, (_, i) => ({
    id: i === 2060 ? "  " : `insb_${i}`,
    vector: [1, 0, 0, 0],
    text: "doc",
  }));
  assert.throws(() => atomicCol.insert(docInputsBlankId), /cannot be empty/);
  assert.equal(atomicCol.count(), 1);

  // Verify WAL on disk did not get partial chunks committed
  atomicCol.close();
  db.close();
  const dbReload = new SutraDB(dir);
  const reloadedAtomic = dbReload.getCollection("atomic_chunk_node");
  assert.equal(reloadedAtomic.count(), 1);

  // 3. Corrupt .sutra causes getOrCreateCollection to propagate error instead of masking with CollectionAlreadyExists
  const corruptPath = path.join(dir, "corrupt_db.sutra");
  fs.writeFileSync(corruptPath, Buffer.from("BADMAGIC"));
  assert.throws(() => dbReload.getOrCreateCollection("corrupt_db", 4), /Invalid header|Invalid magic|Corrupt/i);
  reloadedAtomic.close();
  dbReload.close();

  // 4. SutraClient SSRF, URL validation, path segment traversal, and NaN rejection
  for (const badUrl of [
    "http://user:pass@127.0.0.1:8765",
    "http://127.0.0.1:8765/?q=1",
    "http://169.254.169.254/latest/meta-data",
    "http://[::ffff:169.254.169.254]",
    "http://metadata.google.internal",
  ]) {
    assert.throws(() => new SutraClient({ baseUrl: badUrl }), SutraClientError);
  }

  const client = new SutraClient("http://127.0.0.1:8765");
  for (const badSeg of [".", "..", "a/b", "a\\b", "bad\0id"]) {
    await assert.rejects(() => client.get("valid", badSeg), SutraClientError);
    await assert.rejects(() => client.dropCollection(badSeg), SutraClientError);
  }
  await assert.rejects(
    () => client.insert("valid", [{ id: "x", vector: new Float32Array([1, Number.NaN, 0, 0]) }]),
    SutraClientError
  );
  await assert.rejects(
    () => client.query("valid", { vector: [1, Infinity, 0, 0] }),
    SutraClientError
  );
});

test("v6.0.3 native close/flushWal/Symbol.dispose, timeDecay, and SutraClient defaults", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "sutradb-node-v603-"));
  try {
    // 1. Deterministic flushWal, close (idempotent), and Symbol.dispose
    {
      const db = new SutraDB(dir);
      const col = db.createCollection("node_v603", 4, "cosine", true);
      assert.equal(typeof db[Symbol.dispose], "function");
      assert.equal(typeof col[Symbol.dispose], "function");

      col.insert([
        {
          id: "n_old",
          vector: new Float32Array([1, 0, 0, 0]),
          text: "node time decay old",
          metadata: { published_at: "2024-01-01T00:00:00Z", snowflake: 9007199254740992 },
        },
        {
          id: "n_fresh",
          vector: new Float32Array([0.95, 0.31, 0, 0]),
          text: "node time decay fresh",
          metadata: { published_at: new Date().toISOString(), snowflake: 9007199254740993 },
        },
      ]);

      const decHits = col.query({
        vector: new Float32Array([1, 0, 0, 0]),
        topK: 2,
        hybrid: false,
        timeDecay: {
          field: "published_at",
          scaleSeconds: 86400,
          curve: "exponential",
          weight: 0.9,
        },
      });
      assert.equal(decHits[0].id, "n_fresh");

      col.flushWal();
      col.close();
      col.close(); // idempotent
      db[Symbol.dispose]();
      db.close(); // idempotent after dispose
    }

    // Reopen and confirm data durability + Symbol.dispose lifecycle (Node 18+ compatible)
    {
      const db2 = new SutraDB(dir);
      const col2 = db2.getCollection("node_v603");
      try {
        assert.equal(col2.count(), 2);
        assert.ok(col2.get("n_fresh"));
        assert.equal(typeof col2[Symbol.dispose], "function");
        assert.equal(typeof db2[Symbol.dispose], "function");
      } finally {
        col2[Symbol.dispose]();
        db2[Symbol.dispose]();
      }
    }

    // 2. SutraClient HTTP payload defaults: enable_wal=true, use_ann omitted when unset, time_decay forwarded
    const http = await import("node:http");
    const captured = [];
    const srv = http.createServer((req, res) => {
      let raw = "";
      req.on("data", (c) => {
        raw += c;
      });
      req.on("end", () => {
        const body = raw ? JSON.parse(raw) : null;
        captured.push({ method: req.method, url: req.url, body });
        res.writeHead(200, { "Content-Type": "application/json" });
        if (req.url.endsWith("/query")) {
          res.end(JSON.stringify({ results: [] }));
        } else {
          res.end(JSON.stringify({ success: true }));
        }
      });
    });
    await new Promise((resolve) => srv.listen(0, "127.0.0.1", resolve));
    const port = srv.address().port;

    try {
      const client = new SutraClient(`http://127.0.0.1:${port}`);
      await client.createCollection("c_def", 4);
      await client.query("c_def", {
        vector: [1, 0, 0, 0],
        timeDecay: { field: "ts", scaleSeconds: 3600, curve: "linear", weight: 0.5 },
      });

      assert.equal(captured[0].body.enable_wal, true);
      assert.equal("use_ann" in captured[1].body, false);
      assert.deepEqual(captured[1].body.time_decay, {
        field: "ts",
        scale_seconds: 3600,
        curve: "linear",
        weight: 0.5,
      });
    } finally {
      srv.close();
    }
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("createEmbedder local fallback, auto resolution, and edge subpath", async () => {
  const savedGem = process.env.GEMINI_API_KEY;
  const savedGoogle = process.env.GOOGLE_API_KEY;
  const savedOpenai = process.env.OPENAI_API_KEY;
  delete process.env.GEMINI_API_KEY;
  delete process.env.GOOGLE_API_KEY;
  delete process.env.OPENAI_API_KEY;
  try {
    const autoLocal = createEmbedder();
    assert.equal(autoLocal.provider, "local");
    assert.equal(autoLocal.dimension, 384);

    const v1 = await autoLocal.embed("SutraDB agent memory sk-stg-0041");
    const v2 = await autoLocal.embed("SutraDB agent memory sk-stg-0041");
    assert.equal(v1.length, 384);
    assert.deepEqual(v1, v2);
    assert.deepEqual(v1, deterministicLocalEmbed("SutraDB agent memory sk-stg-0041", 384));

    const norm = Math.sqrt(v1.reduce((acc, x) => acc + x * x, 0));
    assert.ok(Math.abs(norm - 1.0) < 1e-5);

    const batch = await autoLocal.embedBatch(["alpha", "beta"]);
    assert.equal(batch.length, 2);
    assert.deepEqual(await autoLocal.embedBatch([]), []);

    process.env.OPENAI_API_KEY = "dummy-openai-key";
    assert.equal(createEdgeEmbedder().provider, "openai");

    process.env.GEMINI_API_KEY = "dummy-gemini-key";
    assert.equal(createEdgeEmbedder().provider, "gemini");
  } finally {
    if (savedGem === undefined) delete process.env.GEMINI_API_KEY;
    else process.env.GEMINI_API_KEY = savedGem;
    if (savedGoogle === undefined) delete process.env.GOOGLE_API_KEY;
    else process.env.GOOGLE_API_KEY = savedGoogle;
    if (savedOpenai === undefined) delete process.env.OPENAI_API_KEY;
    else process.env.OPENAI_API_KEY = savedOpenai;
  }
});

test("createEmbedder mock HTTP for Gemini and OpenAI + key redaction", async () => {
  const captured = [];
  const srv = createMockHttpServer((req, res) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      const body = chunks.length ? JSON.parse(Buffer.concat(chunks).toString("utf8")) : {};
      captured.push({ url: req.url, headers: req.headers, body });

      if (req.url === "/v1beta/models/gemini-embedding-001:embedContent") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ embedding: { values: [0.6, 0.8, 0, 0] } }));
        return;
      }
      if (req.url === "/v1beta/models/gemini-embedding-001:batchEmbedContents") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            embeddings: [{ values: [1, 0, 0, 0] }, { values: [0, 1, 0, 0] }],
          }),
        );
        return;
      }
      if (req.url === "/v1/embeddings") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            data: [
              { index: 1, embedding: [0, 1, 0] },
              { index: 0, embedding: [1, 0, 0] },
            ],
          }),
        );
        return;
      }
      if (req.url === "/err/v1/embeddings") {
        res.writeHead(401, { "content-type": "application/json" });
        res.end(JSON.stringify({ error: { message: "bad key node-dummy-secret-999" } }));
        return;
      }
      res.writeHead(404);
      res.end("{}");
    });
  });

  await new Promise((resolve) => srv.listen(0, "127.0.0.1", resolve));
  try {
    const port = srv.address().port;
    const gemini = createEmbedder({
      provider: "gemini",
      apiKey: "gem-node-secret",
      dimension: 4,
      baseUrl: `http://127.0.0.1:${port}/v1beta`,
    });
    const gSingle = await gemini.embed("hello");
    assert.deepEqual(gSingle, [0.6, 0.8, 0, 0]);
    const gBatch = await gemini.embedBatch(["one", "two"]);
    assert.deepEqual(gBatch, [
      [1, 0, 0, 0],
      [0, 1, 0, 0],
    ]);

    const openai = createEmbedder({
      provider: "openai",
      apiKey: "oa-node-secret",
      dimension: 3,
      baseUrl: `http://127.0.0.1:${port}/v1`,
    });
    const oBatch = await openai.embedBatch(["first", "second"]);
    assert.deepEqual(oBatch, [
      [1, 0, 0],
      [0, 1, 0],
    ]);

    assert.equal(captured[0].headers["x-goog-api-key"], "gem-node-secret");
    assert.equal(captured[0].body.outputDimensionality, 4);
    assert.equal(captured[1].body.requests[0].outputDimensionality, 4);
    assert.equal(captured[2].headers.authorization, "Bearer oa-node-secret");
    assert.equal(captured[2].body.dimensions, 3);

    const failing = createEmbedder({
      provider: "openai",
      apiKey: "node-dummy-secret-999",
      baseUrl: `http://127.0.0.1:${port}/err/v1`,
    });
    await assert.rejects(
      () => failing.embed("fail"),
      (err) => !String(err.message).includes("node-dummy-secret-999"),
    );
  } finally {
    srv.close();
  }
});
