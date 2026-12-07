#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVER_BIN="${SUTRA_SERVER_BIN:-${ROOT_DIR}/target/release/sutradb-server}"

if [ ! -x "$SERVER_BIN" ]; then
  echo "FAIL: Release binary not found or not executable at ${SERVER_BIN}" >&2
  echo "Build with: CARGO_INCREMENTAL=0 cargo build --release --no-default-features --features cloud-r2 --bin sutradb-server" >&2
  exit 2
fi

RUN_TAG="r2rec_$(date +%s)_$$"
COL_NAME="r2_col_${RUN_TAG}"
TMP_DIR="$(mktemp -d)"
DATA_DIR="${TMP_DIR}/data"
mkdir -p "${DATA_DIR}"

SERVER_PID=""
STUB_PID=""
USE_LOCAL_STUB=0

cleanup() {
  if [ -n "${SERVER_PID}" ] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill -TERM "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
  if [ -n "${STUB_PID}" ] && kill -0 "${STUB_PID}" 2>/dev/null; then
    kill -TERM "${STUB_PID}" 2>/dev/null || true
    wait "${STUB_PID}" 2>/dev/null || true
  fi
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

# Allocate free localhost ports cleanly via Python socket(0)
read -r STUB_PORT GRPC_PORT HTTP_PORT < <(python3 - <<'PY'
import socket
def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
print(free_port(), free_port(), free_port())
PY
)

ADMIN_KEY="${SUTRA_API_KEY:-r2_test_admin_secret_${RUN_TAG}}"

if [ -n "${SUTRA_R2_ENDPOINT:-}" ] && [ -n "${SUTRA_R2_BUCKET:-}" ] && \
   [ -n "${SUTRA_R2_ACCESS_KEY_ID:-}" ] && [ -n "${SUTRA_R2_SECRET_ACCESS_KEY:-}" ]; then
  export SUTRA_R2_PREFIX="${SUTRA_R2_PREFIX:-canary_${RUN_TAG}}"
  export SUTRA_R2_REGION="${SUTRA_R2_REGION:-auto}"
  echo "=== SutraDB v6.2.0 R2 Wipe-and-Restore Check (Real R2: ${SUTRA_R2_ENDPOINT}, bucket=${SUTRA_R2_BUCKET}, prefix=${SUTRA_R2_PREFIX}) ==="
else
  USE_LOCAL_STUB=1
  cat > "${TMP_DIR}/s3_stub.py" <<'PY'
import hashlib
import json
import os
import signal
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from xml.sax.saxutils import escape

STORE = {}
LOCK = threading.Lock()
AUDIT_LOG = sys.argv[2]

def log_event(evt):
    with open(AUDIT_LOG, "a") as f:
        f.write(json.dumps(evt) + "\n")

class S3StubHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        return

    def _split_bucket_key(self):
        parsed = urllib.parse.urlsplit(self.path)
        path = urllib.parse.unquote(parsed.path.lstrip("/"))
        parts = path.split("/", 1)
        bucket = parts[0] if parts else ""
        key = parts[1] if len(parts) > 1 else ""
        qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
        return bucket, key, qs

    def _read_body(self):
        cl = int(self.headers.get("Content-Length", "0") or "0")
        return self.rfile.read(cl) if cl > 0 else b""

    def _send_empty(self, code, headers=None):
        self.send_response(code)
        self.send_header("Content-Length", "0")
        if headers:
            for k, v in headers.items():
                self.send_header(k, v)
        self.end_headers()

    def _send_bytes(self, code, data, ctype="application/octet-stream", headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        if headers:
            for k, v in headers.items():
                self.send_header(k, v)
        self.end_headers()
        if data:
            self.wfile.write(data)

    def do_HEAD(self):
        bucket, key, _ = self._split_bucket_key()
        with LOCK:
            item = STORE.get((bucket, key))
        if item is None:
            self._send_empty(404)
            return
        data, etag = item
        self.send_response(200)
        self.send_header("ETag", etag)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()

    def do_GET(self):
        bucket, key, qs = self._split_bucket_key()
        if key == "" and qs.get("list-type") == ["2"]:
            prefix = qs.get("prefix", [""])[0]
            cont = qs.get("continuation-token", [None])[0]
            max_keys = int(qs.get("max-keys", ["1000"])[0])
            with LOCK:
                matching = sorted(
                    (k, len(v[0]), v[1])
                    for (b, k), v in STORE.items()
                    if b == bucket and k.startswith(prefix)
                )
            start_idx = int(cont) if cont is not None else 0
            page = matching[start_idx : start_idx + max_keys]
            is_trunc = (start_idx + max_keys) < len(matching)
            next_tok = str(start_idx + max_keys) if is_trunc else ""
            parts = [
                '<?xml version="1.0" encoding="UTF-8"?>',
                '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">',
                f"<Name>{escape(bucket)}</Name>",
                f"<Prefix>{escape(prefix)}</Prefix>",
                f"<KeyCount>{len(page)}</KeyCount>",
                f"<MaxKeys>{max_keys}</MaxKeys>",
                f"<IsTruncated>{'true' if is_trunc else 'false'}</IsTruncated>",
            ]
            if is_trunc:
                parts.append(f"<NextContinuationToken>{escape(next_tok)}</NextContinuationToken>")
            for k, sz, et in page:
                parts.append(
                    f"<Contents><Key>{escape(k)}</Key><Size>{sz}</Size><ETag>{escape(et)}</ETag></Contents>"
                )
            parts.append("</ListBucketResult>")
            xml_bytes = "".join(parts).encode("utf-8")
            self._send_bytes(200, xml_bytes, ctype="application/xml")
            return

        with LOCK:
            item = STORE.get((bucket, key))
        if item is None:
            self._send_bytes(404, b"NoSuchKey", ctype="text/plain")
            return
        data, etag = item
        self._send_bytes(200, data, headers={"ETag": etag})

    def do_PUT(self):
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("AWS4-HMAC-SHA256 "):
            self._send_bytes(403, b"Missing SigV4 Authorization", ctype="text/plain")
            return
        bucket, key, _ = self._split_bucket_key()
        body = self._read_body()
        if_match = self.headers.get("If-Match")
        if_none_match = self.headers.get("If-None-Match")

        with LOCK:
            existing = STORE.get((bucket, key))
            if if_none_match == "*" and existing is not None:
                log_event({"op": "PUT", "key": key, "status": 412, "reason": "If-None-Match"})
                self._send_bytes(412, b"PreconditionFailed", ctype="text/plain")
                return
            if if_match is not None:
                cur_etag = existing[1] if existing else None
                if cur_etag != if_match:
                    log_event({"op": "PUT", "key": key, "status": 412, "reason": "If-Match"})
                    self._send_bytes(412, b"PreconditionFailed", ctype="text/plain")
                    return
            etag = '"' + hashlib.md5(body).hexdigest() + '"'
            STORE[(bucket, key)] = (body, etag)

        log_event({"op": "PUT", "key": key, "status": 200, "bytes": len(body), "etag": etag})
        self._send_empty(200, headers={"ETag": etag})

    def do_DELETE(self):
        bucket, key, _ = self._split_bucket_key()
        with LOCK:
            STORE.pop((bucket, key), None)
        log_event({"op": "DELETE", "key": key, "status": 204})
        self._send_empty(204)

if __name__ == "__main__":
    port = int(sys.argv[1])
    ThreadingHTTPServer.allow_reuse_address = True
    httpd = ThreadingHTTPServer(("127.0.0.1", port), S3StubHandler)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    httpd.serve_forever()
PY
  python3 "${TMP_DIR}/s3_stub.py" "${STUB_PORT}" "${TMP_DIR}/s3_audit.jsonl" >"${TMP_DIR}/stub.log" 2>&1 &
  STUB_PID=$!
  python3 - <<'PY' "${STUB_PORT}"
import socket, sys, time
port = int(sys.argv[1])
for _ in range(100):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
            sys.exit(0)
    except OSError:
        time.sleep(0.05)
print(f"FAIL: S3 stub failed to bind port {port}", file=sys.stderr)
sys.exit(1)
PY
  export SUTRA_R2_ENDPOINT="http://127.0.0.1:${STUB_PORT}"
  export SUTRA_R2_BUCKET="sutradb-test"
  export SUTRA_R2_ACCESS_KEY_ID="test-ak"
  export SUTRA_R2_SECRET_ACCESS_KEY="test-sk"
  export SUTRA_R2_PREFIX="prod"
  export SUTRA_R2_REGION="auto"
  echo "=== SutraDB v6.2.0 R2 Wipe-and-Restore Check (Local S3 Stub @ ${SUTRA_R2_ENDPOINT}) ==="
fi

BASE_URL="http://127.0.0.1:${HTTP_PORT}"

start_server() {
  local auto_restore="$1"
  local log_file="$2"
  SUTRA_API_KEY="${ADMIN_KEY}" \
  SUTRA_R2_AUTO_RESTORE="${auto_restore}" \
  SUTRA_R2_SYNC_INTERVAL_SECS="3600" \
    "${SERVER_BIN}" \
      --host 127.0.0.1 \
      --port "${GRPC_PORT}" \
      --data-dir "${DATA_DIR}" \
      --http-bridge-addr "127.0.0.1:${HTTP_PORT}" \
      >"${log_file}" 2>&1 &
  SERVER_PID=$!

  for _ in $(seq 1 80); do
    if curl -sS -o /dev/null "${BASE_URL}/health" 2>/dev/null; then
      return 0
    fi
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      echo "FAIL: sutradb-server exited prematurely. Log:" >&2
      cat "${log_file}" >&2
      exit 1
    fi
    sleep 0.1
  done
  echo "FAIL: sutradb-server failed to respond on ${BASE_URL}/health" >&2
  cat "${log_file}" >&2
  exit 1
}

stop_server() {
  if [ -n "${SERVER_PID}" ] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill -TERM "${SERVER_PID}"
    wait "${SERVER_PID}" || true
  fi
  SERVER_PID=""
}

# 1. Start server (auto_restore=false)
start_server "false" "${TMP_DIR}/server_1.log"

# 2. Create collection, insert 10 docs, backup (creates seg_000001 + tombstones_v0000.rb), delete 2 docs (-> tombstones_v0001.rb), backup again
CR_CODE=$(curl -sS -o "${TMP_DIR}/create.json" -w "%{http_code}" \
  -X POST "${BASE_URL}/collections" \
  -H "Authorization: Bearer ${ADMIN_KEY}" \
  -H "Content-Type: application/json" \
  -d "{\"name\":\"${COL_NAME}\",\"dimension\":4,\"metric\":\"cosine\",\"enable_wal\":true}")
[ "$CR_CODE" = "201" ] || { echo "FAIL: create collection returned ${CR_CODE}: $(cat "${TMP_DIR}/create.json")"; exit 1; }

python3 - <<'PY' "${BASE_URL}" "${ADMIN_KEY}" "${COL_NAME}"
import json, sys, urllib.request
base, key, col = sys.argv[1], sys.argv[2], sys.argv[3]
docs = []
for i in range(1, 11):
    vec = [1.0, float(i) * 0.05, 0.0, 0.0]
    docs.append({
        "id": f"doc_{i:02d}",
        "vector": vec,
        "text": f"cloud durability document number {i}",
        "metadata": {"idx": i, "group": "active" if i not in (3, 7) else "doomed"}
    })
req = urllib.request.Request(
    f"{base}/collections/{col}/insert",
    data=json.dumps({"documents": docs}).encode(),
    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req) as resp:
    assert resp.status == 200
    body = json.loads(resp.read())
    assert body["total_count"] == 10, body
PY

BK1_CODE=$(curl -sS -o "${TMP_DIR}/backup1.json" -w "%{http_code}" \
  -X POST "${BASE_URL}/admin/backup/${COL_NAME}" \
  -H "Authorization: Bearer ${ADMIN_KEY}")
[ "$BK1_CODE" = "200" ] || { echo "FAIL: backup #1 returned ${BK1_CODE}: $(cat "${TMP_DIR}/backup1.json")"; exit 1; }

# Delete 2 docs from sealed segment -> creates tombstones_v0001.rb locally
DEL_CODE=$(curl -sS -o "${TMP_DIR}/del.json" -w "%{http_code}" \
  -X DELETE "${BASE_URL}/collections/${COL_NAME}/documents" \
  -H "Authorization: Bearer ${ADMIN_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"ids":["doc_03","doc_07"]}')
[ "$DEL_CODE" = "200" ] || { echo "FAIL: delete 2 docs returned ${DEL_CODE}: $(cat "${TMP_DIR}/del.json")"; exit 1; }

TOMB_V1=$(find "${DATA_DIR}/${COL_NAME}.lsm/segments" -name "tombstones_v0001.rb" | head -n 1 || true)
[ -n "${TOMB_V1}" ] && [ -f "${TOMB_V1}" ] || {
  echo "FAIL: tombstones_v0001.rb was not created locally on delete"
  find "${DATA_DIR}/${COL_NAME}.lsm" -maxdepth 4
  exit 1
}

BK2_CODE=$(curl -sS -o "${TMP_DIR}/backup2.json" -w "%{http_code}" \
  -X POST "${BASE_URL}/admin/backup/${COL_NAME}" \
  -H "Authorization: Bearer ${ADMIN_KEY}")
[ "$BK2_CODE" = "200" ] || { echo "FAIL: backup #2 returned ${BK2_CODE}: $(cat "${TMP_DIR}/backup2.json")"; exit 1; }

python3 - <<'PY' "${TMP_DIR}/backup2.json" "${TOMB_V1}"
import json, struct, sys, zlib
b2 = json.load(open(sys.argv[1]))
assert b2["generation"] >= 1, f"Expected generation >= 1: {b2}"
assert b2["synced_lsn"] >= 1, f"Expected synced_lsn >= 1: {b2}"
assert b2.get("etag"), f"Expected non-empty ETag: {b2}"
with open(sys.argv[2], "rb") as f:
    raw = f.read()
assert raw[:4] == b"STRB", f"Bad tombstone magic: {raw[:4]!r}"
crc_stored = struct.unpack("<I", raw[4:8])[0]
assert (zlib.crc32(raw[8:]) & 0xffffffff) == crc_stored, "Tombstone CRC32 mismatch"
print(f"[PASS] 1/4 Pre-wipe backup verified (gen={b2['generation']}, synced_lsn={b2['synced_lsn']}, etag={b2['etag']}, tombstones_v0001.rb STRB+CRC32 valid)")
PY

US_CODE=$(curl -sS -o "${TMP_DIR}/usage.json" -w "%{http_code}" \
  -H "Authorization: Bearer ${ADMIN_KEY}" "${BASE_URL}/admin/usage")
[ "$US_CODE" = "200" ] || { echo "FAIL: /admin/usage returned ${US_CODE}"; exit 1; }
MT_CODE=$(curl -sS -o "${TMP_DIR}/metrics.prom" -w "%{http_code}" \
  -H "Authorization: Bearer ${ADMIN_KEY}" "${BASE_URL}/metrics")
[ "$MT_CODE" = "200" ] || { echo "FAIL: /metrics returned ${MT_CODE}"; exit 1; }
python3 - <<'PY' "${TMP_DIR}/usage.json" "${TMP_DIR}/metrics.prom" "${COL_NAME}"
import json, sys
u = json.load(open(sys.argv[1]))
prom = open(sys.argv[2]).read()
assert u.get("r2_enabled") is True and u.get("r2_synced_lsn", 0) >= 1 and u.get("r2_last_sync_ts", 0) >= 1, u
assert f'sutradb_r2_synced_lsn{{collection="{sys.argv[3]}"}}' in prom
assert f'sutradb_r2_last_sync_ts{{collection="{sys.argv[3]}"}}' in prom
print("[PASS] 2/4 GET /admin/usage and /metrics expose r2_synced_lsn & r2_last_sync_ts")
PY

if [ "$USE_LOCAL_STUB" = "1" ]; then
  grep -q "tombstones_v0001.rb" "${TMP_DIR}/s3_audit.jsonl" || {
    echo "FAIL: S3 stub did not receive tombstones_v0001.rb"
    exit 1
  }
fi

# 3. Stop server cleanly, WIPE ENTIRE LOCAL DATA_DIR, restart with SUTRA_R2_AUTO_RESTORE=true
stop_server
rm -rf "${DATA_DIR}"
mkdir -p "${DATA_DIR}"
[ -z "$(ls -A "${DATA_DIR}")" ] || { echo "FAIL: data_dir not empty after rm -rf"; exit 1; }

start_server "true" "${TMP_DIR}/server_2.log"

# Direct query BEFORE explicit POST /admin/restore triggers lazy cold hydration from R2!
Q_CODE=$(curl -sS -o "${TMP_DIR}/query_lazy.json" -w "%{http_code}" \
  -X POST "${BASE_URL}/collections/${COL_NAME}/query" \
  -H "Authorization: Bearer ${ADMIN_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"vector":[1.0,0.2,0.0,0.0],"top_k":20,"hybrid":false}')
[ "$Q_CODE" = "200" ] || { echo "FAIL: lazy auto-restore query returned ${Q_CODE}: $(cat "${TMP_DIR}/query_lazy.json")"; exit 1; }

# Validate 8 active docs, 0 resurrected deletes, AND all manifest CRC32s on restored local disk
python3 - <<'PY' "${TMP_DIR}/query_lazy.json" "${DATA_DIR}/${COL_NAME}.lsm"
import json, os, struct, sys, zlib
q = json.load(open(sys.argv[1]))
ids = sorted(r["id"] for r in q["results"])
expected = ["doc_01", "doc_02", "doc_04", "doc_05", "doc_06", "doc_08", "doc_09", "doc_10"]
assert ids == expected, f"Expected 8 active docs {expected}, got {ids}"
assert "doc_03" not in ids and "doc_07" not in ids, f"Deleted doc resurrected! {ids}"

lsm_dir = sys.argv[2]
manifest = json.load(open(os.path.join(lsm_dir, "MANIFEST.json")))
assert manifest["generation"] >= 1
assert len(manifest["segments"]) >= 1
for seg in manifest["segments"]:
    sdir = os.path.join(lsm_dir, "segments", seg["dir_name"])
    if seg.get("sutra_crc32", 0):
        c = zlib.crc32(open(os.path.join(sdir, "segment.sutra"), "rb").read()) & 0xffffffff
        assert c == seg["sutra_crc32"], f"segment.sutra CRC32 mismatch {c} != {seg['sutra_crc32']}"
    if seg.get("idx_crc32", 0):
        c = zlib.crc32(open(os.path.join(sdir, "segment.sutra.idx"), "rb").read()) & 0xffffffff
        assert c == seg["idx_crc32"], f"segment.sutra.idx CRC32 mismatch {c} != {seg['idx_crc32']}"
    tv = seg.get("tombstone_version", 0)
    tfile = os.path.join(sdir, f"tombstones_v{tv:04d}.rb")
    raw = open(tfile, "rb").read()
    assert raw[:4] == b"STRB"
    tcrc = struct.unpack("<I", raw[4:8])[0]
    assert (zlib.crc32(raw[8:]) & 0xffffffff) == tcrc == seg.get("tombstone_crc32", tcrc)
print(f"[PASS] 3/4 Total wipe-and-auto-restore succeeded: {len(ids)} active docs, 0 resurrected deletes, all segment & tombstone CRC32s verified")
PY

# 4. Also exercise explicit POST /admin/restore/{col} and re-verify query
RST_CODE=$(curl -sS -o "${TMP_DIR}/restore.json" -w "%{http_code}" \
  -X POST "${BASE_URL}/admin/restore/${COL_NAME}" \
  -H "Authorization: Bearer ${ADMIN_KEY}")
[ "$RST_CODE" = "200" ] || { echo "FAIL: POST /admin/restore returned ${RST_CODE}: $(cat "${TMP_DIR}/restore.json")"; exit 1; }

Q2_CODE=$(curl -sS -o "${TMP_DIR}/query_explicit.json" -w "%{http_code}" \
  -X POST "${BASE_URL}/collections/${COL_NAME}/query" \
  -H "Authorization: Bearer ${ADMIN_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"vector":[1.0,0.2,0.0,0.0],"top_k":20,"hybrid":false}')
[ "$Q2_CODE" = "200" ] || { echo "FAIL: post-restore query returned ${Q2_CODE}"; exit 1; }

python3 - <<'PY' "${TMP_DIR}/restore.json" "${TMP_DIR}/query_explicit.json" "${COL_NAME}"
import json, sys
rst = json.load(open(sys.argv[1]))
q2 = json.load(open(sys.argv[2]))
assert rst["collection"] == sys.argv[3]
assert rst["generation"] >= 1
assert rst["docs_restored"] == 8, f"Expected docs_restored=8, got: {rst}"
assert rst["segments_restored"] >= 1, f"Expected segments_restored>=1, got: {rst}"
ids = sorted(r["id"] for r in q2["results"])
expected = ["doc_01", "doc_02", "doc_04", "doc_05", "doc_06", "doc_08", "doc_09", "doc_10"]
assert ids == expected, f"Expected {expected}, got {ids}"
print(f"[PASS] 4/4 Explicit POST /admin/restore verified (gen={rst['generation']}, docs_restored={rst['docs_restored']}, segments_restored={rst['segments_restored']})")
PY

echo "=== ALL 4/4 SutraDB v6.2.0 R2 RECOVERY CHECKS PASSED ==="
