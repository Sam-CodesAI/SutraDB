#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${1:-${BASE_URL:-http://127.0.0.1:50052}}"
BASE_URL="${BASE_URL%/}"
ADMIN_KEY="${2:-${SUTRA_API_KEY:-${ADMIN_KEY:-}}}"

if [ -z "$ADMIN_KEY" ]; then
  echo "Usage: $0 <BASE_URL> <ADMIN_KEY> (or set SUTRA_API_KEY)" >&2
  exit 2
fi

RUN_TAG="canary_$(date +%s)_$$"
COL_NAME="live_${RUN_TAG}"
KEY_A_ID=""
KEY_B_ID=""
KEY_A_SECRET=""
KEY_B_SECRET=""

TMP_DIR="$(mktemp -d)"
cleanup() {
  if [ -n "$KEY_A_ID" ]; then
    curl -sS -o /dev/null -X DELETE -H "Authorization: Bearer ${ADMIN_KEY}" \
      "${BASE_URL}/admin/keys/${KEY_A_ID}" || true
  fi
  if [ -n "$KEY_B_ID" ]; then
    curl -sS -o /dev/null -X DELETE -H "Authorization: Bearer ${ADMIN_KEY}" \
      "${BASE_URL}/admin/keys/${KEY_B_ID}" || true
  fi
  curl -sS -o /dev/null -X DELETE -H "Authorization: Bearer ${ADMIN_KEY}" \
    "${BASE_URL}/collections/${COL_NAME}" || true
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

echo "=== SutraDB v6.1.0 6-Point Live Production Verification (${BASE_URL}) ==="

# ------------------------------------------------------------------------------
# Check 1: GET /health returns 200 {"status":"ok"} with zero leaked counts
# ------------------------------------------------------------------------------
H_CODE=$(curl -sS -o "${TMP_DIR}/health.json" -w "%{http_code}" "${BASE_URL}/health")
[ "$H_CODE" = "200" ] || { echo "FAIL Check 1: /health returned ${H_CODE}"; exit 1; }
python3 - <<'PY' "${TMP_DIR}/health.json"
import json, sys
with open(sys.argv[1]) as f:
    data = json.load(f)
assert data == {"status": "ok"}, f"Unexpected /health body: {data}"
PY
echo "[PASS] 1/6 GET /health -> 200 {\"status\":\"ok\"} (no leaked counts)"

# ------------------------------------------------------------------------------
# Check 2: Unauth GET /collections -> 401; POST /admin/keys -> mint A/B; cross-tenant 403
# ------------------------------------------------------------------------------
U_CODE=$(curl -sS -o /dev/null -w "%{http_code}" "${BASE_URL}/collections")
[ "$U_CODE" = "401" ] || { echo "FAIL Check 2: unauth GET /collections returned ${U_CODE}"; exit 1; }

CR_CODE=$(curl -sS -o "${TMP_DIR}/col.json" -w "%{http_code}" \
  -X POST "${BASE_URL}/collections" \
  -H "Authorization: Bearer ${ADMIN_KEY}" \
  -H "Content-Type: application/json" \
  -d "{\"name\":\"${COL_NAME}\",\"dimension\":4,\"metric\":\"cosine\"}")
[ "$CR_CODE" = "201" ] || { echo "FAIL Check 2: create canary collection returned ${CR_CODE}: $(cat "${TMP_DIR}/col.json")"; exit 1; }

HNSW_CODE=$(curl -sS -o /dev/null -w "%{http_code}" \
  -X POST "${BASE_URL}/collections/${COL_NAME}/hnsw" \
  -H "Authorization: Bearer ${ADMIN_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"m":8,"ef_construction":32,"ef_search":16}')
[ "$HNSW_CODE" = "200" ] || { echo "FAIL Check 2: HNSW build returned ${HNSW_CODE}"; exit 1; }

KA_CODE=$(curl -sS -o "${TMP_DIR}/key_a.json" -w "%{http_code}" \
  -X POST "${BASE_URL}/admin/keys" \
  -H "Authorization: Bearer ${ADMIN_KEY}" \
  -H "Content-Type: application/json" \
  -d "{\"role\":\"write\",\"tenant_namespace\":\"ns_a\",\"collections\":[\"${COL_NAME}\"],\"max_qps\":5}")
[ "$KA_CODE" = "201" ] || { echo "FAIL Check 2: mint key A returned ${KA_CODE}"; exit 1; }

KB_CODE=$(curl -sS -o "${TMP_DIR}/key_b.json" -w "%{http_code}" \
  -X POST "${BASE_URL}/admin/keys" \
  -H "Authorization: Bearer ${ADMIN_KEY}" \
  -H "Content-Type: application/json" \
  -d "{\"role\":\"write\",\"tenant_namespace\":\"ns_b\",\"collections\":[\"${COL_NAME}\"],\"max_qps\":20}")
[ "$KB_CODE" = "201" ] || { echo "FAIL Check 2: mint key B returned ${KB_CODE}"; exit 1; }

read -r KEY_A_ID KEY_A_SECRET KEY_B_ID KEY_B_SECRET < <(python3 - <<'PY' "${TMP_DIR}/key_a.json" "${TMP_DIR}/key_b.json"
import json, sys
a = json.load(open(sys.argv[1]))
b = json.load(open(sys.argv[2]))
assert a["api_key"].startswith("sk_sutra_") and b["api_key"].startswith("sk_sutra_")
print(a["key_id"], a["api_key"], b["key_id"], b["api_key"])
PY
)

INS_CODE=$(curl -sS -o "${TMP_DIR}/ins.json" -w "%{http_code}" \
  -X POST "${BASE_URL}/collections/${COL_NAME}/insert" \
  -H "Authorization: Bearer ${KEY_A_SECRET}" \
  -H "Content-Type: application/json" \
  -d '{"documents":[{"id":"doc_ns_a","vector":[1.0,0.0,0.0,0.0],"text":"tenant alpha canary","metadata":{"score":0.9}}]}')
[ "$INS_CODE" = "200" ] || { echo "FAIL Check 2: Key A insert returned ${INS_CODE}: $(cat "${TMP_DIR}/ins.json")"; exit 1; }

B_READ_ID=$(curl -sS -o /dev/null -w "%{http_code}" \
  -H "Authorization: Bearer ${KEY_B_SECRET}" \
  "${BASE_URL}/collections/${COL_NAME}/documents/doc_ns_a")
[ "$B_READ_ID" = "403" ] || { echo "FAIL Check 2: Key B GET doc_ns_a expected 403, got ${B_READ_ID}"; exit 1; }

B_READ_NS=$(curl -sS -o /dev/null -w "%{http_code}" \
  -X POST "${BASE_URL}/collections/${COL_NAME}/query" \
  -H "Authorization: Bearer ${KEY_B_SECRET}" \
  -H "Content-Type: application/json" \
  -d '{"vector":[1.0,0.0,0.0,0.0],"namespace":"ns_a","top_k":3}')
[ "$B_READ_NS" = "403" ] || { echo "FAIL Check 2: Key B query namespace=ns_a expected 403, got ${B_READ_NS}"; exit 1; }

B_DEL_ID=$(curl -sS -o /dev/null -w "%{http_code}" \
  -X DELETE \
  -H "Authorization: Bearer ${KEY_B_SECRET}" \
  "${BASE_URL}/collections/${COL_NAME}/documents/doc_ns_a")
[ "$B_DEL_ID" = "403" ] || { echo "FAIL Check 2: Key B DELETE doc_ns_a expected 403, got ${B_DEL_ID}"; exit 1; }

echo "[PASS] 2/6 Unauth 401, hashed Canary Keys A/B minted, cross-tenant read/delete blocked (403)"

# ------------------------------------------------------------------------------
# Check 3: GET /ui -> 200; POST /query (omitting use_ann) -> 200 with X-Request-Id
# ------------------------------------------------------------------------------
UI_CODE=$(curl -sS -D "${TMP_DIR}/ui.hdr" -o "${TMP_DIR}/ui.html" -w "%{http_code}" "${BASE_URL}/ui")
[ "$UI_CODE" = "200" ] || { echo "FAIL Check 3: GET /ui returned ${UI_CODE}"; exit 1; }

Q_CODE=$(curl -sS -D "${TMP_DIR}/q.hdr" -o "${TMP_DIR}/q.json" -w "%{http_code}" \
  -X POST "${BASE_URL}/collections/${COL_NAME}/query" \
  -H "Authorization: Bearer ${KEY_A_SECRET}" \
  -H "Content-Type: application/json" \
  -d '{"vector":[1.0,0.0,0.0,0.0],"top_k":3,"hybrid":false}')
[ "$Q_CODE" = "200" ] || { echo "FAIL Check 3: POST /query returned ${Q_CODE}: $(cat "${TMP_DIR}/q.json")"; exit 1; }

python3 - <<'PY' "${TMP_DIR}/q.hdr" "${TMP_DIR}/q.json" "${TMP_DIR}/ui.html"
import json, sys
hdrs = open(sys.argv[1]).read()
assert any(line.lower().startswith("x-request-id:") and line.split(":", 1)[1].strip() for line in hdrs.splitlines()), f"Missing X-Request-Id header: {hdrs}"
q = json.load(open(sys.argv[2]))
assert q["results"][0]["id"] == "doc_ns_a", f"Expected doc_ns_a, got: {q}"
assert "SutraDB Console" in open(sys.argv[3]).read()
PY
echo "[PASS] 3/6 GET /ui -> 200 and POST /query (default use_ann) -> 200 with X-Request-Id"

# ------------------------------------------------------------------------------
# Check 4: Invalid filter {"$gteq": 0.5} -> 400
# ------------------------------------------------------------------------------
BADF_CODE=$(curl -sS -o "${TMP_DIR}/badf.json" -w "%{http_code}" \
  -X POST "${BASE_URL}/collections/${COL_NAME}/query" \
  -H "Authorization: Bearer ${KEY_B_SECRET}" \
  -H "Content-Type: application/json" \
  -d '{"vector":[1.0,0.0,0.0,0.0],"filter":{"score":{"$gteq":0.5}},"top_k":3}')
[ "$BADF_CODE" = "400" ] || { echo "FAIL Check 4: invalid filter expected 400, got ${BADF_CODE}"; exit 1; }
echo "[PASS] 4/6 Invalid filter operator rejected cleanly (400)"

# ------------------------------------------------------------------------------
# Check 5: Burst past Key A max_qps=5 triggers 429 + Retry-After
# ------------------------------------------------------------------------------
GOT_429=0
GOT_RETRY_AFTER=0
for _ in $(seq 1 15); do
  CODE=$(curl -sS -D "${TMP_DIR}/burst.hdr" -o /dev/null -w "%{http_code}" \
    -X POST "${BASE_URL}/collections/${COL_NAME}/query" \
    -H "Authorization: Bearer ${KEY_A_SECRET}" \
    -H "Content-Type: application/json" \
    -d '{"vector":[1.0,0.0,0.0,0.0],"top_k":1,"hybrid":false}')
  if [ "$CODE" = "429" ]; then
    GOT_429=1
    if grep -qi "^retry-after:" "${TMP_DIR}/burst.hdr"; then
      GOT_RETRY_AFTER=1
    fi
    break
  fi
done
[ "$GOT_429" = "1" ] && [ "$GOT_RETRY_AFTER" = "1" ] || {
  echo "FAIL Check 5: burst past max_qps did not yield 429 + Retry-After"
  exit 1
}
echo "[PASS] 5/6 Per-key rate limit burst enforced (429 + Retry-After)"

# ------------------------------------------------------------------------------
# Check 6: GET /admin/usage & GET /metrics -> 200, then clean up canary keys/collection
# ------------------------------------------------------------------------------
US_CODE=$(curl -sS -o "${TMP_DIR}/usage.json" -w "%{http_code}" \
  -H "Authorization: Bearer ${ADMIN_KEY}" "${BASE_URL}/admin/usage")
[ "$US_CODE" = "200" ] || { echo "FAIL Check 6: GET /admin/usage returned ${US_CODE}"; exit 1; }

MT_CODE=$(curl -sS -o "${TMP_DIR}/metrics.prom" -w "%{http_code}" \
  -H "Authorization: Bearer ${ADMIN_KEY}" "${BASE_URL}/metrics")
[ "$MT_CODE" = "200" ] || { echo "FAIL Check 6: GET /metrics returned ${MT_CODE}"; exit 1; }

python3 - <<'PY' "${TMP_DIR}/usage.json" "${TMP_DIR}/metrics.prom" "${COL_NAME}"
import json, sys
usage = json.load(open(sys.argv[1]))
tenants = {t["tenant_namespace"]: t for t in usage["tenants"]}
assert "ns_a" in tenants and tenants["ns_a"]["docs"] >= 1 and tenants["ns_a"]["queries_total"] >= 1, f"Unexpected usage: {usage}"
prom = open(sys.argv[2]).read()
assert f'collection="{sys.argv[3]}"' in prom, "Canary collection missing from /metrics"
PY

DA_CODE=$(curl -sS -o /dev/null -w "%{http_code}" -X DELETE -H "Authorization: Bearer ${ADMIN_KEY}" "${BASE_URL}/admin/keys/${KEY_A_ID}")
DB_CODE=$(curl -sS -o /dev/null -w "%{http_code}" -X DELETE -H "Authorization: Bearer ${ADMIN_KEY}" "${BASE_URL}/admin/keys/${KEY_B_ID}")
DC_CODE=$(curl -sS -o /dev/null -w "%{http_code}" -X DELETE -H "Authorization: Bearer ${ADMIN_KEY}" "${BASE_URL}/collections/${COL_NAME}")
[ "$DA_CODE" = "200" ] && [ "$DB_CODE" = "200" ] && [ "$DC_CODE" = "200" ] || {
  echo "FAIL Check 6: cleanup failed (DA=${DA_CODE}, DB=${DB_CODE}, DC=${DC_CODE})"
  exit 1
}

REV_CODE=$(curl -sS -o /dev/null -w "%{http_code}" -H "Authorization: Bearer ${KEY_A_SECRET}" "${BASE_URL}/collections")
[ "$REV_CODE" = "401" ] || { echo "FAIL Check 6: revoked key still accepted (${REV_CODE})"; exit 1; }

KEY_A_ID=""
KEY_B_ID=""
echo "[PASS] 6/6 GET /admin/usage & /metrics -> 200; canary keys & collection cleaned up"
echo "=== ALL 6 LIVE PRODUCTION CHECKS PASSED ==="
