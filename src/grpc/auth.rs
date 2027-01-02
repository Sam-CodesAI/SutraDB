use std::collections::HashMap;
use std::fmt;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use tonic::metadata::MetadataMap;
use tonic::Status;

use crate::error::SutraError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    Read = 1,
    Write = 2,
    Admin = 3,
}

impl Role {
    pub fn from_str_strict(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "read" => Ok(Role::Read),
            "write" => Ok(Role::Write),
            "admin" => Ok(Role::Admin),
            _ => Err(format!(
                "Invalid role '{}': expected 'read', 'write', or 'admin'",
                s
            )),
        }
    }
}

/// FIPS 180-4 SHA-256 implementation with zero external dependency overhead.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9).div_ceil(64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn hex_decode_32(s: &str) -> Result<[u8; 32], String> {
    if s.len() != 64 {
        return Err("SHA-256 hex digest must be 64 characters".to_string());
    }
    let bytes = s.as_bytes();
    let hex_nibble = |b: u8| -> Result<u8, String> {
        match b {
            b'0'..=b'9' => Ok(b - b'0'),
            b'a'..=b'f' => Ok(b - b'a' + 10),
            b'A'..=b'F' => Ok(b - b'A' + 10),
            _ => Err("Invalid hex character in SHA-256 digest".to_string()),
        }
    };
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = (hex_nibble(bytes[i * 2])? << 4) | hex_nibble(bytes[i * 2 + 1])?;
    }
    Ok(out)
}

mod hex32_serde {
    use super::*;

    pub fn serialize<S: Serializer>(val: &[u8; 32], ser: S) -> Result<S::Ok, S::Error> {
        ser.serialize_str(&hex_encode(val))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<[u8; 32], D::Error> {
        let s = String::deserialize(de)?;
        hex_decode_32(&s).map_err(serde::de::Error::custom)
    }
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn safe_key_prefix(raw: &str) -> String {
    if raw.starts_with("sk_sutra_") && raw.len() > 16 {
        format!("{}...", &raw[..16])
    } else if raw.len() > 8 {
        format!("{}...", &raw[..4])
    } else if raw.is_empty() {
        String::new()
    } else {
        format!("{}***", &raw[..raw.len().min(2)])
    }
}

fn env_key_id(hash: &[u8; 32]) -> String {
    format!("env_{}", hex_encode(&hash[..6]))
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum RawPolicyInput {
    RoleOnly(Role),
    Detailed {
        role: Role,
        #[serde(default)]
        collections: Option<Vec<String>>,
        #[serde(default)]
        prefixes: Option<Vec<String>>,
        #[serde(default)]
        tenant_namespace: Option<String>,
        #[serde(default)]
        max_qps: Option<u32>,
        #[serde(default)]
        max_docs: Option<u64>,
        #[serde(default)]
        max_collections: Option<u32>,
        #[serde(default, alias = "expires_at_epoch_s")]
        expires_at: Option<u64>,
        #[serde(default)]
        agent_id: Option<String>,
    },
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum RawRbacDocument {
    Wrapped {
        keys: HashMap<String, RawPolicyInput>,
    },
    Flat(HashMap<String, RawPolicyInput>),
}

/// Hashed RBAC + multi-tenant policy record. Never stores plaintext keys and redacts hashes from `Debug`.
#[derive(Clone, Serialize, Deserialize)]
pub struct ApiKeyPolicy {
    pub key_id: String,
    pub key_prefix: String,
    #[serde(with = "hex32_serde")]
    key_hash: [u8; 32],
    pub role: Role,
    #[serde(default)]
    pub collections: Option<Vec<String>>,
    #[serde(default)]
    pub prefixes: Option<Vec<String>>,
    #[serde(default)]
    pub tenant_namespace: Option<String>,
    #[serde(default)]
    pub max_qps: Option<u32>,
    #[serde(default)]
    pub max_docs: Option<u64>,
    #[serde(default)]
    pub max_collections: Option<u32>,
    #[serde(default)]
    pub expires_at: Option<u64>,
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(skip)]
    from_env_source: bool,
}

impl fmt::Debug for ApiKeyPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ApiKeyPolicy")
            .field("key_id", &self.key_id)
            .field("key_prefix", &self.key_prefix)
            .field("key_hash", &"[REDACTED]")
            .field("role", &self.role)
            .field("collections", &self.collections)
            .field("prefixes", &self.prefixes)
            .field("tenant_namespace", &self.tenant_namespace)
            .field("max_qps", &self.max_qps)
            .field("max_docs", &self.max_docs)
            .field("max_collections", &self.max_collections)
            .field("expires_at", &self.expires_at)
            .field("agent_id", &self.agent_id)
            .finish()
    }
}

/// Public, secret-free key descriptor returned by `GET /admin/keys`.
#[derive(Debug, Clone, Serialize)]
pub struct PublicKeyView {
    pub key_id: String,
    pub key_prefix: String,
    pub role: Role,
    pub collections: Option<Vec<String>>,
    pub prefixes: Option<Vec<String>>,
    pub tenant_namespace: Option<String>,
    pub max_qps: Option<u32>,
    pub max_docs: Option<u64>,
    pub max_collections: Option<u32>,
    pub expires_at: Option<u64>,
    pub agent_id: Option<String>,
}

impl ApiKeyPolicy {
    pub fn from_secret(raw_secret: &str, spec: CreateKeySpec, from_env_source: bool) -> Self {
        let key_hash = sha256(raw_secret.as_bytes());
        let key_id = env_key_id(&key_hash);
        Self {
            key_id,
            key_prefix: safe_key_prefix(raw_secret),
            key_hash,
            role: spec.role,
            collections: spec.collections,
            prefixes: spec.prefixes,
            tenant_namespace: spec
                .tenant_namespace
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            max_qps: spec.max_qps,
            max_docs: spec.max_docs,
            max_collections: spec.max_collections,
            expires_at: spec.expires_at,
            agent_id: spec
                .agent_id
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            from_env_source,
        }
    }

    pub fn to_public_view(&self) -> PublicKeyView {
        PublicKeyView {
            key_id: self.key_id.clone(),
            key_prefix: self.key_prefix.clone(),
            role: self.role,
            collections: self.collections.clone(),
            prefixes: self.prefixes.clone(),
            tenant_namespace: self.tenant_namespace.clone(),
            max_qps: self.max_qps,
            max_docs: self.max_docs,
            max_collections: self.max_collections,
            expires_at: self.expires_at,
            agent_id: self.agent_id.clone(),
        }
    }

    pub fn is_cluster_admin(&self) -> bool {
        self.role == Role::Admin
            && self.tenant_namespace.is_none()
            && self.collections.is_none()
            && self.prefixes.is_none()
    }

    pub fn allows_collection(&self, collection_name: &str) -> bool {
        if self.collections.is_none() && self.prefixes.is_none() {
            return true;
        }
        if let Some(ref cols) = self.collections {
            for pat in cols {
                if pat == "*" || pat == collection_name {
                    return true;
                }
                if let Some(prefix) = pat.strip_suffix('*') {
                    if collection_name.starts_with(prefix) {
                        return true;
                    }
                }
            }
        }
        if let Some(ref prefs) = self.prefixes {
            for p in prefs {
                if !p.is_empty() && collection_name.starts_with(p) {
                    return true;
                }
            }
        }
        false
    }

    /// Returns `false` if explicit collection/prefix ACLs restrict this key to zero collections.
    pub fn allows_any_collection(&self) -> bool {
        if self.collections.is_none() && self.prefixes.is_none() {
            return true;
        }
        let col_ok = self
            .collections
            .as_ref()
            .is_some_and(|c| !c.is_empty());
        let pref_ok = self
            .prefixes
            .as_ref()
            .is_some_and(|p| p.iter().any(|s| !s.is_empty()));
        col_ok || pref_ok
    }

    /// Forces `tenant_namespace` when scoped, rejecting mismatched caller namespaces with HTTP 403.
    pub fn enforce_namespace_http(&self, requested: Option<&str>) -> Result<Option<String>, HttpAuthError> {
        let req_norm = requested.filter(|s| !s.is_empty());
        if let Some(ref tenant_ns) = self.tenant_namespace {
            if let Some(req_ns) = req_norm {
                if req_ns != tenant_ns {
                    return Err(HttpAuthError {
                        status: 403,
                        message: format!(
                            "Forbidden: API key is isolated to tenant_namespace '{}', cannot access '{}'",
                            tenant_ns, req_ns
                        ),
                        retry_after_secs: None,
                    });
                }
            }
            Ok(Some(tenant_ns.clone()))
        } else {
            Ok(req_norm.map(|s| s.to_string()))
        }
    }

    /// Forces `tenant_namespace` when scoped on gRPC, rejecting mismatches with `PermissionDenied`.
    #[allow(clippy::result_large_err)]
    pub fn enforce_namespace_grpc(&self, requested: Option<&str>) -> Result<Option<String>, Status> {
        self.enforce_namespace_http(requested)
            .map_err(|e| Status::permission_denied(e.message))
    }
}

/// HTTP-oriented auth/rate-limit failure mapped to 401/403/429 status codes.
#[derive(Debug, Clone)]
pub struct HttpAuthError {
    pub status: u16,
    pub message: String,
    pub retry_after_secs: Option<u64>,
}

impl HttpAuthError {
    fn from_status(status: Status) -> Self {
        let code = match status.code() {
            tonic::Code::Unauthenticated => 401,
            tonic::Code::PermissionDenied => 403,
            tonic::Code::ResourceExhausted => 429,
            _ => 500,
        };
        Self {
            status: code,
            message: status.message().to_string(),
            retry_after_secs: if code == 429 { Some(1) } else { None },
        }
    }
}

/// Constant-time byte comparison that inspects all bytes up to `max(a.len(), b.len())`
/// without early-returning on mismatch or length difference.
#[inline]
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff: usize = a.len() ^ b.len();
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let x = a.get(i).copied().unwrap_or(0) as usize;
        let y = b.get(i).copied().unwrap_or(0) as usize;
        diff |= x ^ y;
    }
    std::hint::black_box(diff) == 0
}

#[derive(Debug, Clone, Default)]
pub struct AuthConfig {
    policies: Vec<ApiKeyPolicy>,
}

impl AuthConfig {
    /// Loads auth policy from `SUTRA_API_KEY` (admin key) and optional `SUTRA_RBAC_CONFIG` JSON.
    pub fn from_env() -> Result<Self, SutraError> {
        let admin_key = std::env::var("SUTRA_API_KEY").ok();
        let rbac_json = std::env::var("SUTRA_RBAC_CONFIG").ok();
        Self::from_parts(admin_key.as_deref(), rbac_json.as_deref())
    }

    /// Constructs auth policy from explicit admin key and optional JSON RBAC string.
    pub fn from_parts(
        admin_key: Option<&str>,
        rbac_json: Option<&str>,
    ) -> Result<Self, SutraError> {
        let mut policies_map: HashMap<[u8; 32], ApiKeyPolicy> = HashMap::new();

        if let Some(raw_admin) = admin_key {
            let trimmed = raw_admin.trim();
            if !trimmed.is_empty() {
                let p = ApiKeyPolicy::from_secret(
                    trimmed,
                    CreateKeySpec {
                        role: Role::Admin,
                        collections: None,
                        prefixes: None,
                        tenant_namespace: None,
                        max_qps: None,
                        max_docs: None,
                        max_collections: None,
                        expires_at: None,
                        agent_id: None,
                    },
                    true,
                );
                policies_map.insert(p.key_hash, p);
            }
        }

        if let Some(raw_rbac) = rbac_json {
            let trimmed = raw_rbac.trim();
            if !trimmed.is_empty() {
                let parsed: RawRbacDocument = serde_json::from_str(trimmed).map_err(|e| {
                    SutraError::Serialization(format!("Invalid SUTRA_RBAC_CONFIG JSON: {}", e))
                })?;
                let entries = match parsed {
                    RawRbacDocument::Wrapped { keys } => keys,
                    RawRbacDocument::Flat(map) => map,
                };
                for (k, raw_policy) in entries {
                    let key_trimmed = k.trim();
                    if key_trimmed.is_empty() {
                        return Err(SutraError::InvalidQuery(
                            "SUTRA_RBAC_CONFIG contains an empty API key".into(),
                        ));
                    }
                    let spec = match raw_policy {
                        RawPolicyInput::RoleOnly(role) => CreateKeySpec {
                            role,
                            collections: None,
                            prefixes: None,
                            tenant_namespace: None,
                            max_qps: None,
                            max_docs: None,
                            max_collections: None,
                            expires_at: None,
                            agent_id: None,
                        },
                        RawPolicyInput::Detailed {
                            role,
                            collections,
                            prefixes,
                            tenant_namespace,
                            max_qps,
                            max_docs,
                            max_collections,
                            expires_at,
                            agent_id,
                        } => CreateKeySpec {
                            role,
                            collections,
                            prefixes,
                            tenant_namespace,
                            max_qps,
                            max_docs,
                            max_collections,
                            expires_at,
                            agent_id,
                        },
                    };
                    let policy = ApiKeyPolicy::from_secret(key_trimmed, spec, true);
                    policies_map.insert(policy.key_hash, policy);
                }
            }
        }

        let mut policies: Vec<ApiKeyPolicy> = policies_map.into_values().collect();
        policies.sort_by(|a, b| a.key_id.cmp(&b.key_id));
        Ok(Self { policies })
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        !self.policies.is_empty()
    }

    pub fn policies(&self) -> &[ApiKeyPolicy] {
        &self.policies
    }

    #[allow(clippy::result_large_err)]
    fn authenticate_token(&self, token: Option<&str>) -> Result<Option<ApiKeyPolicy>, Status> {
        if !self.is_enabled() {
            return Ok(None);
        }
        let provided = match token {
            Some(t) if !t.trim().is_empty() => t.trim(),
            _ => return Err(Status::unauthenticated("Missing API key")),
        };

        let provided_hash = sha256(provided.as_bytes());
        // Always evaluate all configured hashes in constant time to avoid timing side channels.
        let mut matched: Option<usize> = None;
        for (idx, policy) in self.policies.iter().enumerate() {
            if constant_time_eq(&policy.key_hash, &provided_hash) {
                matched = Some(idx);
            }
        }

        match matched {
            Some(idx) => {
                let policy = &self.policies[idx];
                if let Some(exp) = policy.expires_at {
                    if now_epoch_secs() >= exp {
                        return Err(Status::unauthenticated("API key has expired"));
                    }
                }
                Ok(Some(policy.clone()))
            }
            None => Err(Status::unauthenticated("Invalid API key")),
        }
    }

    pub fn extract_token_from_http_headers(headers: &HashMap<String, String>) -> Option<String> {
        if let Some(auth_val) = headers.get("authorization") {
            let trimmed = auth_val.trim();
            if trimmed
                .as_bytes()
                .get(..7)
                .is_some_and(|p| p.eq_ignore_ascii_case(b"bearer "))
            {
                let tok = trimmed[7..].trim();
                if !tok.is_empty() {
                    return Some(tok.to_string());
                }
            }
        }
        if let Some(api_key) = headers.get("x-api-key") {
            let tok = api_key.trim();
            if !tok.is_empty() {
                return Some(tok.to_string());
            }
        }
        None
    }

    pub fn extract_token_from_grpc_metadata(metadata: &MetadataMap) -> Option<String> {
        if let Some(auth_val) = metadata.get("authorization").and_then(|v| v.to_str().ok()) {
            let trimmed = auth_val.trim();
            if trimmed
                .as_bytes()
                .get(..7)
                .is_some_and(|p| p.eq_ignore_ascii_case(b"bearer "))
            {
                let tok = trimmed[7..].trim();
                if !tok.is_empty() {
                    return Some(tok.to_string());
                }
            }
        }
        if let Some(api_key) = metadata.get("x-api-key").and_then(|v| v.to_str().ok()) {
            let tok = api_key.trim();
            if !tok.is_empty() {
                return Some(tok.to_string());
            }
        }
        None
    }

    #[allow(clippy::result_large_err)]
    pub fn authorize_grpc_metadata(
        &self,
        metadata: &MetadataMap,
        required_role: Role,
        collection: Option<&str>,
    ) -> Result<Option<ApiKeyPolicy>, Status> {
        if !self.is_enabled() {
            return Ok(None);
        }
        let token = Self::extract_token_from_grpc_metadata(metadata);
        let Some(policy) = self.authenticate_token(token.as_deref())? else {
            return Ok(None);
        };
        if policy.role < required_role {
            return Err(Status::permission_denied(format!(
                "Insufficient role: requires {:?}, got {:?}",
                required_role, policy.role
            )));
        }
        if let Some(col_name) = collection {
            if !policy.allows_collection(col_name) {
                return Err(Status::permission_denied(format!(
                    "API key is not authorized for collection '{}'",
                    col_name
                )));
            }
        }
        Ok(Some(policy))
    }

    pub fn authorize_http(
        &self,
        headers: &HashMap<String, String>,
        required_role: Role,
        collection: Option<&str>,
    ) -> Result<Option<ApiKeyPolicy>, HttpAuthError> {
        if !self.is_enabled() {
            return Ok(None);
        }
        let token = Self::extract_token_from_http_headers(headers);
        let Some(policy) = self
            .authenticate_token(token.as_deref())
            .map_err(HttpAuthError::from_status)?
        else {
            return Ok(None);
        };
        if policy.role < required_role {
            return Err(HttpAuthError {
                status: 403,
                message: format!(
                    "Insufficient role: requires {:?}, got {:?}",
                    required_role, policy.role
                ),
                retry_after_secs: None,
            });
        }
        if let Some(col_name) = collection {
            if !policy.allows_collection(col_name) {
                return Err(HttpAuthError {
                    status: 403,
                    message: format!("API key is not authorized for collection '{}'", col_name),
                    retry_after_secs: None,
                });
            }
        }
        Ok(Some(policy))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedKeysFile {
    version: u32,
    keys: Vec<ApiKeyPolicy>,
}

#[derive(Debug, Clone)]
struct TokenBucket {
    tokens: f64,
    last_refill: Instant,
    max_qps: u32,
}

impl TokenBucket {
    fn new(max_qps: u32) -> Self {
        let cap = max_qps.max(1) as f64;
        Self {
            tokens: cap,
            last_refill: Instant::now(),
            max_qps: max_qps.max(1),
        }
    }

    fn try_consume(&mut self, configured_qps: u32) -> Result<(), u64> {
        self.try_consume_cost(configured_qps, 1, false)
    }

    fn try_consume_extra(&mut self, configured_qps: u32, extra_cost: u64) -> Result<(), u64> {
        self.try_consume_cost(configured_qps, extra_cost, true)
    }

    fn try_consume_cost(
        &mut self,
        configured_qps: u32,
        cost: u64,
        allow_single_oversized_burst: bool,
    ) -> Result<(), u64> {
        if cost == 0 {
            return Ok(());
        }
        let rate = configured_qps.max(1) as f64;
        if self.max_qps != configured_qps.max(1) {
            self.max_qps = configured_qps.max(1);
            self.tokens = self.tokens.min(rate);
        }
        let now = Instant::now();
        let elapsed = now.duration_since(self.last_refill).as_secs_f64();
        if elapsed > 0.0 {
            self.tokens = (self.tokens + elapsed * rate).min(rate);
            self.last_refill = now;
        }
        let cost_f = cost as f64;
        let required = if allow_single_oversized_burst {
            cost_f.min((rate - 1.0).max(0.0))
        } else {
            cost_f.min(rate)
        };
        if self.tokens >= required {
            let max_debt = rate * 10.0;
            self.tokens = (self.tokens - cost_f).max(-max_debt);
            Ok(())
        } else {
            let deficit = (required - self.tokens).max(0.0);
            let wait_secs = (deficit / rate).ceil().max(1.0) as u64;
            Err(wait_secs)
        }
    }
}

/// Request parameters to mint a new dynamic API key via `POST /admin/keys`.
#[derive(Debug, Clone)]
pub struct CreateKeySpec {
    pub role: Role,
    pub collections: Option<Vec<String>>,
    pub prefixes: Option<Vec<String>>,
    pub tenant_namespace: Option<String>,
    pub max_qps: Option<u32>,
    pub max_docs: Option<u64>,
    pub max_collections: Option<u32>,
    pub expires_at: Option<u64>,
    pub agent_id: Option<String>,
}

/// Thread-safe, disk-persisted key registry with token-bucket rate limiting and fail-closed support.
pub struct AuthRegistry {
    config: RwLock<AuthConfig>,
    rate_limiters: Mutex<HashMap<String, TokenBucket>>,
    fail_closed: AtomicBool,
    keys_file: Option<PathBuf>,
}

impl AuthRegistry {
    pub fn new(initial: AuthConfig, data_dir: Option<&Path>) -> Self {
        Self::try_new(initial, data_dir).unwrap_or_else(|e| {
            panic!("[SutraDB] Fatal auth keys persistence error: {}", e);
        })
    }

    pub fn try_new(mut initial: AuthConfig, data_dir: Option<&Path>) -> Result<Self, SutraError> {
        let keys_file = data_dir.map(|d| d.join("keys.json"));
        if let Some(ref kf) = keys_file {
            if kf.is_file() {
                let bytes = std::fs::read(kf).map_err(|e| {
                    SutraError::Io(std::io::Error::new(
                        e.kind(),
                        format!("Failed to read '{}': {}", kf.display(), e),
                    ))
                })?;
                let parsed = serde_json::from_slice::<PersistedKeysFile>(&bytes).map_err(|e| {
                    SutraError::Serialization(format!(
                        "Failed to parse '{}': {}",
                        kf.display(),
                        e
                    ))
                })?;
                initial.policies = Self::merge_policies(initial.policies, parsed.keys);
            }
        }
        Ok(Self {
            config: RwLock::new(initial),
            rate_limiters: Mutex::new(HashMap::new()),
            fail_closed: AtomicBool::new(false),
            keys_file,
        })
    }

    pub fn keys_file_path(&self) -> Option<&Path> {
        self.keys_file.as_deref()
    }

    fn merge_policies(base: Vec<ApiKeyPolicy>, loaded: Vec<ApiKeyPolicy>) -> Vec<ApiKeyPolicy> {
        let mut seen: HashMap<String, ApiKeyPolicy> =
            base.into_iter().map(|p| (p.key_id.clone(), p)).collect();
        for p in loaded {
            seen.entry(p.key_id.clone()).or_insert(p);
        }
        let mut merged: Vec<ApiKeyPolicy> = seen.into_values().collect();
        merged.sort_by(|a, b| a.key_id.cmp(&b.key_id));
        merged
    }

    fn serialize_dynamic_keys(policies: &[ApiKeyPolicy]) -> Result<Vec<u8>, SutraError> {
        let persisted = PersistedKeysFile {
            version: 1,
            keys: policies
                .iter()
                .filter(|p| !p.from_env_source)
                .cloned()
                .collect(),
        };
        serde_json::to_vec_pretty(&persisted).map_err(|e| SutraError::Serialization(e.to_string()))
    }

    fn write_keys_file_atomic(kf: &Path, payload: &[u8]) -> Result<(), SutraError> {
        if let Some(parent) = kf.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let temp_path = crate::storage::temp_path_for(kf);
        let write_res = (|| -> Result<(), SutraError> {
            let mut opts = std::fs::OpenOptions::new();
            opts.create_new(true).write(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let mut file = opts.open(&temp_path)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                // Ensure exact 0o600 regardless of process umask before exposing data or renaming.
                file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
            }
            file.write_all(payload)?;
            file.flush()?;
            file.sync_data()?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = std::fs::remove_file(&temp_path);
            return Err(e);
        }
        if let Err(e) = std::fs::rename(&temp_path, kf) {
            let _ = std::fs::remove_file(&temp_path);
            return Err(SutraError::Io(e));
        }
        crate::storage::sync_parent_dir(kf)?;
        Ok(())
    }

    pub fn set_fail_closed(&self, enabled: bool) {
        self.fail_closed.store(enabled, Ordering::Release);
    }

    pub fn is_fail_closed(&self) -> bool {
        self.fail_closed.load(Ordering::Acquire)
    }

    pub fn is_enabled(&self) -> bool {
        self.config
            .read()
            .map(|c| c.is_enabled())
            .unwrap_or(false)
    }

    pub fn requires_auth(&self) -> bool {
        self.is_enabled() || self.is_fail_closed()
    }

    pub fn check_rate_limit(&self, policy: &ApiKeyPolicy) -> Result<(), HttpAuthError> {
        self.check_rate_limit_extra(policy, 1, false)
    }

    /// Charges the caller's token bucket for the additional items in a batch request
    /// after `authorize_http` has already consumed 1 token for the request itself.
    pub fn check_rate_limit_batch(
        &self,
        policy: &ApiKeyPolicy,
        batch_size: usize,
    ) -> Result<(), HttpAuthError> {
        let extra = (batch_size as u64).saturating_sub(1);
        if extra == 0 {
            return Ok(());
        }
        self.check_rate_limit_extra(policy, extra, true)
    }

    fn check_rate_limit_extra(
        &self,
        policy: &ApiKeyPolicy,
        cost: u64,
        is_batch_extra: bool,
    ) -> Result<(), HttpAuthError> {
        let Some(max_qps) = policy.max_qps else {
            return Ok(());
        };
        let mut guard = self.rate_limiters.lock().map_err(|_| HttpAuthError {
            status: 500,
            message: "Rate limiter lock poisoned".to_string(),
            retry_after_secs: None,
        })?;
        let bucket = guard
            .entry(policy.key_id.clone())
            .or_insert_with(|| TokenBucket::new(max_qps));
        let res = if is_batch_extra {
            bucket.try_consume_extra(max_qps, cost)
        } else {
            bucket.try_consume(max_qps)
        };
        res.map_err(|retry| HttpAuthError {
            status: 429,
            message: format!(
                "Rate limit exceeded for key '{}' (max_qps={})",
                policy.key_id, max_qps
            ),
            retry_after_secs: Some(retry),
        })
    }

    pub fn authorize_http(
        &self,
        headers: &HashMap<String, String>,
        required_role: Role,
        collection: Option<&str>,
    ) -> Result<Option<ApiKeyPolicy>, HttpAuthError> {
        let cfg = self.config.read().map_err(|_| HttpAuthError {
            status: 500,
            message: "Auth registry lock poisoned".to_string(),
            retry_after_secs: None,
        })?;
        if !cfg.is_enabled() {
            if self.is_fail_closed() {
                return Err(HttpAuthError {
                    status: 401,
                    message: "Authentication required: server bound without API keys; configure SUTRA_API_KEY/keys.json or pass --allow-insecure-no-auth".to_string(),
                    retry_after_secs: None,
                });
            }
            return Ok(None);
        }
        let policy_opt = cfg.authorize_http(headers, required_role, collection)?;
        drop(cfg);
        if let Some(ref policy) = policy_opt {
            self.check_rate_limit(policy)?;
        }
        Ok(policy_opt)
    }

    #[allow(clippy::result_large_err)]
    pub fn authorize_grpc_metadata(
        &self,
        metadata: &MetadataMap,
        required_role: Role,
        collection: Option<&str>,
    ) -> Result<Option<ApiKeyPolicy>, Status> {
        let cfg = self
            .config
            .read()
            .map_err(|_| Status::internal("Auth registry lock poisoned"))?;
        if !cfg.is_enabled() {
            if self.is_fail_closed() {
                return Err(Status::unauthenticated(
                    "Authentication required: server bound without API keys; configure SUTRA_API_KEY/keys.json or pass --allow-insecure-no-auth",
                ));
            }
            return Ok(None);
        }
        let policy_opt = cfg.authorize_grpc_metadata(metadata, required_role, collection)?;
        drop(cfg);
        if let Some(ref policy) = policy_opt {
            self.check_rate_limit(policy)
                .map_err(|e| Status::resource_exhausted(e.message))?;
        }
        Ok(policy_opt)
    }

    fn persist_dynamic_keys(&self, policies: &[ApiKeyPolicy]) -> Result<(), SutraError> {
        let Some(ref kf) = self.keys_file else {
            return Ok(());
        };
        let payload = Self::serialize_dynamic_keys(policies)?;
        Self::write_keys_file_atomic(kf, &payload)
    }

    pub fn export_persisted_keys_bytes(&self) -> Result<Vec<u8>, SutraError> {
        let cfg = self
            .config
            .read()
            .map_err(|_| SutraError::Lock("Auth registry read lock poisoned".into()))?;
        Self::serialize_dynamic_keys(&cfg.policies)
    }

    /// Restores `<data_dir>/keys.json` from validated remote bytes if it does not already exist locally,
    /// and merges the restored dynamic key policies into the active in-memory registry.
    pub fn restore_keys_from_bytes_if_missing(&self, bytes: &[u8]) -> Result<usize, SutraError> {
        let parsed = serde_json::from_slice::<PersistedKeysFile>(bytes)
            .map_err(|e| SutraError::Serialization(format!("Invalid remote keys.json: {}", e)))?;
        let Some(ref kf) = self.keys_file else {
            return Ok(0);
        };
        let mut cfg = self
            .config
            .write()
            .map_err(|_| SutraError::Lock("Auth registry write lock poisoned".into()))?;
        if kf.exists() {
            return Ok(0);
        }
        let restored_count = parsed.keys.len();
        let canonical = Self::serialize_dynamic_keys(&parsed.keys)?;
        Self::write_keys_file_atomic(kf, &canonical)?;
        let base = std::mem::take(&mut cfg.policies);
        cfg.policies = Self::merge_policies(base, parsed.keys);
        Ok(restored_count)
    }

    pub fn create_key(&self, spec: CreateKeySpec) -> Result<(String, PublicKeyView), SutraError> {
        let rand_a = uuid::Uuid::new_v4();
        let rand_b = uuid::Uuid::new_v4();
        let mut combined = [0u8; 32];
        combined[0..16].copy_from_slice(rand_a.as_bytes());
        combined[16..32].copy_from_slice(rand_b.as_bytes());
        let hex_secret = hex_encode(&combined);
        let raw_secret = format!("sk_sutra_{}", &hex_secret[..48]);
        let key_id = format!("key_{}", hex_encode(&uuid::Uuid::new_v4().as_bytes()[..8]));
        let key_hash = sha256(raw_secret.as_bytes());
        let key_prefix = safe_key_prefix(&raw_secret);

        let policy = ApiKeyPolicy {
            key_id,
            key_prefix,
            key_hash,
            role: spec.role,
            collections: spec.collections,
            prefixes: spec.prefixes,
            tenant_namespace: spec
                .tenant_namespace
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            max_qps: spec.max_qps.map(|q| q.max(1)),
            max_docs: spec.max_docs,
            max_collections: spec.max_collections,
            expires_at: spec.expires_at,
            agent_id: spec
                .agent_id
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            from_env_source: false,
        };
        let view = policy.to_public_view();

        let mut cfg = self
            .config
            .write()
            .map_err(|_| SutraError::Lock("Auth registry write lock poisoned".into()))?;
        cfg.policies.push(policy);
        cfg.policies.sort_by(|a, b| a.key_id.cmp(&b.key_id));
        if let Err(e) = self.persist_dynamic_keys(&cfg.policies) {
            cfg.policies.retain(|p| p.key_id != view.key_id);
            return Err(e);
        }
        Ok((raw_secret, view))
    }

    pub fn list_keys(&self) -> Vec<PublicKeyView> {
        self.config
            .read()
            .map(|c| c.policies.iter().map(ApiKeyPolicy::to_public_view).collect())
            .unwrap_or_default()
    }

    pub fn known_tenants(&self) -> Vec<String> {
        let Ok(cfg) = self.config.read() else {
            return Vec::new();
        };
        let mut tenants: Vec<String> = cfg
            .policies
            .iter()
            .filter_map(|p| p.tenant_namespace.clone())
            .collect();
        tenants.sort();
        tenants.dedup();
        tenants
    }

    pub fn revoke_key(&self, key_id: &str) -> Result<bool, SutraError> {
        let mut cfg = self
            .config
            .write()
            .map_err(|_| SutraError::Lock("Auth registry write lock poisoned".into()))?;
        let before = cfg.policies.len();
        cfg.policies.retain(|p| p.key_id != key_id);
        let removed = cfg.policies.len() < before;
        if removed {
            self.persist_dynamic_keys(&cfg.policies)?;
            if let Ok(mut buckets) = self.rate_limiters.lock() {
                buckets.remove(key_id);
            }
        }
        Ok(removed)
    }

    pub fn snapshot_config(&self) -> AuthConfig {
        self.config
            .read()
            .map(|c| c.clone())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_nist_vectors_and_debug_redaction() {
        assert_eq!(
            hex_encode(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_encode(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let secret = "sk_sutra_super_secret_token_value_12345";
        let pol = ApiKeyPolicy::from_secret(
            secret,
            CreateKeySpec {
                role: Role::Write,
                collections: None,
                prefixes: None,
                tenant_namespace: Some("ns_a".into()),
                max_qps: Some(10),
                max_docs: Some(100),
                max_collections: Some(5),
                expires_at: None,
                agent_id: None,
            },
            false,
        );
        let dbg = format!("{:?}", pol);
        assert!(!dbg.contains(secret));
        assert!(!dbg.contains(&hex_encode(&pol.key_hash)));
        assert!(dbg.contains("[REDACTED]"));
    }

    #[test]
    fn restore_keys_from_bytes_if_missing_writes_file_merges_and_respects_existing() {
        let dir1 = tempfile::tempdir().unwrap();
        let admin_pol = ApiKeyPolicy::from_secret(
            "sk_sutra_admin_env_secret_token_999999",
            CreateKeySpec {
                role: Role::Admin,
                collections: None,
                prefixes: None,
                tenant_namespace: None,
                max_qps: None,
                max_docs: None,
                max_collections: None,
                expires_at: None,
                agent_id: None,
            },
            true,
        );
        let base_cfg = AuthConfig {
            policies: vec![admin_pol],
        };

        let reg1 = AuthRegistry::new(base_cfg.clone(), Some(dir1.path()));
        let (tenant_secret, tenant_view) = reg1
            .create_key(CreateKeySpec {
                role: Role::Admin,
                collections: None,
                prefixes: Some(vec!["t_demo_".into()]),
                tenant_namespace: Some("t_demo".into()),
                max_qps: Some(20),
                max_docs: Some(1000),
                max_collections: Some(5),
                expires_at: None,
                agent_id: None,
            })
            .unwrap();
        let exported = reg1.export_persisted_keys_bytes().unwrap();

        // Corrupt bytes must fail without creating keys.json
        let dir2 = tempfile::tempdir().unwrap();
        let reg2 = AuthRegistry::new(base_cfg.clone(), Some(dir2.path()));
        assert!(reg2.restore_keys_from_bytes_if_missing(b"not-json").is_err());
        assert!(!dir2.path().join("keys.json").exists());

        // Valid remote bytes restore disk keys.json and load key into memory alongside env admin
        let restored = reg2.restore_keys_from_bytes_if_missing(&exported).unwrap();
        assert_eq!(restored, 1);
        assert!(dir2.path().join("keys.json").is_file());
        let keys = reg2.list_keys();
        assert!(keys.iter().any(|k| k.key_id == tenant_view.key_id));

        let mut hdrs = HashMap::new();
        hdrs.insert("authorization".into(), format!("Bearer {}", tenant_secret));
        let authed = reg2
            .authorize_http(&hdrs, Role::Read, Some("t_demo_docs"))
            .unwrap();
        assert_eq!(
            authed.and_then(|p| p.tenant_namespace).as_deref(),
            Some("t_demo")
        );

        // Must NOT overwrite existing local keys.json
        let empty_remote = br#"{"version":1,"keys":[]}"#;
        let second_restore = reg2.restore_keys_from_bytes_if_missing(empty_remote).unwrap();
        assert_eq!(second_restore, 0);
        assert!(reg2
            .list_keys()
            .iter()
            .any(|k| k.key_id == tenant_view.key_id));
    }

    #[test]
    fn per_agent_short_lived_key_expires_and_roundtrips_keys_json() {
        let dir1 = tempfile::tempdir().unwrap();
        let now_s = now_epoch_secs();
        let reg1 = AuthRegistry::new(AuthConfig { policies: vec![] }, Some(dir1.path()));

        let (expired_secret, expired_view) = reg1
            .create_key(CreateKeySpec {
                role: Role::Write,
                collections: None,
                prefixes: Some(vec!["t_agent_".into()]),
                tenant_namespace: Some("t_agent".into()),
                max_qps: Some(25),
                max_docs: None,
                max_collections: None,
                expires_at: Some(now_s.saturating_sub(5)),
                agent_id: Some(" agent_expired ".into()),
            })
            .unwrap();
        assert_eq!(expired_view.agent_id.as_deref(), Some("agent_expired"));

        let mut exp_hdrs = HashMap::new();
        exp_hdrs.insert("authorization".into(), format!("Bearer {}", expired_secret));
        let exp_err = reg1
            .authorize_http(&exp_hdrs, Role::Read, Some("t_agent_mem"))
            .unwrap_err();
        assert_eq!(exp_err.status, 401);

        let (active_secret, active_view) = reg1
            .create_key(CreateKeySpec {
                role: Role::Write,
                collections: None,
                prefixes: Some(vec!["t_agent_".into()]),
                tenant_namespace: Some("t_agent".into()),
                max_qps: Some(25),
                max_docs: None,
                max_collections: None,
                expires_at: Some(now_s.saturating_add(3600)),
                agent_id: Some("planner-bot-1".into()),
            })
            .unwrap();
        assert_eq!(active_view.agent_id.as_deref(), Some("planner-bot-1"));
        assert!(active_view.expires_at.is_some());

        let (perm_secret, perm_view) = reg1
            .create_key(CreateKeySpec {
                role: Role::Read,
                collections: None,
                prefixes: Some(vec!["t_agent_".into()]),
                tenant_namespace: Some("t_agent".into()),
                max_qps: None,
                max_docs: None,
                max_collections: None,
                expires_at: None,
                agent_id: None,
            })
            .unwrap();
        assert_eq!(perm_view.expires_at, None);
        assert_eq!(perm_view.agent_id, None);

        let exported = reg1.export_persisted_keys_bytes().unwrap();
        let dir2 = tempfile::tempdir().unwrap();
        let reg2 = AuthRegistry::new(AuthConfig { policies: vec![] }, Some(dir2.path()));
        let restored = reg2.restore_keys_from_bytes_if_missing(&exported).unwrap();
        assert_eq!(restored, 3);

        let mut act_hdrs = HashMap::new();
        act_hdrs.insert("authorization".into(), format!("Bearer {}", active_secret));
        let pol = reg2
            .authorize_http(&act_hdrs, Role::Write, Some("t_agent_mem"))
            .unwrap()
            .unwrap();
        assert_eq!(pol.agent_id.as_deref(), Some("planner-bot-1"));
        assert_eq!(pol.expires_at, active_view.expires_at);

        let mut perm_hdrs = HashMap::new();
        perm_hdrs.insert("authorization".into(), format!("Bearer {}", perm_secret));
        assert!(reg2
            .authorize_http(&perm_hdrs, Role::Read, Some("t_agent_mem"))
            .is_ok());

        // Legacy persisted JSON without agent_id / expires_at still deserializes cleanly
        let legacy_json = br#"{"version":1,"keys":[{"key_id":"key_legacy","key_prefix":"sk_sutra_leg","key_hash":"0000000000000000000000000000000000000000000000000000000000000000","role":"read"}]}"#;
        let dir3 = tempfile::tempdir().unwrap();
        let reg3 = AuthRegistry::new(AuthConfig { policies: vec![] }, Some(dir3.path()));
        assert_eq!(reg3.restore_keys_from_bytes_if_missing(legacy_json).unwrap(), 1);
    }

    #[test]
    fn scoped_admin_is_not_cluster_admin() {
        let base = ApiKeyPolicy {
            key_id: "k".into(),
            key_prefix: "sk_sutra_adm".into(),
            key_hash: [0u8; 32],
            role: Role::Admin,
            collections: None,
            prefixes: None,
            tenant_namespace: None,
            max_qps: None,
            max_docs: None,
            max_collections: None,
            expires_at: None,
            agent_id: None,
            from_env_source: false,
        };
        assert!(base.is_cluster_admin());

        let mut col_scoped = base.clone();
        col_scoped.collections = Some(vec!["sandbox".into()]);
        assert!(!col_scoped.is_cluster_admin());

        let mut wildcard_col_scoped = base.clone();
        wildcard_col_scoped.collections = Some(vec!["*".into()]);
        assert!(!wildcard_col_scoped.is_cluster_admin());

        let mut prefix_scoped = base.clone();
        prefix_scoped.prefixes = Some(vec!["dev_".into()]);
        assert!(!prefix_scoped.is_cluster_admin());

        let mut tenant_scoped = base;
        tenant_scoped.tenant_namespace = Some("ns_a".into());
        assert!(!tenant_scoped.is_cluster_admin());
    }

    #[test]
    fn corrupt_keys_json_fails_loudly_and_persisted_keys_are_0600() {
        let dir = tempfile::tempdir().unwrap();
        let kf = dir.path().join("keys.json");
        std::fs::write(&kf, b"{not valid json").unwrap();
        assert!(AuthRegistry::try_new(AuthConfig::default(), Some(dir.path())).is_err());

        std::fs::remove_file(&kf).unwrap();
        let reg = AuthRegistry::try_new(AuthConfig::default(), Some(dir.path())).unwrap();
        let _ = reg
            .create_key(CreateKeySpec {
                role: Role::Read,
                collections: None,
                prefixes: None,
                tenant_namespace: None,
                max_qps: None,
                max_docs: None,
                max_collections: None,
                expires_at: None,
                agent_id: None,
            })
            .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&kf).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
    }
}
