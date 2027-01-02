use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hmac::{Hmac, Mac};
use reqwest::header::{HeaderMap, HeaderValue};
use reqwest::{Client, Method, StatusCode};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::error::SutraError;
use crate::storage::manifest::{
    is_valid_safe_filename, lsm_dir_for_storage, manifest_path_for, segments_dir_for, wal_dir_for,
    CollectionManifest,
};
use crate::storage::segment::{
    parse_and_verify_versioned_tombstones, tombstone_file_name, verify_segment_files_crc,
};
use crate::storage::wal::{
    inspect_wal_file_strict, list_rotated_wals_sorted, parse_wal_seq, replay_wal_file_readonly,
};
use crate::storage::{atomic_write_with, bytes_crc32, sync_dir, validate_collection_name};
use std::io::Write;

type HmacSha256 = Hmac<Sha256>;

const DEFAULT_REGION: &str = "auto";
const DEFAULT_SYNC_INTERVAL_SECS: u64 = 5;

#[inline]
fn now_epoch_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn env_flag_true_with<F>(lookup: &F, key: &str) -> bool
where
    F: Fn(&str) -> Option<String>,
{
    lookup(key)
        .map(|s| {
            matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn parse_optional_env_flag_with<F>(lookup: &F, key: &str) -> Result<Option<bool>, R2Error>
where
    F: Fn(&str) -> Option<String>,
{
    let Some(raw) = lookup(key) else {
        return Ok(None);
    };
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        return Ok(None);
    }
    match trimmed.as_str() {
        "1" | "true" | "yes" | "on" => Ok(Some(true)),
        "0" | "false" | "no" | "off" => Ok(Some(false)),
        _ => Err(R2Error::Config(format!(
            "Invalid boolean value '{}' for {}",
            raw.trim(),
            key
        ))),
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn hmac_sha256(key: &[u8], data: &[u8]) -> Result<Vec<u8>, R2Error> {
    let mut mac = HmacSha256::new_from_slice(key)
        .map_err(|e| R2Error::Config(format!("HMAC key initialization failed: {}", e)))?;
    mac.update(data);
    Ok(mac.finalize().into_bytes().to_vec())
}

/// Converts UNIX epoch seconds into `(YYYYMMDD, YYYYMMDDTHHMMSSZ)` in UTC using Howard Hinnant's civil calendar algorithm.
fn format_amz_utc(unix_secs: u64) -> (String, String) {
    let days = (unix_secs / 86_400) as i64;
    let rem = unix_secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    if month <= 2 {
        year += 1;
    }

    let date = format!("{:04}{:02}{:02}", year, month, day);
    let datetime = format!("{}T{:02}{:02}{:02}Z", date, hour, minute, second);
    (date, datetime)
}

fn is_unreserved(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~')
}

fn pct_encode_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        if is_unreserved(b) {
            out.push(b as char);
        } else {
            out.push('%');
            out.push_str(&format!("{:02X}", b));
        }
    }
    out
}

fn pct_encode_path(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        if is_unreserved(b) || b == b'/' {
            out.push(b as char);
        } else {
            out.push('%');
            out.push_str(&format!("{:02X}", b));
        }
    }
    out
}

fn decode_xml_entities(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
}

fn extract_xml_tag_values(xml: &str, tag: &str) -> Vec<String> {
    let open = format!("<{}>", tag);
    let close = format!("</{}>", tag);
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(start) = rest.find(&open) {
        let after_open = &rest[start + open.len()..];
        let Some(end) = after_open.find(&close) else {
            break;
        };
        out.push(decode_xml_entities(after_open[..end].trim()));
        rest = &after_open[end + close.len()..];
    }
    out
}

fn extract_first_xml_tag(xml: &str, tag: &str) -> Option<String> {
    extract_xml_tag_values(xml, tag).into_iter().next()
}

#[derive(Clone)]
pub struct R2Config {
    pub origin: String,
    pub host_header: String,
    pub base_path: String,
    pub bucket: String,
    pub access_key_id: String,
    pub secret_access_key: String,
    pub prefix: String,
    pub region: String,
    pub auto_restore: bool,
    pub sync_interval_secs: u64,
    pub conditional_writes: bool,
}

impl std::fmt::Debug for R2Config {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("R2Config")
            .field("origin", &self.origin)
            .field("host_header", &self.host_header)
            .field("base_path", &self.base_path)
            .field("bucket", &self.bucket)
            .field("access_key_id", &"[REDACTED]")
            .field("secret_access_key", &"[REDACTED]")
            .field("prefix", &self.prefix)
            .field("region", &self.region)
            .field("auto_restore", &self.auto_restore)
            .field("sync_interval_secs", &self.sync_interval_secs)
            .field("conditional_writes", &self.conditional_writes)
            .finish()
    }
}

fn is_loopback_host(host_authority: &str) -> bool {
    let host = if let Some(rest) = host_authority.strip_prefix('[') {
        rest.split_once(']').map(|(h, _)| h).unwrap_or(rest)
    } else {
        host_authority
            .split_once(':')
            .map(|(h, _)| h)
            .unwrap_or(host_authority)
    };
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    host.parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

impl R2Config {
    pub fn is_configured_env() -> bool {
        let vars = [
            "SUTRA_R2_ENDPOINT",
            "SUTRA_R2_BUCKET",
            "SUTRA_R2_ACCESS_KEY_ID",
            "SUTRA_R2_SECRET_ACCESS_KEY",
        ];
        vars.iter()
            .all(|k| std::env::var(k).ok().is_some_and(|v| !v.trim().is_empty()))
    }

    pub fn from_env() -> Result<Option<Self>, R2Error> {
        Self::from_env_with(|k| std::env::var(k).ok())
    }

    pub(crate) fn from_env_with<F>(lookup: F) -> Result<Option<Self>, R2Error>
    where
        F: Fn(&str) -> Option<String>,
    {
        let raw_endpoint = lookup("SUTRA_R2_ENDPOINT").unwrap_or_default();
        let raw_bucket = lookup("SUTRA_R2_BUCKET").unwrap_or_default();
        let raw_key = lookup("SUTRA_R2_ACCESS_KEY_ID").unwrap_or_default();
        let raw_secret = lookup("SUTRA_R2_SECRET_ACCESS_KEY").unwrap_or_default();

        if raw_endpoint.trim().is_empty()
            || raw_bucket.trim().is_empty()
            || raw_key.trim().is_empty()
            || raw_secret.trim().is_empty()
        {
            return Ok(None);
        }

        let endpoint_trimmed = raw_endpoint.trim().trim_end_matches('/').to_string();
        let (scheme, after_scheme) = endpoint_trimmed
            .split_once("://")
            .ok_or_else(|| {
                R2Error::Config(format!(
                    "SUTRA_R2_ENDPOINT '{}' must include http:// or https://",
                    endpoint_trimmed
                ))
            })?;
        let scheme_lower = scheme.to_ascii_lowercase();
        if scheme_lower != "http" && scheme_lower != "https" {
            return Err(R2Error::Config(format!(
                "SUTRA_R2_ENDPOINT scheme '{}' is unsupported; expected http or https",
                scheme
            )));
        }
        let (host_header, base_path_raw) = match after_scheme.find('/') {
            Some(idx) => (&after_scheme[..idx], after_scheme[idx..].trim_end_matches('/')),
            None => (after_scheme, ""),
        };
        if host_header.is_empty() {
            return Err(R2Error::Config(
                "SUTRA_R2_ENDPOINT is missing host authority".into(),
            ));
        }
        if host_header.contains('@') || host_header.chars().any(|c| c.is_whitespace()) {
            return Err(R2Error::Config(
                "SUTRA_R2_ENDPOINT host authority must not contain userinfo or whitespace".into(),
            ));
        }
        if scheme_lower == "http" && !is_loopback_host(host_header) {
            return Err(R2Error::Config(format!(
                "SUTRA_R2_ENDPOINT '{}' must use https:// (plaintext http:// is allowed only for loopback hosts)",
                endpoint_trimmed
            )));
        }
        let origin = format!("{}://{}", scheme_lower, host_header);

        let bucket = raw_bucket.trim().trim_matches('/').to_string();
        let prefix = lookup("SUTRA_R2_PREFIX")
            .unwrap_or_default()
            .trim()
            .trim_matches('/')
            .to_string();
        if prefix.chars().any(|c| c.is_control())
            || prefix.contains('\\')
            || prefix.split('/').any(|seg| seg == "..")
        {
            return Err(R2Error::Config(
                "SUTRA_R2_PREFIX contains disallowed traversal or control characters".into(),
            ));
        }
        let region = lookup("SUTRA_R2_REGION")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| DEFAULT_REGION.to_string());
        let auto_restore = env_flag_true_with(&lookup, "SUTRA_R2_AUTO_RESTORE");
        let sync_interval_secs = lookup("SUTRA_R2_SYNC_INTERVAL_SECS")
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_SYNC_INTERVAL_SECS);
        let default_conditional = !endpoint_trimmed.to_ascii_lowercase().contains("backblazeb2.com");
        let conditional_writes =
            parse_optional_env_flag_with(&lookup, "SUTRA_R2_CONDITIONAL_WRITES")?
                .unwrap_or(default_conditional);

        Ok(Some(Self {
            origin,
            host_header: host_header.to_string(),
            base_path: base_path_raw.to_string(),
            bucket,
            access_key_id: raw_key.trim().to_string(),
            secret_access_key: raw_secret.trim().to_string(),
            prefix,
            region,
            auto_restore,
            sync_interval_secs,
            conditional_writes,
        }))
    }

    #[inline]
    pub fn collection_prefix(&self, collection: &str) -> String {
        if self.prefix.is_empty() {
            collection.to_string()
        } else {
            format!("{}/{}", self.prefix, collection)
        }
    }

    #[inline]
    pub fn manifest_key(&self, collection: &str) -> String {
        format!("{}/MANIFEST.json", self.collection_prefix(collection))
    }

    #[inline]
    pub fn segment_dir_prefix(&self, collection: &str, seg_dir_name: &str) -> String {
        format!(
            "{}/segments/{}/",
            self.collection_prefix(collection),
            seg_dir_name
        )
    }

    #[inline]
    pub fn segment_file_key(&self, collection: &str, seg_dir_name: &str, file_name: &str) -> String {
        format!(
            "{}/segments/{}/{}",
            self.collection_prefix(collection),
            seg_dir_name,
            file_name
        )
    }

    #[inline]
    pub fn wal_dir_prefix(&self, collection: &str) -> String {
        format!("{}/wal/", self.collection_prefix(collection))
    }

    #[inline]
    pub fn wal_file_key(&self, collection: &str, file_name: &str) -> String {
        format!("{}/wal/{}", self.collection_prefix(collection), file_name)
    }

    #[inline]
    pub fn meta_key(&self, file_name: &str) -> String {
        let clean = file_name.trim_start_matches('/');
        if self.prefix.is_empty() {
            format!("__meta/{}", clean)
        } else {
            format!("{}/__meta/{}", self.prefix, clean)
        }
    }

    #[inline]
    pub fn keys_meta_key(&self) -> String {
        self.meta_key("keys.json")
    }

    #[inline]
    pub fn root_list_prefix(&self) -> String {
        if self.prefix.is_empty() {
            String::new()
        } else {
            format!("{}/", self.prefix)
        }
    }
}

#[derive(Debug, Clone)]
pub enum R2Error {
    Config(String),
    PreconditionFailed(String),
    NotFound(String),
    Http { status: u16, body: String },
    Network(String),
    Storage(String),
}

impl std::fmt::Display for R2Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            R2Error::Config(m) => write!(f, "R2 config error: {}", m),
            R2Error::PreconditionFailed(m) => write!(f, "R2 CAS precondition failed (412): {}", m),
            R2Error::NotFound(m) => write!(f, "R2 object not found: {}", m),
            R2Error::Http { status, body } => write!(f, "R2 HTTP {}: {}", status, body),
            R2Error::Network(m) => write!(f, "R2 network error: {}", m),
            R2Error::Storage(m) => write!(f, "R2 storage error: {}", m),
        }
    }
}

impl std::error::Error for R2Error {}

impl From<SutraError> for R2Error {
    fn from(err: SutraError) -> Self {
        R2Error::Storage(err.to_string())
    }
}

impl From<std::io::Error> for R2Error {
    fn from(err: std::io::Error) -> Self {
        R2Error::Storage(err.to_string())
    }
}

#[derive(Debug, Clone)]
pub enum PutCondition {
    None,
    IfNoneMatchStar,
    IfMatch(String),
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct R2CollectionStatus {
    pub r2_synced_lsn: u64,
    pub r2_last_sync_ts: u64,
    pub generation: u64,
    pub etag: Option<String>,
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct R2BackupResult {
    pub collection: String,
    pub generation: u64,
    pub synced_lsn: u64,
    pub objects_uploaded: u64,
    pub etag: String,
    #[serde(skip)]
    pub pruned_wal_names: Vec<String>,
    #[serde(skip)]
    pub removed_gc_ids: HashSet<u64>,
}

#[derive(Debug, Clone)]
pub struct RestoredCollectionFiles {
    pub manifest: CollectionManifest,
    pub etag: Option<String>,
    pub segments_restored: usize,
    pub wal_files_restored: usize,
}

#[derive(Debug, Clone)]
pub struct RemoteCatalogManifest {
    pub name: String,
    pub manifest: CollectionManifest,
    pub etag: Option<String>,
}

pub struct R2Client {
    config: R2Config,
    http: Client,
    status: StdMutex<HashMap<String, R2CollectionStatus>>,
    keys_etag: StdMutex<Option<String>>,
}

impl R2Client {
    pub fn from_env() -> Result<Option<Arc<Self>>, R2Error> {
        let Some(cfg) = R2Config::from_env()? else {
            return Ok(None);
        };
        Self::new(cfg).map(Some)
    }

    pub fn new(config: R2Config) -> Result<Arc<Self>, R2Error> {
        let http = Client::builder()
            .use_rustls_tls()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(60))
            .build()
            .map_err(|e| R2Error::Config(format!("Failed to construct HTTP client: {}", e)))?;
        Ok(Arc::new(Self {
            config,
            http,
            status: StdMutex::new(HashMap::new()),
            keys_etag: StdMutex::new(None),
        }))
    }

    pub fn config(&self) -> &R2Config {
        &self.config
    }

    pub fn record_success(
        &self,
        collection: &str,
        synced_lsn: u64,
        generation: u64,
        etag: Option<String>,
        sync_ts: u64,
    ) {
        if let Ok(mut guard) = self.status.lock() {
            let entry = guard.entry(collection.to_string()).or_default();
            entry.r2_synced_lsn = entry.r2_synced_lsn.max(synced_lsn);
            if sync_ts > 0 {
                entry.r2_last_sync_ts = entry.r2_last_sync_ts.max(sync_ts);
            }
            entry.generation = entry.generation.max(generation);
            if etag.is_some() {
                entry.etag = etag;
            }
            entry.last_error = None;
        }
    }

    pub fn record_error(&self, collection: &str, err: &str) {
        if let Ok(mut guard) = self.status.lock() {
            let entry = guard.entry(collection.to_string()).or_default();
            entry.last_error = Some(err.to_string());
        }
    }

    pub fn seed_status_from_manifest(&self, collection: &str, manifest: &CollectionManifest) {
        if let Ok(mut guard) = self.status.lock() {
            let entry = guard.entry(collection.to_string()).or_default();
            entry.r2_synced_lsn = entry.r2_synced_lsn.max(manifest.remote_synced_lsn);
            entry.generation = entry.generation.max(manifest.generation);
            if entry.etag.is_none() {
                entry.etag = manifest.remote_etag.clone();
            }
        }
    }

    pub fn get_status(&self, collection: &str) -> R2CollectionStatus {
        self.status
            .lock()
            .ok()
            .and_then(|g| g.get(collection).cloned())
            .unwrap_or_default()
    }

    pub fn status_snapshot(&self) -> HashMap<String, R2CollectionStatus> {
        self.status
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub fn remove_status(&self, collection: &str) {
        if let Ok(mut guard) = self.status.lock() {
            guard.remove(collection);
        }
    }

    fn build_object_canonical_uri(&self, key: Option<&str>) -> String {
        let clean_bucket = pct_encode_component(&self.config.bucket);
        let prefix = if self.config.base_path.is_empty() {
            format!("/{}", clean_bucket)
        } else {
            format!(
                "{}/{}",
                pct_encode_path(&self.config.base_path),
                clean_bucket
            )
        };
        match key {
            Some(k) if !k.is_empty() => format!("{}/{}", prefix, pct_encode_path(k.trim_start_matches('/'))),
            _ => prefix,
        }
    }

    fn sign_and_build(
        &self,
        method: Method,
        canonical_uri: &str,
        query: &[(&str, &str)],
        payload: &[u8],
        extra_headers: HeaderMap,
    ) -> Result<reqwest::RequestBuilder, R2Error> {
        let now_s = now_epoch_s();
        let (date_stamp, amz_date) = format_amz_utc(now_s);
        let payload_hash = hex_lower(&Sha256::digest(payload));

        let mut encoded_query: Vec<(String, String)> = query
            .iter()
            .map(|(k, v)| (pct_encode_component(k), pct_encode_component(v)))
            .collect();
        encoded_query.sort();
        let canonical_query = encoded_query
            .iter()
            .map(|(k, v)| format!("{}={}", k, v))
            .collect::<Vec<_>>()
            .join("&");

        let url = if canonical_query.is_empty() {
            format!("{}{}", self.config.origin, canonical_uri)
        } else {
            format!("{}{}?{}", self.config.origin, canonical_uri, canonical_query)
        };

        let canonical_headers = format!(
            "host:{}\nx-amz-content-sha256:{}\nx-amz-date:{}\n",
            self.config.host_header, payload_hash, amz_date
        );
        let signed_headers = "host;x-amz-content-sha256;x-amz-date";
        let canonical_request = format!(
            "{}\n{}\n{}\n{}\n{}\n{}",
            method.as_str(),
            canonical_uri,
            canonical_query,
            canonical_headers,
            signed_headers,
            payload_hash
        );
        let scope = format!("{}/{}/s3/aws4_request", date_stamp, self.config.region);
        let canon_hash = hex_lower(&Sha256::digest(canonical_request.as_bytes()));
        let string_to_sign = format!(
            "AWS4-HMAC-SHA256\n{}\n{}\n{}",
            amz_date, scope, canon_hash
        );

        let k_secret = format!("AWS4{}", self.config.secret_access_key);
        let k_date = hmac_sha256(k_secret.as_bytes(), date_stamp.as_bytes())?;
        let k_region = hmac_sha256(&k_date, self.config.region.as_bytes())?;
        let k_service = hmac_sha256(&k_region, b"s3")?;
        let k_signing = hmac_sha256(&k_service, b"aws4_request")?;
        let signature = hex_lower(&hmac_sha256(&k_signing, string_to_sign.as_bytes())?);

        let auth_hdr = format!(
            "AWS4-HMAC-SHA256 Credential={}/{}, SignedHeaders={}, Signature={}",
            self.config.access_key_id, scope, signed_headers, signature
        );

        let mut headers = extra_headers;
        headers.insert(
            "authorization",
            HeaderValue::from_str(&auth_hdr)
                .map_err(|e| R2Error::Config(format!("Invalid Auth header: {}", e)))?,
        );
        headers.insert(
            "x-amz-date",
            HeaderValue::from_str(&amz_date)
                .map_err(|e| R2Error::Config(format!("Invalid x-amz-date header: {}", e)))?,
        );
        headers.insert(
            "x-amz-content-sha256",
            HeaderValue::from_str(&payload_hash)
                .map_err(|e| R2Error::Config(format!("Invalid sha256 header: {}", e)))?,
        );

        let mut req = self.http.request(method, url).headers(headers);
        if !payload.is_empty() {
            req = req.body(payload.to_vec());
        }
        Ok(req)
    }

    pub async fn head_object(&self, key: &str) -> Result<Option<String>, R2Error> {
        let uri = self.build_object_canonical_uri(Some(key));
        let req = self.sign_and_build(Method::HEAD, &uri, &[], &[], HeaderMap::new())?;
        let resp = req.send().await.map_err(|e| R2Error::Network(e.to_string()))?;
        let status = resp.status();
        if status == StatusCode::NOT_FOUND {
            return Ok(None);
        }
        if !status.is_success() {
            let code = status.as_u16();
            let txt = read_capped_error_text(resp).await;
            return Err(R2Error::Http { status: code, body: txt });
        }
        let etag = resp
            .headers()
            .get("etag")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        Ok(Some(etag))
    }

    pub async fn get_object(&self, key: &str) -> Result<Option<(Vec<u8>, Option<String>)>, R2Error> {
        let uri = self.build_object_canonical_uri(Some(key));
        let req = self.sign_and_build(Method::GET, &uri, &[], &[], HeaderMap::new())?;
        let resp = req.send().await.map_err(|e| R2Error::Network(e.to_string()))?;
        let status = resp.status();
        if status == StatusCode::NOT_FOUND {
            return Ok(None);
        }
        if !status.is_success() {
            let code = status.as_u16();
            let txt = read_capped_error_text(resp).await;
            return Err(R2Error::Http { status: code, body: txt });
        }
        let etag = resp
            .headers()
            .get("etag")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_string());
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| R2Error::Network(e.to_string()))?;
        Ok(Some((bytes.to_vec(), etag)))
    }

    async fn send_put_once(
        &self,
        key: &str,
        body: &[u8],
        content_type: &str,
        condition: &PutCondition,
    ) -> Result<reqwest::Response, R2Error> {
        let uri = self.build_object_canonical_uri(Some(key));
        let mut extra = HeaderMap::new();
        if let Ok(ct) = HeaderValue::from_str(content_type) {
            extra.insert("content-type", ct);
        }
        match condition {
            PutCondition::None => {}
            PutCondition::IfNoneMatchStar => {
                extra.insert("if-none-match", HeaderValue::from_static("*"));
            }
            PutCondition::IfMatch(etag) => {
                let hdr = HeaderValue::from_str(etag)
                    .map_err(|e| R2Error::Config(format!("Invalid ETag '{}': {}", etag, e)))?;
                extra.insert("if-match", hdr);
            }
        }
        let req = self.sign_and_build(Method::PUT, &uri, &[], body, extra)?;
        req.send().await.map_err(|e| R2Error::Network(e.to_string()))
    }

    pub async fn put_object(
        &self,
        key: &str,
        body: Vec<u8>,
        content_type: &str,
        condition: PutCondition,
    ) -> Result<String, R2Error> {
        let effective_condition = if self.config.conditional_writes {
            condition
        } else {
            PutCondition::None
        };

        let mut resp = self
            .send_put_once(key, &body, content_type, &effective_condition)
            .await?;

        // Backblaze B2 and similar S3 gateways reject conditional PutObject headers with 501.
        if resp.status() == StatusCode::NOT_IMPLEMENTED
            && !matches!(effective_condition, PutCondition::None)
        {
            resp = self
                .send_put_once(key, &body, content_type, &PutCondition::None)
                .await?;
        }

        let status = resp.status();
        if status == StatusCode::PRECONDITION_FAILED {
            let body_txt = read_capped_error_text(resp).await;
            return Err(R2Error::PreconditionFailed(format!(
                "CAS rejected for '{}': {}",
                key, body_txt
            )));
        }
        if !status.is_success() {
            let code = status.as_u16();
            let body_txt = read_capped_error_text(resp).await;
            return Err(R2Error::Http {
                status: code,
                body: body_txt,
            });
        }
        let etag = resp
            .headers()
            .get("etag")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        Ok(etag)
    }

    pub async fn sync_keys_bytes(&self, payload: Vec<u8>) -> Result<(), R2Error> {
        let key = self.config.keys_meta_key();
        let cached_etag = self
            .keys_etag
            .lock()
            .ok()
            .and_then(|g| g.clone())
            .filter(|s| !s.trim().is_empty());
        let condition = if let Some(etag) = cached_etag {
            PutCondition::IfMatch(etag)
        } else {
            match self.head_object(&key).await? {
                Some(etag) if !etag.trim().is_empty() => PutCondition::IfMatch(etag),
                _ => PutCondition::IfNoneMatchStar,
            }
        };
        let new_etag = self
            .put_object(&key, payload, "application/json", condition)
            .await?;
        if !new_etag.trim().is_empty() {
            if let Ok(mut g) = self.keys_etag.lock() {
                *g = Some(new_etag);
            }
        }
        Ok(())
    }

    pub async fn fetch_keys_bytes(&self) -> Result<Option<Vec<u8>>, R2Error> {
        let key = self.config.keys_meta_key();
        let Some((bytes, etag)) = self.get_object(&key).await? else {
            return Ok(None);
        };
        if let Some(e) = etag.filter(|s| !s.trim().is_empty()) {
            if let Ok(mut g) = self.keys_etag.lock() {
                *g = Some(e);
            }
        }
        Ok(Some(bytes))
    }

    pub async fn delete_object(&self, key: &str) -> Result<(), R2Error> {
        let uri = self.build_object_canonical_uri(Some(key));
        let req = self.sign_and_build(Method::DELETE, &uri, &[], &[], HeaderMap::new())?;
        let resp = req.send().await.map_err(|e| R2Error::Network(e.to_string()))?;
        let status = resp.status();
        if status == StatusCode::NOT_FOUND || status == StatusCode::NO_CONTENT || status.is_success() {
            return Ok(());
        }
        let code = status.as_u16();
        let body_txt = read_capped_error_text(resp).await;
        Err(R2Error::Http {
            status: code,
            body: body_txt,
        })
    }

    pub async fn list_objects_v2(&self, prefix: &str) -> Result<Vec<String>, R2Error> {
        let uri = self.build_object_canonical_uri(None);
        let mut keys = Vec::new();
        let mut token: Option<String> = None;

        loop {
            let mut query: Vec<(&str, &str)> = vec![("list-type", "2"), ("prefix", prefix)];
            let token_owned = token.take();
            if let Some(ref t) = token_owned {
                query.push(("continuation-token", t.as_str()));
            }
            let req = self.sign_and_build(Method::GET, &uri, &query, &[], HeaderMap::new())?;
            let resp = req.send().await.map_err(|e| R2Error::Network(e.to_string()))?;
            let status = resp.status();
            if status == StatusCode::NOT_FOUND {
                return Ok(Vec::new());
            }
            if !status.is_success() {
                let code = status.as_u16();
                let txt = read_capped_error_text(resp).await;
                return Err(R2Error::Http { status: code, body: txt });
            }
            let xml = resp.text().await.map_err(|e| R2Error::Network(e.to_string()))?;
            // Parse only <Key> elements inside <Contents> blocks when present, falling back to <Key>.
            if xml.contains("<Contents>") {
                let mut rest = xml.as_str();
                while let Some(c_start) = rest.find("<Contents>") {
                    let after = &rest[c_start + "<Contents>".len()..];
                    let Some(c_end) = after.find("</Contents>") else {
                        break;
                    };
                    if let Some(k) = extract_first_xml_tag(&after[..c_end], "Key") {
                        keys.push(k);
                    }
                    rest = &after[c_end + "</Contents>".len()..];
                }
            } else {
                keys.extend(extract_xml_tag_values(&xml, "Key"));
            }

            let is_truncated = extract_first_xml_tag(&xml, "IsTruncated")
                .is_some_and(|v| v.eq_ignore_ascii_case("true"));
            if !is_truncated {
                break;
            }
            let next_tok = extract_first_xml_tag(&xml, "NextContinuationToken");
            match next_tok {
                Some(t) if !t.is_empty() => token = Some(t),
                _ => break,
            }
        }
        Ok(keys)
    }

    /// Uploads local immutable segments, versioned tombstones, and rotated WALs first,
    /// then uploads `MANIFEST.json` last with S3 CAS (`If-Match` / `If-None-Match: *`).
    /// Never acquires collection write locks across async HTTP requests.
    pub async fn sync_collection_from_dir(
        &self,
        collection_name: &str,
        data_dir: &Path,
        force_manifest_check: bool,
    ) -> Result<Option<R2BackupResult>, R2Error> {
        self.sync_collection_from_dir_for_handle(
            collection_name,
            data_dir,
            force_manifest_check,
            None,
        )
        .await
    }

    /// Synchronized variant of [`Self::sync_collection_from_dir`] that acquires the resident
    /// `NativeCollection` write lock strictly around post-ACK local `MANIFEST.json` load,
    /// generation check, WAL/tombstone pruning, `save_atomic`, and in-memory ACK refresh
    /// (never across network I/O).
    pub async fn sync_collection_from_dir_for_handle(
        &self,
        collection_name: &str,
        data_dir: &Path,
        force_manifest_check: bool,
        resident: Option<&std::sync::Arc<tokio::sync::RwLock<crate::collection::NativeCollection>>>,
    ) -> Result<Option<R2BackupResult>, R2Error> {
        let sutra_path = data_dir.join(format!("{}.sutra", collection_name));
        let lsm_dir = lsm_dir_for_storage(&sutra_path);
        let manifest_path = manifest_path_for(&lsm_dir);

        let Some(local_manifest) = CollectionManifest::load(&manifest_path)? else {
            return Ok(None);
        };

        let start_gen = local_manifest.generation;
        let last_tracked = self.get_status(collection_name);
        let wdir = wal_dir_for(&lsm_dir);
        let rotated_wals = if wdir.is_dir() {
            list_rotated_wals_sorted(&wdir)
        } else {
            Vec::new()
        };

        let mut has_unsynced_wal = false;
        for (_, wpath) in &rotated_wals {
            if let Ok((_, sum)) = replay_wal_file_readonly(wpath) {
                if sum.max_lsn > local_manifest.remote_synced_lsn {
                    has_unsynced_wal = true;
                    break;
                }
            }
        }
        let now_s = now_epoch_s();
        let has_expired_gc = local_manifest
            .pending_gc_segments
            .iter()
            .any(|g| now_s >= g.gc_after_epoch_s);

        if !force_manifest_check
            && local_manifest.remote_etag.is_some()
            && last_tracked.generation >= start_gen
            && !has_unsynced_wal
            && !has_expired_gc
        {
            return Ok(None);
        }

        let mut uploaded: u64 = 0;

        // 1. Upload immutable segments & current versioned tombstones FIRST
        for seg_meta in &local_manifest.segments {
            let seg_dir = segments_dir_for(&lsm_dir).join(&seg_meta.dir_name);

            let sutra_local = seg_dir.join("segment.sutra");
            if !sutra_local.is_file() {
                return Err(R2Error::Storage(format!(
                    "Segment file '{}' disappeared before R2 upload",
                    seg_meta.dir_name
                )));
            }
            let sutra_key = self
                .config
                .segment_file_key(collection_name, &seg_meta.dir_name, "segment.sutra");
            if self.head_object(&sutra_key).await?.is_none() {
                let bytes = std::fs::read(&sutra_local)?;
                let _ = self
                    .put_object(&sutra_key, bytes, "application/octet-stream", PutCondition::None)
                    .await?;
                uploaded += 1;
            }

            let idx_local = seg_dir.join("segment.sutra.idx");
            if idx_local.is_file() {
                let idx_key = self.config.segment_file_key(
                    collection_name,
                    &seg_meta.dir_name,
                    "segment.sutra.idx",
                );
                if self.head_object(&idx_key).await?.is_none() {
                    let bytes = std::fs::read(&idx_local)?;
                    let _ = self
                        .put_object(&idx_key, bytes, "application/octet-stream", PutCondition::None)
                        .await?;
                    uploaded += 1;
                }
            }

            let ver_tomb_name = tombstone_file_name(seg_meta.tombstone_version);
            let ver_tomb_local = seg_dir.join(&ver_tomb_name);
            if ver_tomb_local.is_file() {
                let tkey = self.config.segment_file_key(
                    collection_name,
                    &seg_meta.dir_name,
                    &ver_tomb_name,
                );
                if self.head_object(&tkey).await?.is_none() {
                    let bytes = std::fs::read(&ver_tomb_local)?;
                    let _ = self
                        .put_object(&tkey, bytes, "application/octet-stream", PutCondition::None)
                        .await?;
                    uploaded += 1;
                }
            } else {
                let legacy_local = seg_dir.join("tombstones.rb");
                if legacy_local.is_file() {
                    let tkey = self.config.segment_file_key(
                        collection_name,
                        &seg_meta.dir_name,
                        "tombstones.rb",
                    );
                    if self.head_object(&tkey).await?.is_none() {
                        let bytes = std::fs::read(&legacy_local)?;
                        let _ = self
                            .put_object(&tkey, bytes, "application/octet-stream", PutCondition::None)
                            .await?;
                        uploaded += 1;
                    }
                }
            }
        }

        // 2. Upload rotated WAL files BEFORE MANIFEST.json
        let mut max_wal_lsn: u64 = 0;
        let mut uploaded_wal_meta: BTreeMap<String, u64> = BTreeMap::new();
        for (_seq, wpath) in &rotated_wals {
            let Some(fname) = wpath.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if !is_valid_safe_filename(fname) {
                continue;
            }
            let sum = inspect_wal_file_strict(wpath).map_err(|e| {
                R2Error::Storage(format!(
                    "Refusing to upload corrupt rotated WAL '{}': {}",
                    fname, e
                ))
            })?;
            max_wal_lsn = max_wal_lsn.max(sum.max_lsn);
            uploaded_wal_meta.insert(fname.to_string(), sum.max_lsn);
            let wkey = self.config.wal_file_key(collection_name, fname);
            if self.head_object(&wkey).await?.is_none() {
                let bytes = std::fs::read(wpath)?;
                let _ = self
                    .put_object(&wkey, bytes, "application/octet-stream", PutCondition::None)
                    .await?;
                uploaded += 1;
            }
        }

        // Re-check local manifest generation before committing CAS MANIFEST.json remotely
        let latest_disk = CollectionManifest::load(&manifest_path)?
            .ok_or_else(|| R2Error::Storage("MANIFEST.json removed mid-sync".into()))?;
        if latest_disk.generation != start_gen {
            return Err(R2Error::Storage(format!(
                "Manifest generation advanced locally ({} -> {}) during upload; retry required",
                start_gen, latest_disk.generation
            )));
        }

        let target_synced_lsn = local_manifest
            .remote_synced_lsn
            .max(local_manifest.flushed_lsn)
            .max(max_wal_lsn);

        // 3. Identify expired pending_gc_segments and commit MANIFEST.json FIRST (before any remote DELETE)
        let gc_candidates: Vec<_> = local_manifest
            .pending_gc_segments
            .iter()
            .filter(|gc| now_s >= gc.gc_after_epoch_s)
            .cloned()
            .collect();
        let gc_candidate_ids: HashSet<u64> =
            gc_candidates.iter().map(|g| g.segment_id).collect();

        let mut remote_manifest = local_manifest.clone();
        remote_manifest.remote_synced_lsn = target_synced_lsn;
        remote_manifest.remote_etag = None;
        if !gc_candidate_ids.is_empty() {
            remote_manifest
                .pending_gc_segments
                .retain(|g| !gc_candidate_ids.contains(&g.segment_id));
        }
        let manifest_payload = serde_json::to_vec_pretty(&remote_manifest)
            .map_err(|e| R2Error::Storage(e.to_string()))?;

        let need_manifest_put = force_manifest_check
            || local_manifest.remote_etag.is_none()
            || uploaded > 0
            || target_synced_lsn > local_manifest.remote_synced_lsn
            || last_tracked.generation != start_gen
            || !gc_candidate_ids.is_empty();

        let effective_etag = if need_manifest_put {
            let cond = match local_manifest.remote_etag.as_deref() {
                Some(etag) if !etag.trim().is_empty() => PutCondition::IfMatch(etag.to_string()),
                _ => PutCondition::IfNoneMatchStar,
            };
            let mkey = self.config.manifest_key(collection_name);
            let new_etag = self
                .put_object(&mkey, manifest_payload, "application/json", cond)
                .await?;
            uploaded += 1;
            new_etag
        } else {
            local_manifest.remote_etag.clone().unwrap_or_default()
        };

        // 3b. Execute remote GC ONLY AFTER MANIFEST.json commit succeeded (never leaves dangling pointers)
        let mut gc_removed_ids: HashSet<u64> = HashSet::new();
        for gc in &gc_candidates {
            let seg_prefix = self
                .config
                .segment_dir_prefix(collection_name, &gc.dir_name);
            if let Ok(keys) = self.list_objects_v2(&seg_prefix).await {
                let mut all_ok = true;
                for k in keys {
                    if self.delete_object(&k).await.is_err() {
                        all_ok = false;
                    }
                }
                if all_ok {
                    gc_removed_ids.insert(gc.segment_id);
                }
            }
        }

        // 4. Synchronized post-ACK local update & safe cleanup under resident write lock
        //    so background R2 sync never races with foreground flushes, rotations, or compactions.
        let mut col_guard = match resident {
            Some(h) => Some(h.write().await),
            None => None,
        };
        let Some(mut post_local) = CollectionManifest::load(&manifest_path)? else {
            // Collection was dropped locally mid-sync; never resurrect MANIFEST.json.
            return Ok(None);
        };
        let mut removed_wal_names: Vec<String> = Vec::new();
        let reported_synced_lsn = post_local.remote_synced_lsn.max(target_synced_lsn);

        if post_local.generation == start_gen {
            post_local.remote_synced_lsn = reported_synced_lsn;
            if !effective_etag.is_empty() {
                post_local.remote_etag = Some(effective_etag.clone());
            }
            if !gc_removed_ids.is_empty() {
                post_local
                    .pending_gc_segments
                    .retain(|g| !gc_removed_ids.contains(&g.segment_id));
            }

            // Prune local superseded versioned tombstones < synced version
            let segs_root = segments_dir_for(&lsm_dir);
            for seg_meta in &local_manifest.segments {
                let seg_dir = segs_root.join(&seg_meta.dir_name);
                let _ = prune_local_tombstones_below(&seg_dir, seg_meta.tombstone_version);
            }

            // Prune local rotated WALs whose wal_max_lsn <= min(flushed_lsn, remote_synced_lsn)
            if wdir.is_dir() {
                let mut removed_set: HashSet<String> = HashSet::new();
                for (_seq, wpath) in list_rotated_wals_sorted(&wdir) {
                    let Some(fname) = wpath.file_name().and_then(|s| s.to_str()) else {
                        continue;
                    };
                    let w_max = uploaded_wal_meta
                        .get(fname)
                        .copied()
                        .or_else(|| {
                            post_local
                                .wal_files
                                .iter()
                                .find(|w| w.file_name == fname)
                                .map(|w| w.max_lsn)
                        })
                        .unwrap_or(u64::MAX);
                    if w_max > 0
                        && w_max <= post_local.flushed_lsn
                        && w_max <= post_local.remote_synced_lsn
                        && std::fs::remove_file(&wpath).is_ok()
                    {
                        removed_set.insert(fname.to_string());
                    }
                }
                if !removed_set.is_empty() {
                    post_local
                        .wal_files
                        .retain(|w| !removed_set.contains(&w.file_name));
                    removed_wal_names = removed_set.into_iter().collect();
                }
            }

            // Persist updated remote_etag / remote_synced_lsn without advancing generation
            post_local.save_atomic(&manifest_path)?;

            if let Some(ref mut col) = col_guard {
                refresh_collection_r2_ack(
                    col,
                    start_gen,
                    post_local.remote_synced_lsn,
                    post_local.remote_etag.as_deref(),
                    &removed_wal_names,
                    &gc_removed_ids,
                );
            }

            let ts = now_epoch_s();
            self.record_success(
                collection_name,
                post_local.remote_synced_lsn,
                start_gen,
                post_local.remote_etag.clone(),
                ts,
            );
        } else if need_manifest_put && !effective_etag.is_empty() {
            // Local generation advanced mid-sync: do NOT advance remote_synced_lsn or
            // prune local rotated WALs/tombstones, but record the new remote_etag so the
            // next sync does not hit a sticky 412 PreconditionFailed with a stale ETag.
            if post_local.remote_etag.as_deref() != Some(effective_etag.as_str()) {
                post_local.remote_etag = Some(effective_etag.clone());
                post_local.save_atomic(&manifest_path)?;
                if let Some(ref mut col) = col_guard {
                    if let Some(ref mut m) = col.lsm_manifest {
                        m.remote_etag = Some(effective_etag.clone());
                    }
                }
            }
            if let Ok(mut guard) = self.status.lock() {
                let entry = guard.entry(collection_name.to_string()).or_default();
                entry.etag = Some(effective_etag.clone());
            }
        }
        drop(col_guard);

        Ok(Some(R2BackupResult {
            collection: collection_name.to_string(),
            generation: start_gen,
            synced_lsn: reported_synced_lsn,
            objects_uploaded: uploaded,
            etag: effective_etag,
            pruned_wal_names: removed_wal_names,
            removed_gc_ids: gc_removed_ids,
        }))
    }

    /// Deletes all remote objects stored under `<prefix>/<collection>/` so dropped collections
    /// are not resurrected on cold boot with `SUTRA_R2_AUTO_RESTORE=true`.
    pub async fn delete_collection_objects(&self, collection_name: &str) -> Result<usize, R2Error> {
        validate_collection_name(collection_name)?;
        let col_prefix = format!("{}/", self.config.collection_prefix(collection_name));
        let keys = self.list_objects_v2(&col_prefix).await?;
        let mut deleted = 0usize;
        for key in keys {
            self.delete_object(&key).await?;
            deleted += 1;
        }
        Ok(deleted)
    }

    /// Lists `<prefix>/*/MANIFEST.json` on R2 and fetches each collection's manifest into cold catalog metadata.
    pub async fn list_remote_collections(&self) -> Result<Vec<RemoteCatalogManifest>, R2Error> {
        let root_prefix = self.config.root_list_prefix();
        let all_keys = self.list_objects_v2(&root_prefix).await?;
        let mut names = HashSet::new();
        for key in all_keys {
            let trimmed = key.strip_prefix(&root_prefix).unwrap_or(key.as_str());
            if let Some(col_name) = trimmed.strip_suffix("/MANIFEST.json") {
                if !col_name.contains('/') && validate_collection_name(col_name).is_ok() {
                    names.insert(col_name.to_string());
                }
            }
        }
        let mut sorted: Vec<String> = names.into_iter().collect();
        sorted.sort();

        let mut out = Vec::with_capacity(sorted.len());
        for col_name in sorted {
            let mkey = self.config.manifest_key(&col_name);
            let Some((bytes, etag)) = self.get_object(&mkey).await? else {
                continue;
            };
            let mut manifest = CollectionManifest::from_bytes(&bytes)?;
            manifest.remote_etag = etag.clone();
            self.seed_status_from_manifest(&col_name, &manifest);
            out.push(RemoteCatalogManifest {
                name: col_name,
                manifest,
                etag,
            });
        }
        Ok(out)
    }

    /// Downloads `<prefix>/<collection>/MANIFEST.json`, all referenced segments, tombstones, and trailing WALs,
    /// verifies every CRC32 checksum, and stages atomically into `<data_dir>`.
    /// Caller must hold `per_collection_lock(collection_name)` and ensure resident handle is closed first.
    pub async fn restore_collection_into_dir(
        &self,
        collection_name: &str,
        data_dir: &Path,
    ) -> Result<RestoredCollectionFiles, R2Error> {
        validate_collection_name(collection_name)?;
        std::fs::create_dir_all(data_dir)?;

        let mkey = self.config.manifest_key(collection_name);
        let Some((manifest_bytes, etag)) = self.get_object(&mkey).await? else {
            return Err(R2Error::NotFound(format!(
                "No R2 MANIFEST.json found at key '{}'",
                mkey
            )));
        };

        let mut manifest = CollectionManifest::from_bytes(&manifest_bytes)?;
        manifest.remote_etag = etag.clone();
        manifest.ensure_writer_identity();

        let staging_root = data_dir.join(format!(
            ".tmp_restore_{}_{}_{}",
            collection_name,
            std::process::id(),
            now_epoch_s()
        ));
        if staging_root.exists() {
            let _ = std::fs::remove_dir_all(&staging_root);
        }
        std::fs::create_dir_all(&staging_root)?;

        let res = self
            .stage_restore_files(collection_name, &staging_root, &mut manifest)
            .await;

        let (segments_restored, wal_files_restored) = match res {
            Ok(counts) => counts,
            Err(e) => {
                let _ = std::fs::remove_dir_all(&staging_root);
                return Err(e);
            }
        };

        let final_sutra = data_dir.join(format!("{}.sutra", collection_name));
        let final_lsm = lsm_dir_for_storage(&final_sutra);
        let staging_lsm = staging_root.join(format!("{}.lsm", collection_name));

        // Clean any leftover local files for this collection before renaming staged LSM tree into place
        for p in [
            final_sutra.clone(),
            data_dir.join(format!("{}.sutra.idx", collection_name)),
            data_dir.join(format!("{}.wal", collection_name)),
            data_dir.join(format!("{}.tmp", collection_name)),
        ] {
            if p.is_file() {
                let _ = std::fs::remove_file(&p);
            }
        }
        // Atomic .bak swap: preserve previous LSM directory until new staging dir is safely renamed & fsynced.
        let mut backup_os = crate::storage::temp_path_for(&final_lsm).into_os_string();
        backup_os.push(".bak");
        let backup_lsm = std::path::PathBuf::from(backup_os);
        let had_backup = if final_lsm.exists() {
            std::fs::rename(&final_lsm, &backup_lsm)?;
            true
        } else {
            false
        };
        if let Err(e) = std::fs::rename(&staging_lsm, &final_lsm) {
            if had_backup {
                let _ = std::fs::rename(&backup_lsm, &final_lsm);
            }
            let _ = std::fs::remove_dir_all(&staging_root);
            return Err(R2Error::Storage(format!(
                "Failed to swap restored LSM dir '{}' into place: {}",
                final_lsm.display(),
                e
            )));
        }
        sync_dir(data_dir)?;
        if had_backup {
            let _ = std::fs::remove_dir_all(&backup_lsm);
        }
        let _ = std::fs::remove_dir_all(&staging_root);

        let sync_ts = now_epoch_s();
        self.record_success(
            collection_name,
            manifest.remote_synced_lsn.max(manifest.flushed_lsn),
            manifest.generation,
            etag.clone(),
            sync_ts,
        );

        Ok(RestoredCollectionFiles {
            manifest,
            etag,
            segments_restored,
            wal_files_restored,
        })
    }

    async fn stage_restore_files(
        &self,
        collection_name: &str,
        staging_root: &Path,
        manifest: &mut CollectionManifest,
    ) -> Result<(usize, usize), R2Error> {
        let staging_lsm = staging_root.join(format!("{}.lsm", collection_name));
        let segs_root = segments_dir_for(&staging_lsm);
        let wal_root = wal_dir_for(&staging_lsm);
        std::fs::create_dir_all(&segs_root)?;
        std::fs::create_dir_all(&wal_root)?;

        // 1. Download and CRC-verify every segment referenced by MANIFEST.json
        for seg_meta in &manifest.segments {
            let seg_dir = segs_root.join(&seg_meta.dir_name);
            std::fs::create_dir_all(&seg_dir)?;

            // segment.sutra
            let skey = self.config.segment_file_key(
                collection_name,
                &seg_meta.dir_name,
                "segment.sutra",
            );
            let Some((sutra_bytes, _)) = self.get_object(&skey).await? else {
                return Err(R2Error::NotFound(format!(
                    "Missing segment object '{}'",
                    skey
                )));
            };
            if seg_meta.sutra_crc32 != 0 && bytes_crc32(&sutra_bytes) != seg_meta.sutra_crc32 {
                return Err(R2Error::Storage(format!(
                    "Segment '{}' segment.sutra CRC32 verification failed during restore",
                    seg_meta.dir_name
                )));
            }
            write_synced_bytes(&seg_dir.join("segment.sutra"), &sutra_bytes)?;

            // segment.sutra.idx
            let ikey = self.config.segment_file_key(
                collection_name,
                &seg_meta.dir_name,
                "segment.sutra.idx",
            );
            match self.get_object(&ikey).await? {
                Some((idx_bytes, _)) => {
                    if seg_meta.idx_crc32 != 0 && bytes_crc32(&idx_bytes) != seg_meta.idx_crc32 {
                        return Err(R2Error::Storage(format!(
                            "Segment '{}' segment.sutra.idx CRC32 verification failed during restore",
                            seg_meta.dir_name
                        )));
                    }
                    write_synced_bytes(&seg_dir.join("segment.sutra.idx"), &idx_bytes)?;
                }
                None if seg_meta.idx_crc32 != 0 => {
                    return Err(R2Error::NotFound(format!(
                        "Missing segment index object '{}'",
                        ikey
                    )));
                }
                None => {}
            }

            // tombstones_vNNNN.rb (with fallback to legacy tombstones.rb only when unversioned & unchecksummed)
            let tomb_name = tombstone_file_name(seg_meta.tombstone_version);
            let tkey = self.config.segment_file_key(
                collection_name,
                &seg_meta.dir_name,
                &tomb_name,
            );
            if let Some((tomb_bytes, _)) = self.get_object(&tkey).await? {
                let (_bm, tcrc) = parse_and_verify_versioned_tombstones(&tomb_bytes)?;
                if seg_meta.tombstone_crc32 != 0 && tcrc != seg_meta.tombstone_crc32 {
                    return Err(R2Error::Storage(format!(
                        "Segment '{}' {} CRC32 disagrees with MANIFEST during restore",
                        seg_meta.dir_name, tomb_name
                    )));
                }
                write_synced_bytes(&seg_dir.join(&tomb_name), &tomb_bytes)?;
            } else if seg_meta.tombstone_version == 0 && seg_meta.tombstone_crc32 == 0 {
                let lkey = self.config.segment_file_key(
                    collection_name,
                    &seg_meta.dir_name,
                    "tombstones.rb",
                );
                if let Some((lbytes, _)) = self.get_object(&lkey).await? {
                    write_synced_bytes(&seg_dir.join("tombstones.rb"), &lbytes)?;
                }
            } else {
                return Err(R2Error::NotFound(format!(
                    "Missing versioned tombstone object '{}'",
                    tkey
                )));
            }

            verify_segment_files_crc(&seg_dir, seg_meta)?;
            sync_dir(&seg_dir)?;
        }

        // 2. Pull trailing rotated WALs (wal_*.swb2 with max_lsn > manifest.flushed_lsn) and verify every CRC32
        let wprefix = self.config.wal_dir_prefix(collection_name);
        let wal_keys = self.list_objects_v2(&wprefix).await?;
        let mut parsed_wals: Vec<(u64, String, String)> = Vec::new();
        for key in wal_keys {
            let fname = key
                .strip_prefix(&wprefix)
                .unwrap_or(key.as_str())
                .to_string();
            if let Some(seq) = parse_wal_seq(&fname) {
                parsed_wals.push((seq, key, fname));
            }
        }
        parsed_wals.sort_by_key(|(seq, _, _)| *seq);

        let mut kept_wals = Vec::new();
        let mut wal_files_restored = 0usize;
        for (seq, key, fname) in parsed_wals {
            manifest.next_wal_seq = manifest.next_wal_seq.max(seq.saturating_add(1));
            let Some((wbytes, _)) = self.get_object(&key).await? else {
                continue;
            };
            let actual_crc = bytes_crc32(&wbytes);
            if let Some(meta_wal) = manifest.wal_files.iter().find(|w| w.file_name == fname) {
                if meta_wal.crc32 != 0 && actual_crc != meta_wal.crc32 {
                    return Err(R2Error::Storage(format!(
                        "WAL '{}' CRC32 mismatch during R2 restore",
                        fname
                    )));
                }
            }
            let wpath = wal_root.join(&fname);
            write_synced_bytes(&wpath, &wbytes)?;
            let sum = inspect_wal_file_strict(&wpath)?;
            let needs_replay = sum.max_lsn > manifest.flushed_lsn
                || (sum.count > 0 && sum.max_lsn == 0 && manifest.flushed_lsn == 0);
            if needs_replay {
                wal_files_restored += 1;
                kept_wals.push(crate::storage::RotatedWalMeta {
                    file_name: fname,
                    min_lsn: sum.min_lsn,
                    max_lsn: sum.max_lsn,
                    crc32: actual_crc,
                    size_bytes: wbytes.len() as u64,
                });
            } else {
                let _ = std::fs::remove_file(&wpath);
            }
        }
        manifest.wal_files = kept_wals;
        manifest.save_atomic(manifest_path_for(&staging_lsm))?;
        sync_dir(&staging_lsm)?;
        sync_dir(&segs_root)?;
        sync_dir(&wal_root)?;

        Ok((manifest.segments.len(), wal_files_restored))
    }
}

const MAX_R2_ERROR_BODY_BYTES: usize = 4096;

async fn read_capped_error_text(mut resp: reqwest::Response) -> String {
    let mut out = Vec::new();
    while let Ok(Some(chunk)) = resp.chunk().await {
        let remaining = MAX_R2_ERROR_BODY_BYTES.saturating_sub(out.len());
        if remaining == 0 {
            break;
        }
        let take = chunk.len().min(remaining);
        out.extend_from_slice(&chunk[..take]);
        if out.len() >= MAX_R2_ERROR_BODY_BYTES {
            break;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn write_synced_bytes(path: &Path, data: &[u8]) -> Result<(), SutraError> {
    atomic_write_with(path, 64 * 1024, |writer| {
        writer.write_all(data)?;
        Ok(())
    })
}

fn prune_local_tombstones_below(seg_dir: &Path, keep_min_version: u64) -> usize {
    if !seg_dir.is_dir() || keep_min_version == 0 {
        return 0;
    }
    let mut removed = 0usize;
    if let Ok(entries) = std::fs::read_dir(seg_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if fname == "tombstones.rb" {
                if std::fs::remove_file(&p).is_ok() {
                    removed += 1;
                }
            } else if let Some(stem) = fname
                .strip_prefix("tombstones_v")
                .and_then(|s| s.strip_suffix(".rb"))
            {
                if let Ok(v) = stem.parse::<u64>() {
                    if v < keep_min_version && std::fs::remove_file(&p).is_ok() {
                        removed += 1;
                    }
                }
            }
        }
    }
    removed
}

/// Validates and updates `NativeCollection::lsm_manifest` with R2 ACK metadata without blocking network I/O.
pub fn refresh_collection_r2_ack(
    col: &mut crate::collection::NativeCollection,
    expected_generation: u64,
    remote_synced_lsn: u64,
    remote_etag: Option<&str>,
    wal_names_to_prune: &[String],
    removed_gc_ids: &HashSet<u64>,
) {
    let Some(ref mut m) = col.lsm_manifest else {
        return;
    };
    if m.generation != expected_generation {
        return;
    }
    m.remote_synced_lsn = m.remote_synced_lsn.max(remote_synced_lsn);
    if let Some(etag) = remote_etag {
        if !etag.is_empty() {
            m.remote_etag = Some(etag.to_string());
        }
    }
    if !wal_names_to_prune.is_empty() {
        m.wal_files.retain(|w| !wal_names_to_prune.contains(&w.file_name));
    }
    if !removed_gc_ids.is_empty() {
        m.pending_gc_segments
            .retain(|g| !removed_gc_ids.contains(&g.segment_id));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    fn base_env<'a>(endpoint: &'a str, extra: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |key: &str| {
            for &(k, v) in extra {
                if k == key {
                    return Some(v.to_string());
                }
            }
            match key {
                "SUTRA_R2_ENDPOINT" => Some(endpoint.to_string()),
                "SUTRA_R2_BUCKET" => Some("test-bucket".to_string()),
                "SUTRA_R2_ACCESS_KEY_ID" => Some("test-ak".to_string()),
                "SUTRA_R2_SECRET_ACCESS_KEY" => Some("test-sk".to_string()),
                _ => None,
            }
        }
    }

    #[derive(Debug)]
    struct RecordedRequest {
        method: String,
        path: String,
        headers: HashMap<String, String>,
    }

    type MockS3Response = (u16, Vec<(String, String)>, Vec<u8>);

    fn spawn_mock_s3(
        responses: Vec<MockS3Response>,
    ) -> (String, std::thread::JoinHandle<Vec<RecordedRequest>>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind localhost");
        let port = listener.local_addr().unwrap().port();
        let origin = format!("http://127.0.0.1:{}", port);

        let handle = std::thread::spawn(move || {
            let mut recorded = Vec::with_capacity(responses.len());
            for (status, resp_headers, body) in responses {
                let (mut stream, _) = listener.accept().expect("accept");
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));

                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let header_end;
                loop {
                    let n = stream.read(&mut tmp).expect("read headers");
                    assert!(n > 0, "unexpected EOF reading request headers");
                    buf.extend_from_slice(&tmp[..n]);
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        header_end = pos + 4;
                        break;
                    }
                }

                let head_str = String::from_utf8_lossy(&buf[..header_end - 4]);
                let mut lines = head_str.split("\r\n");
                let req_line = lines.next().unwrap_or("");
                let mut parts = req_line.split_whitespace();
                let method = parts.next().unwrap_or("").to_string();
                let path = parts.next().unwrap_or("").to_string();

                let mut headers = HashMap::new();
                for line in lines {
                    if let Some((k, v)) = line.split_once(':') {
                        headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
                    }
                }

                let content_len: usize = headers
                    .get("content-length")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                while buf.len() < header_end + content_len {
                    let n = stream.read(&mut tmp).expect("read body");
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                }

                recorded.push(RecordedRequest {
                    method,
                    path,
                    headers,
                });

                let reason = match status {
                    200 => "OK",
                    412 => "Precondition Failed",
                    501 => "Not Implemented",
                    _ => "Error",
                };
                let mut raw_resp = format!(
                    "HTTP/1.1 {} {}\r\nContent-Length: {}\r\nConnection: close\r\n",
                    status,
                    reason,
                    body.len()
                );
                for (hk, hv) in resp_headers {
                    raw_resp.push_str(&format!("{}: {}\r\n", hk, hv));
                }
                raw_resp.push_str("\r\n");
                stream.write_all(raw_resp.as_bytes()).expect("write headers");
                if !body.is_empty() {
                    stream.write_all(&body).expect("write body");
                }
                let _ = stream.flush();
            }
            recorded
        });

        (origin, handle)
    }

    fn client_for(origin: &str, conditional_writes: bool) -> Arc<R2Client> {
        let host_header = origin.strip_prefix("http://").unwrap().to_string();
        R2Client::new(R2Config {
            origin: origin.to_string(),
            host_header,
            base_path: String::new(),
            bucket: "test-bucket".to_string(),
            access_key_id: "test-ak".to_string(),
            secret_access_key: "test-sk".to_string(),
            prefix: "prod".to_string(),
            region: "auto".to_string(),
            auto_restore: false,
            sync_interval_secs: 5,
            conditional_writes,
        })
        .expect("build R2Client")
    }

    #[test]
    fn test_conditional_writes_defaults_and_overrides() {
        let r2_cfg = R2Config::from_env_with(base_env(
            "https://acct123.r2.cloudflarestorage.com",
            &[],
        ))
        .unwrap()
        .unwrap();
        assert!(r2_cfg.conditional_writes);

        let b2_cfg = R2Config::from_env_with(base_env(
            "https://s3.us-west-004.backblazeb2.com",
            &[],
        ))
        .unwrap()
        .unwrap();
        assert!(!b2_cfg.conditional_writes);

        let b2_upper_cfg = R2Config::from_env_with(base_env(
            "https://S3.US-EAST-005.BACKBLAZEB2.COM/",
            &[("SUTRA_R2_CONDITIONAL_WRITES", "")],
        ))
        .unwrap()
        .unwrap();
        assert!(!b2_upper_cfg.conditional_writes);

        let b2_override_true = R2Config::from_env_with(base_env(
            "https://s3.us-west-004.backblazeb2.com",
            &[("SUTRA_R2_CONDITIONAL_WRITES", "true")],
        ))
        .unwrap()
        .unwrap();
        assert!(b2_override_true.conditional_writes);

        let r2_override_false = R2Config::from_env_with(base_env(
            "https://acct123.r2.cloudflarestorage.com",
            &[("SUTRA_R2_CONDITIONAL_WRITES", "false")],
        ))
        .unwrap()
        .unwrap();
        assert!(!r2_override_false.conditional_writes);

        let invalid = R2Config::from_env_with(base_env(
            "https://acct123.r2.cloudflarestorage.com",
            &[("SUTRA_R2_CONDITIONAL_WRITES", "invalid")],
        ));
        assert!(matches!(invalid, Err(R2Error::Config(_))));
    }

    #[tokio::test]
    async fn test_put_object_skips_conditional_headers_when_disabled() {
        let (origin, server) = spawn_mock_s3(vec![
            (200, vec![("ETag".into(), "\"etag-1\"".into())], Vec::new()),
            (200, vec![("ETag".into(), "\"etag-2\"".into())], Vec::new()),
        ]);
        let client = client_for(&origin, false);

        let etag1 = client
            .put_object(
                "prod/demo/MANIFEST.json",
                b"{}".to_vec(),
                "application/json",
                PutCondition::IfNoneMatchStar,
            )
            .await
            .expect("put IfNoneMatchStar with conditional_writes=false");
        assert_eq!(etag1, "\"etag-1\"");

        let etag2 = client
            .put_object(
                "prod/demo/MANIFEST.json",
                b"{}".to_vec(),
                "application/json",
                PutCondition::IfMatch("\"etag-1\"".into()),
            )
            .await
            .expect("put IfMatch with conditional_writes=false");
        assert_eq!(etag2, "\"etag-2\"");

        let reqs = server.join().unwrap();
        assert_eq!(reqs.len(), 2);
        for req in &reqs {
            assert_eq!(req.method, "PUT");
            assert_eq!(req.path, "/test-bucket/prod/demo/MANIFEST.json");
            assert!(!req.headers.contains_key("if-none-match"));
            assert!(!req.headers.contains_key("if-match"));
        }
    }

    #[tokio::test]
    async fn test_put_object_retries_without_conditional_headers_on_501() {
        let (origin, server) = spawn_mock_s3(vec![
            (
                501,
                Vec::new(),
                b"<Error><Code>NotImplemented</Code></Error>".to_vec(),
            ),
            (200, vec![("ETag".into(), "\"etag-retry-1\"".into())], Vec::new()),
            (
                501,
                Vec::new(),
                b"<Error><Code>NotImplemented</Code></Error>".to_vec(),
            ),
            (200, vec![("ETag".into(), "\"etag-retry-2\"".into())], Vec::new()),
        ]);
        let client = client_for(&origin, true);

        let etag1 = client
            .put_object(
                "prod/demo/MANIFEST.json",
                b"{}".to_vec(),
                "application/json",
                PutCondition::IfNoneMatchStar,
            )
            .await
            .expect("retry after 501 for IfNoneMatchStar");
        assert_eq!(etag1, "\"etag-retry-1\"");

        let etag2 = client
            .put_object(
                "prod/demo/MANIFEST.json",
                b"{}".to_vec(),
                "application/json",
                PutCondition::IfMatch("\"etag-retry-1\"".into()),
            )
            .await
            .expect("retry after 501 for IfMatch");
        assert_eq!(etag2, "\"etag-retry-2\"");

        let reqs = server.join().unwrap();
        assert_eq!(reqs.len(), 4);
        assert_eq!(reqs[0].headers.get("if-none-match").map(String::as_str), Some("*"));
        assert!(!reqs[1].headers.contains_key("if-none-match"));
        assert!(!reqs[1].headers.contains_key("if-match"));
        assert_eq!(
            reqs[2].headers.get("if-match").map(String::as_str),
            Some("\"etag-retry-1\"")
        );
        assert!(!reqs[3].headers.contains_key("if-none-match"));
        assert!(!reqs[3].headers.contains_key("if-match"));
    }

    #[tokio::test]
    async fn test_put_object_keeps_strict_cas_on_412_and_avoids_loop_on_unconditional_501() {
        let (origin, server) = spawn_mock_s3(vec![
            (412, Vec::new(), b"PreconditionFailed".to_vec()),
            (501, Vec::new(), b"NotImplemented".to_vec()),
        ]);
        let client = client_for(&origin, true);

        let err_412 = client
            .put_object(
                "prod/demo/MANIFEST.json",
                b"{}".to_vec(),
                "application/json",
                PutCondition::IfMatch("\"stale\"".into()),
            )
            .await
            .expect_err("412 must fail without unconditional retry");
        assert!(matches!(err_412, R2Error::PreconditionFailed(_)));

        let err_501 = client
            .put_object(
                "prod/demo/MANIFEST.json",
                b"{}".to_vec(),
                "application/json",
                PutCondition::None,
            )
            .await
            .expect_err("PutCondition::None should not retry 501");
        assert!(matches!(err_501, R2Error::Http { status: 501, .. }));

        let reqs = server.join().unwrap();
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0].path, "/test-bucket/prod/demo/MANIFEST.json");
        assert_eq!(reqs[0].headers.get("if-match").map(String::as_str), Some("\"stale\""));
        assert!(!reqs[1].headers.contains_key("if-match"));
        assert!(!reqs[1].headers.contains_key("if-none-match"));
    }

    #[tokio::test]
    async fn test_meta_keys_key_layout_and_sync_fetch() {
        let with_prefix = R2Config::from_env_with(base_env(
            "https://acct123.r2.cloudflarestorage.com",
            &[("SUTRA_R2_PREFIX", "cluster-a")],
        ))
        .unwrap()
        .unwrap();
        assert_eq!(with_prefix.keys_meta_key(), "cluster-a/__meta/keys.json");

        let no_prefix = R2Config::from_env_with(base_env(
            "https://acct123.r2.cloudflarestorage.com",
            &[("SUTRA_R2_PREFIX", "")],
        ))
        .unwrap()
        .unwrap();
        assert_eq!(no_prefix.keys_meta_key(), "__meta/keys.json");

        let sample_payload = br#"{"version":1,"keys":[]}"#.to_vec();
        let (origin, server) = spawn_mock_s3(vec![
            (404, Vec::new(), Vec::new()),
            (200, vec![("ETag".into(), "\"k1\"".into())], Vec::new()),
            (200, vec![("ETag".into(), "\"k1\"".into())], sample_payload.clone()),
            (412, Vec::new(), b"precondition failed".to_vec()),
        ]);
        let client = client_for(&origin, true);
        assert_eq!(client.config().keys_meta_key(), "prod/__meta/keys.json");

        client
            .sync_keys_bytes(sample_payload.clone())
            .await
            .expect("sync_keys_bytes should upload to __meta/keys.json with If-None-Match: *");
        let fetched = client
            .fetch_keys_bytes()
            .await
            .expect("fetch_keys_bytes should succeed");
        assert_eq!(fetched.as_deref(), Some(sample_payload.as_slice()));

        let conflict = client
            .sync_keys_bytes(sample_payload.clone())
            .await
            .expect_err("stale/conflicting ETag must return PreconditionFailed");
        assert!(matches!(conflict, R2Error::PreconditionFailed(_)));

        let reqs = server.join().unwrap();
        assert_eq!(reqs.len(), 4);
        assert_eq!(reqs[0].method, "HEAD");
        assert_eq!(reqs[0].path, "/test-bucket/prod/__meta/keys.json");
        assert_eq!(reqs[1].method, "PUT");
        assert_eq!(reqs[1].path, "/test-bucket/prod/__meta/keys.json");
        assert_eq!(
            reqs[1].headers.get("if-none-match").map(String::as_str),
            Some("*")
        );
        assert_eq!(reqs[2].method, "GET");
        assert_eq!(reqs[2].path, "/test-bucket/prod/__meta/keys.json");
        assert_eq!(reqs[3].method, "PUT");
        assert_eq!(
            reqs[3].headers.get("if-match").map(String::as_str),
            Some("\"k1\"")
        );
    }

    #[test]
    fn r2_config_debug_redacts_credentials() {
        let cfg = R2Config::from_env_with(base_env(
            "https://acct123.r2.cloudflarestorage.com",
            &[
                ("SUTRA_R2_ACCESS_KEY_ID", "SUPER_SECRET_AK_99"),
                ("SUTRA_R2_SECRET_ACCESS_KEY", "SUPER_SECRET_SK_99"),
            ],
        ))
        .unwrap()
        .unwrap();
        let dbg = format!("{:?}", cfg);
        assert!(!dbg.contains("SUPER_SECRET_AK_99"));
        assert!(!dbg.contains("SUPER_SECRET_SK_99"));
        assert!(dbg.contains("[REDACTED]"));
    }

    #[tokio::test]
    async fn sync_commits_manifest_before_remote_gc() {
        let tmp = tempfile::tempdir().unwrap();
        let sutra_path = tmp.path().join("demo.sutra");
        let lsm_dir = lsm_dir_for_storage(&sutra_path);
        let seg_dir = segments_dir_for(&lsm_dir).join("seg_000001");
        std::fs::create_dir_all(&seg_dir).unwrap();
        std::fs::write(seg_dir.join("segment.sutra"), b"segdata").unwrap();

        let mut manifest = CollectionManifest::new(4, "cosine");
        manifest.generation = 2;
        manifest.next_segment_id = 2;
        manifest.remote_etag = Some("\"etag-v1\"".to_string());
        manifest.segments.push(crate::storage::SegmentMeta {
            segment_id: 1,
            dir_name: "seg_000001".to_string(),
            doc_count: 1,
            tombstone_count: 0,
            tombstone_version: 0,
            min_lsn: 1,
            max_lsn: 1,
            sutra_crc32: 0,
            idx_crc32: 0,
            ..Default::default()
        });
        manifest.pending_gc_segments.push(crate::storage::PendingGcSegment {
            segment_id: 0,
            dir_name: "seg_000000".to_string(),
            gc_after_epoch_s: 1,
        });
        manifest.save_atomic(manifest_path_for(&lsm_dir)).unwrap();

        // 1. If MANIFEST.json PUT fails, zero remote DELETE requests may be issued.
        let (fail_origin, fail_server) = spawn_mock_s3(vec![
            (200, vec![("ETag".into(), "\"s1\"".into())], Vec::new()),
            (500, Vec::new(), b"manifest put error".to_vec()),
        ]);
        let fail_client = client_for(&fail_origin, true);
        let err = fail_client
            .sync_collection_from_dir("demo", tmp.path(), true)
            .await
            .expect_err("expected manifest PUT failure");
        assert!(matches!(err, R2Error::Http { status: 500, .. }));
        let fail_reqs = fail_server.join().unwrap();
        assert!(fail_reqs.iter().all(|r| r.method != "DELETE"));

        // 2. When MANIFEST.json PUT succeeds, LIST/DELETE of expired GC runs strictly AFTER it.
        let list_xml = b"<ListBucketResult><IsTruncated>false</IsTruncated><Contents><Key>prod/demo/segments/seg_000000/segment.sutra</Key></Contents></ListBucketResult>".to_vec();
        let (ok_origin, ok_server) = spawn_mock_s3(vec![
            (200, vec![("ETag".into(), "\"s1\"".into())], Vec::new()),
            (200, vec![("ETag".into(), "\"etag-v2\"".into())], Vec::new()),
            (200, Vec::new(), list_xml),
            (200, Vec::new(), Vec::new()),
        ]);
        let ok_client = client_for(&ok_origin, true);
        let res = ok_client
            .sync_collection_from_dir("demo", tmp.path(), true)
            .await
            .expect("expected sync ok")
            .expect("expected backup result");
        assert!(res.removed_gc_ids.contains(&0));
        let ok_reqs = ok_server.join().unwrap();
        let put_manifest_idx = ok_reqs
            .iter()
            .position(|r| r.method == "PUT" && r.path.ends_with("/MANIFEST.json"))
            .expect("expected MANIFEST.json PUT");
        let delete_idx = ok_reqs
            .iter()
            .position(|r| r.method == "DELETE")
            .expect("expected remote GC DELETE");
        assert!(
            put_manifest_idx < delete_idx,
            "MANIFEST.json PUT ({}) must precede remote GC DELETE ({})",
            put_manifest_idx,
            delete_idx
        );
    }

    #[test]
    fn rejects_invalid_r2_scheme_and_traversal_prefix() {
        let bad_scheme = R2Config::from_env_with(base_env("file:///etc/passwd", &[]));
        assert!(matches!(bad_scheme, Err(R2Error::Config(_))));

        let ftp_scheme = R2Config::from_env_with(base_env("ftp://example.com", &[]));
        assert!(matches!(ftp_scheme, Err(R2Error::Config(_))));

        let dotdot_prefix = R2Config::from_env_with(base_env(
            "https://acct123.r2.cloudflarestorage.com",
            &[("SUTRA_R2_PREFIX", "prod/../escape")],
        ));
        assert!(matches!(dotdot_prefix, Err(R2Error::Config(_))));

        let ctrl_prefix = R2Config::from_env_with(base_env(
            "https://acct123.r2.cloudflarestorage.com",
            &[("SUTRA_R2_PREFIX", "prod\nheader")],
        ));
        assert!(matches!(ctrl_prefix, Err(R2Error::Config(_))));
    }

    #[tokio::test]
    async fn caps_r2_error_body_reads_at_4kb() {
        let big_body = vec![b'E'; MAX_R2_ERROR_BODY_BYTES * 4];
        let (origin, server) = spawn_mock_s3(vec![(500, Vec::new(), big_body)]);
        let client = client_for(&origin, true);
        let err = client
            .get_object("missing")
            .await
            .expect_err("expected HTTP 500 error");
        let _ = server.join().unwrap();
        match err {
            R2Error::Http { status, body } => {
                assert_eq!(status, 500);
                assert_eq!(body.len(), MAX_R2_ERROR_BODY_BYTES);
            }
            other => panic!("expected R2Error::Http, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn rejects_corrupt_rotated_wal_upload() {
        let tmp = tempfile::tempdir().unwrap();
        let lsm_dir = lsm_dir_for_storage(&tmp.path().join("walbad.sutra"));
        let wal_dir = wal_dir_for(&lsm_dir);
        std::fs::create_dir_all(&wal_dir).unwrap();
        let mut manifest = CollectionManifest::new(4, "cosine");
        manifest.generation = 1;
        manifest.save_atomic(manifest_path_for(&lsm_dir)).unwrap();
        // Write a corrupt/truncated rotated WAL frame (bad CRC / garbage bytes).
        std::fs::write(
            wal_dir.join(crate::storage::wal::wal_file_name(1)),
            b"SWB2corrupt-truncated-bytes",
        )
        .unwrap();

        let (origin, server) = spawn_mock_s3(vec![]);
        let client = client_for(&origin, true);
        let err = client
            .sync_collection_from_dir("walbad", tmp.path(), true)
            .await
            .expect_err("corrupt rotated WAL must fail sync instead of uploading");
        // Drop listener thread gracefully by verifying zero HTTP requests were sent.
        drop(client);
        let _ = std::net::TcpStream::connect(origin.trim_start_matches("http://"));
        let _ = server.join();
        assert!(
            matches!(err, R2Error::Storage(ref msg) if msg.contains("corrupt rotated WAL")),
            "unexpected error: {:?}",
            err
        );
    }

    #[test]
    fn enforces_https_only_for_non_loopback_endpoints() {
        for bad in [
            "http://s3.us-east-1.amazonaws.com",
            "http://acct.r2.cloudflarestorage.com",
            "http://localhost.evil.example:9000",
            "http://127.0.0.1.nip.io",
            "http://localhost@evil.example",
        ] {
            let err = R2Config::from_env_with(base_env(bad, &[]))
                .expect_err(&format!("expected {} to be rejected", bad));
            assert!(
                matches!(err, R2Error::Config(_)),
                "expected R2Error::Config for {}, got {:?}",
                bad,
                err
            );
        }

        for ok in [
            "https://acct.r2.cloudflarestorage.com",
            "http://localhost:9000",
            "http://127.0.0.1:8080",
            "http://[::1]:9000",
        ] {
            assert!(
                R2Config::from_env_with(base_env(ok, &[])).unwrap().is_some(),
                "expected {} to be accepted",
                ok
            );
        }
    }

    #[tokio::test]
    async fn disables_http_redirects_on_r2_client() {
        let (origin, server) = spawn_mock_s3(vec![(
            302,
            vec![("Location".into(), "http://127.0.0.1:1/should-not-follow".into())],
            Vec::new(),
        )]);
        let client = client_for(&origin, true);
        let err = client
            .get_object("meta/test")
            .await
            .expect_err("302 redirect must not be followed");
        assert!(matches!(err, R2Error::Http { status: 302, .. }));
        let reqs = server.join().unwrap();
        assert_eq!(reqs.len(), 1);
    }

    #[tokio::test]
    async fn advances_remote_etag_when_generation_bumps_mid_sync() {
        let tmp = tempfile::tempdir().unwrap();
        let sutra_path = tmp.path().join("genbump.sutra");
        let lsm_dir = lsm_dir_for_storage(&sutra_path);
        std::fs::create_dir_all(&lsm_dir).unwrap();
        let mpath = manifest_path_for(&lsm_dir);

        let mut manifest = CollectionManifest::new(4, "cosine");
        manifest.generation = 1;
        manifest.flushed_lsn = 5;
        manifest.remote_synced_lsn = 0;
        manifest.remote_etag = Some("\"etag-v1\"".to_string());
        manifest.save_atomic(&mpath).unwrap();

        // Mock S3 accepts MANIFEST.json PUT with new ETag "etag-v2", while bumping local
        // generation from 1 -> 2 before post-ACK runs (simulating concurrent foreground write).
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let origin = format!("http://127.0.0.1:{}", port);
        let mpath_bg = mpath.clone();
        let server = std::thread::spawn(move || {
            use std::io::{Read, Write};
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let mut bumped = CollectionManifest::load(&mpath_bg).unwrap().unwrap();
            bumped.generation = 2;
            bumped.flushed_lsn = 9;
            bumped.save_atomic(&mpath_bg).unwrap();
            let resp = "HTTP/1.1 200 OK\r\nETag: \"etag-v2\"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            stream.write_all(resp.as_bytes()).unwrap();
        });

        let client = client_for(&origin, true);
        let _ = client
            .sync_collection_from_dir("genbump", tmp.path(), true)
            .await
            .unwrap()
            .unwrap();
        server.join().unwrap();

        let post = CollectionManifest::load(&mpath).unwrap().unwrap();
        assert_eq!(post.generation, 2);
        assert_eq!(
            post.remote_synced_lsn, 0,
            "must NOT advance remote_synced_lsn across generation mismatch"
        );
        assert_eq!(
            post.remote_etag.as_deref(),
            Some("\"etag-v2\""),
            "must advance remote_etag after successful PUT to prevent sticky 412"
        );
    }
}
