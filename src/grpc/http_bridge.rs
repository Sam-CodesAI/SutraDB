use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{watch, RwLock, Semaphore};
use tokio::task::JoinSet;
use tonic::Status;

use crate::collection::{NativeCollection, NativeDocument, UpsertDocMeta};
use crate::fusion::TimeDecayConfig;
use crate::grpc::auth::{ApiKeyPolicy, CreateKeySpec, HttpAuthError, Role};
use crate::grpc::metrics::{classify_query_mode, MetricsRegistry};
use crate::grpc::pool::{write_manifest_for_collection_with_meta, CatalogEntry};
use crate::grpc::service::{
    max_batch_concurrency, sutra_err_to_status, wal_records_for_collection, SutraGrpcService,
    MAX_BATCH_QUERIES,
};
use crate::index::hnsw::HNSWConfig;
use crate::sparse::SparseVector;

pub const MAX_PAYLOAD_SIZE: usize = 10 * 1024 * 1024;
pub const MAX_BATCH_DOCS: usize = 10_000;
pub const MAX_AGENT_ID_LEN: usize = 128;
pub const DEFAULT_MAX_CONNECTIONS: usize = 256;
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_HNSW_EF: u64 = 100_000;
const IDLE_READ_TIMEOUT: Duration = Duration::from_secs(30);
const REQUEST_READ_TIMEOUT: Duration = Duration::from_secs(30);
const WRITE_TIMEOUT: Duration = Duration::from_secs(30);
const WORKBENCH_CSP: &str = "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'; object-src 'none'";
const WORKBENCH_HTML_TEMPLATE: &str = include_str!("../ui_assets/workbench.html");

struct HttpRequest {
    method: String,
    target: String,
    version: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

struct RequestAudit {
    req_id: String,
    key_id: Option<String>,
    tenant: Option<String>,
    agent_id: Option<String>,
}

impl RequestAudit {
    fn new(req_id: String) -> Self {
        Self {
            req_id,
            key_id: None,
            tenant: None,
            agent_id: None,
        }
    }

    fn set_policy(&mut self, policy: Option<&ApiKeyPolicy>) {
        if let Some(p) = policy {
            self.key_id = Some(p.key_id.clone());
            self.tenant = p.tenant_namespace.clone();
            self.agent_id = p.agent_id.clone();
        }
    }
}

struct HttpResponse {
    status_code: u16,
    reason: &'static str,
    content_type: &'static str,
    body: Vec<u8>,
    force_close: bool,
    csp: Option<&'static str>,
    retry_after_secs: Option<u64>,
    r2_keys_synced: Option<bool>,
}

impl HttpResponse {
    fn json(status_code: u16, value: &Value) -> Self {
        let body = serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec());
        Self {
            status_code,
            reason: reason_phrase(status_code),
            content_type: "application/json",
            body,
            force_close: false,
            csp: None,
            retry_after_secs: None,
            r2_keys_synced: None,
        }
    }

    fn text(status_code: u16, content_type: &'static str, text: String) -> Self {
        Self {
            status_code,
            reason: reason_phrase(status_code),
            content_type,
            body: text.into_bytes(),
            force_close: false,
            csp: None,
            retry_after_secs: None,
            r2_keys_synced: None,
        }
    }

    fn empty(status_code: u16) -> Self {
        Self {
            status_code,
            reason: reason_phrase(status_code),
            content_type: "text/plain; charset=utf-8",
            body: Vec::new(),
            force_close: false,
            csp: None,
            retry_after_secs: None,
            r2_keys_synced: None,
        }
    }

    fn with_csp(mut self, csp: &'static str) -> Self {
        self.csp = Some(csp);
        self
    }

    fn error(status_code: u16, msg: impl Into<String>) -> Self {
        let s = msg.into();
        let val = serde_json::json!({
            "error": s,
            "detail": s,
        });
        Self::json(status_code, &val)
    }

    fn with_force_close(mut self) -> Self {
        self.force_close = true;
        self
    }

    fn from_auth_err(err: HttpAuthError) -> Self {
        let mut resp = Self::error(err.status, err.message);
        resp.retry_after_secs = err.retry_after_secs;
        resp
    }
}

fn reason_phrase(code: u16) -> &'static str {
    match code {
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        409 => "Conflict",
        413 => "Payload Too Large",
        422 => "Unprocessable Entity",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        _ => "Unknown",
    }
}

fn status_to_http(status: Status) -> HttpResponse {
    let code = match status.code() {
        tonic::Code::InvalidArgument | tonic::Code::FailedPrecondition => 400,
        tonic::Code::Unauthenticated => 401,
        tonic::Code::PermissionDenied => 403,
        tonic::Code::NotFound => 404,
        tonic::Code::AlreadyExists => 409,
        tonic::Code::ResourceExhausted => 429,
        _ => 500,
    };
    let mut resp = HttpResponse::error(code, status.message());
    if code == 429 {
        resp.retry_after_secs = Some(1);
    }
    resp
}

fn format_utc_iso8601_now() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = dur.as_secs() as i64;
    let millis = dur.subsec_millis();
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;

    // Civil-from-days algorithm (Howard Hinnant) for UTC timestamp formatting
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if month <= 2 { 1 } else { 0 };

    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z",
        year, month, day, hour, minute, second, millis
    )
}

fn resolve_request_id(headers: &HashMap<String, String>) -> String {
    if let Some(raw) = headers.get("x-request-id") {
        let trimmed = raw.trim();
        if !trimmed.is_empty()
            && trimmed.len() <= 128
            && trimmed
                .bytes()
                .all(|b| b.is_ascii_graphic() || b == b' ')
        {
            return trimmed.to_string();
        }
    }
    uuid::Uuid::new_v4().to_string()
}

fn emit_json_access_log(
    audit: &RequestAudit,
    method: &str,
    path: &str,
    status: u16,
    elapsed: Duration,
) {
    let latency_ms = ((elapsed.as_secs_f64() * 1000.0) * 1000.0).round() / 1000.0;
    let log_line = serde_json::json!({
        "ts": format_utc_iso8601_now(),
        "req_id": audit.req_id,
        "key_id": audit.key_id,
        "tenant": audit.tenant,
        "agent_id": audit.agent_id,
        "method": method,
        "path": path,
        "status": status,
        "latency_ms": latency_ms,
    });
    println!("{}", log_line);
}

pub async fn serve_http_bridge(
    listener: TcpListener,
    service: SutraGrpcService,
    mut shutdown: watch::Receiver<bool>,
) -> std::io::Result<()> {
    let max_conns = std::env::var("SUTRA_MAX_CONNECTIONS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_MAX_CONNECTIONS);
    let conn_sem = Arc::new(Semaphore::new(max_conns));
    service.spawn_pool_reaper(shutdown.clone());

    let mut conn_tasks = JoinSet::new();
    loop {
        if *shutdown.borrow() {
            break;
        }
        while conn_tasks.try_join_next().is_some() {}

        let permit = tokio::select! {
            res = shutdown.changed() => {
                if res.is_err() || *shutdown.borrow() {
                    break;
                }
                continue;
            }
            p_res = Arc::clone(&conn_sem).acquire_owned() => {
                match p_res {
                    Ok(p) => p,
                    Err(_) => break,
                }
            }
        };

        tokio::select! {
            res = shutdown.changed() => {
                drop(permit);
                if res.is_err() || *shutdown.borrow() {
                    break;
                }
            }
            accept_res = listener.accept() => {
                match accept_res {
                    Ok((stream, _peer)) => {
                        let svc = service.clone();
                        let conn_shutdown = shutdown.clone();
                        conn_tasks.spawn(async move {
                            let _permit = permit;
                            handle_connection(stream, svc, conn_shutdown).await;
                        });
                    }
                    Err(e) => {
                        drop(permit);
                        eprintln!("[SutraDB] HTTP bridge accept error: {}", e);
                    }
                }
            }
        }
    }
    drop(listener);
    let _ = tokio::time::timeout(Duration::from_secs(5), async {
        while conn_tasks.join_next().await.is_some() {}
    })
    .await;
    conn_tasks.abort_all();
    Ok(())
}

async fn handle_connection(
    mut stream: TcpStream,
    service: SutraGrpcService,
    mut shutdown: watch::Receiver<bool>,
) {
    let mut buf: Vec<u8> = Vec::with_capacity(8192);

    loop {
        if *shutdown.borrow() && buf.is_empty() {
            break;
        }
        let read_res = if buf.is_empty() {
            tokio::select! {
                res = read_http_request(&mut stream, &mut buf) => res,
                _ = async {
                    while !*shutdown.borrow() {
                        if shutdown.changed().await.is_err() {
                            break;
                        }
                    }
                } => {
                    if buf.is_empty() {
                        break;
                    }
                    read_http_request(&mut stream, &mut buf).await
                }
            }
        } else {
            read_http_request(&mut stream, &mut buf).await
        };

        match read_res {
            Ok(Some(req)) => {
                let start = Instant::now();
                let req_id = resolve_request_id(&req.headers);
                let method_log = req.method.clone();
                let path_log = req
                    .target
                    .split_once('?')
                    .map(|(p, _)| p)
                    .unwrap_or(&req.target)
                    .to_string();

                let conn_hdr = req
                    .headers
                    .get("connection")
                    .map(|s| s.to_ascii_lowercase())
                    .unwrap_or_default();
                let wants_close = if req.version == "HTTP/1.0" {
                    !conn_hdr.contains("keep-alive")
                } else {
                    conn_hdr.contains("close")
                };

                let req_origin = req.headers.get("origin").cloned();
                let is_head = method_log == "HEAD";
                let mut audit = RequestAudit::new(req_id);
                let resp = route_request(&service, req, &mut audit).await;
                if resp.status_code >= 400 {
                    service.metrics().record_error();
                }
                let close_after = wants_close || resp.force_close || *shutdown.borrow();
                let auth_enabled = service.auth_registry().requires_auth();

                let write_res = write_http_response(
                    &mut stream,
                    &resp,
                    !close_after,
                    req_origin.as_deref(),
                    &audit.req_id,
                    auth_enabled,
                    is_head,
                )
                .await;
                emit_json_access_log(&audit, &method_log, &path_log, resp.status_code, start.elapsed());

                if write_res.is_err() || close_after {
                    break;
                }
            }
            Ok(None) => break,
            Err(early_resp) => {
                let req_id = uuid::Uuid::new_v4().to_string();
                let auth_enabled = service.auth_registry().requires_auth();
                let _ = write_http_response(&mut stream, &early_resp, false, None, &req_id, auth_enabled, false).await;
                let audit = RequestAudit::new(req_id);
                emit_json_access_log(&audit, "BAD_REQUEST", "/", early_resp.status_code, Duration::ZERO);
                break;
            }
        }
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn is_valid_header_name(name: &str) -> bool {
    !name.is_empty()
        && name.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(
                    b,
                    b'!' | b'#' | b'$' | b'%' | b'&' | b'\'' | b'*' | b'+' | b'-' | b'.' | b'^' | b'_' | b'`' | b'|' | b'~'
                )
        })
}

async fn read_with_deadline(
    stream: &mut TcpStream,
    tmp: &mut [u8],
    deadline: Option<tokio::time::Instant>,
) -> Result<usize, bool> {
    let wait = match deadline {
        Some(dl) => {
            let now = tokio::time::Instant::now();
            if now >= dl {
                return Err(true);
            }
            IDLE_READ_TIMEOUT.min(dl.duration_since(now))
        }
        None => IDLE_READ_TIMEOUT,
    };
    match tokio::time::timeout(wait, stream.read(tmp)).await {
        Ok(Ok(n)) => Ok(n),
        Ok(Err(_)) => Err(false),
        Err(_) => Err(true),
    }
}

async fn read_http_request(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
) -> Result<Option<HttpRequest>, HttpResponse> {
    let mut deadline: Option<tokio::time::Instant> = if buf.is_empty() {
        None
    } else {
        Some(tokio::time::Instant::now() + REQUEST_READ_TIMEOUT)
    };

    let header_end = loop {
        if let Some(pos) = find_header_end(buf) {
            break pos;
        }
        if buf.len() > MAX_HEADER_BYTES {
            return Err(
                HttpResponse::error(431, "Request headers exceed maximum allowed size")
                    .with_force_close(),
            );
        }

        let mut tmp = [0u8; 4096];
        let n = match read_with_deadline(stream, &mut tmp, deadline).await {
            Ok(n) => n,
            Err(timed_out) => {
                if buf.is_empty() || !timed_out {
                    return Ok(None);
                }
                return Err(
                    HttpResponse::error(408, "Request header read timeout").with_force_close()
                );
            }
        };
        if n == 0 {
            if buf.is_empty() {
                return Ok(None);
            }
            return Err(HttpResponse::error(400, "Incomplete HTTP request").with_force_close());
        }
        if deadline.is_none() {
            deadline = Some(tokio::time::Instant::now() + REQUEST_READ_TIMEOUT);
        }
        buf.extend_from_slice(&tmp[..n]);
    };

    let deadline = deadline.unwrap_or_else(|| tokio::time::Instant::now() + REQUEST_READ_TIMEOUT);
    let head_bytes = buf[..header_end].to_vec();
    buf.drain(..header_end + 4);

    let head_str = std::str::from_utf8(&head_bytes)
        .map_err(|_| HttpResponse::error(400, "Invalid UTF-8 in HTTP headers").with_force_close())?;

    let mut lines = head_str.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| HttpResponse::error(400, "Empty HTTP request").with_force_close())?;
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| HttpResponse::error(400, "Missing HTTP method").with_force_close())?
        .to_ascii_uppercase();
    let target = parts
        .next()
        .ok_or_else(|| HttpResponse::error(400, "Missing request target").with_force_close())?
        .to_string();
    let version = parts
        .next()
        .ok_or_else(|| HttpResponse::error(400, "Missing HTTP version").with_force_close())?
        .to_ascii_uppercase();
    if parts.next().is_some() || (version != "HTTP/1.1" && version != "HTTP/1.0") {
        return Err(HttpResponse::error(400, "Unsupported HTTP request line").with_force_close());
    }

    let mut headers = HashMap::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let Some((raw_k, raw_v)) = line.split_once(':') else {
            return Err(HttpResponse::error(400, "Malformed HTTP header").with_force_close());
        };
        if !is_valid_header_name(raw_k) {
            return Err(HttpResponse::error(400, "Invalid HTTP header name").with_force_close());
        }
        let key = raw_k.to_ascii_lowercase();
        let val = raw_v.trim().to_string();
        if let Some(prev) = headers.get(&key) {
            if matches!(
                key.as_str(),
                "content-length" | "transfer-encoding" | "authorization" | "x-api-key" | "host"
            ) {
                if key == "content-length" && prev == &val {
                    continue;
                }
                return Err(HttpResponse::error(
                    400,
                    format!("Duplicate '{}' header is not allowed", key),
                )
                .with_force_close());
            }
        }
        headers.insert(key, val);
    }

    let has_te = headers.contains_key("transfer-encoding");
    let has_cl = headers.contains_key("content-length");
    if has_te && has_cl {
        return Err(HttpResponse::error(
            400,
            "Conflicting Transfer-Encoding and Content-Length headers",
        )
        .with_force_close());
    }

    let is_chunked = if let Some(te) = headers.get("transfer-encoding") {
        if te.eq_ignore_ascii_case("chunked") {
            true
        } else {
            return Err(
                HttpResponse::error(501, "Unsupported Transfer-Encoding").with_force_close()
            );
        }
    } else {
        false
    };

    let body = if is_chunked {
        read_chunked_body(stream, buf, deadline).await?
    } else if let Some(cl_str) = headers.get("content-length") {
        if cl_str.is_empty() || !cl_str.bytes().all(|b| b.is_ascii_digit()) {
            return Err(
                HttpResponse::error(400, "Invalid Content-Length header").with_force_close()
            );
        }
        let content_length = cl_str.parse::<usize>().map_err(|_| {
            HttpResponse::error(400, "Invalid Content-Length header").with_force_close()
        })?;
        if content_length > MAX_PAYLOAD_SIZE {
            return Err(HttpResponse::error(
                413,
                "Payload exceeds maximum allowed size of 10MB",
            )
            .with_force_close());
        }
        read_exact_body(stream, buf, content_length, deadline).await?
    } else {
        Vec::new()
    };

    Ok(Some(HttpRequest {
        method,
        target,
        version,
        headers,
        body,
    }))
}

async fn read_exact_body(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
    content_length: usize,
    deadline: tokio::time::Instant,
) -> Result<Vec<u8>, HttpResponse> {
    while buf.len() < content_length {
        let mut tmp = [0u8; 8192];
        let n = match read_with_deadline(stream, &mut tmp, Some(deadline)).await {
            Ok(n) => n,
            Err(true) => {
                return Err(
                    HttpResponse::error(408, "Timeout reading request body").with_force_close()
                );
            }
            Err(false) => {
                return Err(
                    HttpResponse::error(400, "Connection closed while reading body")
                        .with_force_close(),
                );
            }
        };
        if n == 0 {
            return Err(HttpResponse::error(400, "Unexpected EOF in request body").with_force_close());
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    let body = buf.drain(..content_length).collect();
    Ok(body)
}

async fn read_line_from_buf(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
    deadline: tokio::time::Instant,
) -> Result<String, HttpResponse> {
    loop {
        if let Some(pos) = buf.windows(2).position(|w| w == b"\r\n") {
            let line_bytes: Vec<u8> = buf.drain(..pos).collect();
            buf.drain(..2);
            return String::from_utf8(line_bytes).map_err(|_| {
                HttpResponse::error(400, "Invalid UTF-8 in chunked framing").with_force_close()
            });
        }
        if buf.len() > MAX_HEADER_BYTES {
            return Err(HttpResponse::error(400, "Chunk header too large").with_force_close());
        }
        let mut tmp = [0u8; 4096];
        let n = match read_with_deadline(stream, &mut tmp, Some(deadline)).await {
            Ok(n) => n,
            Err(_) => {
                return Err(HttpResponse::error(408, "Timeout reading chunked body").with_force_close());
            }
        };
        if n == 0 {
            return Err(HttpResponse::error(400, "Unexpected EOF in chunked body").with_force_close());
        }
        buf.extend_from_slice(&tmp[..n]);
    }
}

async fn read_chunked_body(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
    deadline: tokio::time::Instant,
) -> Result<Vec<u8>, HttpResponse> {
    let mut decoded = Vec::new();
    loop {
        let size_line = read_line_from_buf(stream, buf, deadline).await?;
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        if size_hex.is_empty() || !size_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(HttpResponse::error(400, "Invalid chunk size in Transfer-Encoding: chunked")
                .with_force_close());
        }
        let chunk_size = usize::from_str_radix(size_hex, 16).map_err(|_| {
            HttpResponse::error(400, "Invalid chunk size in Transfer-Encoding: chunked")
                .with_force_close()
        })?;
        if chunk_size == 0 {
            let mut trailer_bytes: usize = 0;
            loop {
                let trailer = read_line_from_buf(stream, buf, deadline).await?;
                if trailer.is_empty() {
                    break;
                }
                trailer_bytes = trailer_bytes.saturating_add(trailer.len() + 2);
                if trailer_bytes > MAX_HEADER_BYTES {
                    return Err(HttpResponse::error(
                        431,
                        "Chunked trailers exceed maximum allowed size",
                    )
                    .with_force_close());
                }
            }
            break;
        }
        if decoded.len().saturating_add(chunk_size) > MAX_PAYLOAD_SIZE {
            return Err(HttpResponse::error(
                413,
                "Payload exceeds maximum allowed size of 10MB",
            )
            .with_force_close());
        }
        let chunk_bytes = read_exact_body(stream, buf, chunk_size, deadline).await?;
        decoded.extend_from_slice(&chunk_bytes);
        let crlf = read_exact_body(stream, buf, 2, deadline).await?;
        if crlf != b"\r\n" {
            return Err(HttpResponse::error(400, "Malformed chunk terminator").with_force_close());
        }
    }
    Ok(decoded)
}

fn resolve_cors_origin_with(
    raw_origins: Option<&str>,
    req_origin: Option<&str>,
    auth_enabled: bool,
) -> (Option<String>, bool) {
    let trimmed = raw_origins.unwrap_or("").trim();
    if trimmed.is_empty() {
        if auth_enabled {
            return (None, true);
        }
        return (Some("*".to_string()), false);
    }
    if trimmed == "*" {
        return (Some("*".to_string()), false);
    }
    let Some(origin) = req_origin else {
        return (None, true);
    };
    if origin.contains('\r') || origin.contains('\n') {
        return (None, true);
    }
    let allowed = trimmed
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .any(|pat| pat == "*" || pat == origin);
    if allowed {
        (Some(origin.to_string()), true)
    } else {
        (None, true)
    }
}

fn resolve_cors_origin(req_origin: Option<&str>, auth_enabled: bool) -> (Option<String>, bool) {
    let raw = std::env::var("SUTRA_CORS_ORIGINS").ok();
    resolve_cors_origin_with(raw.as_deref(), req_origin, auth_enabled)
}

async fn write_http_response(
    stream: &mut TcpStream,
    resp: &HttpResponse,
    keep_alive: bool,
    req_origin: Option<&str>,
    req_id: &str,
    auth_enabled: bool,
    suppress_body: bool,
) -> std::io::Result<()> {
    let conn_val = if keep_alive { "keep-alive" } else { "close" };
    let mut head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: {}\r\nX-Request-Id: {}\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nReferrer-Policy: no-referrer\r\n",
        resp.status_code,
        resp.reason,
        resp.content_type,
        resp.body.len(),
        conn_val,
        req_id
    );
    if let Some(secs) = resp.retry_after_secs {
        head.push_str(&format!("Retry-After: {}\r\n", secs.max(1)));
    }
    if let Some(synced) = resp.r2_keys_synced {
        head.push_str(&format!("X-Sutra-R2-Keys-Synced: {}\r\n", synced));
    }
    if let Some(csp) = resp.csp {
        head.push_str("Content-Security-Policy: ");
        head.push_str(csp);
        head.push_str("\r\n");
    }
    let (cors_origin, add_vary) = resolve_cors_origin(req_origin, auth_enabled);
    if let Some(origin) = cors_origin {
        head.push_str("Access-Control-Allow-Origin: ");
        head.push_str(&origin);
        head.push_str("\r\nAccess-Control-Allow-Methods: GET, POST, PUT, PATCH, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, X-API-Key, X-Request-Id\r\nAccess-Control-Expose-Headers: X-Request-Id, Retry-After\r\n");
    }
    if add_vary {
        head.push_str("Vary: Origin\r\n");
    }
    head.push_str("\r\n");

    tokio::time::timeout(WRITE_TIMEOUT, async {
        stream.write_all(head.as_bytes()).await?;
        if !suppress_body && !resp.body.is_empty() {
            stream.write_all(&resp.body).await?;
        }
        stream.flush().await
    })
    .await
    .map_err(|_| std::io::Error::new(std::io::ErrorKind::TimedOut, "HTTP response write timeout"))?
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode(input: &str, plus_as_space: bool) -> Result<String, ()> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' => {
                if i + 2 >= bytes.len() {
                    return Err(());
                }
                let hi = hex_val(bytes[i + 1]).ok_or(())?;
                let lo = hex_val(bytes[i + 2]).ok_or(())?;
                out.push((hi << 4) | lo);
                i += 3;
            }
            b'+' if plus_as_space => {
                out.push(b' ');
                i += 1;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8(out).map_err(|_| ())
}

fn parse_query_params(raw_query: &str) -> Result<HashMap<String, String>, ()> {
    let mut params = HashMap::new();
    if raw_query.is_empty() {
        return Ok(params);
    }
    for pair in raw_query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        let key = percent_decode(k, true)?;
        let val = percent_decode(v, true)?;
        params.insert(key, val);
    }
    Ok(params)
}

fn col_stats_json(col: &NativeCollection, tenant_ns: Option<&str>) -> Value {
    let mut val = col.stats();
    if let Some(obj) = val.as_object_mut() {
        if let Some(ns) = tenant_ns {
            let scoped_count = col.list_active_documents_in_namespace(Some(ns), 0, 0).0;
            obj.insert("count".to_string(), Value::from(scoped_count));
        }
        obj.insert(
            "wal_records".to_string(),
            Value::from(wal_records_for_collection(col)),
        );
        obj.insert("is_dirty".to_string(), Value::from(col.dirty_index));
    }
    val
}

fn cold_entry_stats_json(ce: &CatalogEntry, tenant_ns: Option<&str>) -> Value {
    let count = match tenant_ns {
        Some(ns) => ce.namespace_doc_counts.get(ns).copied().unwrap_or(0),
        None => ce.doc_count_hint,
    };
    serde_json::json!({
        "name": ce.name,
        "count": count,
        "dimension": ce.dimension,
        "metric": ce.metric.as_str(),
        "enable_wal": ce.enable_wal,
        "disk_bytes": ce.disk_bytes_hint,
        "resident": false,
        "wal_records": 0,
        "is_dirty": false,
    })
}

fn sparse_to_json(sv: &Option<SparseVector>) -> Value {
    match sv {
        None => Value::Null,
        Some(s) => {
            let mut m = Map::new();
            for (&idx, &val) in s.indices.iter().zip(s.values.iter()) {
                m.insert(idx.to_string(), Value::from(val));
            }
            Value::Object(m)
        }
    }
}

fn native_doc_to_json(
    doc: &NativeDocument,
    vec_opt: Option<&[f32]>,
    include_vector: bool,
) -> Value {
    let mut obj = Map::new();
    obj.insert("id".to_string(), Value::String(doc.id.clone()));
    obj.insert("text".to_string(), Value::String(doc.text.clone()));
    obj.insert("metadata".to_string(), doc.metadata.clone());
    obj.insert(
        "namespace".to_string(),
        match &doc.namespace {
            Some(ns) => Value::String(ns.clone()),
            None => Value::Null,
        },
    );
    obj.insert(
        "sparse_vector".to_string(),
        sparse_to_json(&doc.sparse_vector),
    );
    obj.insert(
        "colbert_tokens".to_string(),
        match &doc.colbert_tokens {
            Some(toks) => serde_json::to_value(toks).unwrap_or(Value::Null),
            None => Value::Null,
        },
    );
    if include_vector {
        obj.insert(
            "vector".to_string(),
            vec_opt
                .map(|v| serde_json::to_value(v).unwrap_or(Value::Null))
                .unwrap_or(Value::Null),
        );
    }
    Value::Object(obj)
}

fn parse_f32_vec(val: &Value, field_name: &str) -> Result<Vec<f32>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("'{}' must be an array of numbers", field_name))?;
    let mut out = Vec::with_capacity(arr.len());
    for elem in arr {
        let num = elem
            .as_f64()
            .ok_or_else(|| format!("'{}' must contain only finite numbers", field_name))?;
        let f = num as f32;
        if !f.is_finite() {
            return Err(format!("'{}' contains non-finite float", field_name));
        }
        out.push(f);
    }
    Ok(out)
}

fn parse_sparse_vector_json(val: &Value) -> Result<Option<SparseVector>, String> {
    if val.is_null() {
        return Ok(None);
    }
    let obj = val
        .as_object()
        .ok_or_else(|| "sparse_vector must be a JSON object".to_string())?;

    if obj.contains_key("indices") || obj.contains_key("values") {
        let indices_val = obj
            .get("indices")
            .ok_or_else(|| "sparse_vector must contain 'indices' and 'values'".to_string())?;
        let values_val = obj
            .get("values")
            .ok_or_else(|| "sparse_vector must contain 'indices' and 'values'".to_string())?;

        let idx_arr = indices_val
            .as_array()
            .ok_or_else(|| "sparse_vector.indices must be an array of integers".to_string())?;
        let val_arr = values_val
            .as_array()
            .ok_or_else(|| "sparse_vector.values must be an array of numbers".to_string())?;

        let mut indices = Vec::with_capacity(idx_arr.len());
        for item in idx_arr {
            let u = item
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| "sparse_vector.indices must contain u32 integers".to_string())?;
            indices.push(u);
        }

        let mut values = Vec::with_capacity(val_arr.len());
        for item in val_arr {
            let f = item
                .as_f64()
                .map(|v| v as f32)
                .filter(|v| v.is_finite())
                .ok_or_else(|| "sparse_vector.values must contain finite numbers".to_string())?;
            values.push(f);
        }

        let sv = SparseVector::try_new(indices, values).map_err(|e| e.to_string())?;
        return Ok(Some(sv));
    }

    let mut pairs: Vec<(u32, f32)> = Vec::with_capacity(obj.len());
    for (k, v) in obj {
        let idx = k
            .parse::<u32>()
            .map_err(|_| format!("Invalid sparse_vector index key '{}'", k))?;
        let weight = v
            .as_f64()
            .map(|x| x as f32)
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("Invalid sparse_vector weight for key '{}'", k))?;
        pairs.push((idx, weight));
    }
    pairs.sort_by_key(|p| p.0);
    let indices = pairs.iter().map(|p| p.0).collect();
    let values = pairs.iter().map(|p| p.1).collect();
    let sv = SparseVector::try_new(indices, values).map_err(|e| e.to_string())?;
    Ok(Some(sv))
}

fn parse_colbert_tokens_json(val: &Value) -> Result<Option<Vec<Vec<f32>>>, String> {
    if val.is_null() {
        return Ok(None);
    }
    let arr = val
        .as_array()
        .ok_or_else(|| "colbert_tokens must be an array of token vectors".to_string())?;
    let mut tokens = Vec::with_capacity(arr.len());
    for tok_val in arr {
        let vec = parse_f32_vec(tok_val, "colbert_tokens[]")?;
        if vec.is_empty() {
            return Err("colbert_tokens[] cannot contain empty token vectors".to_string());
        }
        tokens.push(vec);
    }
    Ok(Some(tokens))
}

fn parse_json_body(body: &[u8]) -> Result<Value, HttpResponse> {
    if body.is_empty() {
        return Ok(Value::Object(Map::new()));
    }
    serde_json::from_slice(body)
        .map_err(|e| HttpResponse::error(400, format!("Invalid JSON body: {}", e)))
}

fn parse_optional_json_body(body: &[u8]) -> Result<Value, HttpResponse> {
    if body.iter().all(|b| b.is_ascii_whitespace()) {
        return Ok(Value::Object(Map::new()));
    }
    serde_json::from_slice(body)
        .map_err(|e| HttpResponse::error(400, format!("Invalid JSON body: {}", e)))
}

fn parse_string_list_field(obj: &Map<String, Value>, key: &str) -> Result<Option<Vec<String>>, HttpResponse> {
    match obj.get(key) {
        Some(v) if !v.is_null() => {
            let arr = v
                .as_array()
                .ok_or_else(|| HttpResponse::error(400, format!("Field '{}' must be an array of strings", key)))?;
            let mut out = Vec::with_capacity(arr.len());
            for elem in arr {
                let s = elem
                    .as_str()
                    .ok_or_else(|| HttpResponse::error(400, format!("All '{}' entries must be strings", key)))?;
                out.push(s.to_string());
            }
            Ok(Some(out))
        }
        _ => Ok(None),
    }
}

fn validate_tenant_namespace_input(raw: &str) -> Result<String, &'static str> {
    let t = raw.trim();
    if t.is_empty()
        || t.len() > 128
        || t.contains("..")
        || t.chars()
            .any(|c| c.is_control() || c.is_whitespace() || c == '/' || c == '\\')
    {
        return Err("Invalid 'tenant_namespace'");
    }
    Ok(t.to_string())
}

fn validate_agent_id_input(raw: &str) -> Result<String, &'static str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("'agent_id' must not be empty");
    }
    if trimmed.len() > MAX_AGENT_ID_LEN {
        return Err("'agent_id' must be at most 128 characters");
    }
    if trimmed.chars().any(|c| c.is_control()) {
        return Err("'agent_id' must not contain control characters");
    }
    Ok(trimmed.to_string())
}

fn authorize_cluster_admin(
    service: &SutraGrpcService,
    headers: &HashMap<String, String>,
    audit: &mut RequestAudit,
) -> Result<Option<ApiKeyPolicy>, HttpResponse> {
    let policy = service
        .auth_registry()
        .authorize_http(headers, Role::Admin, None)
        .map_err(HttpResponse::from_auth_err)?;
    audit.set_policy(policy.as_ref());
    if let Some(ref p) = policy {
        if !p.is_cluster_admin() {
            return Err(HttpResponse::error(
                403,
                "Forbidden: cluster-wide admin key (without tenant_namespace) required",
            ));
        }
    }
    Ok(policy)
}

async fn authorize_http_and_audit(
    service: &SutraGrpcService,
    headers: &HashMap<String, String>,
    required_role: Role,
    collection: Option<&str>,
    audit: &mut RequestAudit,
) -> Result<Option<ApiKeyPolicy>, HttpResponse> {
    let policy = service
        .auth_registry()
        .authorize_http(headers, required_role, collection)
        .map_err(HttpResponse::from_auth_err)?;
    audit.set_policy(policy.as_ref());
    if let Some(col_name) = collection {
        service
            .ensure_tenant_collection_access(policy.as_ref(), col_name)
            .await
            .map_err(|s| status_to_http(*s))?;
    }
    Ok(policy)
}

async fn execute_json_query(
    col_arc: Arc<RwLock<NativeCollection>>,
    payload: &Value,
    metrics: &MetricsRegistry,
    policy: Option<&ApiKeyPolicy>,
) -> Result<Value, HttpResponse> {
    let start = Instant::now();
    let obj = payload
        .as_object()
        .ok_or_else(|| HttpResponse::error(400, "Query payload must be a JSON object"))?;

    let raw_ns = match obj.get("namespace") {
        Some(v) if !v.is_null() => Some(
            v.as_str()
                .ok_or_else(|| HttpResponse::error(400, "'namespace' must be a string"))?,
        ),
        _ => None,
    };
    let namespace_owned = if let Some(p) = policy {
        p.enforce_namespace_http(raw_ns)
            .map_err(HttpResponse::from_auth_err)?
    } else {
        raw_ns.filter(|s| !s.is_empty()).map(|s| s.to_string())
    };

    let vector = match obj.get("vector") {
        Some(v) if !v.is_null() => Some(parse_f32_vec(v, "vector").map_err(|e| HttpResponse::error(400, e))?),
        _ => None,
    };

    let text = match obj.get("text") {
        Some(v) if !v.is_null() => {
            let s = v
                .as_str()
                .ok_or_else(|| HttpResponse::error(400, "'text' must be a string"))?;
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(s.to_string())
            }
        }
        _ => None,
    };

    let sparse_vector = match obj.get("sparse_vector") {
        Some(v) => parse_sparse_vector_json(v).map_err(|e| HttpResponse::error(400, e))?,
        None => None,
    };

    let colbert_tokens = match obj.get("colbert_tokens") {
        Some(v) => parse_colbert_tokens_json(v).map_err(|e| HttpResponse::error(400, e))?,
        None => None,
    };

    let has_any_signal = vector.is_some()
        || text.is_some()
        || sparse_vector.as_ref().is_some_and(|sv| !sv.is_empty())
        || colbert_tokens.as_ref().is_some_and(|ct| !ct.is_empty());
    if !has_any_signal {
        return Err(HttpResponse::error(
            400,
            "Query must specify at least one of vector, text, sparse_vector, or colbert_tokens",
        ));
    }

    let filter_owned = match obj.get("filter") {
        Some(v) if !v.is_null() => {
            if !v.is_object() {
                return Err(HttpResponse::error(400, "'filter' must be a JSON object"));
            }
            crate::filter::FilterEngine::validate(Some(v))
                .map_err(|e| status_to_http(sutra_err_to_status(e)))?;
            Some(v.clone())
        }
        _ => None,
    };

    let top_k: usize = match obj.get("top_k") {
        Some(v) if !v.is_null() => {
            let k = v
                .as_u64()
                .ok_or_else(|| HttpResponse::error(400, "'top_k' must be a positive integer"))?;
            if k == 0 || k > 10_000 {
                return Err(HttpResponse::error(400, "'top_k' must be between 1 and 10000"));
            }
            k as usize
        }
        _ => 10,
    };

    let hybrid = match obj.get("hybrid") {
        Some(v) if !v.is_null() => v
            .as_bool()
            .ok_or_else(|| HttpResponse::error(400, "'hybrid' must be a boolean"))?,
        _ => true,
    };

    let alpha = match obj.get("alpha") {
        Some(v) if !v.is_null() => {
            let a = v
                .as_f64()
                .map(|x| x as f32)
                .filter(|x| x.is_finite() && (0.0..=1.0).contains(x))
                .ok_or_else(|| HttpResponse::error(400, "'alpha' must be between 0.0 and 1.0"))?;
            Some(a)
        }
        _ => None,
    };

    let rrf_constant: usize = match obj.get("rrf_constant") {
        Some(v) if !v.is_null() => {
            let c = v
                .as_u64()
                .ok_or_else(|| HttpResponse::error(400, "'rrf_constant' must be >= 1"))?;
            if c == 0 || c > 1_000_000 {
                return Err(HttpResponse::error(400, "'rrf_constant' must be between 1 and 1000000"));
            }
            c as usize
        }
        _ => 60,
    };

    let parse_weight = |key: &str| -> Result<f32, HttpResponse> {
        match obj.get(key) {
            Some(v) if !v.is_null() => v
                .as_f64()
                .map(|x| x as f32)
                .filter(|x| x.is_finite() && *x >= 0.0)
                .ok_or_else(|| HttpResponse::error(400, format!("'{}' must be >= 0.0", key))),
            _ => Ok(1.0),
        }
    };

    let dense_weight = parse_weight("dense_weight")?;
    let bm25_weight = parse_weight("bm25_weight")?;
    let sparse_weight = parse_weight("sparse_weight")?;
    let colbert_weight = parse_weight("colbert_weight")?;

    let use_ann: Option<bool> = match obj.get("use_ann") {
        Some(v) if !v.is_null() => Some(
            v.as_bool()
                .ok_or_else(|| HttpResponse::error(400, "'use_ann' must be a boolean"))?,
        ),
        _ => None,
    };

    let rerank_k: Option<usize> = match obj.get("rerank_k") {
        Some(v) if !v.is_null() => {
            let rk = v
                .as_u64()
                .ok_or_else(|| HttpResponse::error(400, "'rerank_k' must be a positive integer"))?;
            if rk == 0 || rk > 100_000 {
                return Err(HttpResponse::error(
                    400,
                    "'rerank_k' must be between 1 and 100000",
                ));
            }
            Some(rk as usize)
        }
        _ => None,
    };

    let time_decay = match obj.get("time_decay") {
        Some(v) if !v.is_null() => Some(
            TimeDecayConfig::from_json_value(v)
                .map_err(|e| status_to_http(sutra_err_to_status(e)))?,
        ),
        _ => None,
    };

    let col = col_arc.read_owned().await;
    let col_name = col.name.clone();
    let effective_ann = col.resolve_use_ann(use_ann);
    let mode = classify_query_mode(
        &col,
        vector.is_some(),
        text.is_some(),
        sparse_vector.as_ref().is_some_and(|sv| !sv.is_empty()),
        colbert_tokens.as_ref().is_some_and(|ct| !ct.is_empty()),
        hybrid,
        effective_ann,
    );
    let metric_tenant = policy
        .and_then(|p| p.tenant_namespace.clone())
        .or_else(|| namespace_owned.clone());
    let search_results = tokio::task::spawn_blocking(move || {
        col.query_with_options_and_decay(
            vector.as_deref(),
            text.as_deref(),
            sparse_vector.as_ref(),
            colbert_tokens.as_deref(),
            namespace_owned.as_deref(),
            filter_owned.as_ref(),
            top_k,
            hybrid,
            alpha,
            rrf_constant,
            dense_weight,
            bm25_weight,
            sparse_weight,
            colbert_weight,
            use_ann,
            rerank_k,
            time_decay.as_ref(),
        )
    })
    .await
    .map_err(|_| HttpResponse::error(500, "Query execution failed"))?
    .map_err(|e| status_to_http(sutra_err_to_status(e)))?;

    let results_json: Vec<Value> = search_results
        .into_iter()
        .map(|r| {
            serde_json::json!({
                "id": r.id,
                "score": r.score,
                "text": r.text,
                "metadata": r.metadata,
                "dense_score": r.dense_score,
                "bm25_score": r.bm25_score,
                "sparse_score": r.sparse_score,
                "colbert_score": r.colbert_score,
                "namespace": r.namespace,
            })
        })
        .collect();

    let elapsed = start.elapsed();
    metrics.record_query_for_tenant(&col_name, mode, elapsed.as_secs_f64(), metric_tenant.as_deref());
    let latency_micros = elapsed.as_micros() as u64;
    Ok(serde_json::json!({
        "count": results_json.len(),
        "results": results_json,
        "latency_micros": latency_micros,
    }))
}

async fn route_request(
    service: &SutraGrpcService,
    req: HttpRequest,
    audit: &mut RequestAudit,
) -> HttpResponse {
    if req.method == "OPTIONS" {
        return HttpResponse::empty(204);
    }

    let (raw_path, raw_query) = match req.target.split_once('?') {
        Some((p, q)) => (p, q),
        None => (req.target.as_str(), ""),
    };

    let query_params = match parse_query_params(raw_query) {
        Ok(qp) => qp,
        Err(()) => return HttpResponse::error(400, "Malformed query string encoding"),
    };
    if query_params.iter().any(|(k, v)| k.contains('\0') || v.contains('\0')) {
        return HttpResponse::error(400, "Malformed NUL byte in query parameters");
    }

    let trimmed_path = raw_path.trim_end_matches('/');
    let segments: Vec<String> = if trimmed_path.is_empty() || trimmed_path == "/" {
        Vec::new()
    } else {
        let mut decoded = Vec::new();
        for seg in trimmed_path.trim_start_matches('/').split('/') {
            match percent_decode(seg, false) {
                Ok(s) if !s.contains('\0') => decoded.push(s),
                Ok(_) => return HttpResponse::error(400, "Malformed NUL byte in URL path"),
                Err(()) => return HttpResponse::error(400, "Malformed percent-encoding in URL path"),
            }
        }
        decoded
    };

    let seg_refs: Vec<&str> = segments.iter().map(|s| s.as_str()).collect();

    match (req.method.as_str(), seg_refs.as_slice()) {
        // Minimal public health endpoint leaking zero collection counts or keys
        ("GET" | "HEAD", []) | ("GET" | "HEAD", ["health"]) => {
            HttpResponse::json(200, &serde_json::json!({ "status": "ok" }))
        }

        // Public Workbench UI with strict CSP
        ("GET", ["ui"]) | ("GET", ["dashboard"]) => {
            let html = WORKBENCH_HTML_TEMPLATE.replace("__VERSION__", env!("CARGO_PKG_VERSION"));
            HttpResponse::text(200, "text/html; charset=utf-8", html).with_csp(WORKBENCH_CSP)
        }

        // POST /admin/keys (Cluster-Admin only; mints hashed key and returns raw secret ONCE)
        ("POST", ["admin", "keys"]) => {
            if let Err(resp) = authorize_cluster_admin(service, &req.headers, audit) {
                return resp;
            }
            let body = match parse_optional_json_body(&req.body) {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            let Some(obj) = body.as_object() else {
                return HttpResponse::error(400, "Request body must be a JSON object");
            };
            let role = match obj.get("role") {
                Some(v) if !v.is_null() => {
                    let Some(s) = v.as_str() else {
                        return HttpResponse::error(400, "'role' must be a string");
                    };
                    match Role::from_str_strict(s) {
                        Ok(r) => r,
                        Err(e) => return HttpResponse::error(400, e),
                    }
                }
                _ => Role::Read,
            };
            let tenant_namespace = match obj.get("tenant_namespace") {
                Some(v) if !v.is_null() => {
                    let Some(s) = v.as_str() else {
                        return HttpResponse::error(400, "'tenant_namespace' must be a string");
                    };
                    match validate_tenant_namespace_input(s) {
                        Ok(t) => Some(t),
                        Err(msg) => return HttpResponse::error(400, msg),
                    }
                }
                _ => None,
            };
            let collections = match parse_string_list_field(obj, "collections") {
                Ok(c) => c,
                Err(r) => return r,
            };
            let prefixes = match parse_string_list_field(obj, "prefixes") {
                Ok(p) => p,
                Err(r) => return r,
            };
            let max_qps = match obj.get("max_qps") {
                Some(v) if !v.is_null() => {
                    let Some(n) = v.as_u64().and_then(|x| u32::try_from(x).ok()) else {
                        return HttpResponse::error(400, "'max_qps' must be a positive u32 integer");
                    };
                    if n == 0 {
                        return HttpResponse::error(400, "'max_qps' must be >= 1");
                    }
                    Some(n)
                }
                _ => None,
            };
            let max_docs = match obj.get("max_docs") {
                Some(v) if !v.is_null() => {
                    let Some(n) = v.as_u64() else {
                        return HttpResponse::error(400, "'max_docs' must be a non-negative integer");
                    };
                    Some(n)
                }
                _ => None,
            };
            let max_collections = match obj.get("max_collections") {
                Some(v) if !v.is_null() => {
                    let Some(n) = v.as_u64().and_then(|x| u32::try_from(x).ok()) else {
                        return HttpResponse::error(400, "'max_collections' must be a non-negative u32 integer");
                    };
                    Some(n)
                }
                _ => None,
            };
            let agent_id = match obj.get("agent_id") {
                Some(v) if !v.is_null() => {
                    let Some(s) = v.as_str() else {
                        return HttpResponse::error(400, "'agent_id' must be a string");
                    };
                    match validate_agent_id_input(s) {
                        Ok(a) => Some(a),
                        Err(msg) => return HttpResponse::error(400, msg),
                    }
                }
                _ => None,
            };

            let parse_u64_opt = |field: &str| -> Result<Option<u64>, HttpResponse> {
                match obj.get(field) {
                    Some(v) if !v.is_null() => v.as_u64().map(Some).ok_or_else(|| {
                        HttpResponse::error(400, format!("'{}' must be a non-negative integer", field))
                    }),
                    _ => Ok(None),
                }
            };
            let abs_a = match parse_u64_opt("expires_at") {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            let abs_b = match parse_u64_opt("expires_at_epoch_s") {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            let abs_ts = match (abs_a, abs_b) {
                (Some(a), Some(b)) if a != b => {
                    return HttpResponse::error(
                        400,
                        "'expires_at' and 'expires_at_epoch_s' must match if both are provided",
                    );
                }
                (Some(a), _) => Some(a),
                (_, Some(b)) => Some(b),
                (None, None) => None,
            };

            let rel_a = match parse_u64_opt("ttl_secs") {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            let rel_b = match parse_u64_opt("expires_in_secs") {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            let rel_ttl = match (rel_a, rel_b) {
                (Some(a), Some(b)) if a != b => {
                    return HttpResponse::error(
                        400,
                        "'ttl_secs' and 'expires_in_secs' must match if both are provided",
                    );
                }
                (Some(a), _) => Some(a),
                (_, Some(b)) => Some(b),
                (None, None) => None,
            };

            let expires_at = match (abs_ts, rel_ttl) {
                (Some(_), Some(_)) => {
                    return HttpResponse::error(
                        400,
                        "Specify only one of expires_at/expires_at_epoch_s or ttl_secs/expires_in_secs",
                    );
                }
                (Some(ts), None) => Some(ts),
                (None, Some(ttl)) => {
                    let now = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    Some(now.saturating_add(ttl))
                }
                (None, None) => None,
            };

            let spec = CreateKeySpec {
                role,
                collections,
                prefixes,
                tenant_namespace,
                max_qps,
                max_docs,
                max_collections,
                expires_at,
                agent_id,
            };
            match service.auth_registry().create_key(spec) {
                Ok((raw_secret, view)) => {
                    let sync_err = match service.sync_keys_to_r2().await {
                        Ok(_) => None,
                        Err(e) => {
                            eprintln!(
                                "[SutraDB] Warning: failed to sync keys.json to R2 after key create: {}",
                                e
                            );
                            Some(e)
                        }
                    };
                    let mut body = serde_json::json!({
                        "api_key": raw_secret,
                        "key_id": view.key_id,
                        "key_prefix": view.key_prefix,
                        "role": view.role,
                        "collections": view.collections,
                        "prefixes": view.prefixes,
                        "tenant_namespace": view.tenant_namespace,
                        "max_qps": view.max_qps,
                        "max_docs": view.max_docs,
                        "max_collections": view.max_collections,
                        "expires_at": view.expires_at,
                        "agent_id": view.agent_id,
                    });
                    if let Some(err_msg) = sync_err {
                        body["r2_synced"] = serde_json::json!(false);
                        body["r2_warning"] = serde_json::json!(err_msg);
                        let mut r = HttpResponse::json(201, &body);
                        r.r2_keys_synced = Some(false);
                        r
                    } else {
                        HttpResponse::json(201, &body)
                    }
                }
                Err(e) => status_to_http(sutra_err_to_status(e)),
            }
        }

        // GET /admin/keys
        ("GET", ["admin", "keys"]) => {
            if let Err(resp) = authorize_cluster_admin(service, &req.headers, audit) {
                return resp;
            }
            let keys = service.auth_registry().list_keys();
            HttpResponse::json(200, &serde_json::json!({ "keys": keys }))
        }

        // DELETE /admin/keys/{key_id}
        ("DELETE", ["admin", "keys", key_id]) => {
            if let Err(resp) = authorize_cluster_admin(service, &req.headers, audit) {
                return resp;
            }
            match service.auth_registry().revoke_key(key_id) {
                Ok(true) => {
                    let sync_err = match service.sync_keys_to_r2().await {
                        Ok(_) => None,
                        Err(e) => {
                            eprintln!(
                                "[SutraDB] Warning: failed to sync keys.json to R2 after key revoke: {}",
                                e
                            );
                            Some(e)
                        }
                    };
                    let mut body = serde_json::json!({
                        "deleted": true,
                        "key_id": key_id,
                    });
                    if let Some(err_msg) = sync_err {
                        body["r2_synced"] = serde_json::json!(false);
                        body["r2_warning"] = serde_json::json!(err_msg);
                        let mut r = HttpResponse::json(200, &body);
                        r.r2_keys_synced = Some(false);
                        r
                    } else {
                        HttpResponse::json(200, &body)
                    }
                }
                Ok(false) => HttpResponse::error(404, format!("Key '{}' not found", key_id)),
                Err(e) => status_to_http(sutra_err_to_status(e)),
            }
        }

        // GET /admin/usage (Zero-wake usage report from cold catalog + counters)
        ("GET", ["admin", "usage"]) => {
            if let Err(resp) = authorize_cluster_admin(service, &req.headers, audit) {
                return resp;
            }
            let known_tenants = service.auth_registry().known_tenants();
            let tenant_queries = service.metrics().tenant_query_totals();
            let summary = service
                .pool()
                .usage_summary(&known_tenants, &tenant_queries)
                .await;
            HttpResponse::json(
                200,
                &serde_json::to_value(summary).unwrap_or(Value::Null),
            )
        }

        // POST /admin/backup/{collection}
        ("POST", ["admin", "backup", name]) => {
            if let Err(resp) = authorize_cluster_admin(service, &req.headers, audit) {
                return resp;
            }
            #[cfg(feature = "cloud-r2")]
            {
                match service.pool().backup_collection_to_r2(name).await {
                    Ok(res) => HttpResponse::json(
                        200,
                        &serde_json::json!({
                            "collection": res.collection,
                            "generation": res.generation,
                            "synced_lsn": res.synced_lsn,
                            "objects_uploaded": res.objects_uploaded,
                            "etag": res.etag,
                        }),
                    ),
                    Err(status) => {
                        if status.code() == tonic::Code::Aborted {
                            HttpResponse::error(412, status.message())
                        } else {
                            status_to_http(*status)
                        }
                    }
                }
            }
            #[cfg(not(feature = "cloud-r2"))]
            {
                let _ = name;
                HttpResponse::error(
                    400,
                    "Cloudflare R2 backup requires sutradb-server compiled with '--features cloud-r2'",
                )
            }
        }

        // POST /admin/restore/{collection}
        ("POST", ["admin", "restore", name]) => {
            if let Err(resp) = authorize_cluster_admin(service, &req.headers, audit) {
                return resp;
            }
            #[cfg(feature = "cloud-r2")]
            {
                match service.pool().restore_collection_from_r2(name).await {
                    Ok((generation, docs_restored, segments_restored)) => HttpResponse::json(
                        200,
                        &serde_json::json!({
                            "collection": name,
                            "generation": generation,
                            "docs_restored": docs_restored,
                            "segments_restored": segments_restored,
                        }),
                    ),
                    Err(status) => status_to_http(*status),
                }
            }
            #[cfg(not(feature = "cloud-r2"))]
            {
                let _ = name;
                HttpResponse::error(
                    400,
                    "Cloudflare R2 restore requires sutradb-server compiled with '--features cloud-r2'",
                )
            }
        }

        // GET /ui/stats (RBAC + tenant scoped without waking cold collections)
        ("GET", ["ui", "stats"]) => {
            let policy = match authorize_http_and_audit(service, &req.headers, Role::Read, None, audit).await {
                Ok(p) => p,
                Err(resp) => return resp,
            };
            let tenant_ns = policy.as_ref().and_then(|p| p.tenant_namespace.as_deref());
            let catalog = service.pool().catalog_snapshot().await;
            let resident_names: std::collections::HashSet<String> = service
                .pool()
                .resident_names()
                .into_iter()
                .collect();

            let mut total_documents: u64 = 0;
            let mut cols = Vec::new();
            for ce in catalog {
                if !SutraGrpcService::policy_allows_catalog_entry(policy.as_ref(), &ce) {
                    continue;
                }
                if resident_names.contains(&ce.name) {
                    if let Ok(lease) = service.acquire_lease(&ce.name).await {
                        let col = lease.handle().read().await;
                        let st = col_stats_json(&col, tenant_ns);
                        total_documents = total_documents.saturating_add(
                            st.get("count").and_then(|v| v.as_u64()).unwrap_or(0),
                        );
                        cols.push(st);
                        continue;
                    }
                }
                let st = cold_entry_stats_json(&ce, tenant_ns);
                total_documents = total_documents.saturating_add(
                    st.get("count").and_then(|v| v.as_u64()).unwrap_or(0),
                );
                cols.push(st);
            }
            HttpResponse::json(
                200,
                &serde_json::json!({
                    "version": env!("CARGO_PKG_VERSION"),
                    "total_collections": cols.len(),
                    "total_documents": total_documents,
                    "collections": cols,
                }),
            )
        }

        // GET /metrics (Admin full metrics or strictly scoped to caller ACL/tenant)
        ("GET", ["metrics"]) => {
            let policy = match authorize_http_and_audit(service, &req.headers, Role::Read, None, audit).await {
                Ok(p) => p,
                Err(resp) => return resp,
            };
            let text = service
                .render_prometheus_metrics_for_policy(policy.as_ref())
                .await;
            HttpResponse::text(200, "text/plain; version=0.0.4", text)
        }

        // GET /collections (Catalog-backed without waking cold collections)
        ("GET", ["collections"]) => {
            let policy = match authorize_http_and_audit(service, &req.headers, Role::Read, None, audit).await {
                Ok(p) => p,
                Err(resp) => return resp,
            };
            let tenant_ns = policy.as_ref().and_then(|p| p.tenant_namespace.as_deref());
            let catalog = service.pool().catalog_snapshot().await;
            let resident_names: std::collections::HashSet<String> = service
                .pool()
                .resident_names()
                .into_iter()
                .collect();

            let mut cols = Vec::new();
            for ce in catalog {
                if !SutraGrpcService::policy_allows_catalog_entry(policy.as_ref(), &ce) {
                    continue;
                }
                if resident_names.contains(&ce.name) {
                    if let Ok(lease) = service.acquire_lease(&ce.name).await {
                        let col = lease.handle().read().await;
                        cols.push(col_stats_json(&col, tenant_ns));
                        continue;
                    }
                }
                cols.push(cold_entry_stats_json(&ce, tenant_ns));
            }
            HttpResponse::json(200, &serde_json::json!({ "collections": cols }))
        }

        // POST /collections
        ("POST", ["collections"]) => {
            let policy = match authorize_http_and_audit(service, &req.headers, Role::Admin, None, audit).await {
                Ok(p) => p,
                Err(resp) => return resp,
            };
            let body = match parse_json_body(&req.body) {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            let Some(obj) = body.as_object() else {
                return HttpResponse::error(400, "Request body must be a JSON object");
            };
            let Some(name) = obj.get("name").and_then(|v| v.as_str()) else {
                return HttpResponse::error(400, "Field 'name' (string) is required");
            };
            if let Some(ref p) = policy {
                if !p.allows_collection(name) {
                    return HttpResponse::error(
                        403,
                        format!("API key is not authorized for collection '{}'", name),
                    );
                }
            }
            let Some(dim_u64) = obj.get("dimension").and_then(|v| v.as_u64()) else {
                return HttpResponse::error(400, "Field 'dimension' (positive integer) is required");
            };
            let dimension = match u32::try_from(dim_u64).ok().and_then(|d| usize::try_from(d).ok()) {
                Some(d) if d > 0 => d,
                _ => return HttpResponse::error(400, "Field 'dimension' must be between 1 and u32::MAX"),
            };
            let metric = match obj.get("metric") {
                Some(v) if !v.is_null() => match v.as_str() {
                    Some(s) => s,
                    None => return HttpResponse::error(400, "Field 'metric' must be a string"),
                },
                _ => "cosine",
            };
            let enable_wal = match obj.get("enable_wal") {
                Some(v) if !v.is_null() => match v.as_bool() {
                    Some(b) => b,
                    None => return HttpResponse::error(400, "Field 'enable_wal' must be a boolean"),
                },
                _ => true,
            };

            match service
                .create_collection_internal(name, dimension, metric, None, enable_wal, policy.as_ref())
                .await
            {
                Ok((true, Some(stats))) => HttpResponse::json(
                    201,
                    &serde_json::json!({
                        "message": "Collection created",
                        "stats": stats,
                    }),
                ),
                Ok((false, _)) => HttpResponse::error(
                    409,
                    format!("Collection '{}' already exists", name),
                ),
                Ok((true, None)) => HttpResponse::error(500, "Internal creation error"),
                Err(status) => status_to_http(*status),
            }
        }

        // DELETE /collections/{name}
        ("DELETE", ["collections", name]) => {
            if let Err(resp) = authorize_http_and_audit(service, &req.headers, Role::Admin, Some(name), audit).await {
                return resp;
            }
            match service.drop_collection_internal(name).await {
                Ok(true) => HttpResponse::json(
                    200,
                    &serde_json::json!({
                        "message": format!("Collection '{}' dropped successfully", name)
                    }),
                ),
                Ok(false) => HttpResponse::error(404, format!("Collection '{}' not found", name)),
                Err(status) => status_to_http(*status),
            }
        }

        // GET /collections/{name}/stats
        ("GET", ["collections", name, "stats"]) => {
            let policy = match authorize_http_and_audit(service, &req.headers, Role::Read, Some(name), audit).await {
                Ok(p) => p,
                Err(resp) => return resp,
            };
            let lease = match service.acquire_lease(name).await {
                Ok(l) => l,
                Err(status) => return status_to_http(*status),
            };
            let col = lease.handle().read().await;
            let tenant_ns = policy.as_ref().and_then(|p| p.tenant_namespace.as_deref());
            HttpResponse::json(200, &col_stats_json(&col, tenant_ns))
        }

        // GET /collections/{name}/documents
        ("GET", ["collections", name, "documents"]) => {
            let policy = match authorize_http_and_audit(service, &req.headers, Role::Read, Some(name), audit).await {
                Ok(p) => p,
                Err(resp) => return resp,
            };
            let req_ns = query_params.get("namespace").map(|s| s.as_str());
            let scoped_ns = if let Some(ref p) = policy {
                match p.enforce_namespace_http(req_ns) {
                    Ok(ns) => ns,
                    Err(e) => return HttpResponse::from_auth_err(e),
                }
            } else {
                req_ns.filter(|s| !s.is_empty()).map(|s| s.to_string())
            };

            let limit: usize = match query_params.get("limit") {
                Some(s) => match s.parse::<usize>() {
                    Ok(v) if (1..=10_000).contains(&v) => v,
                    _ => return HttpResponse::error(400, "'limit' must be between 1 and 10000"),
                },
                None => 50,
            };
            let offset: usize = match query_params.get("offset") {
                Some(s) => match s.parse::<usize>() {
                    Ok(v) => v,
                    Err(_) => return HttpResponse::error(400, "'offset' must be >= 0"),
                },
                None => 0,
            };

            let lease = match service.acquire_lease(name).await {
                Ok(l) => l,
                Err(status) => return status_to_http(*status),
            };
            let col = lease.handle().read().await;
            let (total, page_docs) = col.list_active_documents_in_namespace(scoped_ns.as_deref(), offset, limit);
            let docs: Vec<Value> = page_docs
                .iter()
                .map(|doc| native_doc_to_json(doc, None, false))
                .collect();

            HttpResponse::json(
                200,
                &serde_json::json!({
                    "total": total,
                    "limit": limit,
                    "offset": offset,
                    "documents": docs,
                }),
            )
        }

        // GET /collections/{name}/documents/{id}
        ("GET", ["collections", name, "documents", doc_id]) => {
            let policy = match authorize_http_and_audit(service, &req.headers, Role::Read, Some(name), audit).await {
                Ok(p) => p,
                Err(resp) => return resp,
            };
            let req_ns = query_params.get("namespace").map(|s| s.as_str());
            let scoped_ns = if let Some(ref p) = policy {
                match p.enforce_namespace_http(req_ns) {
                    Ok(ns) => ns,
                    Err(e) => return HttpResponse::from_auth_err(e),
                }
            } else {
                req_ns.filter(|s| !s.is_empty()).map(|s| s.to_string())
            };

            let lease = match service.acquire_lease(name).await {
                Ok(l) => l,
                Err(status) => return status_to_http(*status),
            };
            let col = lease.handle().read().await;
            match col.get_document_by_id(doc_id) {
                Some(doc) => {
                    if let Some(ref expected_ns) = scoped_ns {
                        if doc.namespace.as_deref() != Some(expected_ns.as_str()) {
                            if policy.as_ref().is_some_and(|p| p.tenant_namespace.is_some()) {
                                return HttpResponse::error(
                                    403,
                                    format!(
                                        "Forbidden: document '{}' belongs to another tenant_namespace",
                                        doc_id
                                    ),
                                );
                            }
                            return HttpResponse::error(
                                404,
                                format!("Document '{}' not found in collection '{}'", doc_id, name),
                            );
                        }
                    }
                    let vec = col.get_vector_by_id(doc_id);
                    HttpResponse::json(
                        200,
                        &native_doc_to_json(doc.as_ref(), vec.as_deref(), true),
                    )
                }
                None => HttpResponse::error(
                    404,
                    format!("Document '{}' not found in collection '{}'", doc_id, name),
                ),
            }
        }

        // GET /collections/{name}/sample or /collections/{name}/sample_vectors
        ("GET", ["collections", name, "sample"])
        | ("GET", ["collections", name, "sample_vectors"]) => {
            let policy = match authorize_http_and_audit(service, &req.headers, Role::Read, Some(name), audit).await {
                Ok(p) => p,
                Err(resp) => return resp,
            };
            let req_ns = query_params.get("namespace").map(|s| s.as_str());
            let scoped_ns = if let Some(ref p) = policy {
                match p.enforce_namespace_http(req_ns) {
                    Ok(ns) => ns,
                    Err(e) => return HttpResponse::from_auth_err(e),
                }
            } else {
                req_ns.filter(|s| !s.is_empty()).map(|s| s.to_string())
            };

            let limit: usize = match query_params.get("limit") {
                Some(s) => match s.parse::<usize>() {
                    Ok(v) if (1..=10_000).contains(&v) => v,
                    _ => return HttpResponse::error(400, "'limit' must be between 1 and 10000"),
                },
                None => 100,
            };

            let lease = match service.acquire_lease(name).await {
                Ok(l) => l,
                Err(status) => return status_to_http(*status),
            };
            let col = lease.handle().read().await;
            let (_, sample_docs) =
                col.list_active_documents_in_namespace(scoped_ns.as_deref(), 0, limit);
            let mut vectors = Vec::with_capacity(sample_docs.len());
            for doc in sample_docs {
                let preview_vec: Vec<f32> = col
                    .get_vector_by_id(&doc.id)
                    .map(|v| v.iter().take(128).copied().collect())
                    .unwrap_or_default();
                let preview_text: String = doc.text.chars().take(100).collect();
                vectors.push(serde_json::json!({
                    "id": doc.id,
                    "vector": preview_vec,
                    "text": preview_text,
                    "metadata": doc.metadata,
                }));
                if vectors.len() >= limit {
                    break;
                }
            }

            HttpResponse::json(
                200,
                &serde_json::json!({
                    "collection": name,
                    "count": vectors.len(),
                    "vectors": vectors,
                }),
            )
        }

        // POST /collections/{name}/insert | /documents | /upsert
        ("POST", ["collections", name, action @ ("insert" | "documents" | "upsert")]) => {
            let policy = match authorize_http_and_audit(service, &req.headers, Role::Write, Some(name), audit).await {
                Ok(p) => p,
                Err(resp) => return resp,
            };
            let lease = match service.acquire_lease(name).await {
                Ok(l) => l,
                Err(status) => return status_to_http(*status),
            };
            let body = match parse_json_body(&req.body) {
                Ok(v) => v,
                Err(resp) => return resp,
            };

            let mut batch_ttl_secs: Option<u64> = None;
            let raw_docs: Vec<Value> = match body {
                Value::Array(arr) => arr,
                Value::Object(mut obj) => {
                    if let Some(docs_val) = obj.remove("documents") {
                        if let Some(v) = obj.remove("ttl_secs") {
                            if !v.is_null() {
                                let Some(ttl) = v.as_u64() else {
                                    return HttpResponse::error(
                                        400,
                                        "'ttl_secs' must be a non-negative integer",
                                    );
                                };
                                batch_ttl_secs = Some(ttl);
                            }
                        }
                        match docs_val {
                            Value::Array(arr) => arr,
                            _ => return HttpResponse::error(400, "'documents' must be an array"),
                        }
                    } else if obj.contains_key("vector")
                        || obj.contains_key("text")
                        || obj.contains_key("sparse_vector")
                        || obj.contains_key("colbert_tokens")
                    {
                        vec![Value::Object(obj)]
                    } else {
                        Vec::new()
                    }
                }
                _ => return HttpResponse::error(400, "Invalid JSON payload for insert"),
            };

            if raw_docs.is_empty() {
                return HttpResponse::error(400, "Missing 'documents' list");
            }
            if raw_docs.len() > MAX_BATCH_DOCS {
                return HttpResponse::error(
                    400,
                    format!("Batch supports at most {} documents per request", MAX_BATCH_DOCS),
                );
            }
            if let Some(ref p) = policy {
                if let Err(e) = service
                    .auth_registry()
                    .check_rate_limit_batch(p, raw_docs.len())
                {
                    return HttpResponse::from_auth_err(e);
                }
            }

            let mut native_docs = Vec::with_capacity(raw_docs.len());
            let mut vectors = Vec::with_capacity(raw_docs.len());
            let mut upsert_opts = Vec::with_capacity(raw_docs.len());
            let batch_len = raw_docs.len();

            for item in raw_docs {
                let Some(d_obj) = item.as_object() else {
                    return HttpResponse::error(400, "Each document must be a JSON object");
                };
                let id = match d_obj.get("id") {
                    Some(v) if !v.is_null() => {
                        let Some(s) = v.as_str() else {
                            return HttpResponse::error(400, "Document 'id' must be a string");
                        };
                        if s.trim().is_empty() {
                            return HttpResponse::error(400, "Document 'id' cannot be empty");
                        }
                        s.to_string()
                    }
                    _ => uuid::Uuid::new_v4().to_string(),
                };

                let Some(vec_val) = d_obj.get("vector") else {
                    return HttpResponse::error(
                        400,
                        format!("Document '{}' is missing a 'vector' array", id),
                    );
                };
                let vec = match parse_f32_vec(vec_val, "vector") {
                    Ok(v) => v,
                    Err(e) => return HttpResponse::error(400, e),
                };

                let text = match d_obj.get("text") {
                    Some(v) if !v.is_null() => match v.as_str() {
                        Some(s) => s.to_string(),
                        None => return HttpResponse::error(400, "Document 'text' must be a string"),
                    },
                    _ => String::new(),
                };

                let req_ns = match d_obj.get("namespace") {
                    Some(v) if !v.is_null() => match v.as_str() {
                        Some(s) => Some(s),
                        None => {
                            return HttpResponse::error(400, "Document 'namespace' must be a string")
                        }
                    },
                    _ => None,
                };
                let namespace = if let Some(ref p) = policy {
                    match p.enforce_namespace_http(req_ns) {
                        Ok(ns) => ns,
                        Err(e) => return HttpResponse::from_auth_err(e),
                    }
                } else {
                    req_ns.filter(|s| !s.is_empty()).map(|s| s.to_string())
                };

                let metadata = match d_obj.get("metadata") {
                    Some(v) if !v.is_null() => {
                        if !v.is_object() {
                            return HttpResponse::error(
                                400,
                                "Document 'metadata' must be a JSON object",
                            );
                        }
                        v.clone()
                    }
                    _ => Value::Object(Map::new()),
                };

                let sparse_vector = match d_obj.get("sparse_vector") {
                    Some(v) => match parse_sparse_vector_json(v) {
                        Ok(sv) => sv,
                        Err(e) => return HttpResponse::error(400, e),
                    },
                    None => None,
                };

                let colbert_tokens = match d_obj.get("colbert_tokens") {
                    Some(v) => match parse_colbert_tokens_json(v) {
                        Ok(ct) => ct,
                        Err(e) => return HttpResponse::error(400, e),
                    },
                    None => None,
                };

                let doc_ttl_secs = match d_obj.get("ttl_secs") {
                    Some(v) if !v.is_null() => match v.as_u64() {
                        Some(ttl) => Some(ttl),
                        None => {
                            return HttpResponse::error(
                                400,
                                "Document 'ttl_secs' must be a non-negative integer",
                            )
                        }
                    },
                    _ => batch_ttl_secs,
                };
                let supersedes_id = match d_obj.get("supersedes_id") {
                    Some(v) if !v.is_null() => match v.as_str() {
                        Some(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
                        Some(_) => {
                            return HttpResponse::error(
                                400,
                                "Document 'supersedes_id' cannot be empty",
                            )
                        }
                        None => {
                            return HttpResponse::error(
                                400,
                                "Document 'supersedes_id' must be a string",
                            )
                        }
                    },
                    _ => None,
                };
                let logical_key = match d_obj.get("logical_key") {
                    Some(v) if !v.is_null() => match v.as_str() {
                        Some(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
                        Some(_) => {
                            return HttpResponse::error(
                                400,
                                "Document 'logical_key' cannot be empty",
                            )
                        }
                        None => {
                            return HttpResponse::error(
                                400,
                                "Document 'logical_key' must be a string",
                            )
                        }
                    },
                    _ => None,
                };

                native_docs.push(NativeDocument {
                    id,
                    namespace,
                    text,
                    metadata,
                    sparse_vector,
                    colbert_tokens,
                });
                vectors.push(vec);
                upsert_opts.push(UpsertDocMeta {
                    ttl_secs: doc_ttl_secs,
                    supersedes_id,
                    logical_key,
                });
            }

            let is_upsert = *action == "upsert";
            let has_lifecycle_opts = upsert_opts.iter().any(|o| {
                o.ttl_secs.is_some() || o.supersedes_id.is_some() || o.logical_key.is_some()
            });
            if !is_upsert
                && upsert_opts
                    .iter()
                    .any(|o| o.supersedes_id.is_some() || o.logical_key.is_some())
            {
                return HttpResponse::error(
                    400,
                    "'supersedes_id' and 'logical_key' require POST /collections/{name}/upsert",
                );
            }

            let col_arc = Arc::clone(lease.handle());
            let scoped_ns = policy.as_ref().and_then(|p| p.tenant_namespace.clone());
            let new_docs_delta = {
                let guard = col_arc.read().await;
                let incoming_ids: HashSet<&str> =
                    native_docs.iter().map(|d| d.id.as_str()).collect();
                let mut retired_ids: HashSet<String> = HashSet::new();
                let mut delta = 0u64;
                for (d, opt) in native_docs.iter().zip(upsert_opts.iter()) {
                    if let Some(existing) = guard.get_document_by_id(&d.id) {
                        if let Some(ref ns) = scoped_ns {
                            if existing.namespace.as_deref() != Some(ns.as_str()) {
                                return HttpResponse::error(
                                    403,
                                    format!(
                                        "Forbidden: cannot overwrite document '{}' belonging to another tenant_namespace",
                                        d.id
                                    ),
                                );
                            }
                        }
                    } else {
                        delta += 1;
                    }
                    if let Some(ref sup) = opt.supersedes_id {
                        if let Some(existing) = guard.get_document_by_id(sup) {
                            if let Some(ref ns) = scoped_ns {
                                if existing.namespace.as_deref() != Some(ns.as_str()) {
                                    return HttpResponse::error(
                                        403,
                                        format!(
                                            "Forbidden: cannot supersede document '{}' belonging to another tenant_namespace",
                                            sup
                                        ),
                                    );
                                }
                            }
                            if !incoming_ids.contains(sup.as_str()) {
                                retired_ids.insert(sup.clone());
                            }
                        }
                    }
                    if let Some(ref lk) = opt.logical_key {
                        for old_id in guard.find_active_ids_by_logical_key(d.namespace.as_deref(), lk) {
                            if !incoming_ids.contains(old_id.as_str()) {
                                retired_ids.insert(old_id);
                            }
                        }
                    }
                }
                delta.saturating_sub(retired_ids.len() as u64)
            };

            if let Err(status) = service
                .check_doc_quota(policy.as_ref(), name, new_docs_delta)
                .await
            {
                return status_to_http(*status);
            }

            let mut col = Arc::clone(&col_arc).write_owned().await;
            let res = tokio::task::spawn_blocking(move || {
                let total = if is_upsert || has_lifecycle_opts {
                    col.upsert_with_options(native_docs, vectors, &upsert_opts)?
                } else {
                    col.insert(native_docs, vectors)?
                };
                let needs_compact = col.should_auto_compact();
                Ok::<_, crate::error::SutraError>((total, needs_compact))
            })
            .await;
            let res = match res {
                Ok(r) => r,
                Err(_) => return HttpResponse::error(500, "Insert task failed"),
            };
            match res {
                Ok((total_count, needs_compact)) => {
                    {
                        let guard = col_arc.read().await;
                        service.pool().update_catalog_after_write(name, &guard).await;
                    }
                    if needs_compact {
                        SutraGrpcService::spawn_async_compaction(
                            Arc::clone(service.pool()),
                            col_arc,
                            name.to_string(),
                        );
                    }
                    service.metrics().record_ingest(batch_len as u64);
                    let key = if is_upsert { "upserted" } else { "inserted" };
                    HttpResponse::json(
                        200,
                        &serde_json::json!({
                            key: batch_len,
                            "total_count": total_count,
                        }),
                    )
                }
                Err(e) => status_to_http(sutra_err_to_status(e)),
            }
        }

        // DELETE /collections/{name}/documents/{id}
        ("DELETE", ["collections", name, "documents", doc_id]) => {
            let policy = match authorize_http_and_audit(service, &req.headers, Role::Write, Some(name), audit).await {
                Ok(p) => p,
                Err(resp) => return resp,
            };
            let req_ns = query_params.get("namespace").map(|s| s.as_str());
            let scoped_ns = if let Some(ref p) = policy {
                match p.enforce_namespace_http(req_ns) {
                    Ok(ns) => ns,
                    Err(e) => return HttpResponse::from_auth_err(e),
                }
            } else {
                req_ns.filter(|s| !s.is_empty()).map(|s| s.to_string())
            };

            let lease = match service.acquire_lease(name).await {
                Ok(l) => l,
                Err(status) => return status_to_http(*status),
            };
            let col_arc = Arc::clone(lease.handle());
            if let Some(ref expected_ns) = scoped_ns {
                let guard = col_arc.read().await;
                if let Some(existing) = guard.get_document_by_id(doc_id) {
                    if existing.namespace.as_deref() != Some(expected_ns.as_str()) {
                        return HttpResponse::error(
                            403,
                            format!(
                                "Forbidden: cannot delete document '{}' belonging to another tenant_namespace",
                                doc_id
                            ),
                        );
                    }
                }
            }

            let id_owned = (*doc_id).to_string();
            let mut col = Arc::clone(&col_arc).write_owned().await;
            let res = tokio::task::spawn_blocking(move || col.delete(&[id_owned])).await;
            match res {
                Ok(Ok(0)) => HttpResponse::error(
                    404,
                    format!("Document '{}' not found in collection '{}'", doc_id, name),
                ),
                Ok(Ok(deleted)) => {
                    let guard = col_arc.read().await;
                    service.pool().update_catalog_after_write(name, &guard).await;
                    HttpResponse::json(
                        200,
                        &serde_json::json!({
                            "deleted": deleted,
                            "message": format!("Document '{}' deleted successfully", doc_id),
                        }),
                    )
                }
                Ok(Err(e)) => status_to_http(sutra_err_to_status(e)),
                Err(_) => HttpResponse::error(500, "Delete task failed"),
            }
        }

        // DELETE /collections/{name}/documents
        ("DELETE", ["collections", name, "documents"]) => {
            let policy = match authorize_http_and_audit(service, &req.headers, Role::Write, Some(name), audit).await {
                Ok(p) => p,
                Err(resp) => return resp,
            };
            let q_ns = query_params.get("namespace").map(|s| s.as_str());
            if let Some(ref p) = policy {
                if let Err(e) = p.enforce_namespace_http(q_ns) {
                    return HttpResponse::from_auth_err(e);
                }
            }
            let body = match parse_json_body(&req.body) {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            let (body_ns, ids_val) = match body {
                Value::Array(arr) => (None, arr),
                Value::Object(mut obj) => {
                    let bns = obj
                        .remove("namespace")
                        .and_then(|v| v.as_str().map(|s| s.to_string()));
                    let arr = match obj.remove("ids") {
                        Some(Value::Array(arr)) => arr,
                        _ => {
                            return HttpResponse::error(
                                400,
                                "Missing 'ids' list for batch deletion",
                            )
                        }
                    };
                    (bns, arr)
                }
                _ => return HttpResponse::error(400, "Missing 'ids' list for batch deletion"),
            };

            let scoped_ns = if let Some(ref p) = policy {
                match p.enforce_namespace_http(body_ns.as_deref().or(q_ns)) {
                    Ok(ns) => ns,
                    Err(e) => return HttpResponse::from_auth_err(e),
                }
            } else {
                body_ns
                    .or_else(|| q_ns.map(|s| s.to_string()))
                    .filter(|s| !s.is_empty())
            };

            let mut ids = Vec::with_capacity(ids_val.len());
            for v in ids_val {
                let Some(s) = v.as_str() else {
                    return HttpResponse::error(400, "All 'ids' entries must be strings");
                };
                ids.push(s.to_string());
            }
            if ids.is_empty() {
                return HttpResponse::error(400, "Missing 'ids' list for batch deletion");
            }
            if ids.len() > MAX_BATCH_DOCS {
                return HttpResponse::error(
                    400,
                    format!(
                        "Batch delete supports at most {} documents per request",
                        MAX_BATCH_DOCS
                    ),
                );
            }
            if let Some(ref p) = policy {
                if let Err(e) = service.auth_registry().check_rate_limit_batch(p, ids.len()) {
                    return HttpResponse::from_auth_err(e);
                }
            }

            let lease = match service.acquire_lease(name).await {
                Ok(l) => l,
                Err(status) => return status_to_http(*status),
            };
            let col_arc = Arc::clone(lease.handle());
            if let Some(ref expected_ns) = scoped_ns {
                let guard = col_arc.read().await;
                for id in &ids {
                    if let Some(existing) = guard.get_document_by_id(id) {
                        if existing.namespace.as_deref() != Some(expected_ns.as_str()) {
                            return HttpResponse::error(
                                403,
                                format!(
                                    "Forbidden: cannot delete document '{}' belonging to another tenant_namespace",
                                    id
                                ),
                            );
                        }
                    }
                }
            }

            let mut col = Arc::clone(&col_arc).write_owned().await;
            match tokio::task::spawn_blocking(move || col.delete(&ids)).await {
                Ok(Ok(deleted)) => {
                    let guard = col_arc.read().await;
                    service.pool().update_catalog_after_write(name, &guard).await;
                    HttpResponse::json(
                        200,
                        &serde_json::json!({
                            "deleted": deleted,
                            "message": format!("Deleted {} documents", deleted),
                        }),
                    )
                }
                Ok(Err(e)) => status_to_http(sutra_err_to_status(e)),
                Err(_) => HttpResponse::error(500, "Delete task failed"),
            }
        }

        // PATCH /collections/{name}/documents/{id}/metadata
        ("PATCH", ["collections", name, "documents", doc_id, "metadata"]) => {
            let policy = match authorize_http_and_audit(service, &req.headers, Role::Write, Some(name), audit).await {
                Ok(p) => p,
                Err(resp) => return resp,
            };
            let body = match parse_json_body(&req.body) {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            let Some(meta) = body.as_object().and_then(|o| o.get("metadata")).cloned() else {
                return HttpResponse::error(400, "Field 'metadata' (JSON object) is required");
            };
            if !meta.is_object() {
                return HttpResponse::error(400, "Field 'metadata' must be a JSON object");
            }

            let lease = match service.acquire_lease(name).await {
                Ok(l) => l,
                Err(status) => return status_to_http(*status),
            };
            let col_arc = Arc::clone(lease.handle());
            if let Some(ref tenant_ns) = policy.as_ref().and_then(|p| p.tenant_namespace.clone()) {
                let guard = col_arc.read().await;
                if let Some(existing) = guard.get_document_by_id(doc_id) {
                    if existing.namespace.as_deref() != Some(tenant_ns.as_str()) {
                        return HttpResponse::error(
                            403,
                            format!(
                                "Forbidden: cannot modify metadata for document '{}' in another tenant_namespace",
                                doc_id
                            ),
                        );
                    }
                }
            }

            let id_owned = (*doc_id).to_string();
            let mut col = Arc::clone(&col_arc).write_owned().await;
            match tokio::task::spawn_blocking(move || col.update_metadata(&id_owned, meta)).await {
                Ok(Ok(true)) => HttpResponse::json(
                    200,
                    &serde_json::json!({
                        "updated": true,
                        "message": format!("Document '{}' metadata updated", doc_id),
                    }),
                ),
                Ok(Ok(false)) => HttpResponse::error(
                    404,
                    format!("Document '{}' not found in collection '{}'", doc_id, name),
                ),
                Ok(Err(e)) => status_to_http(sutra_err_to_status(e)),
                Err(_) => HttpResponse::error(500, "Metadata update task failed"),
            }
        }

        // POST /collections/{name}/query
        ("POST", ["collections", name, "query"]) => {
            let policy = match authorize_http_and_audit(service, &req.headers, Role::Read, Some(name), audit).await {
                Ok(p) => p,
                Err(resp) => return resp,
            };
            let lease = match service.acquire_lease(name).await {
                Ok(l) => l,
                Err(status) => return status_to_http(*status),
            };
            let body = match parse_json_body(&req.body) {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            match execute_json_query(
                Arc::clone(lease.handle()),
                &body,
                service.metrics(),
                policy.as_ref(),
            )
            .await
            {
                Ok(resp_val) => HttpResponse::json(200, &resp_val),
                Err(resp) => resp,
            }
        }

        // POST /collections/{name}/batch_query
        ("POST", ["collections", name, "batch_query"]) => {
            let policy = match authorize_http_and_audit(service, &req.headers, Role::Read, Some(name), audit).await {
                Ok(p) => p,
                Err(resp) => return resp,
            };
            let lease = match service.acquire_lease(name).await {
                Ok(l) => l,
                Err(status) => return status_to_http(*status),
            };
            let body = match parse_json_body(&req.body) {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            let Some(queries) = body.as_object().and_then(|o| o.get("queries")).and_then(|q| q.as_array()).cloned() else {
                return HttpResponse::error(400, "Field 'queries' (array) is required");
            };
            if queries.is_empty() {
                return HttpResponse::json(200, &serde_json::json!({ "responses": [] }));
            }
            if queries.len() > MAX_BATCH_QUERIES {
                return HttpResponse::error(
                    400,
                    format!("batch_query supports at most {} queries per request", MAX_BATCH_QUERIES),
                );
            }
            if let Some(ref p) = policy {
                if let Err(e) = service
                    .auth_registry()
                    .check_rate_limit_batch(p, queries.len())
                {
                    return HttpResponse::from_auth_err(e);
                }
            }

            let total = queries.len();
            let max_conc = max_batch_concurrency();
            let mut join_set = JoinSet::new();
            let mut ordered: Vec<Option<Value>> = vec![None; total];
            let col_arc = Arc::clone(lease.handle());

            for (idx, q) in queries.into_iter().enumerate() {
                while join_set.len() >= max_conc {
                    match join_set.join_next().await {
                        Some(Ok((done_idx, Ok(val)))) => ordered[done_idx] = Some(val),
                        Some(Ok((_, Err(err_resp)))) => return err_resp,
                        Some(Err(_)) => {
                            return HttpResponse::error(500, "batch_query worker failed")
                        }
                        None => break,
                    }
                }
                let c = Arc::clone(&col_arc);
                let svc = service.clone();
                let pol = policy.clone();
                join_set.spawn(async move {
                    let res = execute_json_query(c, &q, svc.metrics(), pol.as_ref()).await;
                    (idx, res)
                });
            }

            while let Some(joined) = join_set.join_next().await {
                match joined {
                    Ok((idx, Ok(val))) => ordered[idx] = Some(val),
                    Ok((_, Err(err_resp))) => return err_resp,
                    Err(_) => {
                        return HttpResponse::error(500, "batch_query worker failed")
                    }
                }
            }
            let responses: Vec<Value> = ordered.into_iter().flatten().collect();
            HttpResponse::json(200, &serde_json::json!({ "responses": responses }))
        }

        // POST /collections/{name}/hnsw
        ("POST", ["collections", name, "hnsw"]) => {
            let policy = match authorize_http_and_audit(service, &req.headers, Role::Admin, Some(name), audit).await {
                Ok(p) => p,
                Err(resp) => return resp,
            };
            let lease = match service.acquire_lease(name).await {
                Ok(l) => l,
                Err(status) => return status_to_http(*status),
            };
            let body = match parse_optional_json_body(&req.body) {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            let Some(obj) = body.as_object() else {
                return HttpResponse::error(400, "HNSW payload must be a JSON object");
            };

            let m: usize = match obj.get("m") {
                Some(v) if !v.is_null() => match v.as_u64() {
                    Some(n) if (4..=128).contains(&n) => n as usize,
                    _ => return HttpResponse::error(400, "'m' must be between 4 and 128"),
                },
                _ => 16,
            };
            let ef_construction: usize = match obj.get("ef_construction") {
                Some(v) if !v.is_null() => match v.as_u64() {
                    Some(n) if (8..=MAX_HNSW_EF).contains(&n) => n as usize,
                    _ => {
                        return HttpResponse::error(
                            400,
                            format!("'ef_construction' must be between 8 and {}", MAX_HNSW_EF),
                        )
                    }
                },
                _ => 64,
            };
            let ef_search: usize = match obj.get("ef_search") {
                Some(v) if !v.is_null() => match v.as_u64() {
                    Some(n) if (4..=MAX_HNSW_EF).contains(&n) => n as usize,
                    _ => {
                        return HttpResponse::error(
                            400,
                            format!("'ef_search' must be between 4 and {}", MAX_HNSW_EF),
                        )
                    }
                },
                _ => 32,
            };

            let cfg = HNSWConfig {
                m,
                m0: m * 2,
                ef_construction,
                ef_search,
                ml: 1.0 / (m as f64).ln(),
                seed: 42,
            };
            let tenant_ns = policy.as_ref().and_then(|p| p.tenant_namespace.clone());
            let mut col = Arc::clone(lease.handle()).write_owned().await;
            match tokio::task::spawn_blocking(move || {
                col.build_hnsw(Some(cfg)).map(|()| match tenant_ns.as_deref() {
                    Some(ns) => col.list_active_documents_in_namespace(Some(ns), 0, 0).0,
                    None => col.count(),
                })
            })
            .await
            {
                Ok(Ok(count)) => HttpResponse::json(
                    200,
                    &serde_json::json!({
                        "message": "HNSW index built",
                        "config": {
                            "m": m,
                            "ef_construction": ef_construction,
                            "ef_search": ef_search,
                            "count": count,
                        }
                    }),
                ),
                Ok(Err(e)) => status_to_http(sutra_err_to_status(e)),
                Err(_) => HttpResponse::error(500, "HNSW index build failed"),
            }
        }

        // POST /collections/{name}/sq8
        ("POST", ["collections", name, "sq8"]) => {
            let policy = match authorize_http_and_audit(service, &req.headers, Role::Admin, Some(name), audit).await {
                Ok(p) => p,
                Err(resp) => return resp,
            };
            let lease = match service.acquire_lease(name).await {
                Ok(l) => l,
                Err(status) => return status_to_http(*status),
            };
            let tenant_ns = policy.as_ref().and_then(|p| p.tenant_namespace.clone());
            let mut col = Arc::clone(lease.handle()).write_owned().await;
            match tokio::task::spawn_blocking(move || {
                col.enable_sq8();
                col_stats_json(&col, tenant_ns.as_deref())
            })
            .await
            {
                Ok(stats) => HttpResponse::json(
                    200,
                    &serde_json::json!({
                        "message": "SQ8 quantization enabled",
                        "stats": stats,
                    }),
                ),
                Err(_) => HttpResponse::error(500, "SQ8 enable failed"),
            }
        }

        // POST /collections/{name}/bq
        ("POST", ["collections", name, "bq"]) => {
            let policy = match authorize_http_and_audit(service, &req.headers, Role::Admin, Some(name), audit).await {
                Ok(p) => p,
                Err(resp) => return resp,
            };
            let lease = match service.acquire_lease(name).await {
                Ok(l) => l,
                Err(status) => return status_to_http(*status),
            };
            let tenant_ns = policy.as_ref().and_then(|p| p.tenant_namespace.clone());
            let mut col = Arc::clone(lease.handle()).write_owned().await;
            match tokio::task::spawn_blocking(move || {
                col.enable_bq();
                col_stats_json(&col, tenant_ns.as_deref())
            })
            .await
            {
                Ok(stats) => HttpResponse::json(
                    200,
                    &serde_json::json!({
                        "message": "1-Bit Binary Quantization (BQ) enabled (32x RAM reduction)",
                        "stats": stats,
                    }),
                ),
                Err(_) => HttpResponse::error(500, "BQ enable failed"),
            }
        }

        // POST /collections/{name}/pq/train
        ("POST", ["collections", name, "pq", "train"]) => {
            let policy = match authorize_http_and_audit(service, &req.headers, Role::Admin, Some(name), audit).await {
                Ok(p) => p,
                Err(resp) => return resp,
            };
            let lease = match service.acquire_lease(name).await {
                Ok(l) => l,
                Err(status) => return status_to_http(*status),
            };
            let body = match parse_optional_json_body(&req.body) {
                Ok(v) => v,
                Err(resp) => return resp,
            };
            let Some(obj) = body.as_object() else {
                return HttpResponse::error(400, "PQ train payload must be a JSON object");
            };
            let m = match obj.get("m") {
                Some(v) if !v.is_null() => match v.as_u64().and_then(|n| usize::try_from(n).ok()) {
                    Some(n) if n > 0 => Some(n),
                    _ => return HttpResponse::error(400, "'m' must be a positive integer"),
                },
                _ => None,
            };
            let max_samples = match obj.get("max_samples") {
                Some(v) if !v.is_null() => match v.as_u64().and_then(|n| usize::try_from(n).ok()) {
                    Some(n) if n > 0 => Some(n),
                    _ => return HttpResponse::error(400, "'max_samples' must be > 0"),
                },
                _ => None,
            };

            let tenant_ns = policy.as_ref().and_then(|p| p.tenant_namespace.clone());
            let mut col = Arc::clone(lease.handle()).write_owned().await;
            match tokio::task::spawn_blocking(move || {
                col.train_pq(m, max_samples)?;
                Ok::<Value, crate::error::SutraError>(col_stats_json(&col, tenant_ns.as_deref()))
            })
            .await
            {
                Ok(Ok(stats)) => HttpResponse::json(
                    200,
                    &serde_json::json!({
                        "message": "PQ codebook trained",
                        "stats": stats,
                    }),
                ),
                Ok(Err(e)) => status_to_http(sutra_err_to_status(e)),
                Err(_) => HttpResponse::error(500, "PQ training failed"),
            }
        }

        // POST /collections/{name}/pq
        ("POST", ["collections", name, "pq"]) => {
            let policy = match authorize_http_and_audit(service, &req.headers, Role::Admin, Some(name), audit).await {
                Ok(p) => p,
                Err(resp) => return resp,
            };
            let lease = match service.acquire_lease(name).await {
                Ok(l) => l,
                Err(status) => return status_to_http(*status),
            };
            let tenant_ns = policy.as_ref().and_then(|p| p.tenant_namespace.clone());
            let mut col = Arc::clone(lease.handle()).write_owned().await;
            match tokio::task::spawn_blocking(move || {
                col.enable_pq()?;
                Ok::<Value, crate::error::SutraError>(col_stats_json(&col, tenant_ns.as_deref()))
            })
            .await
            {
                Ok(Ok(stats)) => HttpResponse::json(
                    200,
                    &serde_json::json!({
                        "message": "Product Quantization (PQ) enabled (up to 64x RAM reduction)",
                        "stats": stats,
                    }),
                ),
                Ok(Err(e)) => status_to_http(sutra_err_to_status(e)),
                Err(_) => HttpResponse::error(500, "PQ enable failed"),
            }
        }

        // POST /collections/{name}/save
        ("POST", ["collections", name, "save"]) => {
            if let Err(resp) = authorize_http_and_audit(service, &req.headers, Role::Admin, Some(name), audit).await {
                return resp;
            }
            match service.save_collection_internal(name).await {
                Ok((_path, bytes)) => HttpResponse::json(
                    200,
                    &serde_json::json!({
                        "message": "Snapshot saved",
                        "bytes": bytes,
                    }),
                ),
                Err(status) => status_to_http(*status),
            }
        }

        // POST /collections/{name}/compact
        ("POST", ["collections", name, "compact"]) => {
            let policy = match authorize_http_and_audit(service, &req.headers, Role::Admin, Some(name), audit).await {
                Ok(p) => p,
                Err(resp) => return resp,
            };
            let lease = match service.acquire_lease(name).await {
                Ok(l) => l,
                Err(status) => return status_to_http(*status),
            };
            let cat_meta = service.pool().get_catalog_entry(name).await;
            let owner_tenant = cat_meta.as_ref().and_then(|c| c.owner_tenant.clone());
            let owner_key_id = cat_meta.as_ref().and_then(|c| c.owner_key_id.clone());
            let tenant_ns = policy.as_ref().and_then(|p| p.tenant_namespace.clone());
            let col_arc = Arc::clone(lease.handle());
            let mut col = Arc::clone(&col_arc).write_owned().await;
            match tokio::task::spawn_blocking(move || {
                col.compact()?;
                let _ = write_manifest_for_collection_with_meta(
                    &col,
                    owner_tenant.as_deref(),
                    owner_key_id.as_deref(),
                    true,
                );
                Ok::<Value, crate::error::SutraError>(col_stats_json(&col, tenant_ns.as_deref()))
            })
            .await
            {
                Ok(Ok(stats)) => {
                    {
                        let guard = col_arc.read().await;
                        service.pool().update_catalog_after_write(name, &guard).await;
                    }
                    HttpResponse::json(
                        200,
                        &serde_json::json!({
                            "message": "Collection compacted",
                            "stats": stats,
                        }),
                    )
                }
                Ok(Err(e)) => status_to_http(sutra_err_to_status(e)),
                Err(_) => HttpResponse::error(500, "Compaction task failed"),
            }
        }

        _ => {
            if let Err(resp) = authorize_http_and_audit(service, &req.headers, Role::Read, None, audit).await {
                return resp;
            }
            HttpResponse::error(404, "Endpoint not found")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::resolve_cors_origin_with;

    #[test]
    fn cors_allowlist_and_crlf_defense() {
        assert_eq!(
            resolve_cors_origin_with(None, Some("https://any.example.com"), false),
            (Some("*".to_string()), false)
        );
        assert_eq!(
            resolve_cors_origin_with(None, Some("https://any.example.com"), true),
            (None, true)
        );
        assert_eq!(
            resolve_cors_origin_with(
                Some("https://app.sutradb.dev, https://console.sutradb.dev"),
                Some("https://app.sutradb.dev"),
                true
            ),
            (Some("https://app.sutradb.dev".to_string()), true)
        );
        assert_eq!(
            resolve_cors_origin_with(
                Some("https://app.sutradb.dev"),
                Some("https://evil.example.com"),
                true
            ),
            (None, true)
        );
        assert_eq!(
            resolve_cors_origin_with(
                Some("https://app.sutradb.dev"),
                Some("https://app.sutradb.dev\r\nX-Injected: 1"),
                true
            ),
            (None, true)
        );
    }

    #[cfg(feature = "cloud-r2")]
    #[tokio::test]
    async fn admin_keys_r2_sync_and_startup_auto_restore_end_to_end() {
        use std::collections::HashMap;
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};
        use std::time::Duration;

        use crate::grpc::auth::AuthConfig;
        use crate::grpc::service::SutraGrpcService;
        use crate::storage::r2_sync::{R2Client, R2Config};

        let store: Arc<Mutex<HashMap<String, Vec<u8>>>> = Arc::new(Mutex::new(HashMap::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock s3");
        listener.set_nonblocking(true).expect("set_nonblocking");
        let port = listener.local_addr().unwrap().port();
        let origin = format!("http://127.0.0.1:{}", port);

        let store_srv = Arc::clone(&store);
        let stop_srv = Arc::clone(&stop);
        let srv_handle = std::thread::spawn(move || {
            while !stop_srv.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                        let mut buf = Vec::new();
                        let mut tmp = [0u8; 4096];
                        let header_end = loop {
                            let n = match stream.read(&mut tmp) {
                                Ok(0) | Err(_) => break None,
                                Ok(n) => n,
                            };
                            buf.extend_from_slice(&tmp[..n]);
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                break Some(pos + 4);
                            }
                        };
                        let Some(header_end) = header_end else {
                            continue;
                        };
                        let head = String::from_utf8_lossy(&buf[..header_end - 4]).into_owned();
                        let mut lines = head.split("\r\n");
                        let req_line = lines.next().unwrap_or("");
                        let mut parts = req_line.split_whitespace();
                        let method = parts.next().unwrap_or("").to_string();
                        let target = parts.next().unwrap_or("").to_string();
                        let (path, query) = target
                            .split_once('?')
                            .map(|(p, q)| (p.to_string(), q.to_string()))
                            .unwrap_or_else(|| (target.clone(), String::new()));
                        let mut content_len = 0usize;
                        for line in lines {
                            if let Some((k, v)) = line.split_once(':') {
                                if k.trim().eq_ignore_ascii_case("content-length") {
                                    content_len = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                        while buf.len() < header_end + content_len {
                            match stream.read(&mut tmp) {
                                Ok(0) | Err(_) => break,
                                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                            }
                        }
                        let body = &buf[header_end..buf.len().min(header_end + content_len)];
                        let key = path.trim_start_matches('/').to_string();

                        let (status, reason, ctype, resp_body) = match method.as_str() {
                            "HEAD" => {
                                if store_srv.lock().unwrap().contains_key(&key) {
                                    (200, "OK", "application/json", Vec::new())
                                } else {
                                    (404, "Not Found", "text/plain", Vec::new())
                                }
                            }
                            "PUT" => {
                                store_srv.lock().unwrap().insert(key, body.to_vec());
                                (200, "OK", "text/plain", Vec::new())
                            }
                            "GET" if query.contains("list-type=2") => {
                                let xml = b"<ListBucketResult xmlns=\"http://s3.amazonaws.com/doc/2006-03-01/\"><IsTruncated>false</IsTruncated></ListBucketResult>".to_vec();
                                (200, "OK", "application/xml", xml)
                            }
                            "GET" => {
                                if let Some(found) = store_srv.lock().unwrap().get(&key).cloned() {
                                    (200, "OK", "application/json", found)
                                } else {
                                    (404, "Not Found", "text/plain", b"NoSuchKey".to_vec())
                                }
                            }
                            _ => (405, "Method Not Allowed", "text/plain", Vec::new()),
                        };

                        let resp_head = format!(
                            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nETag: \"mock-etag\"\r\nConnection: close\r\n\r\n",
                            status,
                            reason,
                            ctype,
                            resp_body.len()
                        );
                        let _ = stream.write_all(resp_head.as_bytes());
                        if !resp_body.is_empty() {
                            let _ = stream.write_all(&resp_body);
                        }
                        let _ = stream.flush();
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        let admin_secret = "sk_sutra_cluster_admin_secret_for_test_12345";
        let auth_cfg = AuthConfig::from_parts(Some(admin_secret), None).unwrap();

        let make_r2 = |auto_restore: bool| {
            R2Client::new(R2Config {
                origin: origin.clone(),
                host_header: format!("127.0.0.1:{}", port),
                base_path: String::new(),
                bucket: "test-bucket".into(),
                access_key_id: "test-ak".into(),
                secret_access_key: "test-sk".into(),
                prefix: "prod".into(),
                region: "auto".into(),
                auto_restore,
                sync_interval_secs: 60,
                conditional_writes: true,
            })
            .unwrap()
        };

        let send = |svc: &SutraGrpcService,
                    method: &str,
                    target: &str,
                    bearer: &str,
                    body: Option<serde_json::Value>| {
            let mut headers = HashMap::new();
            headers.insert("authorization".into(), format!("Bearer {}", bearer));
            let body_bytes = body.map(|v| serde_json::to_vec(&v).unwrap()).unwrap_or_default();
            let req = super::HttpRequest {
                method: method.into(),
                target: target.into(),
                version: "HTTP/1.1".into(),
                headers,
                body: body_bytes,
            };
            let svc_clone = svc.clone();
            async move {
                let mut audit = super::RequestAudit::new("req-test".into());
                super::route_request(&svc_clone, req, &mut audit).await
            }
        };

        // Node 1: create two keys via POST /admin/keys, then revoke second via DELETE /admin/keys/{id}
        let dir1 = tempfile::tempdir().unwrap();
        let svc1 = SutraGrpcService::with_auth_and_r2(
            Some(dir1.path().to_path_buf()),
            auth_cfg.clone(),
            Some(make_r2(false)),
        );

        let r1 = send(
            &svc1,
            "POST",
            "/admin/keys",
            admin_secret,
            Some(serde_json::json!({
                "role": "admin",
                "tenant_namespace": "t_keep",
                "prefixes": ["t_keep_"]
            })),
        )
        .await;
        assert_eq!(r1.status_code, 201);
        let j1: serde_json::Value = serde_json::from_slice(&r1.body).unwrap();
        let keep_secret = j1["api_key"].as_str().unwrap().to_string();
        let keep_id = j1["key_id"].as_str().unwrap().to_string();

        let r2 = send(
            &svc1,
            "POST",
            "/admin/keys",
            admin_secret,
            Some(serde_json::json!({
                "role": "admin",
                "tenant_namespace": "t_revoke",
                "prefixes": ["t_revoke_"]
            })),
        )
        .await;
        assert_eq!(r2.status_code, 201);
        let j2: serde_json::Value = serde_json::from_slice(&r2.body).unwrap();
        let revoke_secret = j2["api_key"].as_str().unwrap().to_string();
        let revoke_id = j2["key_id"].as_str().unwrap().to_string();

        let r_del = send(
            &svc1,
            "DELETE",
            &format!("/admin/keys/{}", revoke_id),
            admin_secret,
            None,
        )
        .await;
        assert_eq!(r_del.status_code, 200);

        // Verify mock S3 holds prod/__meta/keys.json with only keep_id
        let remote_bytes = store
            .lock()
            .unwrap()
            .get("test-bucket/prod/__meta/keys.json")
            .cloned()
            .expect("R2 should contain prod/__meta/keys.json");
        let remote_json: serde_json::Value = serde_json::from_slice(&remote_bytes).unwrap();
        let remote_ids: Vec<&str> = remote_json["keys"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|k| k["key_id"].as_str())
            .collect();
        assert_eq!(remote_ids, vec![keep_id.as_str()]);

        // Node 2: empty data_dir with SUTRA_R2_AUTO_RESTORE=true restores keys.json at startup
        let dir2 = tempfile::tempdir().unwrap();
        assert!(!dir2.path().join("keys.json").exists());
        let svc2 = SutraGrpcService::with_auth_and_r2(
            Some(dir2.path().to_path_buf()),
            auth_cfg.clone(),
            Some(make_r2(true)),
        );
        let _ = svc2.hydrate_r2_catalog_if_empty().await;
        assert!(dir2.path().join("keys.json").is_file());

        let ok_resp = send(&svc2, "GET", "/collections", &keep_secret, None).await;
        assert_eq!(ok_resp.status_code, 200);
        let denied_resp = send(&svc2, "GET", "/collections", &revoke_secret, None).await;
        assert_eq!(denied_resp.status_code, 401);

        // Node 3: pre-existing local keys.json must NOT be overwritten when SUTRA_R2_AUTO_RESTORE=true
        let dir3 = tempfile::tempdir().unwrap();
        let local_sentinel = r#"{"version":1,"keys":[]}"#;
        std::fs::write(dir3.path().join("keys.json"), local_sentinel).unwrap();
        let svc3 = SutraGrpcService::with_auth_and_r2(
            Some(dir3.path().to_path_buf()),
            auth_cfg,
            Some(make_r2(true)),
        );
        let _ = svc3.hydrate_r2_catalog_if_empty().await;
        assert_eq!(
            std::fs::read_to_string(dir3.path().join("keys.json")).unwrap(),
            local_sentinel
        );
        let rejected_when_local_empty =
            send(&svc3, "GET", "/collections", &keep_secret, None).await;
        assert_eq!(rejected_when_local_empty.status_code, 401);

        stop.store(true, Ordering::Release);
        let _ = srv_handle.join();
    }

    #[tokio::test]
    async fn http_per_agent_short_lived_keys_and_upsert_ttl_supersede() {
        use super::*;
        let dir = tempfile::tempdir().unwrap();
        let admin_secret = "sk_sutra_admin_http_2b_test_token_0001";
        let auth_cfg = crate::grpc::auth::AuthConfig::from_parts(Some(admin_secret), None).unwrap();
        let svc = SutraGrpcService::with_auth(Some(dir.path().to_path_buf()), auth_cfg);
        let send = |method: &str, path: &str, token: &str, body: Option<serde_json::Value>| {
            let svc_ref = &svc;
            let mut headers = HashMap::new();
            headers.insert("authorization".to_string(), format!("Bearer {}", token));
            let body_bytes = body.map(|v| serde_json::to_vec(&v).unwrap()).unwrap_or_default();
            let req = HttpRequest {
                method: method.to_string(),
                target: path.to_string(),
                version: "HTTP/1.1".to_string(),
                headers,
                body: body_bytes,
            };
            async move {
                let mut audit = RequestAudit::new("req-2b".into());
                route_request(svc_ref, req, &mut audit).await
            }
        };

        let now_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        // Mint expired per-agent key and active per-agent key
        let expired_mint = send(
            "POST",
            "/admin/keys",
            admin_secret,
            Some(serde_json::json!({
                "role": "admin",
                "tenant_namespace": "t_mem",
                "prefixes": ["t_mem_"],
                "agent_id": "ephemeral-expired",
                "expires_at_epoch_s": now_s.saturating_sub(5),
            })),
        )
        .await;
        assert_eq!(expired_mint.status_code, 201);
        let expired_json: serde_json::Value = serde_json::from_slice(&expired_mint.body).unwrap();
        let expired_secret = expired_json["api_key"].as_str().unwrap().to_string();
        assert_eq!(expired_json["agent_id"].as_str(), Some("ephemeral-expired"));

        let active_mint = send(
            "POST",
            "/admin/keys",
            admin_secret,
            Some(serde_json::json!({
                "role": "admin",
                "tenant_namespace": "t_mem",
                "prefixes": ["t_mem_"],
                "agent_id": "planner-active",
                "expires_in_secs": 3600,
                "max_docs": 2,
            })),
        )
        .await;
        assert_eq!(active_mint.status_code, 201);
        let active_json: serde_json::Value = serde_json::from_slice(&active_mint.body).unwrap();
        let active_secret = active_json["api_key"].as_str().unwrap().to_string();
        assert_eq!(active_json["agent_id"].as_str(), Some("planner-active"));
        assert!(active_json["expires_at"].as_u64().unwrap() >= now_s + 3500);

        // Expired agent key gets 401
        let denied = send("GET", "/collections", &expired_secret, None).await;
        assert_eq!(denied.status_code, 401);

        // Active agent key lists keys / creates collection / uses upsert with ttl_secs + supersedes_id
        let list_keys = send("GET", "/admin/keys", admin_secret, None).await;
        assert_eq!(list_keys.status_code, 200);
        let keys_body: serde_json::Value = serde_json::from_slice(&list_keys.body).unwrap();
        assert!(keys_body["keys"]
            .as_array()
            .unwrap()
            .iter()
            .any(|k| k["agent_id"].as_str() == Some("planner-active")));

        let create_resp = send(
            "POST",
            "/collections",
            &active_secret,
            Some(serde_json::json!({"name": "t_mem_notes", "dimension": 4, "metric": "cosine"})),
        )
        .await;
        assert_eq!(create_resp.status_code, 201);

        // Upsert an immediately-expired doc (ttl_secs = 0) and a permanent doc (at max_docs = 2)
        let up1 = send(
            "POST",
            "/collections/t_mem_notes/upsert",
            &active_secret,
            Some(serde_json::json!({
                "documents": [
                    {"id": "m_exp", "text": "temp session note", "vector": [1.0, 0.0, 0.0, 0.0], "ttl_secs": 0},
                    {"id": "m_old", "text": "user prefers tabs", "vector": [1.0, 0.0, 0.0, 0.0], "logical_key": "indent"}
                ]
            })),
        )
        .await;
        assert_eq!(up1.status_code, 200);

        // Query hides m_exp cleanly
        let q1 = send(
            "POST",
            "/collections/t_mem_notes/query",
            &active_secret,
            Some(serde_json::json!({"vector": [1.0, 0.0, 0.0, 0.0], "top_k": 5})),
        )
        .await;
        assert_eq!(q1.status_code, 200);
        let q1_body: serde_json::Value = serde_json::from_slice(&q1.body).unwrap();
        let ids1: Vec<&str> = q1_body["results"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|r| r["id"].as_str())
            .collect();
        assert_eq!(ids1, vec!["m_old"]);

        // Supersede m_old while collection is at max_docs=2 -> net delta is 0, succeeds cleanly
        let up2 = send(
            "POST",
            "/collections/t_mem_notes/upsert",
            &active_secret,
            Some(serde_json::json!({
                "documents": [
                    {"id": "m_new", "text": "user prefers 4 spaces", "vector": [1.0, 0.0, 0.0, 0.0], "supersedes_id": "m_old"}
                ]
            })),
        )
        .await;
        assert_eq!(up2.status_code, 200);

        let q2 = send(
            "POST",
            "/collections/t_mem_notes/query",
            &active_secret,
            Some(serde_json::json!({"vector": [1.0, 0.0, 0.0, 0.0], "top_k": 5})),
        )
        .await;
        let q2_body: serde_json::Value = serde_json::from_slice(&q2.body).unwrap();
        let ids2: Vec<&str> = q2_body["results"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|r| r["id"].as_str())
            .collect();
        assert_eq!(ids2, vec!["m_new"]);

        // Cross-tenant supersede must fail with 403 Forbidden
        let cross_mint = send(
            "POST",
            "/admin/keys",
            admin_secret,
            Some(serde_json::json!({
                "role": "admin",
                "tenant_namespace": "t_other",
                "prefixes": ["t_mem_"],
            })),
        )
        .await;
        assert_eq!(cross_mint.status_code, 201);
        let cross_secret = serde_json::from_slice::<serde_json::Value>(&cross_mint.body).unwrap()
            ["api_key"]
            .as_str()
            .unwrap()
            .to_string();
        let cross_up = send(
            "POST",
            "/collections/t_mem_notes/upsert",
            &cross_secret,
            Some(serde_json::json!({
                "documents": [
                    {"id": "m_steal", "text": "hijack", "vector": [1.0, 0.0, 0.0, 0.0], "supersedes_id": "m_new"}
                ]
            })),
        )
        .await;
        assert_eq!(cross_up.status_code, 403);
    }

    #[tokio::test]
    async fn test_head_health_and_root_public_without_body() {
        let dir = tempfile::tempdir().unwrap();
        let auth_cfg = crate::grpc::AuthConfig::from_parts(
            Some("sk_sutra_admin_head_test_secret_123"),
            None,
        )
        .unwrap();
        let svc =
            crate::grpc::SutraGrpcService::with_auth(Some(dir.path().to_path_buf()), auth_cfg);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (tx, rx) = tokio::sync::watch::channel(false);

        let srv = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            super::handle_connection(stream, svc, rx).await;
        });

        let mut client = tokio::net::TcpStream::connect(addr).await.unwrap();
        tokio::io::AsyncWriteExt::write_all(
            &mut client,
            b"HEAD /health HTTP/1.1\r\nHost: localhost\r\n\r\n",
        )
        .await
        .unwrap();

        let mut buf = Vec::new();
        let mut tmp = [0u8; 1024];
        loop {
            let n = tokio::io::AsyncReadExt::read(&mut client, &mut tmp)
                .await
                .unwrap();
            assert!(n > 0, "unexpected EOF before HEAD /health headers");
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                assert_eq!(
                    pos + 4,
                    buf.len(),
                    "HEAD /health must not transmit any response body bytes"
                );
                let head_str = std::str::from_utf8(&buf).unwrap();
                assert!(head_str.starts_with("HTTP/1.1 200 OK\r\n"));
                assert!(head_str.contains("Content-Length: 15\r\n"));
                break;
            }
        }

        // Next keep-alive request HEAD / on same socket with Connection: close
        tokio::io::AsyncWriteExt::write_all(
            &mut client,
            b"HEAD / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await
        .unwrap();
        let mut rest = Vec::new();
        tokio::io::AsyncReadExt::read_to_end(&mut client, &mut rest)
            .await
            .unwrap();
        let rest_str = std::str::from_utf8(&rest).unwrap();
        assert!(rest_str.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(rest_str.ends_with("\r\n\r\n"), "HEAD / must end cleanly with empty body");

        let _ = tx.send(true);
        let _ = srv.await;
    }

    #[test]
    fn validates_tenant_namespace_and_agent_id_inputs() {
        use super::{validate_agent_id_input, validate_tenant_namespace_input, MAX_AGENT_ID_LEN};
        assert_eq!(validate_tenant_namespace_input("t_abc123").unwrap(), "t_abc123");
        assert!(validate_tenant_namespace_input("t_a/../b").is_err());
        assert!(validate_tenant_namespace_input("t_a/b").is_err());
        assert!(validate_tenant_namespace_input("t_a\\b").is_err());
        assert!(validate_tenant_namespace_input("t_a\nb").is_err());
        assert!(validate_tenant_namespace_input("").is_err());

        assert_eq!(validate_agent_id_input("agent-01").unwrap(), "agent-01");
        assert!(validate_agent_id_input("").is_err());
        assert!(validate_agent_id_input("a\r\nX-Injected: 1").is_err());
        assert!(validate_agent_id_input("a\0b").is_err());
        let too_long = "a".repeat(MAX_AGENT_ID_LEN + 1);
        assert!(validate_agent_id_input(&too_long).is_err());
    }

    #[test]
    fn clamps_huge_ttl_secs_into_i64_range() {
        use super::{NativeCollection, NativeDocument, UpsertDocMeta};
        let mut col = NativeCollection::new(
            "ttl_clamp_test".into(),
            2,
            crate::distance::Metric::Cosine,
            None,
            false,
        )
        .unwrap();
        let doc = NativeDocument {
            id: "d1".into(),
            text: "hello".into(),
            metadata: serde_json::json!({}),
            namespace: None,
            sparse_vector: None,
            colbert_tokens: None,
        };
        let opt = UpsertDocMeta {
            ttl_secs: Some(u64::MAX),
            supersedes_id: None,
            logical_key: None,
        };
        col.upsert_with_options(vec![doc], vec![vec![1.0, 0.0]], &[opt])
            .unwrap();
        let stored = col.get_document_by_id("d1").unwrap();
        assert_eq!(
            stored.metadata.get("expires_at").and_then(|v| v.as_u64()),
            Some(i64::MAX as u64)
        );
    }

    #[tokio::test]
    async fn rejects_oversized_batch_docs_above_cap() {
        use super::{
            route_request, HashMap, HttpRequest, NativeCollection, RequestAudit,
            SutraGrpcService, MAX_BATCH_DOCS,
        };
        let mut docs = Vec::with_capacity(MAX_BATCH_DOCS + 1);
        for i in 0..=MAX_BATCH_DOCS {
            docs.push(serde_json::json!({ "id": format!("d{}", i), "vector": [1.0] }));
        }
        let body = serde_json::to_vec(&serde_json::json!({ "documents": docs })).unwrap();
        let svc = SutraGrpcService::with_collection_and_auth(
            "cap_test".into(),
            NativeCollection::new(
                "cap_test".into(),
                1,
                crate::distance::Metric::Cosine,
                None,
                false,
            )
            .unwrap(),
            crate::grpc::auth::AuthConfig::default(),
        );
        let req = HttpRequest {
            method: "POST".into(),
            target: "/collections/cap_test/upsert".into(),
            version: "HTTP/1.1".into(),
            headers: HashMap::new(),
            body,
        };
        let mut audit = RequestAudit::new("req-cap".into());
        let resp = route_request(&svc, req, &mut audit).await;
        assert_eq!(resp.status_code, 400);
        let txt = String::from_utf8_lossy(&resp.body);
        assert!(txt.contains("at most"), "unexpected error: {}", txt);
    }

    #[tokio::test]
    async fn rejects_oversized_batch_delete_above_cap() {
        use super::{
            route_request, HashMap, HttpRequest, NativeCollection, RequestAudit,
            SutraGrpcService, MAX_BATCH_DOCS,
        };
        let ids: Vec<String> = (0..=MAX_BATCH_DOCS).map(|i| format!("d{}", i)).collect();
        let body = serde_json::to_vec(&serde_json::json!({ "ids": ids })).unwrap();
        let svc = SutraGrpcService::with_collection_and_auth(
            "del_cap_test".into(),
            NativeCollection::new(
                "del_cap_test".into(),
                1,
                crate::distance::Metric::Cosine,
                None,
                false,
            )
            .unwrap(),
            crate::grpc::auth::AuthConfig::default(),
        );
        let req = HttpRequest {
            method: "DELETE".into(),
            target: "/collections/del_cap_test/documents".into(),
            version: "HTTP/1.1".into(),
            headers: HashMap::new(),
            body,
        };
        let mut audit = RequestAudit::new("req-del-cap".into());
        let resp = route_request(&svc, req, &mut audit).await;
        assert_eq!(resp.status_code, 400);
        let txt = String::from_utf8_lossy(&resp.body);
        assert!(txt.contains("at most"), "unexpected error: {}", txt);
    }

    #[tokio::test]
    async fn batch_query_charges_proportional_rate_limit_tokens() {
        use super::{
            route_request, HashMap, HttpRequest, NativeCollection, RequestAudit, SutraGrpcService,
        };
        let auth = crate::grpc::auth::AuthConfig::from_parts(
            None,
            Some(
                r#"{"keys":{"sk_sutra_batch_rl":{"role":"read","max_qps":5,"collections":["rl_col"]}}}"#,
            ),
        )
        .unwrap();
        let svc = SutraGrpcService::with_collection_and_auth(
            "rl_col".into(),
            NativeCollection::new(
                "rl_col".into(),
                1,
                crate::distance::Metric::Cosine,
                None,
                false,
            )
            .unwrap(),
            auth,
        );
        let mut hdrs = HashMap::new();
        hdrs.insert("authorization".into(), "Bearer sk_sutra_batch_rl".into());
        let queries: Vec<serde_json::Value> = (0..5)
            .map(|_| serde_json::json!({ "vector": [1.0], "top_k": 1 }))
            .collect();
        let body = serde_json::to_vec(&serde_json::json!({ "queries": queries })).unwrap();

        let resp1 = route_request(
            &svc,
            HttpRequest {
                method: "POST".into(),
                target: "/collections/rl_col/batch_query".into(),
                version: "HTTP/1.1".into(),
                headers: hdrs.clone(),
                body: body.clone(),
            },
            &mut RequestAudit::new("req-rl-1".into()),
        )
        .await;
        assert_eq!(resp1.status_code, 200);

        // Bucket is now drained after 5-query batch; immediate follow-up must return 429.
        let resp2 = route_request(
            &svc,
            HttpRequest {
                method: "POST".into(),
                target: "/collections/rl_col/query".into(),
                version: "HTTP/1.1".into(),
                headers: hdrs,
                body: br#"{"vector":[1.0],"top_k":1}"#.to_vec(),
            },
            &mut RequestAudit::new("req-rl-2".into()),
        )
        .await;
        assert_eq!(resp2.status_code, 429);
    }
}
