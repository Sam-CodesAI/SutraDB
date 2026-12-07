use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use crc32fast::Hasher;
use serde::{Deserialize, Serialize, Serializer};
use serde::ser::SerializeMap;
use crate::error::SutraError;
use crate::sparse::SparseVector;
use crate::storage::manifest::RotatedWalMeta;
use crate::storage::{atomic_write_with, ensure_parent_dir, sync_parent_dir};

const WAL_BIN_MAGIC: [u8; 4] = *b"SWB1";
const WAL_LSN_MAGIC: [u8; 4] = *b"SWB2";
const WAL_BUF_CAP: usize = 64 * 1024;
const WAL_MAX_PREALLOC_ELEMS: usize = 65_536;
pub const WAL_ROTATE_BYTES: u64 = 16 * 1024 * 1024;

pub fn wal_file_name(seq: u64) -> String {
    format!("wal_{:06}.swb2", seq)
}

pub fn parse_wal_seq(fname: &str) -> Option<u64> {
    let stem = fname.strip_prefix("wal_")?.strip_suffix(".swb2")?;
    if stem.is_empty() || !stem.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    stem.parse::<u64>().ok()
}

pub fn list_rotated_wals_sorted(wal_dir: &Path) -> Vec<(u64, PathBuf)> {
    let mut items = Vec::new();
    if let Ok(entries) = std::fs::read_dir(wal_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() {
                if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
                    if let Some(seq) = parse_wal_seq(fname) {
                        items.push((seq, p));
                    }
                }
            }
        }
    }
    items.sort_by_key(|(seq, _)| *seq);
    items
}

#[derive(Deserialize)]
struct WalRecordRaw {
    op: String,
    #[serde(default)]
    docs: Vec<serde_json::Value>,
    #[serde(default)]
    doc: Option<serde_json::Value>,
    #[serde(default)]
    ids: Vec<String>,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    lsn: u64,
}

/// WAL record paired with its monotonic Log Sequence Number (`lsn`).
#[derive(Debug, Clone, PartialEq)]
pub struct LsnWalRecord {
    pub lsn: u64,
    pub record: WalRecord,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(from = "WalRecordRaw")]
pub struct WalRecord {
    pub op: String, // "insert", "update", "delete"
    #[serde(default)]
    pub docs: Vec<serde_json::Value>,
    #[serde(default)]
    pub ids: Vec<String>,
}

impl From<WalRecordRaw> for WalRecord {
    fn from(raw: WalRecordRaw) -> Self {
        let mut docs = raw.docs;
        if docs.is_empty() {
            if let Some(single) = raw.doc {
                docs.push(single);
            }
        }
        let mut ids = raw.ids;
        if ids.is_empty() {
            if let Some(single) = raw.id {
                ids.push(single);
            }
        }
        Self {
            op: raw.op,
            docs,
            ids,
        }
    }
}

/// Borrowed document payload encoded directly into compact `SWB2` binary WAL frames
/// without building intermediate `serde_json::Value::Array` float DOMs.
#[derive(Debug, Clone)]
pub struct BinaryWalDoc<'a> {
    pub id: &'a str,
    pub namespace: Option<&'a str>,
    pub text: &'a str,
    pub metadata: &'a serde_json::Value,
    pub sparse_vector: Option<&'a SparseVector>,
    pub colbert_tokens: Option<&'a [Vec<f32>]>,
    pub vector: &'a [f32],
}

struct SparseJsonRef<'a>(&'a SparseVector);

impl Serialize for SparseJsonRef<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.indices.len()))?;
        for (&idx, &val) in self.0.indices.iter().zip(self.0.values.iter()) {
            let key_buf = itoa_u32(idx);
            let key_str = key_buf.as_str();
            map.serialize_entry(key_str, &val)?;
        }
        map.end()
    }
}

struct SmallNumBuf {
    buf: [u8; 10],
    start: usize,
}

impl SmallNumBuf {
    fn as_str(&self) -> &str {
        // SAFETY: only ASCII digits are written into buf[self.start..10].
        std::str::from_utf8(&self.buf[self.start..]).unwrap_or("0")
    }
}

fn itoa_u32(mut v: u32) -> SmallNumBuf {
    let mut buf = [0u8; 10];
    let mut pos = 10usize;
    if v == 0 {
        pos -= 1;
        buf[pos] = b'0';
    } else {
        while v > 0 {
            pos -= 1;
            buf[pos] = b'0' + (v % 10) as u8;
            v /= 10;
        }
    }
    SmallNumBuf { buf, start: pos }
}

#[derive(Serialize)]
struct CompactWalMeta<'a> {
    id: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    namespace: Option<&'a str>,
    text: &'a str,
    metadata: &'a serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    sparse_vector: Option<SparseJsonRef<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    colbert_tokens: Option<&'a [Vec<f32>]>,
}

/// Zero-copy WAL document holding metadata JSON cleanly separated from raw `f32` vector data.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedWalDoc {
    pub json: serde_json::Value,
    pub vector: Option<Vec<f32>>,
}

/// Decoded WAL record preserving binary vectors without float DOM allocation.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedWalRecord {
    pub op: String,
    pub docs: Vec<DecodedWalDoc>,
    pub ids: Vec<String>,
}

/// Binary WAL record paired with its monotonic Log Sequence Number (`lsn`).
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedLsnWalRecord {
    pub lsn: u64,
    pub record: DecodedWalRecord,
}

impl DecodedWalRecord {
    pub fn into_legacy(self) -> WalRecord {
        let docs = self
            .docs
            .into_iter()
            .map(|mut d| {
                if let Some(vec) = d.vector {
                    if let Some(obj) = d.json.as_object_mut() {
                        let vals: Vec<serde_json::Value> =
                            vec.into_iter().map(|f| serde_json::Value::from(f as f64)).collect();
                        obj.insert("vector".to_string(), serde_json::Value::Array(vals));
                    }
                }
                d.json
            })
            .collect();
        WalRecord {
            op: self.op,
            docs,
            ids: self.ids,
        }
    }
}

fn encode_binary_wal_header(buf: &mut Vec<u8>, op: &str, doc_count: usize) -> Result<(), SutraError> {
    let op_bytes = op.as_bytes();
    let op_len = u16::try_from(op_bytes.len())
        .map_err(|_| SutraError::Serialization("WAL op name too long".into()))?;
    buf.extend_from_slice(&op_len.to_le_bytes());
    buf.extend_from_slice(op_bytes);
    let doc_count_u32 = u32::try_from(doc_count)
        .map_err(|_| SutraError::Serialization("WAL docs count overflow".into()))?;
    buf.extend_from_slice(&doc_count_u32.to_le_bytes());
    Ok(())
}

fn encode_binary_vec_entry(buf: &mut Vec<u8>, json_bytes: &[u8], vec_opt: Option<&[f32]>) -> Result<(), SutraError> {
    let json_len = u32::try_from(json_bytes.len())
        .map_err(|_| SutraError::Serialization("WAL doc JSON exceeds u32::MAX".into()))?;
    if let Some(vec_slice) = vec_opt {
        if vec_slice.iter().any(|x| !x.is_finite()) {
            return Err(SutraError::InvalidQuery(
                "WAL binary vector contains non-finite float".into(),
            ));
        }
        let vec_len = u32::try_from(vec_slice.len())
            .map_err(|_| SutraError::Serialization("WAL vector length exceeds u32::MAX".into()))?;
        buf.push(1u8);
        buf.extend_from_slice(&json_len.to_le_bytes());
        buf.extend_from_slice(json_bytes);
        buf.extend_from_slice(&vec_len.to_le_bytes());
        for &f in vec_slice {
            buf.extend_from_slice(&f.to_le_bytes());
        }
    } else {
        buf.push(0u8);
        buf.extend_from_slice(&json_len.to_le_bytes());
        buf.extend_from_slice(json_bytes);
    }
    Ok(())
}

fn encode_wal_ids(buf: &mut Vec<u8>, ids: &[String]) -> Result<(), SutraError> {
    let id_count = u32::try_from(ids.len())
        .map_err(|_| SutraError::Serialization("WAL ids count overflow".into()))?;
    buf.extend_from_slice(&id_count.to_le_bytes());
    for id in ids {
        let id_bytes = id.as_bytes();
        let id_len = u32::try_from(id_bytes.len())
            .map_err(|_| SutraError::Serialization("WAL id too long".into()))?;
        buf.extend_from_slice(&id_len.to_le_bytes());
        buf.extend_from_slice(id_bytes);
    }
    Ok(())
}

fn finalize_wal_frame(mut frame: Vec<u8>) -> Result<Vec<u8>, SutraError> {
    let payload = &frame[8..];
    let len = u32::try_from(payload.len())
        .map_err(|_| SutraError::Serialization("WAL record exceeds u32::MAX".into()))?;
    let mut hasher = Hasher::new();
    hasher.update(payload);
    let crc = hasher.finalize();
    frame[0..4].copy_from_slice(&len.to_le_bytes());
    frame[4..8].copy_from_slice(&crc.to_le_bytes());
    Ok(frame)
}

fn encode_binary_docs_frame_with_lsn(
    op: &str,
    docs: &[BinaryWalDoc<'_>],
    lsn: u64,
) -> Result<Vec<u8>, SutraError> {
    let approx = 64 + docs.len() * 128;
    let mut frame = Vec::with_capacity(approx);
    frame.extend_from_slice(&[0u8; 8]);
    frame.extend_from_slice(&WAL_LSN_MAGIC);
    frame.extend_from_slice(&lsn.to_le_bytes());
    encode_binary_wal_header(&mut frame, op, docs.len())?;
    let mut json_scratch = Vec::with_capacity(256);
    for doc in docs {
        json_scratch.clear();
        let meta = CompactWalMeta {
            id: doc.id,
            namespace: doc.namespace,
            text: doc.text,
            metadata: doc.metadata,
            sparse_vector: doc.sparse_vector.map(SparseJsonRef),
            colbert_tokens: doc.colbert_tokens,
        };
        serde_json::to_writer(&mut json_scratch, &meta)
            .map_err(|e| SutraError::Serialization(e.to_string()))?;
        encode_binary_vec_entry(&mut frame, &json_scratch, Some(doc.vector))?;
    }
    encode_wal_ids(&mut frame, &[])?;
    finalize_wal_frame(frame)
}

fn encode_decoded_wal_frame_with_lsn(record: &DecodedWalRecord, lsn: u64) -> Result<Vec<u8>, SutraError> {
    let mut frame = Vec::with_capacity(272);
    frame.extend_from_slice(&[0u8; 8]);
    frame.extend_from_slice(&WAL_LSN_MAGIC);
    frame.extend_from_slice(&lsn.to_le_bytes());
    encode_binary_wal_header(&mut frame, &record.op, record.docs.len())?;
    for doc in &record.docs {
        let json_bytes = serde_json::to_vec(&doc.json)
            .map_err(|e| SutraError::Serialization(e.to_string()))?;
        encode_binary_vec_entry(&mut frame, &json_bytes, doc.vector.as_deref())?;
    }
    encode_wal_ids(&mut frame, &record.ids)?;
    finalize_wal_frame(frame)
}

fn encode_wal_body(buf: &mut Vec<u8>, record: &WalRecord) -> Result<(), SutraError> {
    encode_binary_wal_header(buf, &record.op, record.docs.len())?;
    for d in &record.docs {
        // Extract vector slice if present as JSON array of finite numbers for compact LE f32 encoding
        if let Some(obj) = d.as_object() {
            if let Some(vec_arr) = obj.get("vector").and_then(|v| v.as_array()) {
                let all_finite_f32 = vec_arr.iter().all(|x| {
                    x.as_f64()
                        .is_some_and(|f| f.is_finite() && (f as f32).is_finite())
                });
                if all_finite_f32 {
                    let mut rest = obj.clone();
                    rest.remove("vector");
                    let json_bytes = serde_json::to_vec(&serde_json::Value::Object(rest))
                        .map_err(|e| SutraError::Serialization(e.to_string()))?;
                    let json_len = u32::try_from(json_bytes.len())
                        .map_err(|_| SutraError::Serialization("WAL doc JSON exceeds u32::MAX".into()))?;
                    let vec_len = u32::try_from(vec_arr.len())
                        .map_err(|_| SutraError::Serialization("WAL vector length exceeds u32::MAX".into()))?;
                    buf.push(1u8); // flag: has binary vector
                    buf.extend_from_slice(&json_len.to_le_bytes());
                    buf.extend_from_slice(&json_bytes);
                    buf.extend_from_slice(&vec_len.to_le_bytes());
                    for x in vec_arr {
                        let f = x.as_f64().unwrap_or(0.0) as f32;
                        buf.extend_from_slice(&f.to_le_bytes());
                    }
                    continue;
                }
            }
        }
        let json_bytes = serde_json::to_vec(d)
            .map_err(|e| SutraError::Serialization(e.to_string()))?;
        encode_binary_vec_entry(buf, &json_bytes, None)?;
    }
    encode_wal_ids(buf, &record.ids)
}

/// Encodes a `WalRecord` into a complete framed `[u32 len][u32 crc32][SWB2][u64 lsn][body]` buffer.
fn encode_wal_frame_with_lsn(record: &WalRecord, lsn: u64) -> Result<Vec<u8>, SutraError> {
    let mut frame = Vec::with_capacity(272);
    frame.extend_from_slice(&[0u8; 8]);
    frame.extend_from_slice(&WAL_LSN_MAGIC);
    frame.extend_from_slice(&lsn.to_le_bytes());
    encode_wal_body(&mut frame, record)?;
    finalize_wal_frame(frame)
}

fn read_u16_le(slice: &[u8], off: &mut usize) -> Option<u16> {
    let end = off.checked_add(2)?;
    let bytes: [u8; 2] = slice.get(*off..end)?.try_into().ok()?;
    *off = end;
    Some(u16::from_le_bytes(bytes))
}

fn read_u32_le(slice: &[u8], off: &mut usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    let bytes: [u8; 4] = slice.get(*off..end)?.try_into().ok()?;
    *off = end;
    Some(u32::from_le_bytes(bytes))
}

fn decode_wal_body_raw(payload: &[u8], start_off: usize) -> Option<DecodedWalRecord> {
    let mut off = start_off;

    let op_len = read_u16_le(payload, &mut off)? as usize;
    let op_end = off.checked_add(op_len)?;
    let op_bytes = payload.get(off..op_end)?;
    off = op_end;
    let op = String::from_utf8(op_bytes.to_vec()).ok()?;

    let doc_count = read_u32_le(payload, &mut off)? as usize;
    if doc_count.checked_mul(5)? > payload.len().saturating_sub(off) {
        return None;
    }
    let mut docs = Vec::with_capacity(doc_count.min(WAL_MAX_PREALLOC_ELEMS));
    for _ in 0..doc_count {
        let flag = *payload.get(off)?;
        off += 1;
        let json_len = read_u32_le(payload, &mut off)? as usize;
        let json_end = off.checked_add(json_len)?;
        let json_slice = payload.get(off..json_end)?;
        off = json_end;
        let mut val: serde_json::Value = serde_json::from_slice(json_slice).ok()?;
        let vector = match flag {
            0 => {
                // Legacy pure-JSON fallback: extract float vector if present cleanly
                let extracted = val
                    .as_object()
                    .and_then(|o| o.get("vector"))
                    .and_then(|v| v.as_array())
                    .and_then(|arr| {
                        let mut floats = Vec::with_capacity(arr.len());
                        for elem in arr {
                            let f = elem.as_f64()? as f32;
                            if !f.is_finite() {
                                return None;
                            }
                            floats.push(f);
                        }
                        Some(floats)
                    });
                if extracted.is_some() {
                    if let Some(obj) = val.as_object_mut() {
                        obj.remove("vector");
                    }
                }
                extracted
            }
            1 => {
                if !val.is_object() {
                    return None;
                }
                let v_len = read_u32_le(payload, &mut off)? as usize;
                let byte_len = v_len.checked_mul(4)?;
                let v_end = off.checked_add(byte_len)?;
                let f_slice = payload.get(off..v_end)?;
                off = v_end;
                let mut vec_vals = Vec::with_capacity(v_len);
                let (chunks, _) = f_slice.as_chunks::<4>();
                for &chunk in chunks {
                    let f = f32::from_le_bytes(chunk);
                    if !f.is_finite() {
                        return None;
                    }
                    vec_vals.push(f);
                }
                Some(vec_vals)
            }
            _ => return None,
        };
        docs.push(DecodedWalDoc { json: val, vector });
    }

    let id_count = read_u32_le(payload, &mut off)? as usize;
    if id_count.checked_mul(4)? > payload.len().saturating_sub(off) {
        return None;
    }
    let mut ids = Vec::with_capacity(id_count.min(WAL_MAX_PREALLOC_ELEMS));
    for _ in 0..id_count {
        let id_len = read_u32_le(payload, &mut off)? as usize;
        let id_end = off.checked_add(id_len)?;
        let id_bytes = payload.get(off..id_end)?;
        off = id_end;
        ids.push(String::from_utf8(id_bytes.to_vec()).ok()?);
    }

    if off != payload.len() {
        return None;
    }

    Some(DecodedWalRecord { op, docs, ids })
}

fn decode_wal_record_binary_raw(payload: &[u8]) -> Option<DecodedLsnWalRecord> {
    if payload.len() >= 12 && payload[0..4] == WAL_LSN_MAGIC {
        let lsn = u64::from_le_bytes(payload[4..12].try_into().ok()?);
        let record = decode_wal_body_raw(payload, 12)?;
        return Some(DecodedLsnWalRecord { lsn, record });
    }
    if payload.len() >= 4 && payload[0..4] == WAL_BIN_MAGIC {
        let record = decode_wal_body_raw(payload, 4)?;
        return Some(DecodedLsnWalRecord { lsn: 0, record });
    }
    None
}

#[derive(Debug, Clone, Copy, Default)]
pub struct WalScanSummary {
    pub min_lsn: u64,
    pub max_lsn: u64,
    pub valid_offset: u64,
    pub file_len: u64,
    pub count: u64,
}

fn visit_wal_frames(
    wal_path: &Path,
    mut on_record: impl FnMut(DecodedLsnWalRecord) -> bool,
) -> Result<WalScanSummary, SutraError> {
    let file = File::open(wal_path)?;
    let file_len = file.metadata()?.len();
    if file_len == 0 {
        return Ok(WalScanSummary::default());
    }

    let mut reader = BufReader::with_capacity(WAL_BUF_CAP, file);
    let mut min_lsn = 0u64;
    let mut max_lsn = 0u64;
    let mut valid_offset = 0u64;
    let mut count = 0u64;
    let mut payload_buf: Vec<u8> = Vec::new();

    loop {
        let mut header = [0u8; 8];
        match reader.read_exact(&mut header) {
            Ok(()) => {}
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(SutraError::Io(e)),
        }

        let len_u32 = u32::from_le_bytes(header[0..4].try_into().unwrap());
        let expected_crc = u32::from_le_bytes(header[4..8].try_into().unwrap());
        let Ok(len) = usize::try_from(len_u32) else {
            break;
        };
        let Some(frame_end) = valid_offset
            .checked_add(8)
            .and_then(|v| v.checked_add(len_u32 as u64))
        else {
            break;
        };
        if frame_end > file_len {
            break;
        }

        payload_buf.resize(len, 0);
        match reader.read_exact(&mut payload_buf[..len]) {
            Ok(()) => {}
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(SutraError::Io(e)),
        }

        let mut hasher = Hasher::new();
        hasher.update(&payload_buf[..len]);
        if hasher.finalize() != expected_crc {
            break;
        }

        let Some(rec) = WriteAheadLog::decode_payload_raw_with_lsn(&payload_buf[..len]) else {
            break;
        };
        if rec.lsn > 0 && (min_lsn == 0 || rec.lsn < min_lsn) {
            min_lsn = rec.lsn;
        }
        max_lsn = max_lsn.max(rec.lsn);
        count += 1;
        valid_offset = frame_end;
        if !on_record(rec) {
            break;
        }
    }

    Ok(WalScanSummary {
        min_lsn,
        max_lsn,
        valid_offset,
        file_len,
        count,
    })
}

fn scan_wal_frames(
    wal_path: &Path,
    mut out_records: Option<&mut Vec<DecodedLsnWalRecord>>,
) -> Result<WalScanSummary, SutraError> {
    visit_wal_frames(wal_path, |rec| {
        if let Some(ref mut out) = out_records {
            out.push(rec);
        }
        true
    })
}

/// Validates and summarizes a standalone rotated WAL file without modifying it.
pub fn inspect_wal_file_strict(wal_path: &Path) -> Result<WalScanSummary, SutraError> {
    let summary = scan_wal_frames(wal_path, None)?;
    if summary.valid_offset != summary.file_len {
        return Err(SutraError::CorruptWal(format!(
            "Corrupt or truncated rotated WAL '{}': valid {} bytes < total {} bytes",
            wal_path.display(),
            summary.valid_offset,
            summary.file_len
        )));
    }
    Ok(summary)
}

/// Decodes all valid records from a standalone WAL file read-only (does not truncate or open writer).
pub fn replay_wal_file_readonly(
    wal_path: &Path,
) -> Result<(Vec<DecodedLsnWalRecord>, WalScanSummary), SutraError> {
    let mut records = Vec::new();
    let summary = scan_wal_frames(wal_path, Some(&mut records))?;
    Ok((records, summary))
}

/// Append-only Write-Ahead Log with buffered writes (`BufWriter`), batched group commit,
/// LSN-tagged binary framing (`SWB2`) with backward-compatible `SWB1`/JSON replay,
/// CRC32 verification, and corrupted-tail recovery.
pub struct WriteAheadLog {
    path: PathBuf,
    writer: BufWriter<File>,
    pub sync_on_append: bool,
    next_lsn: u64,
    unrepaired_tail: Option<u64>,
    pending_records: AtomicU64,
    bytes_written: u64,
}

impl WriteAheadLog {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, SutraError> {
        Self::open_with_sync(path, true)
    }

    pub fn open_with_sync<P: AsRef<Path>>(path: P, sync_on_append: bool) -> Result<Self, SutraError> {
        let path = path.as_ref().to_path_buf();
        ensure_parent_dir(&path)?;
        let existed = path.exists();
        let (max_existing, unrepaired_tail, initial_count, initial_bytes) =
            match scan_wal_frames(&path, None) {
                Ok(summary) => {
                    let tail = if summary.valid_offset < summary.file_len {
                        Some(summary.valid_offset)
                    } else {
                        None
                    };
                    (summary.max_lsn, tail, summary.count, summary.file_len)
                }
                Err(_) => (0, None, 0, 0),
            };
        let file = OpenOptions::new()
            .read(true)
            .create(true)
            .append(true)
            .open(&path)?;
        if !existed {
            sync_parent_dir(&path)?;
        }
        Ok(Self {
            path,
            writer: BufWriter::with_capacity(WAL_BUF_CAP, file),
            sync_on_append,
            next_lsn: max_existing.saturating_add(1).max(1),
            unrepaired_tail,
            pending_records: AtomicU64::new(initial_count),
            bytes_written: initial_bytes,
        })
    }

    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[inline]
    pub fn byte_len(&self) -> u64 {
        self.bytes_written
    }

    #[inline]
    pub fn exceeds_rotate_threshold(&self, threshold: u64) -> bool {
        self.bytes_written >= threshold
    }

    #[inline]
    pub fn pending_records(&self) -> u64 {
        self.pending_records.load(Ordering::Acquire)
    }

    /// Scans the WAL stream sequentially only until the first non-empty vector insert record is seen.
    pub fn first_vector_dimension<P: AsRef<Path>>(wal_path: P) -> Result<Option<usize>, SutraError> {
        let mut found: Option<usize> = None;
        visit_wal_frames(wal_path.as_ref(), |entry| {
            let rec = entry.record;
            if rec.op == "insert" {
                for doc in rec.docs {
                    if let Some(vec) = doc.vector {
                        if !vec.is_empty() {
                            found = Some(vec.len());
                            return false;
                        }
                    }
                }
            }
            true
        })?;
        Ok(found)
    }

    fn reopen_append_writer(&mut self) -> Result<(), SutraError> {
        let file = OpenOptions::new()
            .read(true)
            .create(true)
            .append(true)
            .open(&self.path)?;
        self.writer = BufWriter::with_capacity(WAL_BUF_CAP, file);
        Ok(())
    }

    fn truncate_file_to(&mut self, valid_offset: u64) -> Result<(), SutraError> {
        self.writer.flush()?;
        {
            let file = OpenOptions::new().write(true).open(&self.path)?;
            file.set_len(valid_offset)?;
            file.sync_all()?;
        }
        self.bytes_written = valid_offset;
        self.reopen_append_writer()?;
        Ok(())
    }

    fn repair_tail_if_needed(&mut self) -> Result<(), SutraError> {
        if let Some(valid_off) = self.unrepaired_tail.take() {
            self.truncate_file_to(valid_off)?;
        }
        Ok(())
    }

    pub fn set_min_next_lsn(&mut self, min_next_lsn: u64) {
        if min_next_lsn > self.next_lsn {
            self.next_lsn = min_next_lsn;
        }
    }

    pub fn last_lsn(&self) -> u64 {
        self.next_lsn.saturating_sub(1)
    }

    pub fn next_lsn(&self) -> u64 {
        self.next_lsn
    }

    pub fn set_sync_on_append(&mut self, sync: bool) {
        self.sync_on_append = sync;
    }

    /// Zero-copy append: writes borrowed documents and raw `f32` slices directly into an `SWB2` WAL frame.
    pub fn append_binary_lsn(&mut self, op: &str, docs: &[BinaryWalDoc<'_>]) -> Result<u64, SutraError> {
        let lsn = self.next_lsn;
        let next = lsn
            .checked_add(1)
            .ok_or_else(|| SutraError::CorruptWal("WAL LSN overflow".into()))?;
        let frame = encode_binary_docs_frame_with_lsn(op, docs, lsn)?;
        self.write_raw_frame(&frame, self.sync_on_append)?;
        self.next_lsn = next;
        self.pending_records.fetch_add(1, Ordering::Relaxed);
        Ok(lsn)
    }

    /// Appends a mutation entry assigning a monotonic LSN, syncing immediately if `sync_on_append` is enabled.
    pub fn append_lsn(&mut self, record: &WalRecord) -> Result<u64, SutraError> {
        let lsn = self.next_lsn;
        let next = lsn
            .checked_add(1)
            .ok_or_else(|| SutraError::CorruptWal("WAL LSN overflow".into()))?;
        let frame = encode_wal_frame_with_lsn(record, lsn)?;
        self.write_raw_frame(&frame, self.sync_on_append)?;
        self.next_lsn = next;
        self.pending_records.fetch_add(1, Ordering::Relaxed);
        Ok(lsn)
    }

    /// Appends a mutation entry using compact LSN-tagged binary framing (`SWB2`).
    pub fn append(&mut self, record: &WalRecord) -> Result<(), SutraError> {
        self.append_lsn(record).map(|_| ())
    }

    /// Buffers a mutation entry in userspace without issuing `fdatasync` until `flush()`.
    pub fn append_buffered(&mut self, record: &WalRecord) -> Result<(), SutraError> {
        let lsn = self.next_lsn;
        let next = lsn
            .checked_add(1)
            .ok_or_else(|| SutraError::CorruptWal("WAL LSN overflow".into()))?;
        let frame = encode_wal_frame_with_lsn(record, lsn)?;
        self.write_raw_frame(&frame, false)?;
        self.next_lsn = next;
        self.pending_records.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Writes a batch of WAL records into the buffered writer and commits with a single group `flush` + `sync_data`.
    pub fn append_batch(&mut self, records: &[WalRecord]) -> Result<(), SutraError> {
        if records.is_empty() {
            return Ok(());
        }
        let mut next = self.next_lsn;
        let mut frames = Vec::with_capacity(records.len());
        for rec in records {
            let lsn = next;
            next = lsn
                .checked_add(1)
                .ok_or_else(|| SutraError::CorruptWal("WAL LSN overflow".into()))?;
            frames.push(encode_wal_frame_with_lsn(rec, lsn)?);
        }
        self.repair_tail_if_needed()?;
        for frame in &frames {
            self.write_raw_frame_no_repair(frame)?;
        }
        self.next_lsn = next;
        self.flush()?;
        self.pending_records
            .fetch_add(records.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Appends an arbitrary serializable JSON WAL record (e.g. `"config"` metadata entry).
    pub fn append_value(&mut self, value: &serde_json::Value) -> Result<(), SutraError> {
        let payload = serde_json::to_vec(value)
            .map_err(|e| SutraError::Serialization(e.to_string()))?;
        self.write_framed(&payload, self.sync_on_append)?;
        self.pending_records.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn write_raw_frame_no_repair(&mut self, frame: &[u8]) -> Result<(), SutraError> {
        if let Err(e) = self.writer.write_all(frame) {
            // Discard any unsent partial bytes inside BufWriter so Drop won't flush a torn frame.
            if let Ok(cloned) = self.writer.get_ref().try_clone() {
                self.writer = BufWriter::with_capacity(WAL_BUF_CAP, cloned);
            }
            return Err(SutraError::Io(e));
        }
        self.bytes_written = self.bytes_written.saturating_add(frame.len() as u64);
        Ok(())
    }

    fn write_raw_frame(&mut self, frame: &[u8], sync: bool) -> Result<(), SutraError> {
        self.repair_tail_if_needed()?;
        self.write_raw_frame_no_repair(frame)?;
        if sync {
            self.flush()?;
        }
        Ok(())
    }

    fn write_framed(&mut self, payload: &[u8], sync: bool) -> Result<(), SutraError> {
        let len = u32::try_from(payload.len())
            .map_err(|_| SutraError::Serialization("WAL record exceeds u32::MAX".into()))?;

        let mut hasher = Hasher::new();
        hasher.update(payload);
        let crc = hasher.finalize();

        let mut frame = Vec::with_capacity(8 + payload.len());
        frame.extend_from_slice(&len.to_le_bytes());
        frame.extend_from_slice(&crc.to_le_bytes());
        frame.extend_from_slice(payload);

        self.write_raw_frame(&frame, sync)
    }

    /// Flushes userspace `BufWriter` buffers and issues `sync_data` for durable group commit.
    pub fn flush(&mut self) -> Result<(), SutraError> {
        self.writer.flush()?;
        self.writer.get_ref().sync_data()?;
        Ok(())
    }

    pub fn decode_payload_raw_with_lsn(payload: &[u8]) -> Option<DecodedLsnWalRecord> {
        if payload.starts_with(&WAL_LSN_MAGIC) || payload.starts_with(&WAL_BIN_MAGIC) {
            decode_wal_record_binary_raw(payload)
        } else {
            let raw = serde_json::from_slice::<WalRecordRaw>(payload).ok()?;
            let lsn = raw.lsn;
            let legacy = WalRecord::from(raw);
            let docs = legacy
                .docs
                .into_iter()
                .map(|mut val| {
                    let vector = val
                        .as_object()
                        .and_then(|o| o.get("vector"))
                        .and_then(|v| v.as_array())
                        .and_then(|arr| {
                            let mut floats = Vec::with_capacity(arr.len());
                            for elem in arr {
                                let f = elem.as_f64()? as f32;
                                if !f.is_finite() {
                                    return None;
                                }
                                floats.push(f);
                            }
                            Some(floats)
                        });
                    if vector.is_some() {
                        if let Some(obj) = val.as_object_mut() {
                            obj.remove("vector");
                        }
                    }
                    DecodedWalDoc { json: val, vector }
                })
                .collect();
            Some(DecodedLsnWalRecord {
                lsn,
                record: DecodedWalRecord {
                    op: legacy.op,
                    docs,
                    ids: legacy.ids,
                },
            })
        }
    }

    /// Decodes a validated payload buffer supporting `SWB2`, legacy `SWB1`, and JSON frames with LSN.
    pub fn decode_payload_with_lsn(payload: &[u8]) -> Option<LsnWalRecord> {
        Self::decode_payload_raw_with_lsn(payload).map(|d| LsnWalRecord {
            lsn: d.lsn,
            record: d.record.into_legacy(),
        })
    }

    /// Decodes a validated payload buffer supporting `SWB2`, `SWB1`, and legacy JSON frames.
    pub fn decode_payload(payload: &[u8]) -> Option<WalRecord> {
        Self::decode_payload_with_lsn(payload).map(|r| r.record)
    }

    /// Counts valid WAL frames read-only without truncating or opening a writer.
    pub fn count_records_at<P: AsRef<Path>>(wal_path: P) -> u64 {
        scan_wal_frames(wal_path.as_ref(), None)
            .map(|s| s.count)
            .unwrap_or(0)
    }

    /// Replays all valid `SWB2`, legacy `SWB1`, and JSON records into zero-copy binary records.
    pub fn replay_binary_with_lsn(&mut self) -> Result<Vec<DecodedLsnWalRecord>, SutraError> {
        self.writer.flush()?;
        let mut records = Vec::new();
        let summary = scan_wal_frames(&self.path, Some(&mut records))?;

        if summary.file_len > summary.valid_offset {
            self.truncate_file_to(summary.valid_offset)?;
        }
        self.unrepaired_tail = None;

        if summary.max_lsn >= self.next_lsn {
            self.next_lsn = summary.max_lsn.saturating_add(1);
        }
        self.pending_records
            .store(summary.count, Ordering::Release);

        Ok(records)
    }

    /// Replays all valid `SWB2`, legacy `SWB1`, and JSON records with their LSNs.
    /// Truncates trailing corrupted bytes to last valid boundary and updates `next_lsn`.
    pub fn replay_with_lsn(&mut self) -> Result<Vec<LsnWalRecord>, SutraError> {
        Ok(self
            .replay_binary_with_lsn()?
            .into_iter()
            .map(|r| LsnWalRecord {
                lsn: r.lsn,
                record: r.record.into_legacy(),
            })
            .collect())
    }

    /// Replays all valid binary (`SWB2` / `SWB1`) and legacy JSON records from the WAL.
    /// In case of torn writes or trailing corruption, truncates file to last valid boundary.
    pub fn replay(&mut self) -> Result<Vec<WalRecord>, SutraError> {
        Ok(self
            .replay_with_lsn()?
            .into_iter()
            .map(|r| r.record)
            .collect())
    }

    /// Rotates active valid WAL frames into an immutable `<wal_dir>/wal_<NNNNNN>.swb2` file
    /// and clears the active WAL handle while preserving `next_lsn`.
    pub fn rotate_into_dir(
        &mut self,
        wal_dir: &Path,
        seq: u64,
    ) -> Result<Option<RotatedWalMeta>, SutraError> {
        self.flush()?;
        self.repair_tail_if_needed()?;
        let summary = scan_wal_frames(&self.path, None)?;
        if summary.valid_offset < summary.file_len {
            self.truncate_file_to(summary.valid_offset)?;
        }
        if summary.count == 0 {
            if self.bytes_written > 0 || summary.file_len > 0 {
                self.clear()?;
            }
            return Ok(None);
        }

        std::fs::create_dir_all(wal_dir)?;
        let file_name = wal_file_name(seq);
        let dst_path = wal_dir.join(&file_name);

        let mut crc = 0u32;
        let mut size_bytes = 0u64;
        atomic_write_with(&dst_path, WAL_BUF_CAP, |writer| {
            let mut src = File::open(&self.path)?;
            let mut hasher = Hasher::new();
            let mut buf = [0u8; 64 * 1024];
            loop {
                let n = src.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                writer.write_all(&buf[..n])?;
                hasher.update(&buf[..n]);
                size_bytes = size_bytes.saturating_add(n as u64);
            }
            crc = hasher.finalize();
            Ok(())
        })?;

        self.clear()?;
        Ok(Some(RotatedWalMeta {
            file_name,
            min_lsn: summary.min_lsn,
            max_lsn: summary.max_lsn,
            crc32: crc,
            size_bytes,
        }))
    }

    /// Atomically rotates the WAL keeping only records with `lsn > flushed_lsn`.
    pub fn truncate_through_lsn(&mut self, flushed_lsn: u64) -> Result<(), SutraError> {
        let records = self.replay_binary_with_lsn()?;
        let surviving: Vec<DecodedLsnWalRecord> = records
            .into_iter()
            .filter(|r| r.lsn > flushed_lsn)
            .collect();
        if surviving.is_empty() {
            self.clear()?;
            self.set_min_next_lsn(flushed_lsn.saturating_add(1));
            return Ok(());
        }

        let mut encoded_frames = Vec::with_capacity(surviving.len());
        let mut new_bytes = 0u64;
        for item in &surviving {
            let f = encode_decoded_wal_frame_with_lsn(&item.record, item.lsn)?;
            new_bytes = new_bytes.saturating_add(f.len() as u64);
            encoded_frames.push(f);
        }

        atomic_write_with(&self.path, WAL_BUF_CAP, |tmp_writer| {
            for frame in &encoded_frames {
                tmp_writer.write_all(frame)?;
            }
            Ok(())
        })?;

        self.reopen_append_writer()?;
        self.bytes_written = new_bytes;
        self.unrepaired_tail = None;
        self.set_min_next_lsn(flushed_lsn.saturating_add(1));
        self.pending_records
            .store(surviving.len() as u64, Ordering::Release);
        Ok(())
    }

    /// Truncates the WAL to 0 bytes after a full snapshot is persisted,
    /// then reopens the handle in buffered append mode for subsequent writes.
    pub fn clear(&mut self) -> Result<(), SutraError> {
        self.writer.flush()?;
        ensure_parent_dir(&self.path)?;
        {
            let truncated = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&self.path)?;
            truncated.sync_all()?;
        }
        sync_parent_dir(&self.path)?;
        self.reopen_append_writer()?;
        self.bytes_written = 0;
        self.unrepaired_tail = None;
        self.pending_records.store(0, Ordering::Release);
        Ok(())
    }
}

impl Drop for WriteAheadLog {
    fn drop(&mut self) {
        if self.writer.flush().is_ok() {
            let _ = self.writer.get_ref().sync_data();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::temp_path_for;
    use serde_json::json;
    use tempfile::tempdir;

    #[test]
    fn wal_open_and_append_repairs_torn_tail_before_writing() {
        let dir = tempdir().unwrap();
        let wal_path = dir.path().join("torn_append.wal");
        {
            let mut wal = WriteAheadLog::open(&wal_path).unwrap();
            wal.append(&WalRecord {
                op: "insert".into(),
                docs: vec![json!({"id": "d1", "vector": [1.0, 0.0]})],
                ids: Vec::new(),
            })
            .unwrap();
            wal.append(&WalRecord {
                op: "insert".into(),
                docs: vec![json!({"id": "d2", "vector": [0.0, 1.0]})],
                ids: Vec::new(),
            })
            .unwrap();
        }
        // Simulate crash leaving partial torn frame at EOF
        {
            let mut f = OpenOptions::new().append(true).open(&wal_path).unwrap();
            f.write_all(&128u32.to_le_bytes()).unwrap();
            f.write_all(&0xCAFE_BABEu32.to_le_bytes()).unwrap();
            f.write_all(&[0xAAu8; 11]).unwrap();
        }

        // Open and immediately append WITHOUT calling replay() first
        {
            let mut wal = WriteAheadLog::open(&wal_path).unwrap();
            let lsn = wal
                .append_lsn(&WalRecord {
                    op: "insert".into(),
                    docs: vec![json!({"id": "d3", "vector": [0.5, 0.5]})],
                    ids: Vec::new(),
                })
                .unwrap();
            assert_eq!(lsn, 3);
        }

        let mut wal_check = WriteAheadLog::open(&wal_path).unwrap();
        let replayed = wal_check.replay_with_lsn().unwrap();
        assert_eq!(replayed.len(), 3);
        assert_eq!(replayed[0].lsn, 1);
        assert_eq!(replayed[1].lsn, 2);
        assert_eq!(replayed[2].lsn, 3);
        assert_eq!(replayed[2].record.docs[0]["id"], "d3");
    }

    #[test]
    fn wal_rejects_bad_flag_and_nan_binary_vector_and_preserves_json_array() {
        // 1. Corrupt binary flag = 2
        let mut bad_flag = Vec::new();
        bad_flag.extend_from_slice(&WAL_LSN_MAGIC);
        bad_flag.extend_from_slice(&1u64.to_le_bytes());
        bad_flag.extend_from_slice(&6u16.to_le_bytes());
        bad_flag.extend_from_slice(b"insert");
        bad_flag.extend_from_slice(&1u32.to_le_bytes());
        bad_flag.push(2u8); // invalid flag
        bad_flag.extend_from_slice(&2u32.to_le_bytes());
        bad_flag.extend_from_slice(b"{}");
        bad_flag.extend_from_slice(&0u32.to_le_bytes());
        assert!(WriteAheadLog::decode_payload_with_lsn(&bad_flag).is_none());

        // 2. Corrupt binary vector containing NaN f32 LE bytes
        let mut nan_vec = Vec::new();
        nan_vec.extend_from_slice(&WAL_LSN_MAGIC);
        nan_vec.extend_from_slice(&1u64.to_le_bytes());
        nan_vec.extend_from_slice(&6u16.to_le_bytes());
        nan_vec.extend_from_slice(b"insert");
        nan_vec.extend_from_slice(&1u32.to_le_bytes());
        nan_vec.push(1u8);
        nan_vec.extend_from_slice(&2u32.to_le_bytes());
        nan_vec.extend_from_slice(b"{}");
        nan_vec.extend_from_slice(&1u32.to_le_bytes());
        nan_vec.extend_from_slice(&f32::NAN.to_le_bytes());
        nan_vec.extend_from_slice(&0u32.to_le_bytes());
        assert!(WriteAheadLog::decode_payload_with_lsn(&nan_vec).is_none());

        // 3. Non-numeric "vector" falls back to JSON flag=0 without corrupting to 0.0
        let rec = WalRecord {
            op: "insert".into(),
            docs: vec![json!({"id": "str_vec", "vector": ["bad", "val"]})],
            ids: Vec::new(),
        };
        let frame = encode_wal_frame_with_lsn(&rec, 7).unwrap();
        let decoded = WriteAheadLog::decode_payload_with_lsn(&frame[8..]).unwrap();
        assert_eq!(decoded.lsn, 7);
        assert_eq!(decoded.record.docs[0]["vector"], json!(["bad", "val"]));
    }

    #[test]
    fn wal_truncate_through_lsn_and_batch_error_atomicity() {
        let dir = tempdir().unwrap();
        let wal_path = dir.path().join("rotate.wal");
        let mut wal = WriteAheadLog::open_with_sync(&wal_path, false).unwrap();

        for i in 1..=5 {
            wal.append(&WalRecord {
                op: "insert".into(),
                docs: vec![json!({"id": format!("doc_{}", i), "vector": [i as f32, 0.0]})],
                ids: Vec::new(),
            })
            .unwrap();
        }
        wal.flush().unwrap();

        // Failing batch (op > u16::MAX) must not advance next_lsn
        let huge_op = "x".repeat(70_000);
        let bad_batch = vec![
            WalRecord {
                op: "insert".into(),
                docs: vec![json!({"id": "ok"})],
                ids: Vec::new(),
            },
            WalRecord {
                op: huge_op,
                docs: Vec::new(),
                ids: Vec::new(),
            },
        ];
        assert!(wal.append_batch(&bad_batch).is_err());
        assert_eq!(wal.next_lsn(), 6);

        wal.truncate_through_lsn(3).unwrap();
        assert!(!temp_path_for(&wal_path).exists());
        let rem = wal.replay_with_lsn().unwrap();
        assert_eq!(rem.len(), 2);
        assert_eq!(rem[0].lsn, 4);
        assert_eq!(rem[1].lsn, 5);
        assert_eq!(wal.next_lsn(), 6);

        wal.truncate_through_lsn(5).unwrap();
        assert_eq!(std::fs::metadata(&wal_path).unwrap().len(), 0);
        assert_eq!(wal.next_lsn(), 6);
    }
}
