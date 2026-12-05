use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use crc32fast::Hasher;
use serde::{Deserialize, Serialize};
use crate::error::SutraError;

const WAL_BIN_MAGIC: [u8; 4] = *b"SWB1";
const WAL_LSN_MAGIC: [u8; 4] = *b"SWB2";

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

fn encode_wal_body(buf: &mut Vec<u8>, record: &WalRecord) -> Result<(), SutraError> {
    let op_bytes = record.op.as_bytes();
    let op_len = u16::try_from(op_bytes.len())
        .map_err(|_| SutraError::Serialization("WAL op name too long".into()))?;
    buf.extend_from_slice(&op_len.to_le_bytes());
    buf.extend_from_slice(op_bytes);

    let doc_count = u32::try_from(record.docs.len())
        .map_err(|_| SutraError::Serialization("WAL docs count overflow".into()))?;
    buf.extend_from_slice(&doc_count.to_le_bytes());
    for d in &record.docs {
        // Extract vector slice if present as JSON array of numbers for compact LE f32 encoding
        if let Some(obj) = d.as_object() {
            if let Some(vec_arr) = obj.get("vector").and_then(|v| v.as_array()) {
                let mut rest = obj.clone();
                rest.remove("vector");
                let json_bytes = serde_json::to_vec(&serde_json::Value::Object(rest))
                    .map_err(|e| SutraError::Serialization(e.to_string()))?;
                buf.push(1u8); // flag: has binary vector
                buf.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
                buf.extend_from_slice(&json_bytes);
                buf.extend_from_slice(&(vec_arr.len() as u32).to_le_bytes());
                for x in vec_arr {
                    let f = x.as_f64().unwrap_or(0.0) as f32;
                    buf.extend_from_slice(&f.to_le_bytes());
                }
                continue;
            }
        }
        let json_bytes = serde_json::to_vec(d)
            .map_err(|e| SutraError::Serialization(e.to_string()))?;
        buf.push(0u8); // flag: pure JSON doc
        buf.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&json_bytes);
    }

    let id_count = u32::try_from(record.ids.len())
        .map_err(|_| SutraError::Serialization("WAL ids count overflow".into()))?;
    buf.extend_from_slice(&id_count.to_le_bytes());
    for id in &record.ids {
        let id_bytes = id.as_bytes();
        let id_len = u32::try_from(id_bytes.len())
            .map_err(|_| SutraError::Serialization("WAL id too long".into()))?;
        buf.extend_from_slice(&id_len.to_le_bytes());
        buf.extend_from_slice(id_bytes);
    }

    Ok(())
}

/// Encodes a `WalRecord` into compact LSN-tagged binary format (`SWB2`), storing `lsn` + raw LE floats.
fn encode_wal_record_with_lsn(record: &WalRecord, lsn: u64) -> Result<Vec<u8>, SutraError> {
    let mut buf = Vec::with_capacity(264);
    buf.extend_from_slice(&WAL_LSN_MAGIC);
    buf.extend_from_slice(&lsn.to_le_bytes());
    encode_wal_body(&mut buf, record)?;
    Ok(buf)
}

fn read_u16_le(slice: &[u8], off: &mut usize) -> Option<u16> {
    let bytes: [u8; 2] = slice.get(*off..*off + 2)?.try_into().ok()?;
    *off += 2;
    Some(u16::from_le_bytes(bytes))
}

fn read_u32_le(slice: &[u8], off: &mut usize) -> Option<u32> {
    let bytes: [u8; 4] = slice.get(*off..*off + 4)?.try_into().ok()?;
    *off += 4;
    Some(u32::from_le_bytes(bytes))
}

fn decode_wal_body(payload: &[u8], start_off: usize) -> Option<WalRecord> {
    let mut off = start_off;

    let op_len = read_u16_le(payload, &mut off)? as usize;
    let op_bytes = payload.get(off..off.checked_add(op_len)?)?;
    off += op_len;
    let op = String::from_utf8(op_bytes.to_vec()).ok()?;

    let doc_count = read_u32_le(payload, &mut off)? as usize;
    let mut docs = Vec::with_capacity(doc_count.min(65536));
    for _ in 0..doc_count {
        let flag = *payload.get(off)?;
        off += 1;
        let json_len = read_u32_le(payload, &mut off)? as usize;
        let json_slice = payload.get(off..off.checked_add(json_len)?)?;
        off += json_len;
        let mut val: serde_json::Value = serde_json::from_slice(json_slice).ok()?;
        if flag == 1 {
            let v_len = read_u32_le(payload, &mut off)? as usize;
            let byte_len = v_len.checked_mul(4)?;
            let f_slice = payload.get(off..off.checked_add(byte_len)?)?;
            off += byte_len;
            let mut vec_vals = Vec::with_capacity(v_len);
            let (chunks, _) = f_slice.as_chunks::<4>();
            for &chunk in chunks {
                let f = f32::from_le_bytes(chunk);
                vec_vals.push(serde_json::Value::from(f as f64));
            }
            if let Some(map) = val.as_object_mut() {
                map.insert("vector".to_string(), serde_json::Value::Array(vec_vals));
            }
        }
        docs.push(val);
    }

    let id_count = read_u32_le(payload, &mut off)? as usize;
    let mut ids = Vec::with_capacity(id_count.min(65536));
    for _ in 0..id_count {
        let id_len = read_u32_le(payload, &mut off)? as usize;
        let id_bytes = payload.get(off..off.checked_add(id_len)?)?;
        off += id_len;
        ids.push(String::from_utf8(id_bytes.to_vec()).ok()?);
    }

    if off != payload.len() {
        return None;
    }

    Some(WalRecord { op, docs, ids })
}

fn decode_wal_record_binary(payload: &[u8]) -> Option<LsnWalRecord> {
    if payload.len() >= 12 && payload[0..4] == WAL_LSN_MAGIC {
        let lsn = u64::from_le_bytes(payload[4..12].try_into().ok()?);
        let record = decode_wal_body(payload, 12)?;
        return Some(LsnWalRecord { lsn, record });
    }
    if payload.len() >= 4 && payload[0..4] == WAL_BIN_MAGIC {
        let record = decode_wal_body(payload, 4)?;
        return Some(LsnWalRecord { lsn: 0, record });
    }
    None
}

/// Append-only Write-Ahead Log with buffered writes (`BufWriter`), batched group commit,
/// LSN-tagged binary framing (`SWB2`) with backward-compatible `SWB1`/JSON replay,
/// CRC32 verification, and corrupted-tail recovery.
pub struct WriteAheadLog {
    path: PathBuf,
    writer: BufWriter<File>,
    pub sync_on_append: bool,
    next_lsn: u64,
}

impl WriteAheadLog {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, SutraError> {
        Self::open_with_sync(path, true)
    }

    pub fn open_with_sync<P: AsRef<Path>>(path: P, sync_on_append: bool) -> Result<Self, SutraError> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let max_existing = Self::scan_max_lsn(&path);
        let file = OpenOptions::new()
            .read(true)
            .create(true)
            .append(true)
            .open(&path)?;
        Ok(Self {
            path,
            writer: BufWriter::with_capacity(64 * 1024, file),
            sync_on_append,
            next_lsn: max_existing.saturating_add(1).max(1),
        })
    }

    fn scan_max_lsn(wal_path: &Path) -> u64 {
        let mut reader = match File::open(wal_path) {
            Ok(f) => f,
            Err(_) => return 0,
        };
        let file_len = match reader.metadata() {
            Ok(m) => m.len(),
            Err(_) => return 0,
        };
        if file_len == 0 {
            return 0;
        }
        let mut max_lsn = 0u64;
        let mut offset = 0u64;
        loop {
            let mut header = [0u8; 8];
            if reader.read_exact(&mut header).is_err() {
                break;
            }
            let len = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
            let expected_crc = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
            if offset.saturating_add(8).saturating_add(len as u64) > file_len {
                break;
            }
            let mut payload = vec![0u8; len];
            if reader.read_exact(&mut payload).is_err() {
                break;
            }
            let mut hasher = Hasher::new();
            hasher.update(&payload);
            if hasher.finalize() != expected_crc {
                break;
            }
            let Some(rec) = Self::decode_payload_with_lsn(&payload) else {
                break;
            };
            max_lsn = max_lsn.max(rec.lsn);
            offset += 8 + len as u64;
        }
        max_lsn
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

    /// Appends a mutation entry assigning a monotonic LSN, syncing immediately if `sync_on_append` is enabled.
    pub fn append_lsn(&mut self, record: &WalRecord) -> Result<u64, SutraError> {
        let lsn = self.next_lsn;
        let payload = encode_wal_record_with_lsn(record, lsn)?;
        self.write_framed(&payload, self.sync_on_append)?;
        self.next_lsn = lsn.saturating_add(1);
        Ok(lsn)
    }

    /// Appends a mutation entry using compact LSN-tagged binary framing (`SWB2`).
    pub fn append(&mut self, record: &WalRecord) -> Result<(), SutraError> {
        self.append_lsn(record).map(|_| ())
    }

    /// Buffers a mutation entry in userspace without issuing `fdatasync` until `flush()`.
    pub fn append_buffered(&mut self, record: &WalRecord) -> Result<(), SutraError> {
        let lsn = self.next_lsn;
        let payload = encode_wal_record_with_lsn(record, lsn)?;
        self.write_framed(&payload, false)?;
        self.next_lsn = lsn.saturating_add(1);
        Ok(())
    }

    /// Writes a batch of WAL records into the buffered writer and commits with a single group `flush` + `sync_data`.
    pub fn append_batch(&mut self, records: &[WalRecord]) -> Result<(), SutraError> {
        if records.is_empty() {
            return Ok(());
        }
        for rec in records {
            let lsn = self.next_lsn;
            let payload = encode_wal_record_with_lsn(rec, lsn)?;
            self.write_framed(&payload, false)?;
            self.next_lsn = lsn.saturating_add(1);
        }
        self.flush()
    }

    /// Appends an arbitrary serializable JSON WAL record (e.g. `"config"` metadata entry).
    pub fn append_value(&mut self, value: &serde_json::Value) -> Result<(), SutraError> {
        let payload = serde_json::to_vec(value)
            .map_err(|e| SutraError::Serialization(e.to_string()))?;
        self.write_framed(&payload, self.sync_on_append)
    }

    fn write_framed(&mut self, payload: &[u8], sync: bool) -> Result<(), SutraError> {
        let len = u32::try_from(payload.len())
            .map_err(|_| SutraError::Serialization("WAL record exceeds u32::MAX".into()))?;

        let mut hasher = Hasher::new();
        hasher.update(payload);
        let crc = hasher.finalize();

        let mut header = [0u8; 8];
        header[0..4].copy_from_slice(&len.to_le_bytes());
        header[4..8].copy_from_slice(&crc.to_le_bytes());

        self.writer.write_all(&header)?;
        self.writer.write_all(payload)?;
        if sync {
            self.flush()?;
        }
        Ok(())
    }

    /// Flushes userspace `BufWriter` buffers and issues `sync_data` for durable group commit.
    pub fn flush(&mut self) -> Result<(), SutraError> {
        self.writer.flush()?;
        self.writer.get_ref().sync_data()?;
        Ok(())
    }

    /// Decodes a validated payload buffer supporting `SWB2`, legacy `SWB1`, and JSON frames with LSN.
    pub fn decode_payload_with_lsn(payload: &[u8]) -> Option<LsnWalRecord> {
        if payload.starts_with(&WAL_LSN_MAGIC) || payload.starts_with(&WAL_BIN_MAGIC) {
            decode_wal_record_binary(payload)
        } else {
            let raw = serde_json::from_slice::<WalRecordRaw>(payload).ok()?;
            let lsn = raw.lsn;
            Some(LsnWalRecord {
                lsn,
                record: WalRecord::from(raw),
            })
        }
    }

    /// Decodes a validated payload buffer supporting `SWB2`, `SWB1`, and legacy JSON frames.
    pub fn decode_payload(payload: &[u8]) -> Option<WalRecord> {
        Self::decode_payload_with_lsn(payload).map(|r| r.record)
    }

    /// Counts valid WAL frames read-only without truncating or opening a writer.
    pub fn count_records_at<P: AsRef<Path>>(wal_path: P) -> u64 {
        let mut reader = match File::open(wal_path) {
            Ok(f) => f,
            Err(_) => return 0,
        };
        let file_len = match reader.metadata() {
            Ok(m) => m.len(),
            Err(_) => return 0,
        };
        if file_len == 0 {
            return 0;
        }
        let mut count: u64 = 0;
        let mut offset: u64 = 0;
        loop {
            let mut header = [0u8; 8];
            if reader.read_exact(&mut header).is_err() {
                break;
            }
            let len = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
            let expected_crc = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);

            if offset.saturating_add(8).saturating_add(len as u64) > file_len {
                break;
            }
            let mut payload = vec![0u8; len];
            if reader.read_exact(&mut payload).is_err() {
                break;
            }
            let mut hasher = Hasher::new();
            hasher.update(&payload);
            if hasher.finalize() != expected_crc {
                break;
            }
            if Self::decode_payload(&payload).is_none() {
                break;
            }
            count += 1;
            offset += 8 + len as u64;
        }
        count
    }

    /// Replays all valid `SWB2`, legacy `SWB1`, and JSON records with their LSNs.
    /// Truncates trailing corrupted bytes to last valid boundary and updates `next_lsn`.
    pub fn replay_with_lsn(&mut self) -> Result<Vec<LsnWalRecord>, SutraError> {
        self.writer.flush()?;
        let mut reader = File::open(&self.path)?;
        let file_len = reader.metadata()?.len();
        let mut records = Vec::new();
        let mut valid_offset: u64 = 0;
        let mut max_lsn: u64 = 0;

        loop {
            let mut header = [0u8; 8];
            match reader.read_exact(&mut header) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                    break;
                }
                Err(e) => return Err(SutraError::Io(e)),
            }

            let len = u32::from_le_bytes(header[0..4].try_into().unwrap()) as usize;
            let expected_crc = u32::from_le_bytes(header[4..8].try_into().unwrap());

            if valid_offset.saturating_add(8).saturating_add(len as u64) > file_len {
                break;
            }

            let mut payload = vec![0u8; len];
            match reader.read_exact(&mut payload) {
                Ok(()) => {}
                Err(_) => break,
            }

            let mut hasher = Hasher::new();
            hasher.update(&payload);
            let computed_crc = hasher.finalize();

            if computed_crc != expected_crc {
                break;
            }

            match Self::decode_payload_with_lsn(&payload) {
                Some(rec) => {
                    max_lsn = max_lsn.max(rec.lsn);
                    records.push(rec);
                    valid_offset += 8 + len as u64;
                }
                None => break,
            }
        }

        if file_len > valid_offset {
            let file = OpenOptions::new().write(true).open(&self.path)?;
            file.set_len(valid_offset)?;
        }

        if max_lsn >= self.next_lsn {
            self.next_lsn = max_lsn.saturating_add(1);
        }

        Ok(records)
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

    /// Atomically rotates the WAL keeping only records with `lsn > flushed_lsn`.
    pub fn truncate_through_lsn(&mut self, flushed_lsn: u64) -> Result<(), SutraError> {
        let records = self.replay_with_lsn()?;
        let surviving: Vec<LsnWalRecord> = records
            .into_iter()
            .filter(|r| r.lsn > flushed_lsn)
            .collect();
        if surviving.is_empty() {
            self.clear()?;
            self.set_min_next_lsn(flushed_lsn.saturating_add(1));
            return Ok(());
        }

        let tmp_path = self.path.with_extension("wal.tmp");
        {
            let tmp_file = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&tmp_path)?;
            let mut tmp_writer = BufWriter::with_capacity(64 * 1024, tmp_file);
            for item in &surviving {
                let payload = encode_wal_record_with_lsn(&item.record, item.lsn)?;
                let len = u32::try_from(payload.len())
                    .map_err(|_| SutraError::Serialization("WAL record exceeds u32::MAX".into()))?;
                let mut hasher = Hasher::new();
                hasher.update(&payload);
                let crc = hasher.finalize();
                let mut hdr = [0u8; 8];
                hdr[0..4].copy_from_slice(&len.to_le_bytes());
                hdr[4..8].copy_from_slice(&crc.to_le_bytes());
                tmp_writer.write_all(&hdr)?;
                tmp_writer.write_all(&payload)?;
            }
            tmp_writer.flush()?;
            tmp_writer.get_ref().sync_data()?;
        }
        std::fs::rename(&tmp_path, &self.path)?;
        let file = OpenOptions::new()
            .read(true)
            .create(true)
            .append(true)
            .open(&self.path)?;
        self.writer = BufWriter::with_capacity(64 * 1024, file);
        self.set_min_next_lsn(flushed_lsn.saturating_add(1));
        Ok(())
    }

    /// Truncates the WAL to 0 bytes after a full snapshot is persisted,
    /// then reopens the handle in buffered append mode for subsequent writes.
    pub fn clear(&mut self) -> Result<(), SutraError> {
        self.writer.flush()?;
        {
            let truncated = OpenOptions::new()
                .write(true)
                .truncate(true)
                .open(&self.path)?;
            truncated.sync_data()?;
        }
        let file = OpenOptions::new()
            .read(true)
            .create(true)
            .append(true)
            .open(&self.path)?;
        self.writer = BufWriter::with_capacity(64 * 1024, file);
        Ok(())
    }
}

impl Drop for WriteAheadLog {
    fn drop(&mut self) {
        let _ = self.writer.flush();
    }
}
