use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::ops::Index;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock, Weak};
use std::time::{SystemTime, UNIX_EPOCH};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::bm25::BM25Index;
use crate::distance::bq::BQVector;
use crate::distance::pq::PQCodebook;
use crate::distance::simd::{compute_vector_score, normalize_copy, normalize_in_place};
use crate::distance::pq::PQConfig;
use crate::distance::{BQArena, Metric, PQArena, SQ8Arena, VectorArena};
use crate::error::SutraError;
use crate::filter::FilterEngine;
use crate::fusion::{linear_score_fusion, reciprocal_rank_fusion, TimeDecayConfig};
use crate::index::hnsw::{
    exact_scan_filtered_indices, should_bypass_ann_for_filter, truncate_and_sort_topk, BqHnswSource,
    HNSWConfig, HNSWIndex, HnswQuantization, Sq8HnswSource,
};
use crate::index::ivf::{auto_n_lists, IVFConfig, IVFIndex};
use crate::storage::wal::{list_rotated_wals_sorted, replay_wal_file_readonly};
use crate::storage::{
    index_sidecar_path, lsm_dir_for_storage, manifest_path_for, r2_gc_grace_secs,
    r2_sync_configured_from_env, segments_dir_for, validate_collection_name, wal_dir_for,
    BinaryStorage, BinaryWalDoc, CollectionDirLock, CollectionManifest, DecodedLsnWalRecord,
    IndexStorage, MmapVectorStorage, PendingGcSegment, PersistedDocDirectory, PersistedIndexes,
    RotatedWalMeta, SealedSegment, SegmentBuildConfig, SegmentMeta, SegmentQueryOutput,
    SegmentQueryParams, WalRecord, WriteAheadLog, HEADER_MAGIC_V4, HEADER_SIZE, WAL_ROTATE_BYTES,
};

pub const DEFAULT_MEMTABLE_MAX_DOCS: usize = 50_000;

fn current_epoch_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[inline]
fn is_expires_at_expired(meta: &Value, now_s: i64) -> bool {
    let Some(val) = meta.get("expires_at") else {
        return false;
    };
    let check_scalar = |v: &Value| -> bool {
        match v {
            Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    i <= now_s
                } else if let Some(u) = n.as_u64() {
                    u <= now_s.max(0) as u64
                } else if let Some(f) = n.as_f64() {
                    f.is_finite() && f <= now_s as f64
                } else {
                    false
                }
            }
            Value::String(s) => crate::filter::parse_iso8601_epoch_ms(s)
                .is_some_and(|ms| ms <= now_s.saturating_mul(1000)),
            _ => false,
        }
    };
    match val {
        Value::Array(arr) => arr.iter().any(check_scalar),
        other => check_scalar(other),
    }
}

/// Per-document lifecycle options supplied on `upsert_with_options` / HTTP `/upsert`.
#[derive(Debug, Clone, Default)]
pub struct UpsertDocMeta {
    pub ttl_secs: Option<u64>,
    pub supersedes_id: Option<String>,
    pub logical_key: Option<String>,
}

/// Tracks the authoritative storage location of an active document across memtable or sealed segments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocLocation {
    Memtable(usize),
    Sealed { segment_id: u64, local_idx: usize },
}

/// Completed lock-free compaction output ready for atomic manifest commit.
pub struct CompactionOutput {
    pub built: Option<(Arc<SealedSegment>, SegmentMeta)>,
    pub replaced_ids: Vec<u64>,
    pub lsm_dir: PathBuf,
}

pub(crate) struct CompactionFlightGuard(Arc<AtomicBool>);

impl CompactionFlightGuard {
    pub(crate) fn try_acquire(flag: &Arc<AtomicBool>) -> Option<Self> {
        flag.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| Self(Arc::clone(flag)))
    }
}

impl Drop for CompactionFlightGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Snapshot plan for lock-free background segment compaction.
pub struct CompactionPlan {
    pub lsm_dir: PathBuf,
    pub dimension: usize,
    pub metric: Metric,
    pub analyzer: crate::bm25::Analyzer,
    pub new_segment_id: u64,
    pub source_segments: Vec<Arc<SealedSegment>>,
    pub source_metas: Vec<SegmentMeta>,
    pub hnsw_config: Option<HNSWConfig>,
    pub hnsw_quantization: HnswQuantization,
    pub ivf_config: Option<IVFConfig>,
    pub enable_bq: bool,
    pub enable_sq8: bool,
    pub enable_pq: bool,
    pub pq_m: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NativeDocument {
    pub id: String,
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub metadata: Value,
    #[serde(default)]
    pub sparse_vector: Option<crate::sparse::SparseVector>,
    #[serde(default)]
    pub colbert_tokens: Option<Vec<Vec<f32>>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NativeSearchResult {
    pub id: String,
    pub score: f32,
    pub text: String,
    pub metadata: Value,
    pub dense_score: Option<f32>,
    pub bm25_score: Option<f32>,
    #[serde(default)]
    pub sparse_score: Option<f32>,
    #[serde(default)]
    pub colbert_score: Option<f32>,
    #[serde(default)]
    pub namespace: Option<String>,
}

fn default_empty_metadata() -> Value {
    Value::Object(serde_json::Map::new())
}

#[derive(Deserialize)]
struct PersistedDocDe {
    #[serde(default)]
    id: String,
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    text: String,
    #[serde(default = "default_empty_metadata")]
    metadata: Value,
    #[serde(default)]
    sparse_vector: Option<serde_json::Map<String, Value>>,
    #[serde(default)]
    colbert_tokens: Option<Vec<Vec<f32>>>,
}

#[derive(Serialize)]
struct PersistedDocRef<'a> {
    id: &'a str,
    namespace: &'a Option<String>,
    text: &'a str,
    metadata: &'a Value,
    sparse_vector: Option<serde_json::Map<String, Value>>,
    colbert_tokens: &'a Option<Vec<Vec<f32>>>,
}

pub(crate) fn parse_persisted_doc_slice(slice: &[u8]) -> Result<NativeDocument, SutraError> {
    let raw: PersistedDocDe = serde_json::from_slice(slice)
        .map_err(|e| SutraError::Serialization(e.to_string()))?;
    let sparse_vector = if let Some(map) = raw.sparse_vector {
        let mut pairs: Vec<(u32, f32)> = map
            .iter()
            .filter_map(|(k, val)| {
                let idx = k.parse::<u32>().ok()?;
                let f = val.as_f64()? as f32;
                Some((idx, f))
            })
            .collect();
        pairs.sort_by_key(|p| p.0);
        let idxs = pairs.iter().map(|p| p.0).collect();
        let vals = pairs.iter().map(|p| p.1).collect();
        Some(crate::sparse::SparseVector::try_new(idxs, vals)?)
    } else {
        None
    };
    Ok(NativeDocument {
        id: raw.id,
        namespace: raw.namespace,
        text: raw.text,
        metadata: raw.metadata,
        sparse_vector,
        colbert_tokens: raw.colbert_tokens,
    })
}

pub(crate) fn parse_doc_from_value(d_val: &Value) -> Result<NativeDocument, SutraError> {
    let id = d_val.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let namespace = d_val.get("namespace").and_then(|v| v.as_str()).map(|s| s.to_string());
    let text = d_val.get("text").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let metadata = d_val
        .get("metadata")
        .cloned()
        .unwrap_or_else(default_empty_metadata);

    let sparse_vector = if let Some(v) = d_val.get("sparse_vector") {
        if let Some(map) = v.as_object() {
            let mut pairs: Vec<(u32, f32)> = map
                .iter()
                .filter_map(|(k, val)| {
                    let idx = k.parse::<u32>().ok()?;
                    let f = val.as_f64()? as f32;
                    Some((idx, f))
                })
                .collect();
            pairs.sort_by_key(|p| p.0);
            let idxs = pairs.iter().map(|p| p.0).collect();
            let vals = pairs.iter().map(|p| p.1).collect();
            Some(crate::sparse::SparseVector::try_new(idxs, vals)?)
        } else {
            None
        }
    } else {
        None
    };

    let colbert_tokens: Option<Vec<Vec<f32>>> = d_val.get("colbert_tokens").and_then(|v| {
        v.as_array().map(|arr| {
            arr.iter()
                .filter_map(|tok_arr| {
                    tok_arr.as_array().map(|vec_arr| {
                        vec_arr
                            .iter()
                            .filter_map(|x| x.as_f64().map(|f| f as f32))
                            .collect()
                    })
                })
                .collect()
        })
    });

    Ok(NativeDocument {
        id,
        namespace,
        text,
        metadata,
        sparse_vector,
        colbert_tokens,
    })
}

pub(crate) fn serialize_doc_json(out: &mut Vec<u8>, doc: &NativeDocument) -> Result<(), SutraError> {
    let sparse_map = doc.sparse_vector.as_ref().map(|sv| {
        let mut m = serde_json::Map::new();
        for (&idx, &val) in sv.indices.iter().zip(sv.values.iter()) {
            m.insert(idx.to_string(), serde_json::Value::from(val));
        }
        m
    });
    let doc_ref = PersistedDocRef {
        id: &doc.id,
        namespace: &doc.namespace,
        text: &doc.text,
        metadata: &doc.metadata,
        sparse_vector: sparse_map,
        colbert_tokens: &doc.colbert_tokens,
    };
    serde_json::to_writer(out, &doc_ref).map_err(|e| SutraError::Serialization(e.to_string()))
}

pub struct LazyDocState {
    pub mmap: Arc<MmapVectorStorage>,
    pub ids: Vec<String>,
    pub namespaces: HashMap<usize, String>,
    pub payload_offsets: Vec<(u64, u32)>,
    pub multimodal_docs: RoaringBitmap,
    pub overlay: HashMap<usize, NativeDocument>,
    pub appended: Vec<NativeDocument>,
}

/// Hybrid document store supporting full RAM storage and offset-indexed lazy mmap decoding.
pub enum DocumentStore {
    Heap(Vec<NativeDocument>),
    Lazy(Box<LazyDocState>),
}

impl Default for DocumentStore {
    fn default() -> Self {
        Self::Heap(Vec::new())
    }
}

pub struct DocumentStoreIter<'a> {
    store: &'a DocumentStore,
    idx: usize,
    total: usize,
}

impl<'a> Iterator for DocumentStoreIter<'a> {
    type Item = Cow<'a, NativeDocument>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.idx >= self.total {
            return None;
        }
        let item = self.store.get(self.idx);
        self.idx += 1;
        item
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.total.saturating_sub(self.idx);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for DocumentStoreIter<'_> {}

impl DocumentStore {
    pub fn len(&self) -> usize {
        match self {
            Self::Heap(v) => v.len(),
            Self::Lazy(l) => l.ids.len() + l.appended.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_lazy(&self) -> bool {
        matches!(self, Self::Lazy(_))
    }

    pub fn clear(&mut self) {
        *self = Self::Heap(Vec::new());
    }

    pub fn iter(&self) -> DocumentStoreIter<'_> {
        DocumentStoreIter {
            store: self,
            idx: 0,
            total: self.len(),
        }
    }

    #[inline]
    pub fn id_at(&self, idx: usize) -> Option<&str> {
        match self {
            Self::Heap(v) => v.get(idx).map(|d| d.id.as_str()),
            Self::Lazy(l) => {
                if idx < l.ids.len() {
                    if let Some(ov) = l.overlay.get(&idx) {
                        Some(ov.id.as_str())
                    } else {
                        Some(l.ids[idx].as_str())
                    }
                } else {
                    l.appended.get(idx - l.ids.len()).map(|d| d.id.as_str())
                }
            }
        }
    }

    #[inline]
    pub fn namespace_at(&self, idx: usize) -> Option<&str> {
        match self {
            Self::Heap(v) => v.get(idx).and_then(|d| d.namespace.as_deref()),
            Self::Lazy(l) => {
                if idx < l.ids.len() {
                    if let Some(ov) = l.overlay.get(&idx) {
                        ov.namespace.as_deref()
                    } else {
                        l.namespaces.get(&idx).map(String::as_str)
                    }
                } else {
                    l.appended
                        .get(idx - l.ids.len())
                        .and_then(|d| d.namespace.as_deref())
                }
            }
        }
    }

    pub fn get(&self, idx: usize) -> Option<Cow<'_, NativeDocument>> {
        match self {
            Self::Heap(v) => v.get(idx).map(Cow::Borrowed),
            Self::Lazy(l) => {
                if idx < l.ids.len() {
                    if let Some(ov) = l.overlay.get(&idx) {
                        return Some(Cow::Borrowed(ov));
                    }
                    let (off, len) = *l.payload_offsets.get(idx)?;
                    let slice = l.mmap.try_get_metadata_slice(off, len).ok()?;
                    parse_persisted_doc_slice(slice).ok().map(Cow::Owned)
                } else {
                    l.appended.get(idx - l.ids.len()).map(Cow::Borrowed)
                }
            }
        }
    }

    pub fn get_mut_or_load(&mut self, idx: usize) -> Result<Option<&mut NativeDocument>, SutraError> {
        match self {
            Self::Heap(v) => Ok(v.get_mut(idx)),
            Self::Lazy(l) => {
                if idx < l.ids.len() {
                    if !l.overlay.contains_key(&idx) {
                        let &(off, len) = l.payload_offsets.get(idx).ok_or_else(|| {
                            SutraError::InvalidHeader(format!("Lazy doc offset out of bounds: {}", idx))
                        })?;
                        let slice = l.mmap.try_get_metadata_slice(off, len)?;
                        let doc = parse_persisted_doc_slice(slice)?;
                        l.overlay.insert(idx, doc);
                    }
                    Ok(l.overlay.get_mut(&idx))
                } else {
                    Ok(l.appended.get_mut(idx - l.ids.len()))
                }
            }
        }
    }

    pub fn push(&mut self, doc: NativeDocument) {
        match self {
            Self::Heap(v) => v.push(doc),
            Self::Lazy(l) => l.appended.push(doc),
        }
    }

    pub fn set(&mut self, idx: usize, doc: NativeDocument) {
        match self {
            Self::Heap(v) => v[idx] = doc,
            Self::Lazy(l) => {
                if idx < l.ids.len() {
                    l.ids[idx] = doc.id.clone();
                    if doc.sparse_vector.is_some() || doc.colbert_tokens.is_some() {
                        l.multimodal_docs.insert(idx as u32);
                    } else {
                        l.multimodal_docs.remove(idx as u32);
                    }
                    l.overlay.insert(idx, doc);
                } else {
                    l.appended[idx - l.ids.len()] = doc;
                }
            }
        }
    }

    pub fn drain_all(&mut self) -> Result<Vec<NativeDocument>, SutraError> {
        let old = std::mem::replace(self, Self::Heap(Vec::new()));
        match old {
            Self::Heap(v) => Ok(v),
            Self::Lazy(mut l) => {
                let n = l.ids.len() + l.appended.len();
                let mut out = Vec::with_capacity(n);
                for idx in 0..l.ids.len() {
                    if let Some(ov) = l.overlay.remove(&idx) {
                        out.push(ov);
                    } else {
                        let &(off, len) = l.payload_offsets.get(idx).ok_or_else(|| {
                            SutraError::InvalidHeader(format!("Lazy doc offset out of bounds: {}", idx))
                        })?;
                        let slice = l.mmap.try_get_metadata_slice(off, len)?;
                        out.push(parse_persisted_doc_slice(slice)?);
                    }
                }
                out.extend(l.appended);
                Ok(out)
            }
        }
    }
}

impl Index<usize> for DocumentStore {
    type Output = NativeDocument;

    fn index(&self, idx: usize) -> &Self::Output {
        match self {
            Self::Heap(v) => &v[idx],
            Self::Lazy(l) => {
                if idx >= l.ids.len() {
                    &l.appended[idx - l.ids.len()]
                } else {
                    l.overlay
                        .get(&idx)
                        .expect("Lazy DocumentStore direct Index requires get_document(idx)")
                }
            }
        }
    }
}

/// Industrial Multi-Tenant Collection engine supporting HNSW, SQ8, BM25, and Hybrid RRF.
pub struct NativeCollection {
    pub name: String,
    pub dimension: usize,
    pub metric: Metric,
    pub storage_path: Option<PathBuf>,
    pub documents: DocumentStore,
    pub vectors: VectorArena,
    pub mmap_storage: Option<Arc<MmapVectorStorage>>,
    pub vectors_evicted: bool,
    pub sq8_vectors: SQ8Arena,
    pub use_sq8: bool,
    pub bq_vectors: BQArena,
    pub bq_centroid: Option<Vec<f32>>,
    pub use_bq: bool,
    pub pq_codebook: Option<PQCodebook>,
    pub pq_vectors: PQArena,
    pub use_pq: bool,
    pub id_to_index: HashMap<String, usize>,
    pub tombstones: Vec<bool>,
    pub(crate) memtable_tombstone_count: usize,
    pub bm25: BM25Index,
    pub hnsw: Option<HNSWIndex>,
    pub ivf: Option<IVFIndex>,
    pub metadata_index: crate::filter::SecondaryMetadataIndex,
    pub sparse_index: crate::sparse::SparseIndex,
    pub colbert_index: crate::colbert::ColbertIndex,
    pub wal: Option<WriteAheadLog>,
    pub dirty_index: bool,
    pub sealed: Arc<RwLock<Vec<Arc<SealedSegment>>>>,
    pub doc_locator: HashMap<String, DocLocation>,
    pub memtable_max_docs: usize,
    pub lsm_manifest: Option<CollectionManifest>,
    pub current_lsn: u64,
    pub memtable_min_lsn: u64,
    pub last_hnsw_config: Option<HNSWConfig>,
    pub last_hnsw_quantization: HnswQuantization,
    pub compaction_in_flight: Arc<AtomicBool>,
    pub(crate) dir_lock: Option<CollectionDirLock>,
    pub(crate) self_handle: Option<Weak<RwLock<NativeCollection>>>,
    pub(crate) managed_async_compaction: bool,
    pub r2_sync_enabled: bool,
}

impl NativeCollection {
    pub fn new(
        name: String,
        dimension: usize,
        metric: Metric,
        storage_path: Option<PathBuf>,
        enable_wal: bool,
    ) -> Result<Self, SutraError> {
        Self::with_analyzer(
            name,
            dimension,
            metric,
            storage_path,
            enable_wal,
            crate::bm25::Analyzer::default(),
        )
    }

    pub fn with_analyzer(
        name: String,
        dimension: usize,
        metric: Metric,
        storage_path: Option<PathBuf>,
        enable_wal: bool,
        analyzer: crate::bm25::Analyzer,
    ) -> Result<Self, SutraError> {
        Self::construct_with_replay(name, dimension, metric, storage_path, enable_wal, analyzer, true)
    }

    /// Creates a collection without replaying any existing WAL file on disk.
    /// Used by recovery paths that immediately call `load()` so WAL entries are replayed once.
    pub fn new_without_replay(
        name: String,
        dimension: usize,
        metric: Metric,
        storage_path: Option<PathBuf>,
        enable_wal: bool,
        analyzer: crate::bm25::Analyzer,
    ) -> Result<Self, SutraError> {
        Self::construct_with_replay(name, dimension, metric, storage_path, enable_wal, analyzer, false)
    }

    fn construct_with_replay(
        name: String,
        dimension: usize,
        metric: Metric,
        storage_path: Option<PathBuf>,
        enable_wal: bool,
        analyzer: crate::bm25::Analyzer,
        replay_wal: bool,
    ) -> Result<Self, SutraError> {
        validate_collection_name(&name)?;
        let dir_lock = if let Some(ref sp) = storage_path {
            Some(CollectionDirLock::acquire(sp)?)
        } else {
            None
        };
        let mut wal = None;
        if enable_wal {
            if let Some(ref sp) = storage_path {
                let wal_path = sp.with_extension("wal");
                wal = Some(WriteAheadLog::open(wal_path)?);
            }
        }

        let mut col = Self {
            name,
            dimension,
            metric,
            storage_path,
            documents: DocumentStore::Heap(Vec::new()),
            vectors: VectorArena::new(dimension),
            mmap_storage: None,
            vectors_evicted: false,
            sq8_vectors: SQ8Arena::new(dimension),
            use_sq8: false,
            bq_vectors: BQArena::new(dimension),
            bq_centroid: None,
            use_bq: false,
            pq_codebook: None,
            pq_vectors: PQArena::new(0),
            use_pq: false,
            id_to_index: HashMap::new(),
            tombstones: Vec::new(),
            memtable_tombstone_count: 0,
            bm25: BM25Index::with_analyzer(1.5, 0.75, analyzer),
            hnsw: None,
            ivf: None,
            metadata_index: crate::filter::SecondaryMetadataIndex::new(),
            sparse_index: crate::sparse::SparseIndex::new(),
            colbert_index: crate::colbert::ColbertIndex::new(dimension),
            wal,
            dirty_index: false,
            sealed: Arc::new(RwLock::new(Vec::new())),
            doc_locator: HashMap::new(),
            memtable_max_docs: DEFAULT_MEMTABLE_MAX_DOCS,
            lsm_manifest: None,
            current_lsn: 0,
            memtable_min_lsn: 0,
            last_hnsw_config: None,
            last_hnsw_quantization: HnswQuantization::Fp32,
            compaction_in_flight: Arc::new(AtomicBool::new(false)),
            dir_lock,
            self_handle: None,
            managed_async_compaction: false,
            r2_sync_enabled: r2_sync_configured_from_env(),
        };

        if replay_wal {
            col.replay_wal_if_present()?;
        }
        Ok(col)
    }

    pub fn attach_weak_handle(&mut self, handle: Weak<RwLock<NativeCollection>>) {
        self.self_handle = Some(handle);
    }

    pub fn set_r2_sync_enabled(&mut self, enabled: bool) {
        self.r2_sync_enabled = enabled;
    }

    pub fn set_managed_async_compaction(&mut self, managed: bool) {
        self.managed_async_compaction = managed;
    }

    /// Returns `true` when sealed segments >= 8 or total sealed tombstones + expired docs exceed 25% of sealed docs.
    pub fn should_auto_compact(&self) -> bool {
        if self.storage_path.is_none() {
            return false;
        }
        let Ok(guard) = self.sealed.read() else {
            return false;
        };
        if guard.len() >= 8 {
            return true;
        }
        let now_s = current_epoch_s() as i64;
        let mut total_docs: usize = 0;
        let mut total_tombs: usize = 0;
        for seg in guard.iter() {
            total_docs = total_docs.saturating_add(seg.doc_count);
            total_tombs = total_tombs
                .saturating_add(seg.tombstone_count())
                .saturating_add(seg.expired_active_count(now_s));
        }
        total_docs > 0 && total_tombs.saturating_mul(4) > total_docs
    }

    /// Creates a collection resolving `enable_wal = None` automatically to `true`
    /// whenever a disk `storage_path` is provided (and `false` for in-memory collections).
    pub fn with_options(
        name: String,
        dimension: usize,
        metric: Metric,
        storage_path: Option<PathBuf>,
        enable_wal: Option<bool>,
        analyzer: crate::bm25::Analyzer,
    ) -> Result<Self, SutraError> {
        let resolved_wal = enable_wal.unwrap_or_else(|| storage_path.is_some());
        Self::with_analyzer(name, dimension, metric, storage_path, resolved_wal, analyzer)
    }

    /// Flushes and syncs any buffered WAL records to disk.
    pub fn flush_wal(&mut self) -> Result<(), SutraError> {
        if let Some(ref mut wal) = self.wal {
            wal.flush()?;
        }
        Ok(())
    }

    /// Deterministically flushes WAL buffers and releases open WAL/mmap file handles and OS flock.
    /// Idempotent across repeated calls.
    pub fn close(&mut self) -> Result<(), SutraError> {
        if let Some(mut wal) = self.wal.take() {
            wal.flush()?;
        }
        self.mmap_storage = None;
        if let DocumentStore::Lazy(_) = &self.documents {
            self.documents = DocumentStore::Heap(Vec::new());
        }
        if let Ok(mut guard) = self.sealed.write() {
            guard.clear();
        }
        self.hnsw = None;
        self.dir_lock = None;
        Ok(())
    }

    /// Configures maximum document capacity of the active mutable memtable before auto-flushing to an immutable segment.
    pub fn set_memtable_max_docs(&mut self, max_docs: usize) {
        self.memtable_max_docs = max_docs.max(1);
    }

    pub fn sealed_segment_count(&self) -> usize {
        self.sealed.read().map(|s| s.len()).unwrap_or(0)
    }

    fn has_sealed_segments(&self) -> bool {
        self.sealed.read().map(|s| !s.is_empty()).unwrap_or(false)
    }

    #[inline]
    fn memtable_active_count(&self) -> usize {
        self.documents.len().saturating_sub(self.memtable_tombstone_count)
    }

    /// Looks up any live, non-expired document by ID across both the active memtable and sealed segments in O(1).
    pub fn get_document_by_id(&self, doc_id: &str) -> Option<Cow<'_, NativeDocument>> {
        let now_s = current_epoch_s() as i64;
        if let Some(loc) = self.doc_locator.get(doc_id).copied() {
            return match loc {
                DocLocation::Memtable(idx) => {
                    if idx < self.tombstones.len() && self.tombstones[idx] {
                        None
                    } else {
                        self.documents
                            .get(idx)
                            .filter(|doc| !is_expires_at_expired(&doc.metadata, now_s))
                    }
                }
                DocLocation::Sealed { segment_id, local_idx } => {
                    let guard = self.sealed.read().ok()?;
                    let seg = guard.iter().find(|s| s.segment_id == segment_id)?;
                    seg.get_document(local_idx)
                        .ok()
                        .flatten()
                        .filter(|doc| !is_expires_at_expired(&doc.metadata, now_s))
                        .map(Cow::Owned)
                }
            };
        }
        if let Some(&idx) = self.id_to_index.get(doc_id) {
            if idx >= self.tombstones.len() || !self.tombstones[idx] {
                return self
                    .documents
                    .get(idx)
                    .filter(|doc| !is_expires_at_expired(&doc.metadata, now_s));
            }
        }
        None
    }

    /// Looks up a live, non-expired vector by document ID across memtable and sealed segments in O(1).
    pub fn get_vector_by_id(&self, doc_id: &str) -> Option<Cow<'_, [f32]>> {
        let now_s = current_epoch_s() as i64;
        if let Some(loc) = self.doc_locator.get(doc_id).copied() {
            return match loc {
                DocLocation::Memtable(idx) => {
                    if (idx < self.tombstones.len() && self.tombstones[idx])
                        || self
                            .documents
                            .get(idx)
                            .is_some_and(|doc| is_expires_at_expired(&doc.metadata, now_s))
                    {
                        None
                    } else {
                        self.get_vector(idx)
                    }
                }
                DocLocation::Sealed { segment_id, local_idx } => {
                    let guard = self.sealed.read().ok()?;
                    let seg = guard.iter().find(|s| s.segment_id == segment_id)?;
                    if seg.is_tombstoned(local_idx)
                        || seg
                            .get_document_raw(local_idx)
                            .ok()
                            .flatten()
                            .is_some_and(|doc| is_expires_at_expired(&doc.metadata, now_s))
                    {
                        None
                    } else {
                        seg.get_vector(local_idx).map(|v| Cow::Owned(v.into_owned()))
                    }
                }
            };
        }
        if let Some(&idx) = self.id_to_index.get(doc_id) {
            if idx >= self.tombstones.len() || !self.tombstones[idx] {
                if self
                    .documents
                    .get(idx)
                    .is_some_and(|doc| is_expires_at_expired(&doc.metadata, now_s))
                {
                    return None;
                }
                return self.get_vector(idx);
            }
        }
        None
    }

    /// Returns `(total_active_count, paginated_documents)` spanning sealed segments + active memtable.
    pub fn list_active_documents(&self, offset: usize, limit: usize) -> (usize, Vec<NativeDocument>) {
        let total = self.count();
        if limit == 0 || offset >= total {
            return (total, Vec::new());
        }
        let mut skipped = 0usize;
        let mut out = Vec::with_capacity(limit.min(total.saturating_sub(offset)));

        if let Ok(guard) = self.sealed.read() {
            for seg in guard.iter() {
                for i in 0..seg.doc_count {
                    if seg.is_tombstoned(i) {
                        continue;
                    }
                    if skipped < offset {
                        skipped += 1;
                        continue;
                    }
                    if let Ok(Some(doc)) = seg.get_document_raw(i) {
                        out.push(doc);
                        if out.len() >= limit {
                            return (total, out);
                        }
                    }
                }
            }
        }

        for i in 0..self.documents.len() {
            if i < self.tombstones.len() && self.tombstones[i] {
                continue;
            }
            if skipped < offset {
                skipped += 1;
                continue;
            }
            if let Some(doc) = self.documents.get(i) {
                out.push(doc.into_owned());
                if out.len() >= limit {
                    return (total, out);
                }
            }
        }
        (total, out)
    }

    pub fn list_active_documents_in_namespace(
        &self,
        namespace: Option<&str>,
        offset: usize,
        limit: usize,
    ) -> (usize, Vec<NativeDocument>) {
        if namespace.is_none() {
            return self.list_active_documents(offset, limit);
        }
        let target_ns = namespace;
        let mut total = 0usize;
        let mut out = Vec::with_capacity(limit.min(64));

        if let Ok(guard) = self.sealed.read() {
            for seg in guard.iter() {
                for i in 0..seg.doc_count {
                    if seg.is_tombstoned(i) {
                        continue;
                    }
                    if let Ok(Some(doc)) = seg.get_document_raw(i) {
                        if doc.namespace.as_deref() != target_ns {
                            continue;
                        }
                        if total >= offset && out.len() < limit {
                            out.push(doc);
                        }
                        total += 1;
                    }
                }
            }
        }

        for i in 0..self.documents.len() {
            if i < self.tombstones.len() && self.tombstones[i] {
                continue;
            }
            if let Some(doc) = self.documents.get(i) {
                if doc.namespace.as_deref() != target_ns {
                    continue;
                }
                if total >= offset && out.len() < limit {
                    out.push(doc.into_owned());
                }
                total += 1;
            }
        }

        (total, out)
    }

    pub fn namespace_doc_counts(&self) -> HashMap<String, u64> {
        let mut counts: HashMap<String, u64> = HashMap::new();
        if let Ok(guard) = self.sealed.read() {
            for seg in guard.iter() {
                for i in 0..seg.doc_count {
                    if seg.is_tombstoned(i) {
                        continue;
                    }
                    if let Ok(Some(doc)) = seg.get_document_raw(i) {
                        let key = doc.namespace.unwrap_or_else(|| "_default".to_string());
                        *counts.entry(key).or_insert(0) += 1;
                    }
                }
            }
        }
        for i in 0..self.documents.len() {
            if i < self.tombstones.len() && self.tombstones[i] {
                continue;
            }
            if let Some(doc) = self.documents.get(i) {
                let key = doc
                    .namespace
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("_default")
                    .to_string();
                *counts.entry(key).or_insert(0) += 1;
            }
        }
        counts
    }

    /// Returns a document by slot index, lazily decoding from mmap only when needed.
    #[inline]
    pub fn get_document(&self, idx: usize) -> Option<Cow<'_, NativeDocument>> {
        self.documents.get(idx)
    }

    /// Returns an FP32 vector slice from RAM/mmap if active, or SQ8 dequantized fallback.
    #[inline]
    pub fn get_vector(&self, idx: usize) -> Option<Cow<'_, [f32]>> {
        if idx >= self.documents.len() {
            return None;
        }
        if !self.vectors_evicted {
            return self.vectors.get(idx).map(Cow::Borrowed);
        }
        if let Some(ref mmap) = self.mmap_storage {
            if mmap.header().quant_mode == 0 {
                if let Ok(slice) = mmap.try_get_vector_f32(idx) {
                    return Some(Cow::Borrowed(slice));
                }
            }
        }
        if self.use_sq8 && idx < self.sq8_vectors.len() {
            return Some(Cow::Owned(self.sq8_vectors.dequantize(idx)));
        }
        None
    }

    /// Ensures vectors can be read through `self.vectors` without copying mmap-backed vectors onto heap.
    fn ensure_vectors_accessible(&mut self) -> Result<(), SutraError> {
        if self.vectors_evicted {
            self.ensure_vectors_in_ram()?;
        }
        Ok(())
    }

    /// Re-materializes evicted or mmap-backed FP32 vectors into the contiguous heap arena.
    fn ensure_vectors_in_ram(&mut self) -> Result<(), SutraError> {
        if !self.vectors_evicted {
            self.vectors.materialize_in_place();
            self.mmap_storage = None;
            return Ok(());
        }
        let n = self.documents.len();
        let mut restored = Vec::with_capacity(n * self.dimension);
        for i in 0..n {
            if let Some(ref mmap) = self.mmap_storage {
                if mmap.header().quant_mode == 0 {
                    restored.extend_from_slice(mmap.try_get_vector_f32(i)?);
                    continue;
                }
            }
            if self.use_sq8 && i < self.sq8_vectors.len() {
                restored.extend_from_slice(&self.sq8_vectors.dequantize(i));
            } else {
                restored.resize(restored.len() + self.dimension, 0.0);
            }
        }
        self.vectors = VectorArena::from_flat(restored, self.dimension);
        self.vectors_evicted = false;
        self.mmap_storage = None;
        Ok(())
    }

    /// Evicts in-RAM / mmap vector view when quantization is enabled over an active FP32 mmap snapshot.
    fn maybe_evict_fp32_arena(&mut self) {
        let can_evict_mmap = match self.mmap_storage {
            Some(ref mmap) => {
                mmap.header().quant_mode == 0
                    && mmap.doc_count() == self.documents.len()
                    && !self.vectors.has_overrides()
                    && (self.vectors.mmap_count() == 0 || self.vectors.delta_len() == 0)
            }
            None => false,
        };
        let has_quantized_source = self.use_sq8
            || self.use_bq
            || self.use_pq
            || match self.last_hnsw_quantization {
                HnswQuantization::Sq8 => self.sq8_vectors.len() == self.documents.len(),
                HnswQuantization::Bq => self.use_bq && self.bq_vectors.len() == self.documents.len(),
                HnswQuantization::Fp32 => false,
            };
        if can_evict_mmap && has_quantized_source {
            self.vectors.clear();
            self.vectors.shrink_to_fit();
            self.vectors_evicted = true;
        }
    }

    fn hnsw_insert_idx(&mut self, idx: usize, vec_slice: &[f32]) -> Result<(), SutraError> {
        let metric = self.metric;
        let is_cosine = metric == Metric::Cosine;
        let quant = match self.hnsw.as_ref() {
            Some(h) => h.quantization,
            None => return Ok(()),
        };
        match quant {
            HnswQuantization::Fp32 => {
                if let Some(ref mut hnsw) = self.hnsw {
                    hnsw.insert(idx as u32, vec_slice, &self.vectors, metric, is_cosine)?;
                }
            }
            HnswQuantization::Sq8 => {
                let src = Sq8HnswSource {
                    arena: &self.sq8_vectors,
                    metric,
                };
                if let Some(ref mut hnsw) = self.hnsw {
                    hnsw.insert_with_source(idx as u32, &src)?;
                }
            }
            HnswQuantization::Bq => {
                let src = BqHnswSource {
                    arena: &self.bq_vectors,
                    centroid: self.bq_centroid.as_deref(),
                    metric,
                };
                if let Some(ref mut hnsw) = self.hnsw {
                    hnsw.insert_with_source(idx as u32, &src)?;
                }
            }
        }
        Ok(())
    }

    fn replay_wal_if_present(&mut self) -> Result<usize, SutraError> {
        let flushed_lsn = self.lsm_manifest.as_ref().map(|m| m.flushed_lsn).unwrap_or(0);
        let mut combined: Vec<DecodedLsnWalRecord> = Vec::new();
        let mut highest_seen = flushed_lsn;

        if let Some(ref sp) = self.storage_path {
            let wdir = wal_dir_for(&lsm_dir_for_storage(sp));
            if wdir.is_dir() {
                for (_seq, rot_path) in list_rotated_wals_sorted(&wdir) {
                    let (recs, summary) = replay_wal_file_readonly(&rot_path)?;
                    if summary.max_lsn > highest_seen {
                        // Defer advancing highest_seen per record below to preserve order
                    }
                    for r in recs {
                        if flushed_lsn > 0 && r.lsn > 0 && r.lsn <= flushed_lsn {
                            continue;
                        }
                        if r.lsn > 0 && r.lsn <= highest_seen {
                            continue;
                        }
                        if r.lsn > highest_seen {
                            highest_seen = r.lsn;
                        }
                        combined.push(r);
                    }
                }
            }
        }

        if let Some(w) = self.wal.as_mut() {
            if highest_seen > 0 {
                w.set_min_next_lsn(highest_seen.saturating_add(1));
            }
            let active_records = w.replay_binary_with_lsn()?;
            for r in active_records {
                if flushed_lsn > 0 && r.lsn > 0 && r.lsn <= flushed_lsn {
                    continue;
                }
                if r.lsn > 0 && r.lsn <= highest_seen {
                    continue;
                }
                if r.lsn > highest_seen {
                    highest_seen = r.lsn;
                }
                combined.push(r);
            }
            if highest_seen > 0 {
                w.set_min_next_lsn(highest_seen.saturating_add(1));
            }
        }

        let count = combined.len();
        self.apply_decoded_lsn_wal_records(combined)?;
        Ok(count)
    }

    pub fn replay_wal_file<P: AsRef<Path>>(&mut self, path: P) -> Result<(), SutraError> {
        let mut temp_wal = WriteAheadLog::open(path)?;
        let records = temp_wal.replay_binary_with_lsn()?;
        self.apply_decoded_lsn_wal_records(records)
    }

    fn parse_wal_sparse(v: &Value) -> Result<Option<crate::sparse::SparseVector>, SutraError> {
        if let Some(map) = v.as_object() {
            let mut pairs: Vec<(u32, f32)> = map
                .iter()
                .filter_map(|(k, val)| {
                    let idx = k.parse::<u32>().ok()?;
                    let f = val.as_f64()? as f32;
                    Some((idx, f))
                })
                .collect();
            pairs.sort_by_key(|p| p.0);
            let idxs = pairs.iter().map(|p| p.0).collect();
            let vals = pairs.iter().map(|p| p.1).collect();
            Ok(Some(crate::sparse::SparseVector::try_new(idxs, vals)?))
        } else {
            Ok(None)
        }
    }

    fn parse_wal_colbert(v: &Value) -> Option<Vec<Vec<f32>>> {
        v.as_array().map(|arr| {
            arr.iter()
                .filter_map(|tok_arr| {
                    tok_arr.as_array().map(|vec_arr| {
                        vec_arr
                            .iter()
                            .filter_map(|x| x.as_f64().map(|f| f as f32))
                            .collect()
                    })
                })
                .collect()
        })
    }

    fn next_rotated_wal_seq(manifest: Option<&CollectionManifest>, wdir: &Path) -> u64 {
        let m_seq = manifest.map(|m| m.next_wal_seq).unwrap_or(1).max(1);
        let disk_next = list_rotated_wals_sorted(wdir)
            .last()
            .map(|(s, _)| s.saturating_add(1))
            .unwrap_or(1);
        m_seq.max(disk_next)
    }

    /// Rotates active WAL entries into an immutable `<collection>.lsm/wal/wal_<NNNNNN>.swb2` file.
    pub fn rotate_wal(&mut self) -> Result<Option<RotatedWalMeta>, SutraError> {
        let Some(ref sp) = self.storage_path.clone() else {
            return Ok(None);
        };
        if self.wal.is_none() {
            return Ok(None);
        }
        if self.lsm_manifest.is_none() && sp.is_file() {
            self.migrate_legacy_snapshot_to_segment()?;
        }
        let lsm_dir = lsm_dir_for_storage(sp);
        let wdir = wal_dir_for(&lsm_dir);
        let seq = Self::next_rotated_wal_seq(self.lsm_manifest.as_ref(), &wdir);
        let rotated = match self.wal.as_mut() {
            Some(w) => w.rotate_into_dir(&wdir, seq)?,
            None => None,
        };
        let Some(rot_meta) = rotated else {
            return Ok(None);
        };
        let mut manifest = self
            .lsm_manifest
            .clone()
            .unwrap_or_else(|| CollectionManifest::new(self.dimension, self.metric.as_str()));
        manifest.dimension = self.dimension;
        manifest.metric = self.metric.as_str().to_string();
        manifest.enable_wal = Some(true);
        manifest.next_wal_seq = seq.saturating_add(1);
        manifest.wal_files.retain(|w| w.file_name != rot_meta.file_name);
        manifest.wal_files.push(rot_meta.clone());
        manifest.bump_generation();
        manifest.ensure_writer_identity();
        manifest.save_atomic(manifest_path_for(&lsm_dir))?;
        self.lsm_manifest = Some(manifest);
        Ok(Some(rot_meta))
    }

    fn maybe_rotate_wal_on_size(&mut self) -> Result<(), SutraError> {
        let should_rotate = self
            .wal
            .as_ref()
            .is_some_and(|w| w.exceeds_rotate_threshold(WAL_ROTATE_BYTES));
        if should_rotate {
            let _ = self.rotate_wal()?;
        }
        Ok(())
    }

    /// Deletes local rotated WAL files strictly covered by local flush AND (when R2 is configured) remote R2 sync.
    pub fn prune_safe_rotated_wals(&mut self) -> Result<usize, SutraError> {
        let Some(ref sp) = self.storage_path.clone() else {
            return Ok(0);
        };
        let Some(ref mut manifest) = self.lsm_manifest else {
            return Ok(0);
        };
        let lsm_dir = lsm_dir_for_storage(sp);
        let wdir = wal_dir_for(&lsm_dir);
        if !wdir.is_dir() {
            return Ok(0);
        }
        let flushed_lsn = manifest.flushed_lsn;
        let r2_gate = self.r2_sync_enabled;
        let remote_synced = manifest.remote_synced_lsn;

        let mut removed_names: HashSet<String> = HashSet::new();
        for (_seq, path) in list_rotated_wals_sorted(&wdir) {
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let max_lsn = manifest
                .wal_files
                .iter()
                .find(|w| w.file_name == fname)
                .map(|w| w.max_lsn)
                .or_else(|| {
                    replay_wal_file_readonly(&path)
                        .ok()
                        .map(|(_, sum)| sum.max_lsn)
                })
                .unwrap_or(u64::MAX);
            let safe_local = max_lsn > 0 && max_lsn <= flushed_lsn;
            let safe_remote = !r2_gate || max_lsn <= remote_synced;
            if safe_local && safe_remote && std::fs::remove_file(&path).is_ok() {
                removed_names.insert(fname.to_string());
            }
        }

        if !removed_names.is_empty() {
            let before = manifest.wal_files.len();
            manifest
                .wal_files
                .retain(|w| !removed_names.contains(&w.file_name));
            if manifest.wal_files.len() != before {
                manifest.save_atomic(manifest_path_for(&lsm_dir))?;
            }
        }
        Ok(removed_names.len())
    }

    fn sync_manifest_disk(&mut self) -> Result<(), SutraError> {
        let Some(ref sp) = self.storage_path else {
            return Ok(());
        };
        let Some(ref mut manifest) = self.lsm_manifest else {
            return Ok(());
        };
        let mut dirty = false;
        let mut prune_targets: Vec<(Arc<SealedSegment>, u64)> = Vec::new();
        if let Ok(guard) = self.sealed.read() {
            for meta in &mut manifest.segments {
                if let Some(seg) = guard.iter().find(|s| s.segment_id == meta.segment_id) {
                    let tc = seg.tombstone_count();
                    let tv = seg.tombstone_version();
                    let tcrc = seg.tombstone_crc32();
                    if meta.tombstone_count != tc
                        || meta.tombstone_version != tv
                        || meta.tombstone_crc32 != tcrc
                    {
                        dirty = true;
                    }
                    meta.tombstone_count = tc;
                    meta.tombstone_version = tv;
                    meta.tombstone_crc32 = tcrc;
                    if meta.sutra_crc32 == 0 {
                        meta.sutra_crc32 = seg.sutra_crc32;
                    }
                    if meta.idx_crc32 == 0 {
                        meta.idx_crc32 = seg.idx_crc32;
                    }
                    if tv > 0 {
                        prune_targets.push((Arc::clone(seg), tv));
                    }
                }
            }
        }
        if dirty || manifest.generation == 0 {
            manifest.bump_generation();
        }
        manifest.ensure_writer_identity();
        let lsm_dir = lsm_dir_for_storage(sp);
        manifest.save_atomic(manifest_path_for(&lsm_dir))?;
        if !self.r2_sync_enabled {
            for (seg, tv) in prune_targets {
                let _ = seg.prune_tombstones_below(tv);
            }
        }
        Ok(())
    }

    fn apply_decoded_lsn_wal_records(
        &mut self,
        records: Vec<DecodedLsnWalRecord>,
    ) -> Result<(), SutraError> {
        let is_cosine = self.metric == Metric::Cosine;
        for entry in records {
            if entry.lsn > self.current_lsn {
                self.current_lsn = entry.lsn;
            }
            if entry.lsn > 0 && self.memtable_min_lsn == 0 {
                self.memtable_min_lsn = entry.lsn;
            }
            let r = entry.record;
            match r.op.as_str() {
                "insert" => {
                    let mut docs = Vec::with_capacity(r.docs.len());
                    let mut flat_vecs = Vec::with_capacity(r.docs.len() * self.dimension);
                    for dw in r.docs {
                        let d_val = dw.json;
                        let mut doc = parse_doc_from_value(&d_val)?;
                        if doc.sparse_vector.is_none() {
                            if let Some(v) = d_val.get("sparse_vector") {
                                doc.sparse_vector = Self::parse_wal_sparse(v)?;
                            }
                        }
                        if doc.colbert_tokens.is_none() {
                            doc.colbert_tokens =
                                d_val.get("colbert_tokens").and_then(Self::parse_wal_colbert);
                        }
                        match dw.vector {
                            Some(vec) => {
                                if vec.len() != self.dimension {
                                    return Err(SutraError::DimensionMismatch {
                                        expected: self.dimension,
                                        got: vec.len(),
                                    });
                                }
                                flat_vecs.extend_from_slice(&vec);
                            }
                            None => {
                                flat_vecs.extend(std::iter::repeat_n(0.0f32, self.dimension));
                            }
                        }
                        docs.push(doc);
                    }
                    self.insert_flat_internal(docs, flat_vecs, false)?;
                }
                "update" => {
                    for dw in r.docs {
                        let d_val = dw.json;
                        if let Some(id) = d_val.get("id").and_then(|v| v.as_str()) {
                            if let Some(DocLocation::Sealed {
                                segment_id,
                                local_idx,
                            }) = self.doc_locator.get(id).copied()
                            {
                                let promoted = {
                                    let guard = self.sealed.read().map_err(|_| {
                                        SutraError::InvalidQuery("Sealed segments lock poisoned".into())
                                    })?;
                                    if let Some(seg) =
                                        guard.iter().find(|s| s.segment_id == segment_id)
                                    {
                                        let old_doc = seg.get_document_raw(local_idx)?;
                                        let old_vec =
                                            seg.get_vector(local_idx).map(|v| v.into_owned());
                                        old_doc.zip(old_vec)
                                    } else {
                                        None
                                    }
                                };
                                if let Some((mut doc, mut vec)) = promoted {
                                    if let Some(meta_val) =
                                        d_val.get("metadata").filter(|v| !v.is_null())
                                    {
                                        doc.metadata = meta_val.clone();
                                    }
                                    if d_val.get("namespace").is_some() {
                                        doc.namespace = d_val
                                            .get("namespace")
                                            .and_then(|v| v.as_str())
                                            .map(|s| s.to_string());
                                    }
                                    if let Some(sp_val) = d_val.get("sparse_vector") {
                                        doc.sparse_vector = if sp_val.is_null() {
                                            None
                                        } else {
                                            Self::parse_wal_sparse(sp_val)?
                                        };
                                    }
                                    if let Some(cb_val) = d_val.get("colbert_tokens") {
                                        doc.colbert_tokens = if cb_val.is_null() {
                                            None
                                        } else {
                                            Self::parse_wal_colbert(cb_val)
                                        };
                                    }
                                    if let Some(new_text) =
                                        d_val.get("text").and_then(|v| v.as_str())
                                    {
                                        doc.text = new_text.to_string();
                                    }
                                    if let Some(new_vec) = dw.vector {
                                        if new_vec.len() == self.dimension
                                            && new_vec.iter().all(|x| x.is_finite())
                                        {
                                            vec = new_vec;
                                        } else {
                                            return Err(SutraError::InvalidQuery(
                                                "WAL update vector dimension mismatch or non-finite value".into(),
                                            ));
                                        }
                                    }
                                    // insert_internal validates upfront and only tombstones the sealed slot
                                    // after validation succeeds, avoiding premature deletion on error.
                                    self.insert_internal(vec![doc], vec![vec], false)?;
                                    self.sync_manifest_disk()?;
                                } else if let Some(vec) = dw.vector {
                                    if vec.len() == self.dimension
                                        && vec.iter().all(|x| x.is_finite())
                                    {
                                        let doc = parse_doc_from_value(&d_val)?;
                                        self.insert_internal(vec![doc], vec![vec], false)?;
                                        self.sync_manifest_disk()?;
                                    }
                                }
                                continue;
                            }
                            if let Some(&idx) = self.id_to_index.get(id) {
                                if idx < self.tombstones.len() && !self.tombstones[idx] {
                                    if let Some(meta_val) =
                                        d_val.get("metadata").filter(|v| !v.is_null())
                                    {
                                        if let Some(target) = self.documents.get_mut_or_load(idx)? {
                                            target.metadata = meta_val.clone();
                                        }
                                        self.metadata_index.remove_document(idx as u32);
                                        self.metadata_index.index_document(idx as u32, meta_val);
                                    }
                                    if d_val.get("namespace").is_some() {
                                        let ns = d_val
                                            .get("namespace")
                                            .and_then(|v| v.as_str())
                                            .map(|s| s.to_string());
                                        if let Some(target) = self.documents.get_mut_or_load(idx)? {
                                            target.namespace = ns;
                                        }
                                    }
                                    if let Some(sp_val) = d_val.get("sparse_vector") {
                                        let parsed_sp = if sp_val.is_null() {
                                            None
                                        } else {
                                            Self::parse_wal_sparse(sp_val)?
                                        };
                                        self.sparse_index.remove_document(idx as u32);
                                        if let Some(ref sv) = parsed_sp {
                                            self.sparse_index.add_document(idx as u32, sv);
                                        }
                                        if let Some(target) = self.documents.get_mut_or_load(idx)? {
                                            target.sparse_vector = parsed_sp;
                                        }
                                    }
                                    if let Some(cb_val) = d_val.get("colbert_tokens") {
                                        let parsed_cb = if cb_val.is_null() {
                                            None
                                        } else {
                                            Self::parse_wal_colbert(cb_val)
                                        };
                                        self.colbert_index.remove_document(idx as u32);
                                        if let Some(ref tokens) = parsed_cb {
                                            self.colbert_index
                                                .try_add_document(idx as u32, tokens.clone())?;
                                        }
                                        if let Some(target) = self.documents.get_mut_or_load(idx)? {
                                            target.colbert_tokens = parsed_cb;
                                        }
                                    }
                                    if let Some(new_text) =
                                        d_val.get("text").and_then(|v| v.as_str())
                                    {
                                        if let Some(target) = self.documents.get_mut_or_load(idx)? {
                                            let old_text = target.text.clone();
                                            target.text = new_text.to_string();
                                            self.bm25.update_document(
                                                idx as u32,
                                                &old_text,
                                                new_text,
                                            );
                                        }
                                    }
                                    if let Some(mut vec) = dw.vector {
                                        if vec.len() != self.dimension {
                                            return Err(SutraError::DimensionMismatch {
                                                expected: self.dimension,
                                                got: vec.len(),
                                            });
                                        }
                                        if is_cosine {
                                            normalize_in_place(&mut vec);
                                        }
                                        self.ensure_vectors_accessible()?;
                                        if idx < self.vectors.len() {
                                            self.vectors.set_slice(idx, &vec);
                                        }
                                        if (self.use_sq8
                                            || self.last_hnsw_quantization == HnswQuantization::Sq8)
                                            && idx < self.sq8_vectors.len()
                                        {
                                            self.sq8_vectors.set_vec(idx, &vec);
                                        }
                                        if self.use_bq && idx < self.bq_vectors.len() {
                                            self.bq_vectors
                                                .set_vec(idx, &vec, self.bq_centroid.as_deref());
                                        }
                                        if self.use_pq {
                                            if let Some(ref cb) = self.pq_codebook {
                                                if idx < self.pq_vectors.len() {
                                                    let mut codes = vec![0u8; cb.m];
                                                    cb.try_encode_into(&vec, &mut codes)?;
                                                    self.pq_vectors.set_codes(idx, &codes);
                                                }
                                            }
                                        }
                                        if self.ivf.is_some() {
                                            self.dirty_index = true;
                                        }
                                        if let Some(ref mut hnsw) = self.hnsw {
                                            hnsw.delete_node_id(idx as u32);
                                        }
                                        self.hnsw_insert_idx(idx, &vec)?;
                                    }
                                }
                            } else if let Some(vec) = dw.vector {
                                if vec.len() == self.dimension
                                    && vec.iter().all(|x| x.is_finite())
                                {
                                    let doc = parse_doc_from_value(&d_val)?;
                                    self.insert_internal(vec![doc], vec![vec], false)?;
                                }
                            }
                        }
                    }
                }
                "delete" => {
                    self.delete_internal(&r.ids, false)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub fn insert(
        &mut self,
        documents: Vec<NativeDocument>,
        vectors: Vec<Vec<f32>>,
    ) -> Result<usize, SutraError> {
        self.insert_internal(documents, vectors, true)
    }

    /// Zero-copy batch insert from a single contiguous row-major flat `f32` buffer (`n * dimension`).
    pub fn insert_flat(
        &mut self,
        documents: Vec<NativeDocument>,
        flat_vectors: Vec<f32>,
    ) -> Result<usize, SutraError> {
        self.insert_flat_internal(documents, flat_vectors, true)
    }

    fn insert_internal(
        &mut self,
        documents: Vec<NativeDocument>,
        vectors: Vec<Vec<f32>>,
        log_to_wal: bool,
    ) -> Result<usize, SutraError> {
        if documents.len() != vectors.len() {
            return Err(SutraError::DimensionMismatch {
                expected: documents.len(),
                got: vectors.len(),
            });
        }
        let mut flat = Vec::with_capacity(documents.len() * self.dimension);
        for vec in &vectors {
            if vec.len() != self.dimension {
                return Err(SutraError::DimensionMismatch {
                    expected: self.dimension,
                    got: vec.len(),
                });
            }
            flat.extend_from_slice(vec);
        }
        self.insert_flat_internal(documents, flat, log_to_wal)
    }

    fn insert_flat_internal(
        &mut self,
        documents: Vec<NativeDocument>,
        mut flat_vectors: Vec<f32>,
        log_to_wal: bool,
    ) -> Result<usize, SutraError> {
        let expected_flat = documents.len().checked_mul(self.dimension).ok_or(
            SutraError::DimensionMismatch {
                expected: usize::MAX,
                got: flat_vectors.len(),
            },
        )?;
        if flat_vectors.len() != expected_flat {
            return Err(SutraError::DimensionMismatch {
                expected: expected_flat,
                got: flat_vectors.len(),
            });
        }
        if documents.is_empty() {
            return Ok(self.count());
        }

        // Phase 1: Validate ALL vector, metadata, sparse, and colbert inputs upfront BEFORE
        // chunking or mutating state/WAL so Chunk N failures never partially commit Chunk 0.
        if flat_vectors.iter().any(|x| !x.is_finite()) {
            return Err(SutraError::InvalidQuery(
                "Vector contains non-finite value (NaN or Inf)".into(),
            ));
        }
        for doc in &documents {
            if let Some(ref sv) = doc.sparse_vector {
                if sv.indices.len() != sv.values.len() {
                    return Err(SutraError::DimensionMismatch {
                        expected: sv.indices.len(),
                        got: sv.values.len(),
                    });
                }
                if sv.values.iter().any(|x| !x.is_finite()) {
                    return Err(SutraError::InvalidQuery(
                        "Sparse vector contains non-finite value (NaN or Inf)".into(),
                    ));
                }
            }
            if let Some(ref tokens) = doc.colbert_tokens {
                for tok in tokens {
                    if tok.len() != self.dimension {
                        return Err(SutraError::DimensionMismatch {
                            expected: self.dimension,
                            got: tok.len(),
                        });
                    }
                    if tok.iter().any(|x| !x.is_finite()) {
                        return Err(SutraError::InvalidQuery(
                            "ColBERT token vector contains non-finite value (NaN or Inf)".into(),
                        ));
                    }
                }
            }
        }

        if log_to_wal
            && self.storage_path.is_some()
            && self.memtable_max_docs < usize::MAX
            && documents.len() > self.memtable_max_docs
        {
            let chunk_size = self.memtable_max_docs.max(1);
            let dim = self.dimension;
            let mut docs_iter = documents.into_iter();
            let mut vec_off = 0usize;
            while docs_iter.len() > 0 {
                let take = docs_iter.len().min(chunk_size);
                let chunk_docs: Vec<NativeDocument> = docs_iter.by_ref().take(take).collect();
                let next_off = vec_off + take * dim;
                let chunk_vecs = flat_vectors[vec_off..next_off].to_vec();
                vec_off = next_off;
                self.insert_flat_internal(chunk_docs, chunk_vecs, true)?;
            }
            return Ok(self.count());
        }

        self.ensure_vectors_accessible()?;

        // Phase 2: Normalize in place across the flat slab, pre-encode PQ, and prepare WAL
        let is_cosine = self.metric == Metric::Cosine;
        let dim = self.dimension;
        let n_docs = documents.len();
        if is_cosine && dim > 0 {
            for row in flat_vectors.chunks_exact_mut(dim) {
                normalize_in_place(row);
            }
        }

        let pq_flat = if self.use_pq {
            if let Some(ref cb) = self.pq_codebook {
                Some(cb.try_encode_flat(&flat_vectors, n_docs)?)
            } else {
                None
            }
        } else {
            None
        };
        let pq_m = self.pq_codebook.as_ref().map_or(0, |cb| cb.m);

        if log_to_wal && self.wal.is_some() && !documents.is_empty() {
            let mut bin_docs = Vec::with_capacity(n_docs);
            for (i, doc) in documents.iter().enumerate() {
                let vec_slice = &flat_vectors[i * dim..(i + 1) * dim];
                bin_docs.push(BinaryWalDoc {
                    id: &doc.id,
                    namespace: doc.namespace.as_deref(),
                    text: &doc.text,
                    metadata: &doc.metadata,
                    sparse_vector: doc.sparse_vector.as_ref(),
                    colbert_tokens: doc.colbert_tokens.as_deref(),
                    vector: vec_slice,
                });
            }
            if let Some(ref mut wal) = self.wal {
                let lsn = wal.append_binary_lsn("insert", &bin_docs)?;
                self.current_lsn = self.current_lsn.max(lsn);
                if self.memtable_min_lsn == 0 {
                    self.memtable_min_lsn = lsn;
                }
            }
            self.maybe_rotate_wal_on_size()?;
        }

        // Phase 3: Commit in-memory mutations atomically into contiguous arenas
        if self.vectors_evicted {
            self.ensure_vectors_accessible()?;
        }
        let track_sq8 = self.use_sq8 || self.last_hnsw_quantization == HnswQuantization::Sq8;
        self.vectors.reserve_delta(n_docs);
        if track_sq8 {
            self.sq8_vectors.reserve(n_docs);
        }

        let mut sealed_tombstones_dirty = false;

        let mut batch_hnsw_new_ids: Vec<u32> = Vec::new();
        let track_hnsw = self.hnsw.is_some();

        for (i, doc) in documents.into_iter().enumerate() {
            let vec_slice = &flat_vectors[i * dim..(i + 1) * dim];
            let pq_slice = pq_flat.as_ref().map(|c| &c[i * pq_m..(i + 1) * pq_m]);

            if let Some(DocLocation::Sealed { segment_id, local_idx }) =
                self.doc_locator.get(&doc.id).copied()
            {
                if let Ok(guard) = self.sealed.read() {
                    if let Some(seg) = guard.iter().find(|s| s.segment_id == segment_id) {
                        if seg.mark_tombstone(local_idx)? {
                            sealed_tombstones_dirty = true;
                        }
                    }
                }
                self.doc_locator.remove(&doc.id);
            }

            if let Some(&existing_idx) = self.id_to_index.get(&doc.id) {
                self.doc_locator
                    .insert(doc.id.clone(), DocLocation::Memtable(existing_idx));
                self.vectors.set_slice(existing_idx, vec_slice);
                if track_sq8 && existing_idx < self.sq8_vectors.len() {
                    self.sq8_vectors.set_vec(existing_idx, vec_slice);
                }
                if self.use_bq {
                    self.bq_vectors
                        .set_vec(existing_idx, vec_slice, self.bq_centroid.as_deref());
                }
                if let Some(codes) = pq_slice {
                    self.pq_vectors.set_codes(existing_idx, codes);
                }
                self.metadata_index.remove_document(existing_idx as u32);
                self.metadata_index.index_document(existing_idx as u32, &doc.metadata);
                self.sparse_index.remove_document(existing_idx as u32);
                if let Some(ref sv) = doc.sparse_vector {
                    self.sparse_index.add_document(existing_idx as u32, sv);
                }
                self.colbert_index.remove_document(existing_idx as u32);
                if let Some(ref tokens) = doc.colbert_tokens {
                    self.colbert_index.try_add_document(existing_idx as u32, tokens.clone())?;
                }
                if let Some(old_doc) = self.documents.get(existing_idx) {
                    self.bm25.update_document(existing_idx as u32, &old_doc.text, &doc.text);
                }
                self.documents.set(existing_idx, doc);
                if existing_idx < self.tombstones.len() && self.tombstones[existing_idx] {
                    self.tombstones[existing_idx] = false;
                    self.memtable_tombstone_count = self.memtable_tombstone_count.saturating_sub(1);
                }
                if track_hnsw {
                    if let Some(ref mut hnsw) = self.hnsw {
                        hnsw.delete_node_id(existing_idx as u32);
                    }
                    batch_hnsw_new_ids.push(existing_idx as u32);
                    if self.ivf.is_some() {
                        self.dirty_index = true;
                    }
                } else {
                    self.dirty_index = true;
                }
                continue;
            }

            let idx = self.documents.len();
            self.id_to_index.insert(doc.id.clone(), idx);
            self.doc_locator
                .insert(doc.id.clone(), DocLocation::Memtable(idx));

            if track_sq8 {
                self.sq8_vectors.push_vec(vec_slice);
            }
            if self.use_bq {
                self.bq_vectors
                    .push_vec(vec_slice, self.bq_centroid.as_deref());
            }
            if let Some(codes) = pq_slice {
                self.pq_vectors.push_codes(codes);
            }

            self.metadata_index.index_document(idx as u32, &doc.metadata);
            if let Some(ref sv) = doc.sparse_vector {
                self.sparse_index.add_document(idx as u32, sv);
            }
            if let Some(ref tokens) = doc.colbert_tokens {
                self.colbert_index.try_add_document(idx as u32, tokens.clone())?;
            }
            self.bm25.add_documents(std::slice::from_ref(&doc.text));
            self.vectors.push_slice(vec_slice);
            self.documents.push(doc);
            self.tombstones.push(false);
            if track_hnsw {
                batch_hnsw_new_ids.push(idx as u32);
                if self.ivf.is_some() {
                    self.dirty_index = true;
                }
            } else {
                self.dirty_index = true;
            }
        }

        let will_auto_flush = log_to_wal
            && self.storage_path.is_some()
            && (self.memtable_active_count() >= self.memtable_max_docs
                || self.documents.len() >= self.memtable_max_docs);

        if !batch_hnsw_new_ids.is_empty() && !will_auto_flush {
            if batch_hnsw_new_ids.len() >= 64 {
                let metric = self.metric;
                let quant = self
                    .hnsw
                    .as_ref()
                    .map(|h| h.quantization)
                    .unwrap_or(HnswQuantization::Fp32);
                match quant {
                    HnswQuantization::Fp32 => {
                        let is_cos = metric == Metric::Cosine;
                        if let Some(ref mut hnsw) = self.hnsw {
                            hnsw.build_batch(&batch_hnsw_new_ids, &self.vectors, metric, is_cos)?;
                        }
                    }
                    HnswQuantization::Sq8 => {
                        let src = Sq8HnswSource {
                            arena: &self.sq8_vectors,
                            metric,
                        };
                        if let Some(ref mut hnsw) = self.hnsw {
                            hnsw.build_batch_source(&batch_hnsw_new_ids, &src)?;
                        }
                    }
                    HnswQuantization::Bq => {
                        let src = BqHnswSource {
                            arena: &self.bq_vectors,
                            centroid: self.bq_centroid.as_deref(),
                            metric,
                        };
                        if let Some(ref mut hnsw) = self.hnsw {
                            hnsw.build_batch_source(&batch_hnsw_new_ids, &src)?;
                        }
                    }
                }
            } else {
                for id in batch_hnsw_new_ids {
                    let idx = id as usize;
                    let vec_owned = self.vectors[idx].to_vec();
                    self.hnsw_insert_idx(idx, &vec_owned)?;
                }
            }
        }

        if sealed_tombstones_dirty {
            self.sync_manifest_disk()?;
        }

        if will_auto_flush {
            self.flush_memtable_to_segment()?;
        }

        Ok(self.count())
    }

    /// Idempotent batch upsert.
    pub fn upsert(
        &mut self,
        documents: Vec<NativeDocument>,
        vectors: Vec<Vec<f32>>,
    ) -> Result<usize, SutraError> {
        self.insert(documents, vectors)
    }

    /// Finds active (non-tombstoned, non-expired) document IDs with
    /// `metadata["logical_key"] == logical_key` in the matching `namespace`.
    pub fn find_active_ids_by_logical_key(
        &self,
        namespace: Option<&str>,
        logical_key: &str,
    ) -> Vec<String> {
        let now_s = current_epoch_s() as i64;
        let flt = serde_json::json!({ "logical_key": logical_key });
        let mut ids = Vec::new();
        let mem_expired = self.metadata_index.expired_bitmap(now_s);
        match self.metadata_index.evaluate_filter_checked(Some(&flt)) {
            Some((bm, true)) => {
                for doc_id in bm.iter() {
                    let idx = doc_id as usize;
                    if idx < self.documents.len()
                        && (idx >= self.tombstones.len() || !self.tombstones[idx])
                        && !mem_expired.contains(doc_id)
                        && self.documents.namespace_at(idx) == namespace
                    {
                        if let Some(id) = self.documents.id_at(idx) {
                            ids.push(id.to_string());
                        }
                    }
                }
            }
            Some((bm, false)) => {
                for doc_id in bm.iter() {
                    let idx = doc_id as usize;
                    if idx >= self.documents.len()
                        || (idx < self.tombstones.len() && self.tombstones[idx])
                        || mem_expired.contains(doc_id)
                        || self.documents.namespace_at(idx) != namespace
                    {
                        continue;
                    }
                    if let Some(doc) = self.documents.get(idx) {
                        if doc.metadata.get("logical_key").and_then(|v| v.as_str())
                            == Some(logical_key)
                        {
                            ids.push(doc.id.clone());
                        }
                    }
                }
            }
            None => {
                for idx in 0..self.documents.len() {
                    if (idx < self.tombstones.len() && self.tombstones[idx])
                        || mem_expired.contains(idx as u32)
                        || self.documents.namespace_at(idx) != namespace
                    {
                        continue;
                    }
                    if let Some(doc) = self.documents.get(idx) {
                        if doc.metadata.get("logical_key").and_then(|v| v.as_str())
                            == Some(logical_key)
                        {
                            ids.push(doc.id.clone());
                        }
                    }
                }
            }
        }
        let guard = self.sealed.read().unwrap_or_else(|poisoned| poisoned.into_inner());
        for seg in guard.iter() {
            let seg_expired = seg.metadata_index.expired_bitmap(now_s);
            match seg.metadata_index.evaluate_filter_checked(Some(&flt)) {
                Some((bm, true)) => {
                    for doc_id in bm.iter() {
                        let idx = doc_id as usize;
                        if idx < seg.doc_count
                            && !seg.is_tombstoned(idx)
                            && !seg_expired.contains(doc_id)
                            && seg.namespaces.get(&idx).map(|s| s.as_str()) == namespace
                        {
                            if let Ok(Some(doc)) = seg.get_document_raw(idx) {
                                ids.push(doc.id);
                            }
                        }
                    }
                }
                Some((bm, false)) => {
                    for doc_id in bm.iter() {
                        let idx = doc_id as usize;
                        if idx < seg.doc_count
                            && !seg.is_tombstoned(idx)
                            && !seg_expired.contains(doc_id)
                            && seg.namespaces.get(&idx).map(|s| s.as_str()) == namespace
                        {
                            if let Ok(Some(doc)) = seg.get_document_raw(idx) {
                                if doc.metadata.get("logical_key").and_then(|v| v.as_str())
                                    == Some(logical_key)
                                {
                                    ids.push(doc.id);
                                }
                            }
                        }
                    }
                }
                None => {
                    for idx in 0..seg.doc_count {
                        if seg.is_tombstoned(idx)
                            || seg_expired.contains(idx as u32)
                            || seg.namespaces.get(&idx).map(|s| s.as_str()) != namespace
                        {
                            continue;
                        }
                        if let Ok(Some(doc)) = seg.get_document_raw(idx) {
                            if doc.metadata.get("logical_key").and_then(|v| v.as_str())
                                == Some(logical_key)
                            {
                                ids.push(doc.id);
                            }
                        }
                    }
                }
            }
        }
        ids.sort();
        ids.dedup();
        ids
    }

    fn prepare_upsert_options(
        &self,
        documents: &mut [NativeDocument],
        options: &[UpsertDocMeta],
    ) -> Result<Vec<String>, SutraError> {
        if options.is_empty() {
            return Ok(Vec::new());
        }
        if options.len() != documents.len() {
            return Err(SutraError::InvalidQuery(format!(
                "Upsert options length ({}) must match documents length ({})",
                options.len(),
                documents.len()
            )));
        }

        let now_s = current_epoch_s();
        let mut incoming_ids: HashSet<String> = HashSet::with_capacity(documents.len());
        let mut latest_by_lk: HashMap<(Option<String>, String), String> = HashMap::new();
        let mut intra_batch_superseded: Vec<String> = Vec::new();
        let mut parsed_lks: Vec<Option<String>> = Vec::with_capacity(documents.len());

        for (doc, opt) in documents.iter_mut().zip(options.iter()) {
            if let Some(ref sup) = opt.supersedes_id {
                if sup.trim().is_empty() {
                    return Err(SutraError::InvalidQuery(
                        "'supersedes_id' must not be empty".into(),
                    ));
                }
            }
            let lk_clean = if let Some(ref lk) = opt.logical_key {
                let t = lk.trim();
                if t.is_empty() {
                    return Err(SutraError::InvalidQuery(
                        "'logical_key' must not be empty".into(),
                    ));
                }
                Some(t.to_string())
            } else {
                None
            };

            if opt.ttl_secs.is_some() || lk_clean.is_some() {
                if doc.metadata.is_null() {
                    doc.metadata = Value::Object(serde_json::Map::new());
                }
                let map = doc.metadata.as_object_mut().ok_or_else(|| {
                    SutraError::InvalidQuery(
                        "Document metadata must be a JSON object when using ttl_secs or logical_key"
                            .into(),
                    )
                })?;
                if let Some(ttl) = opt.ttl_secs {
                    // Clamp into signed i64 epoch range so query/compaction expiry checks (`as i64`) never miss huge TTLs.
                    let clamped_expires_at = now_s.saturating_add(ttl).min(i64::MAX as u64);
                    map.insert(
                        "expires_at".to_string(),
                        serde_json::json!(clamped_expires_at),
                    );
                }
                if let Some(ref lk) = lk_clean {
                    map.insert("logical_key".to_string(), Value::String(lk.clone()));
                }
            }

            incoming_ids.insert(doc.id.clone());
            if let Some(ref lk) = lk_clean {
                let key = (doc.namespace.clone(), lk.clone());
                if let Some(prev_id) = latest_by_lk.insert(key, doc.id.clone()) {
                    intra_batch_superseded.push(prev_id);
                }
            }
            parsed_lks.push(lk_clean);
        }

        let final_lk_winners: HashSet<String> = latest_by_lk.into_values().collect();
        let mut retire_set: HashSet<String> = HashSet::new();

        for (doc, (opt, lk_opt)) in documents
            .iter()
            .zip(options.iter().zip(parsed_lks.iter()))
        {
            if let Some(ref sup) = opt.supersedes_id {
                if !incoming_ids.contains(sup) {
                    retire_set.insert(sup.clone());
                }
            }
            if let Some(ref lk) = lk_opt {
                for old_id in self.find_active_ids_by_logical_key(doc.namespace.as_deref(), lk) {
                    if !incoming_ids.contains(&old_id) {
                        retire_set.insert(old_id);
                    }
                }
            }
        }
        for id in intra_batch_superseded {
            if !final_lk_winners.contains(&id) {
                retire_set.insert(id);
            }
        }

        let mut retire_ids: Vec<String> = retire_set.into_iter().collect();
        retire_ids.sort();
        Ok(retire_ids)
    }

    /// Upserts documents with optional TTL (`ttl_secs`) and superseding (`supersedes_id` / `logical_key`).
    /// Inserts the new versions first and then tombstones retired IDs; this is insert-then-tombstone
    /// rather than a single cross-step atomic transaction.
    pub fn upsert_with_options(
        &mut self,
        mut documents: Vec<NativeDocument>,
        vectors: Vec<Vec<f32>>,
        options: &[UpsertDocMeta],
    ) -> Result<usize, SutraError> {
        let retire_ids = self.prepare_upsert_options(&mut documents, options)?;
        let inserted = self.insert(documents, vectors)?;
        if !retire_ids.is_empty() {
            let _ = self.delete_internal(&retire_ids, true)?;
        }
        Ok(inserted)
    }

    /// Contiguous row-major flat variant of `upsert_with_options`.
    pub fn upsert_flat_with_options(
        &mut self,
        mut documents: Vec<NativeDocument>,
        flat_vectors: Vec<f32>,
        options: &[UpsertDocMeta],
    ) -> Result<usize, SutraError> {
        let retire_ids = self.prepare_upsert_options(&mut documents, options)?;
        let inserted = self.insert_flat(documents, flat_vectors)?;
        if !retire_ids.is_empty() {
            let _ = self.delete_internal(&retire_ids, true)?;
        }
        Ok(inserted)
    }

    /// Tombstones all active documents whose `metadata["expires_at"] <= now_epoch_s`.
    pub fn expire_stale_documents(&mut self) -> Result<usize, SutraError> {
        let now_s = current_epoch_s() as i64;
        let mut expired_ids: Vec<String> = Vec::new();
        let mem_expired = self.metadata_index.expired_bitmap(now_s);
        if !mem_expired.is_empty() {
            for doc_id in mem_expired.iter() {
                let idx = doc_id as usize;
                if idx < self.documents.len()
                    && (idx >= self.tombstones.len() || !self.tombstones[idx])
                {
                    if let Some(id) = self.documents.id_at(idx) {
                        expired_ids.push(id.to_string());
                    }
                }
            }
        }
        if let Ok(guard) = self.sealed.read() {
            for seg in guard.iter() {
                for local_idx in seg.collect_expired_local_indices(now_s) {
                    if let Ok(Some(doc)) = seg.get_document_raw(local_idx) {
                        expired_ids.push(doc.id);
                    }
                }
            }
        }
        if expired_ids.is_empty() {
            return Ok(0);
        }
        expired_ids.sort();
        expired_ids.dedup();
        self.delete_internal(&expired_ids, true)
    }

    /// In-place partial metadata patch without reallocating or modifying dense vectors.
    pub fn update_metadata(
        &mut self,
        doc_id: &str,
        new_metadata: Value,
    ) -> Result<bool, SutraError> {
        if let Some(DocLocation::Sealed { segment_id, local_idx }) =
            self.doc_locator.get(doc_id).copied()
        {
            let loaded = {
                let guard = self.sealed.read().map_err(|_| {
                    SutraError::InvalidQuery("Sealed segments lock poisoned".into())
                })?;
                if let Some(seg) = guard.iter().find(|s| s.segment_id == segment_id) {
                    if seg.is_tombstoned(local_idx) {
                        None
                    } else {
                        let old_doc = seg.get_document_raw(local_idx)?;
                        let old_vec = seg.get_vector(local_idx).map(|v| v.into_owned());
                        old_doc.zip(old_vec)
                    }
                } else {
                    None
                }
            };
            let Some((mut doc, vec)) = loaded else {
                return Ok(false);
            };
            doc.metadata = new_metadata.clone();
            // Persist full promoted payload to WAL BEFORE tombstoning sealed slot so crash replay recovers 100%
            if let Some(ref mut wal) = self.wal {
                let bin_doc = BinaryWalDoc {
                    id: &doc.id,
                    namespace: doc.namespace.as_deref(),
                    text: &doc.text,
                    metadata: &doc.metadata,
                    sparse_vector: doc.sparse_vector.as_ref(),
                    colbert_tokens: doc.colbert_tokens.as_deref(),
                    vector: &vec,
                };
                let lsn = wal.append_binary_lsn("update", &[bin_doc])?;
                self.current_lsn = self.current_lsn.max(lsn);
                if self.memtable_min_lsn == 0 {
                    self.memtable_min_lsn = lsn;
                }
            }
            self.insert_internal(vec![doc], vec![vec], false)?;
            self.sync_manifest_disk()?;
            return Ok(true);
        }

        let idx = match self.id_to_index.get(doc_id) {
            Some(&i) => i,
            None => return Ok(false),
        };

        if idx < self.tombstones.len() && self.tombstones[idx] {
            return Ok(false);
        }

        if let Some(ref mut wal) = self.wal {
            let record = WalRecord {
                op: "update".to_string(),
                docs: vec![serde_json::json!({
                    "id": doc_id,
                    "metadata": new_metadata
                })],
                ids: Vec::new(),
            };
            let lsn = wal.append_lsn(&record)?;
            self.current_lsn = self.current_lsn.max(lsn);
            if self.memtable_min_lsn == 0 {
                self.memtable_min_lsn = lsn;
            }
        }
        self.maybe_rotate_wal_on_size()?;

        if let Some(target) = self.documents.get_mut_or_load(idx)? {
            target.metadata = new_metadata.clone();
            self.metadata_index.remove_document(idx as u32);
            self.metadata_index.index_document(idx as u32, &new_metadata);
        }

        Ok(true)
    }

    pub fn delete(&mut self, ids: &[String]) -> Result<usize, SutraError> {
        self.delete_internal(ids, true)
    }

    fn delete_internal(&mut self, ids: &[String], log_to_wal: bool) -> Result<usize, SutraError> {
        let mut sealed_targets: Vec<(String, u64, usize)> = Vec::new();
        let mut mem_targets: Vec<(String, usize)> = Vec::new();
        let mut seen_targets: HashSet<&str> = HashSet::new();

        {
            let sealed_guard = self.sealed.read().map_err(|_| {
                SutraError::InvalidQuery("Sealed segments lock poisoned".into())
            })?;
            for id in ids {
                if !seen_targets.insert(id.as_str()) {
                    continue;
                }
                if let Some(DocLocation::Sealed { segment_id, local_idx }) =
                    self.doc_locator.get(id).copied()
                {
                    if let Some(seg) = sealed_guard.iter().find(|s| s.segment_id == segment_id) {
                        if !seg.is_tombstoned(local_idx) {
                            sealed_targets.push((id.clone(), segment_id, local_idx));
                        }
                    }
                    continue;
                }
                if let Some(&idx) = self.id_to_index.get(id) {
                    if idx < self.tombstones.len() && !self.tombstones[idx] {
                        mem_targets.push((id.clone(), idx));
                    }
                }
            }
        }

        if sealed_targets.is_empty() && mem_targets.is_empty() {
            return Ok(0);
        }

        let mut deleted_ids: Vec<String> =
            Vec::with_capacity(sealed_targets.len() + mem_targets.len());
        for (id, _, _) in &sealed_targets {
            deleted_ids.push(id.clone());
        }
        for (id, _) in &mem_targets {
            deleted_ids.push(id.clone());
        }

        if log_to_wal && !deleted_ids.is_empty() {
            if let Some(ref mut wal) = self.wal {
                let lsn = wal.append_lsn(&WalRecord {
                    op: "delete".to_string(),
                    docs: Vec::new(),
                    ids: deleted_ids,
                })?;
                self.current_lsn = self.current_lsn.max(lsn);
                if self.memtable_min_lsn == 0 {
                    self.memtable_min_lsn = lsn;
                }
            }
            self.maybe_rotate_wal_on_size()?;
        }

        let mut deleted_count = 0usize;
        let mut sealed_tombstones_dirty = false;
        if !sealed_targets.is_empty() {
            let mut by_seg: HashMap<u64, Vec<usize>> = HashMap::new();
            for (id, seg_id, local_idx) in sealed_targets {
                by_seg.entry(seg_id).or_default().push(local_idx);
                self.doc_locator.remove(&id);
            }
            let guard = self.sealed.read().map_err(|_| {
                SutraError::InvalidQuery("Sealed segments lock poisoned".into())
            })?;
            for (seg_id, local_idxs) in by_seg {
                if let Some(seg) = guard.iter().find(|s| s.segment_id == seg_id) {
                    let marked = seg.mark_tombstones_batch(&local_idxs)?;
                    if marked > 0 {
                        deleted_count += marked;
                        sealed_tombstones_dirty = true;
                    }
                }
            }
        }

        for (id, idx) in mem_targets {
            if idx < self.tombstones.len() && !self.tombstones[idx] {
                self.tombstones[idx] = true;
                self.memtable_tombstone_count += 1;
                deleted_count += 1;

                self.metadata_index.remove_document(idx as u32);
                self.sparse_index.remove_document(idx as u32);
                self.colbert_index.remove_document(idx as u32);
                if let Some(old_doc) = self.documents.get(idx) {
                    self.bm25.remove_document(idx as u32, &old_doc.text);
                }

                if let Some(ref mut hnsw) = self.hnsw {
                    hnsw.delete_node_id(idx as u32);
                }
            }
            self.id_to_index.remove(&id);
            self.doc_locator.remove(&id);
        }

        if sealed_tombstones_dirty {
            self.sync_manifest_disk()?;
        }

        Ok(deleted_count)
    }

    pub fn count(&self) -> usize {
        let now_s = current_epoch_s() as i64;
        let mem_active = self.memtable_active_count();
        let mem_expired = {
            let bm = self.metadata_index.expired_bitmap(now_s);
            if bm.is_empty() {
                0
            } else {
                bm.iter()
                    .filter(|&doc_id| {
                        let idx = doc_id as usize;
                        idx < self.documents.len()
                            && (idx >= self.tombstones.len() || !self.tombstones[idx])
                    })
                    .count()
            }
        };
        let sealed_active: usize = self
            .sealed
            .read()
            .map(|guard| {
                guard
                    .iter()
                    .map(|s| s.active_count().saturating_sub(s.expired_active_count(now_s)))
                    .sum()
            })
            .unwrap_or(0);
        mem_active
            .saturating_sub(mem_expired)
            .saturating_add(sealed_active)
    }

    pub fn build_hnsw(&mut self, config: Option<HNSWConfig>) -> Result<(), SutraError> {
        self.build_hnsw_with_quantization(config, HnswQuantization::Fp32)
    }

    /// Builds an HNSW graph using either `Fp32`, `Sq8` (4x quantized SIMD), or `Bq` (32x 1-bit POPCNT)
    /// scoring in RAM. When disk-backed FP32 `mmap` is active, quantized modes keep FP32 evicted
    /// from heap RAM and fetch only `rerank_k` candidates on demand during queries.
    pub fn build_hnsw_with_quantization(
        &mut self,
        config: Option<HNSWConfig>,
        quantization: HnswQuantization,
    ) -> Result<(), SutraError> {
        if quantization == HnswQuantization::Bq && self.metric == Metric::Euclidean {
            return Err(SutraError::InvalidQuery(
                "BQ quantized HNSW is not supported for Euclidean metric".into(),
            ));
        }

        let cfg = config.unwrap_or_default();
        self.last_hnsw_config = Some(cfg.clone());
        self.last_hnsw_quantization = quantization;
        let is_cosine = self.metric == Metric::Cosine;

        let active_ids: Vec<u32> = (0..self.documents.len())
            .filter(|&i| i >= self.tombstones.len() || !self.tombstones[i])
            .map(|i| i as u32)
            .collect();

        let mut index = HNSWIndex::new_with_quantization(cfg, quantization);
        match quantization {
            HnswQuantization::Fp32 => {
                self.ensure_vectors_accessible()?;
                if !active_ids.is_empty() {
                    index.build_batch(&active_ids, &self.vectors, self.metric, is_cosine)?;
                }
            }
            HnswQuantization::Sq8 => {
                let doc_len = self.documents.len();
                if self.sq8_vectors.len() != doc_len || self.sq8_vectors.dim != self.dimension {
                    if !self.vectors_evicted {
                        self.sq8_vectors = SQ8Arena::from_store(&self.vectors, self.dimension);
                    } else {
                        let mut arena = SQ8Arena::new(self.dimension);
                        arena.reserve(doc_len);
                        for i in 0..doc_len {
                            if let Some(v) = self.get_vector(i) {
                                arena.push_vec(v.as_ref());
                            } else {
                                return Err(SutraError::InvalidHeader(format!(
                                    "Missing vector at slot {} while building SQ8-HNSW",
                                    i
                                )));
                            }
                        }
                        self.sq8_vectors = arena;
                    }
                }
                if !active_ids.is_empty() {
                    let src = Sq8HnswSource {
                        arena: &self.sq8_vectors,
                        metric: self.metric,
                    };
                    index.build_batch_source(&active_ids, &src)?;
                }
            }
            HnswQuantization::Bq => {
                if !self.use_bq || self.bq_vectors.len() != self.documents.len() {
                    self.use_bq = false;
                    self.enable_bq();
                }
                if !active_ids.is_empty() {
                    let src = BqHnswSource {
                        arena: &self.bq_vectors,
                        centroid: self.bq_centroid.as_deref(),
                        metric: self.metric,
                    };
                    index.build_batch_source(&active_ids, &src)?;
                }
            }
        }

        self.hnsw = Some(index);
        self.dirty_index = false;
        self.maybe_evict_fp32_arena();
        Ok(())
    }

    pub fn build_ivf(&mut self, config: Option<IVFConfig>) -> Result<(), SutraError> {
        self.ensure_vectors_accessible()?;
        let active_count = self.count();
        if active_count == 0 {
            return Err(SutraError::IndexNotTrained("Cannot build index on empty collection".into()));
        }

        let cfg = config.unwrap_or_else(|| IVFConfig {
            n_lists: auto_n_lists(active_count),
            nprobe: 16,
            kmeans_iters: 25,
            seed: 42,
        });

        let mut index = IVFIndex::with_metric(cfg, self.metric);
        let mut active_flat = VectorArena::new(self.dimension);
        active_flat.data.reserve(active_count * self.dimension);
        for (i, v) in self.vectors.iter().enumerate() {
            if i >= self.tombstones.len() || !self.tombstones[i] {
                active_flat.push_slice(v);
            }
        }

        index.train_store(&active_flat, self.dimension)?;

        for (i, v) in self.vectors.iter().enumerate() {
            if i < self.tombstones.len() && self.tombstones[i] {
                continue;
            }
            index.add(i as u32, v)?;
        }

        self.ivf = Some(index);
        self.dirty_index = false;
        Ok(())
    }

    /// Computes per-dimension mean over active vectors without requiring full RAM arena residency.
    fn compute_bq_centroid(&self) -> Option<Vec<f32>> {
        let active_count = self.count();
        if active_count == 0 || self.dimension == 0 {
            return None;
        }
        let mut mean = vec![0.0f64; self.dimension];
        for i in 0..self.documents.len() {
            if i < self.tombstones.len() && self.tombstones[i] {
                continue;
            }
            if let Some(vec) = self.get_vector(i) {
                for (m, &val) in mean.iter_mut().zip(vec.iter()) {
                    *m += val as f64;
                }
            }
        }
        let inv = 1.0 / active_count as f64;
        Some(mean.into_iter().map(|s| (s * inv) as f32).collect())
    }

    pub fn enable_sq8(&mut self) {
        if !self.use_sq8 {
            if !self.vectors_evicted {
                self.sq8_vectors = SQ8Arena::from_store(&self.vectors, self.dimension);
            } else {
                let mut arena = SQ8Arena::new(self.dimension);
                arena.reserve(self.documents.len());
                for i in 0..self.documents.len() {
                    if let Some(v) = self.get_vector(i) {
                        arena.push_vec(&v);
                    }
                }
                self.sq8_vectors = arena;
            }
            self.use_sq8 = true;
            self.maybe_evict_fp32_arena();
        }
    }

    /// Enables 1-bit Binary Quantization (BQ) centered at the corpus per-dimension mean.
    /// Note: Sign-bit BQ approximates angular/cosine similarity and is automatically bypassed
    /// in favor of SQ8/exact scoring when the collection metric is `Metric::Euclidean`.
    pub fn enable_bq(&mut self) {
        if !self.use_bq {
            let centroid = self.compute_bq_centroid();
            if !self.vectors_evicted {
                self.bq_vectors = BQArena::from_store(
                    &self.vectors,
                    self.dimension,
                    centroid.as_deref(),
                );
            } else {
                let mut arena = BQArena::new(self.dimension);
                for i in 0..self.documents.len() {
                    if let Some(v) = self.get_vector(i) {
                        arena.push_vec(&v, centroid.as_deref());
                    }
                }
                self.bq_vectors = arena;
            }
            self.bq_centroid = centroid;
            self.use_bq = true;
            self.maybe_evict_fp32_arena();
        }
    }

    pub fn train_pq(&mut self, m: Option<usize>, max_train_samples: Option<usize>) -> Result<(), SutraError> {
        let active_count = self.count();
        if active_count == 0 {
            return Err(SutraError::IndexNotTrained("Cannot train PQ on empty collection".into()));
        }

        let m_val = m.unwrap_or_else(|| PQCodebook::suggest_m(self.dimension));
        let k_target = 256.min(active_count);
        let sample_cap = max_train_samples.unwrap_or_else(|| 256usize.saturating_mul(k_target));
        let sample_n = active_count.min(sample_cap).max(1);

        let mut train_flat = Vec::with_capacity(sample_n * self.dimension);
        for i in 0..self.documents.len() {
            if i >= self.tombstones.len() || !self.tombstones[i] {
                if let Some(v) = self.get_vector(i) {
                    train_flat.extend_from_slice(&v);
                    if train_flat.len() >= sample_n * self.dimension {
                        break;
                    }
                }
            }
        }
        let actual_train_n = train_flat.len() / self.dimension.max(1);

        let cfg = PQConfig {
            m: m_val,
            k: 256.min(actual_train_n),
            kmeans_iters: 20,
            seed: 42,
        };

        let codebook = PQCodebook::train_flat(&train_flat, actual_train_n, self.dimension, cfg)?;
        let codes = if !self.vectors_evicted && !self.vectors.has_mmap_backing() {
            codebook.try_encode_flat(&self.vectors.data, self.documents.len())?
        } else {
            let mut buf = vec![0u8; self.documents.len() * codebook.m];
            for i in 0..self.documents.len() {
                if let Some(v) = self.get_vector(i) {
                    codebook.try_encode_into(&v, &mut buf[i * codebook.m..(i + 1) * codebook.m])?;
                }
            }
            buf
        };
        self.pq_vectors = PQArena {
            codes,
            m: codebook.m,
        };
        self.pq_codebook = Some(codebook);
        self.use_pq = true;
        self.maybe_evict_fp32_arena();
        Ok(())
    }

    pub fn enable_pq(&mut self) -> Result<(), SutraError> {
        if !self.use_pq {
            if let Some(ref cb) = self.pq_codebook {
                let codes = if !self.vectors_evicted && !self.vectors.has_mmap_backing() {
                    cb.try_encode_flat(&self.vectors.data, self.documents.len())?
                } else {
                    let mut buf = vec![0u8; self.documents.len() * cb.m];
                    for i in 0..self.documents.len() {
                        if let Some(v) = self.get_vector(i) {
                            cb.try_encode_into(&v, &mut buf[i * cb.m..(i + 1) * cb.m])?;
                        }
                    }
                    buf
                };
                self.pq_vectors = PQArena { codes, m: cb.m };
                self.use_pq = true;
                self.maybe_evict_fp32_arena();
            } else {
                self.train_pq(None, None)?;
            }
        }
        Ok(())
    }

    fn build_search_result(
        &self,
        idx: usize,
        score: f32,
        dense_score: Option<f32>,
        bm25_score: Option<f32>,
        sparse_score: Option<f32>,
        colbert_score: Option<f32>,
    ) -> Result<NativeSearchResult, SutraError> {
        let doc = self.documents.get(idx).ok_or_else(|| {
            SutraError::InvalidHeader(format!("Document payload missing at index {}", idx))
        })?;
        Ok(NativeSearchResult {
            id: doc.id.clone(),
            score,
            text: doc.text.clone(),
            metadata: doc.metadata.clone(),
            dense_score,
            bm25_score,
            sparse_score,
            colbert_score,
            namespace: doc.namespace.clone(),
        })
    }

    #[inline]
    pub fn resolve_use_ann(&self, use_ann: Option<bool>) -> bool {
        if let Some(explicit) = use_ann {
            return explicit;
        }
        let mem_hnsw = !self.dirty_index
            && self.hnsw.as_ref().is_some_and(|h| {
                !self.vectors_evicted || h.quantization != HnswQuantization::Fp32
            });
        let mem_ivf = !self.dirty_index
            && !self.vectors_evicted
            && self.ivf.as_ref().is_some_and(|iv| iv.is_trained);
        if mem_hnsw || mem_ivf {
            return true;
        }
        self.sealed
            .read()
            .map(|guard| {
                guard.iter().any(|seg| {
                    !seg.dirty_index
                        && (seg.hnsw.as_ref().is_some_and(|h| {
                            !seg.vectors_evicted || h.quantization != HnswQuantization::Fp32
                        }) || (!seg.vectors_evicted
                            && seg.ivf.as_ref().is_some_and(|iv| iv.is_trained)))
                })
            })
            .unwrap_or(false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn query_with_options(
        &self,
        vector: Option<&[f32]>,
        text: Option<&str>,
        sparse_vector: Option<&crate::sparse::SparseVector>,
        colbert_tokens: Option<&[Vec<f32>]>,
        namespace: Option<&str>,
        filter: Option<&Value>,
        top_k: usize,
        hybrid: bool,
        alpha: Option<f32>,
        rrf_constant: usize,
        dense_weight: f32,
        bm25_weight: f32,
        sparse_weight: f32,
        colbert_weight: f32,
        use_ann: Option<bool>,
        rerank_k: Option<usize>,
    ) -> Result<Vec<NativeSearchResult>, SutraError> {
        self.query_with_options_and_decay(
            vector,
            text,
            sparse_vector,
            colbert_tokens,
            namespace,
            filter,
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
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn query_with_options_and_decay(
        &self,
        vector: Option<&[f32]>,
        text: Option<&str>,
        sparse_vector: Option<&crate::sparse::SparseVector>,
        colbert_tokens: Option<&[Vec<f32>]>,
        namespace: Option<&str>,
        filter: Option<&Value>,
        top_k: usize,
        hybrid: bool,
        alpha: Option<f32>,
        rrf_constant: usize,
        dense_weight: f32,
        bm25_weight: f32,
        sparse_weight: f32,
        colbert_weight: f32,
        use_ann: Option<bool>,
        rerank_k: Option<usize>,
        time_decay: Option<&TimeDecayConfig>,
    ) -> Result<Vec<NativeSearchResult>, SutraError> {
        if let Some(td) = time_decay {
            td.validate()?;
        }
        let effective_ann = self.resolve_use_ann(use_ann);
        let fetch_k = if time_decay.is_some() && top_k > 0 {
            top_k.saturating_mul(4).max(200)
        } else {
            top_k
        };
        let mut results = self.query_with_rerank(
            vector,
            text,
            sparse_vector,
            colbert_tokens,
            namespace,
            filter,
            fetch_k,
            hybrid,
            alpha,
            rrf_constant,
            dense_weight,
            bm25_weight,
            sparse_weight,
            colbert_weight,
            effective_ann,
            rerank_k,
        )?;
        if let Some(td) = time_decay {
            let origin = td.resolve_origin_epoch_s();
            for r in &mut results {
                r.score = td.blend_score(r.score, &r.metadata, origin);
            }
            results.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| a.id.cmp(&b.id))
            });
            results.truncate(top_k);
        }
        Ok(results)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn query(
        &self,
        vector: Option<&[f32]>,
        text: Option<&str>,
        sparse_vector: Option<&crate::sparse::SparseVector>,
        colbert_tokens: Option<&[Vec<f32>]>,
        namespace: Option<&str>,
        filter: Option<&Value>,
        top_k: usize,
        hybrid: bool,
        alpha: Option<f32>,
        rrf_constant: usize,
        dense_weight: f32,
        bm25_weight: f32,
        sparse_weight: f32,
        colbert_weight: f32,
        use_ann: bool,
    ) -> Result<Vec<NativeSearchResult>, SutraError> {
        self.query_with_rerank(
            vector,
            text,
            sparse_vector,
            colbert_tokens,
            namespace,
            filter,
            top_k,
            hybrid,
            alpha,
            rrf_constant,
            dense_weight,
            bm25_weight,
            sparse_weight,
            colbert_weight,
            use_ann,
            None,
        )
    }

    /// Executes search with optional Stage-1 `rerank_k` over-fetch for Quantized HNSW + Mmap reranking.
    #[allow(clippy::too_many_arguments)]
    pub fn query_with_rerank(
        &self,
        vector: Option<&[f32]>,
        text: Option<&str>,
        sparse_vector: Option<&crate::sparse::SparseVector>,
        colbert_tokens: Option<&[Vec<f32>]>,
        namespace: Option<&str>,
        filter: Option<&Value>,
        top_k: usize,
        hybrid: bool,
        alpha: Option<f32>,
        rrf_constant: usize,
        dense_weight: f32,
        bm25_weight: f32,
        sparse_weight: f32,
        colbert_weight: f32,
        use_ann: bool,
        rerank_k: Option<usize>,
    ) -> Result<Vec<NativeSearchResult>, SutraError> {
        self.query_with_rerank_and_idf(
            vector,
            text,
            sparse_vector,
            colbert_tokens,
            namespace,
            filter,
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
            None,
            None,
        )
    }

    /// Collects active `doc_count`, `total_length`, and query term document frequencies
    /// across both the active memtable and all sealed LSM segments for Phase-1 global BM25.
    pub fn collect_bm25_term_stats(&self, query: &str) -> (u64, u64, HashMap<String, u64>) {
        let (mut total_docs, mut total_len, mut total_dfs) = self.bm25.collect_term_stats(query);
        if let Ok(guard) = self.sealed.read() {
            for seg in guard.iter() {
                let (d, l, dfs) = seg.bm25.collect_term_stats(query);
                total_docs = total_docs.saturating_add(d);
                total_len = total_len.saturating_add(l);
                for (t, df) in dfs {
                    *total_dfs.entry(t).or_insert(0) += df;
                }
            }
        }
        (total_docs, total_len, total_dfs)
    }

    /// Executes search with optional cluster-wide BM25 IDF and avg_doc_length overrides.
    #[allow(clippy::too_many_arguments)]
    pub fn query_with_rerank_and_idf(
        &self,
        vector: Option<&[f32]>,
        text: Option<&str>,
        sparse_vector: Option<&crate::sparse::SparseVector>,
        colbert_tokens: Option<&[Vec<f32>]>,
        namespace: Option<&str>,
        filter: Option<&Value>,
        top_k: usize,
        hybrid: bool,
        alpha: Option<f32>,
        rrf_constant: usize,
        dense_weight: f32,
        bm25_weight: f32,
        sparse_weight: f32,
        colbert_weight: f32,
        use_ann: bool,
        rerank_k: Option<usize>,
        idf_overrides: Option<&HashMap<String, f32>>,
        avg_dl_override: Option<f32>,
    ) -> Result<Vec<NativeSearchResult>, SutraError> {
        if let Some(q_vec) = vector {
            if q_vec.len() != self.dimension {
                return Err(SutraError::DimensionMismatch {
                    expected: self.dimension,
                    got: q_vec.len(),
                });
            }
            if q_vec.iter().any(|x| !x.is_finite()) {
                return Err(SutraError::InvalidQuery(
                    "Query vector contains non-finite value (NaN or Inf)".into(),
                ));
            }
        }
        if let Some(sv) = sparse_vector {
            if sv.indices.len() != sv.values.len() {
                return Err(SutraError::DimensionMismatch {
                    expected: sv.indices.len(),
                    got: sv.values.len(),
                });
            }
            if sv.values.iter().any(|x| !x.is_finite()) {
                return Err(SutraError::InvalidQuery(
                    "Query sparse vector contains non-finite value (NaN or Inf)".into(),
                ));
            }
        }
        if let Some(ct) = colbert_tokens {
            for tok in ct {
                if tok.len() != self.dimension {
                    return Err(SutraError::DimensionMismatch {
                        expected: self.dimension,
                        got: tok.len(),
                    });
                }
                if tok.iter().any(|x| !x.is_finite()) {
                    return Err(SutraError::InvalidQuery(
                        "Query ColBERT token contains non-finite value (NaN or Inf)".into(),
                    ));
                }
            }
        }

        if let Some(a) = alpha {
            if !a.is_finite() || !(0.0..=1.0).contains(&a) {
                return Err(SutraError::InvalidQuery(
                    "alpha must be a finite float between 0.0 and 1.0".into(),
                ));
            }
        }
        if !dense_weight.is_finite()
            || !bm25_weight.is_finite()
            || !sparse_weight.is_finite()
            || !colbert_weight.is_finite()
            || dense_weight < 0.0
            || bm25_weight < 0.0
            || sparse_weight < 0.0
            || colbert_weight < 0.0
        {
            return Err(SutraError::InvalidQuery(
                "Fusion weights must be finite numbers >= 0.0".into(),
            ));
        }

        FilterEngine::validate(filter)?;

        if top_k == 0 {
            return Ok(Vec::new());
        }

        if self.has_sealed_segments() {
            return self.query_across_segments(
                vector,
                text,
                sparse_vector,
                colbert_tokens,
                namespace,
                filter,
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
                idf_overrides,
                avg_dl_override,
            );
        }

        let n = self.documents.len();
        if n == 0 {
            return Ok(Vec::new());
        }

        let has_vector = vector.is_some();
        let has_text = text.map(|t| !t.trim().is_empty()).unwrap_or(false);
        let has_sparse = sparse_vector.map(|sv| !sv.is_empty()).unwrap_or(false);
        let has_colbert = colbert_tokens.map(|ct| !ct.is_empty()).unwrap_or(false);
        let is_cosine = self.metric == Metric::Cosine;

        // 1. Sub-microsecond SecondaryMetadataIndex lookup BEFORE any O(N) mask allocation
        let expired_bm = self.metadata_index.expired_bitmap(current_epoch_s() as i64);
        let eval_res = self
            .metadata_index
            .evaluate_filter_checked(filter)
            .map(|(mut bm, exact)| {
                if !expired_bm.is_empty() {
                    bm -= &expired_bm;
                }
                (bm, exact)
            });
        let active_total = if expired_bm.is_empty() {
            self.count().max(1)
        } else {
            let mut dead = expired_bm.clone();
            for (i, &t) in self.tombstones.iter().enumerate() {
                if t {
                    dead.insert(i as u32);
                }
            }
            self.documents.len().saturating_sub(dead.len() as usize).max(1)
        };
        let has_complex = filter.is_some_and(crate::filter::has_complex_operators);
        let has_mem_tombstones = self.memtable_tombstone_count > 0;
        let exact_live_bm: Option<RoaringBitmap> = if !has_complex && namespace.is_none() {
            match eval_res {
                Some((ref bm, true)) => {
                    let mut b = bm.clone();
                    if has_mem_tombstones {
                        for (i, &t) in self.tombstones.iter().enumerate() {
                            if t {
                                b.remove(i as u32);
                            }
                        }
                    }
                    Some(b)
                }
                _ => None,
            }
        } else {
            None
        };
        let tight_cutoff = self.vectors_evicted
            || (self.use_bq && self.metric != Metric::Euclidean)
            || self.use_sq8
            || self.use_pq;

        if let Some(q_vec) = vector {
            if !has_text && !has_sparse && !has_colbert && !has_complex {
                let live_cow: Option<Cow<'_, RoaringBitmap>> = if let Some(ref bm) = exact_live_bm {
                    Some(Cow::Borrowed(bm))
                } else if let Some((ref bitmap, true)) = eval_res {
                    let mut b = bitmap.clone();
                    if has_mem_tombstones {
                        for (i, &t) in self.tombstones.iter().enumerate() {
                            if t {
                                b.remove(i as u32);
                            }
                        }
                    }
                    Some(Cow::Owned(b))
                } else {
                    None
                };

                if let Some(live_bm) = live_cow {
                    let bm_count = live_bm.len() as usize;
                    if bm_count == 0 {
                        return Ok(Vec::new());
                    }
                    if should_bypass_ann_for_filter(bm_count, active_total, tight_cutoff, false) {
                        let normalized_q =
                            if is_cosine { normalize_copy(q_vec) } else { q_vec.to_vec() };
                        let scored = if !self.vectors_evicted
                            && self.vectors.len() >= n
                            && !self.use_sq8
                        {
                            let mut indices = Vec::with_capacity(bm_count);
                            for doc_id in live_bm.iter() {
                                let idx = doc_id as usize;
                                if idx >= n {
                                    continue;
                                }
                                if let Some(ns) = namespace {
                                    if self.documents.namespace_at(idx) != Some(ns) {
                                        continue;
                                    }
                                }
                                indices.push(idx);
                            }
                            exact_scan_filtered_indices(
                                &self.vectors,
                                &indices,
                                &normalized_q,
                                self.metric,
                                is_cosine,
                                top_k,
                            )?
                        } else {
                            let q_sum: f32 = if self.use_sq8 && self.vectors_evicted {
                                normalized_q.iter().sum()
                            } else {
                                0.0
                            };
                            let mut tmp: Vec<(usize, f32)> = Vec::with_capacity(bm_count);
                            for doc_id in live_bm.iter() {
                                let idx = doc_id as usize;
                                if idx >= n {
                                    continue;
                                }
                                if let Some(ns) = namespace {
                                    if self.documents.namespace_at(idx) != Some(ns) {
                                        continue;
                                    }
                                }
                                let score = if !self.vectors_evicted {
                                    compute_vector_score(
                                        &normalized_q,
                                        &self.vectors[idx],
                                        self.metric,
                                        is_cosine,
                                    )?
                                } else if let Some(v) = self.get_vector(idx) {
                                    compute_vector_score(
                                        &normalized_q,
                                        v.as_ref(),
                                        self.metric,
                                        is_cosine,
                                    )?
                                } else if self.use_sq8 && idx < self.sq8_vectors.len() {
                                    self.sq8_vectors.try_score_idx(
                                        idx,
                                        &normalized_q,
                                        q_sum,
                                        self.metric,
                                    )?
                                } else {
                                    continue;
                                };
                                if score.is_finite() {
                                    tmp.push((idx, score));
                                }
                            }
                            truncate_and_sort_topk(&mut tmp, top_k);
                            tmp
                        };
                        return scored
                            .into_iter()
                            .map(|(idx, score)| {
                                self.build_search_result(idx, score, Some(score), None, None, None)
                            })
                            .collect();
                    }
                }
            }
        }

        let is_filtered = filter.is_some() || namespace.is_some();
        let hnsw_is_quantized = self
            .hnsw
            .as_ref()
            .is_some_and(|h| h.quantization != HnswQuantization::Fp32);
        let can_use_hnsw = self
            .hnsw
            .as_ref()
            .is_some_and(|h| !self.vectors_evicted || h.quantization != HnswQuantization::Fp32);

        // Fast-path 2: Pure-vector HNSW with exact bitmap (or unfiltered with no tombstones)
        // avoids allocating O(N) boolean masks and dense_scores buffers.
        if let Some(q_vec) = vector {
            if use_ann
                && !has_text
                && !has_sparse
                && !has_colbert
                && !self.dirty_index
                && can_use_hnsw
                && (exact_live_bm.is_some()
                    || (filter.is_none()
                        && namespace.is_none()
                        && !has_mem_tombstones
                        && expired_bm.is_empty()))
            {
                let fast_valid = exact_live_bm
                    .as_ref()
                    .map(|b| b.len() as usize)
                    .unwrap_or(active_total);
                if fast_valid == 0 {
                    return Ok(Vec::new());
                }
                if !should_bypass_ann_for_filter(
                    fast_valid,
                    active_total,
                    tight_cutoff,
                    hnsw_is_quantized && !is_filtered,
                ) {
                    if let Some(hnsw) = self.hnsw.as_ref() {
                        let normalized_q =
                            if is_cosine { normalize_copy(q_vec) } else { q_vec.to_vec() };
                        let ann_res = hnsw.search_two_stage(
                            &normalized_q,
                            self.dimension,
                            top_k,
                            rerank_k,
                            self.metric,
                            is_cosine,
                            exact_live_bm.as_ref(),
                            Some(&self.vectors),
                            Some(&self.sq8_vectors),
                            Some(&self.bq_vectors),
                            self.bq_centroid.as_deref(),
                            |idx| self.get_vector(idx),
                        )?;
                        return ann_res
                            .into_iter()
                            .map(|(id, score)| {
                                self.build_search_result(
                                    id as usize,
                                    score,
                                    Some(score),
                                    None,
                                    None,
                                    None,
                                )
                            })
                            .collect();
                    }
                }
            }
        }

        // 2. Build compound mask: metadata filter & tombstones & namespace isolation
        let mut mask = if eval_res.is_some() {
            vec![false; n]
        } else {
            vec![true; n]
        };
        let mut index_exact = true;
        let mut exact_filter_bitmap: Option<RoaringBitmap> = exact_live_bm;
        if let Some((bitmap, is_exact)) = eval_res {
            index_exact = is_exact;
            if let Some(ref bm) = exact_filter_bitmap {
                for id in bm.iter() {
                    let idx = id as usize;
                    if idx < n {
                        mask[idx] = true;
                    }
                }
            } else {
                for id in bitmap.iter() {
                    let idx = id as usize;
                    if idx < n {
                        mask[idx] = true;
                    }
                }
                if is_exact && !has_complex && namespace.is_none() {
                    exact_filter_bitmap = Some(bitmap);
                }
            }
        }

        // If the filter has complex operators ($geo_within, $geo_box, $regex, etc.) or index returned a superset,
        // verify remaining matching candidates with the full AST FilterEngine.
        if !index_exact || has_complex {
            for (i, m) in mask.iter_mut().enumerate() {
                if *m {
                    *m = self
                        .documents
                        .get(i)
                        .map(|doc| FilterEngine::evaluate(Some(&doc.metadata), filter))
                        .unwrap_or(false);
                }
            }
        }

        if has_mem_tombstones {
            for (i, &t) in self.tombstones.iter().enumerate() {
                if t && i < mask.len() {
                    mask[i] = false;
                }
            }
        }

        if let Some(ns) = namespace {
            for (i, m) in mask.iter_mut().enumerate() {
                if *m && self.documents.namespace_at(i) != Some(ns) {
                    *m = false;
                }
            }
        }
        if !expired_bm.is_empty() {
            for doc_id in expired_bm.iter() {
                let idx = doc_id as usize;
                if idx < mask.len() {
                    mask[idx] = false;
                }
            }
            if let Some(ref mut bm) = exact_filter_bitmap {
                *bm -= &expired_bm;
            }
        }

        let valid_count = mask.iter().filter(|&&m| m).count();
        if valid_count == 0 {
            return Ok(Vec::new());
        }

        // 3. Cost-Based Query Planning
        let should_bypass_hnsw = should_bypass_ann_for_filter(
            valid_count,
            active_total,
            tight_cutoff,
            hnsw_is_quantized && !is_filtered,
        );
        let can_use_ivf = !self.vectors_evicted && self.ivf.is_some();

        let mut dense_scores = if has_vector {
            vec![f32::NEG_INFINITY; n]
        } else {
            vec![0.0f32; n]
        };

        if let Some(q_vec) = vector {
            let normalized_q = if is_cosine { normalize_copy(q_vec) } else { q_vec.to_vec() };

            // ANN path: HNSW or IVF if pure vector query without BM25 and selectivity is high enough
            if use_ann
                && !has_text
                && !has_sparse
                && !has_colbert
                && !self.dirty_index
                && !should_bypass_hnsw
                && (can_use_hnsw || can_use_ivf)
            {
                if let Some(hnsw) = self.hnsw.as_ref().filter(|_| can_use_hnsw) {
                    let owned_bm: Option<roaring::RoaringBitmap> = if exact_filter_bitmap.is_some() {
                        None
                    } else if filter.is_some()
                        || namespace.is_some()
                        || has_mem_tombstones
                        || !expired_bm.is_empty()
                    {
                        Some(
                            mask.iter()
                                .enumerate()
                                .filter_map(|(i, &ok)| if ok { Some(i as u32) } else { None })
                                .collect(),
                        )
                    } else {
                        None
                    };
                    let filter_bm = exact_filter_bitmap.as_ref().or(owned_bm.as_ref());
                    let ann_res = hnsw.search_two_stage(
                        &normalized_q,
                        self.dimension,
                        top_k,
                        rerank_k,
                        self.metric,
                        is_cosine,
                        filter_bm,
                        Some(&self.vectors),
                        Some(&self.sq8_vectors),
                        Some(&self.bq_vectors),
                        self.bq_centroid.as_deref(),
                        |idx| self.get_vector(idx),
                    )?;
                    return ann_res
                        .into_iter()
                        .map(|(id, score)| {
                            self.build_search_result(
                                id as usize,
                                score,
                                Some(score),
                                None,
                                None,
                                None,
                            )
                        })
                        .collect();
                } else if let Some(ref ivf) = self.ivf {
                    let ann_res = ivf.search(&normalized_q, &self.vectors, top_k, self.metric, is_cosine, Some(&mask))?;
                    return ann_res
                        .into_iter()
                        .map(|(id, score)| {
                            self.build_search_result(
                                id as usize,
                                score,
                                Some(score),
                                None,
                                None,
                                None,
                            )
                        })
                        .collect();
                }
            }

            // Low-selectivity bypass or Exact scoring / Quantized scoring
            if self.use_pq {
                if let Some(ref cb) = self.pq_codebook {
                    let lut = cb.try_compute_lut(&normalized_q, self.metric)?;
                    let mut candidates: Vec<(usize, f32)> = Vec::with_capacity(valid_count);

                    for (i, &allowed) in mask.iter().enumerate().take(n) {
                        if allowed {
                            let score = cb.try_score_adc_slice(
                                self.pq_vectors.code_slice(i),
                                &lut,
                                self.metric,
                            )?;
                            candidates.push((i, score));
                        }
                    }

                    let rerank_count = (top_k * 20).max(200).min(candidates.len());
                    if candidates.len() > rerank_count && rerank_count > 0 {
                        candidates.select_nth_unstable_by(rerank_count - 1, |a, b| {
                            b.1.partial_cmp(&a.1)
                                .unwrap_or(std::cmp::Ordering::Equal)
                                .then_with(|| a.0.cmp(&b.0))
                        });
                    }
                    let q_sum = if self.use_sq8 && self.vectors_evicted {
                        normalized_q.iter().sum()
                    } else {
                        0.0
                    };
                    for &(idx, adc_score) in candidates.iter().take(rerank_count) {
                        if let Some(vec_ref) = self.get_vector(idx) {
                            dense_scores[idx] = compute_vector_score(
                                &normalized_q,
                                vec_ref.as_ref(),
                                self.metric,
                                is_cosine,
                            )?;
                        } else if self.use_sq8 && idx < self.sq8_vectors.len() {
                            dense_scores[idx] = self.sq8_vectors.try_score_idx(
                                idx,
                                &normalized_q,
                                q_sum,
                                self.metric,
                            )?;
                        } else {
                            dense_scores[idx] = adc_score;
                        }
                    }
                }
            } else if self.use_bq && self.metric != Metric::Euclidean {
                // Stage 1: Fast Hamming distance scan over centered 1-bit quantized bitmasks (angular/cosine & dot only)
                let q_bq = match self.bq_centroid {
                    Some(ref centroid) => BQVector::quantize_centered(&normalized_q, centroid),
                    None => BQVector::quantize(&normalized_q),
                };
                let mut candidates: Vec<(usize, u32)> = if n >= 256 {
                    use rayon::prelude::*;
                    (0..n)
                        .into_par_iter()
                        .filter_map(|i| {
                            if mask[i] {
                                Some(
                                    self.bq_vectors
                                        .try_hamming_idx(i, &q_bq.bits)
                                        .map(|d| (i, d)),
                                )
                            } else {
                                None
                            }
                        })
                        .collect::<Result<Vec<_>, _>>()?
                } else {
                    let mut out = Vec::with_capacity(valid_count);
                    for (i, &allowed) in mask.iter().enumerate().take(n) {
                        if allowed {
                            let d = self.bq_vectors.try_hamming_idx(i, &q_bq.bits)?;
                            out.push((i, d));
                        }
                    }
                    out
                };

                // Oversample Hamming candidates via O(N) partial selection before Stage-2 reranking.
                // When disk-backed FP32 vectors are evicted or dim >= 384, cap rerank at max(20*k, 200)
                // to bound mmap page faults; for compact in-RAM embeddings (dim < 384), oversample
                // deeper to sustain >= 90% Recall@10 against high-dimensional sign-bit variance.
                let base_rerank = if self.vectors_evicted || self.dimension >= 384 {
                    (top_k * 20).max(200)
                } else {
                    (top_k * 150).max(1500)
                };
                let rerank_count = base_rerank.min(candidates.len());
                if candidates.len() > rerank_count && rerank_count > 0 {
                    candidates.select_nth_unstable_by(rerank_count - 1, |&(ia, da), &(ib, db)| {
                        da.cmp(&db).then_with(|| ia.cmp(&ib))
                    });
                }

                let q_sum = if self.use_sq8 {
                    normalized_q.iter().sum()
                } else {
                    0.0
                };
                for &(idx, _) in candidates.iter().take(rerank_count) {
                    if self.use_sq8 && (self.vectors_evicted || idx < self.sq8_vectors.len()) {
                        dense_scores[idx] = self.sq8_vectors.try_score_idx(
                            idx,
                            &normalized_q,
                            q_sum,
                            self.metric,
                        )?;
                    } else if let Some(vec_ref) = self.get_vector(idx) {
                        dense_scores[idx] = compute_vector_score(
                            &normalized_q,
                            vec_ref.as_ref(),
                            self.metric,
                            is_cosine,
                        )?;
                    }
                }
            } else if self.use_sq8 {
                let q_sum: f32 = normalized_q.iter().sum();
                let sq_count = self.sq8_vectors.len();
                if sq_count >= 64 {
                    use rayon::prelude::*;
                    dense_scores = (0..sq_count)
                        .into_par_iter()
                        .map(|i| {
                            if mask[i] {
                                self.sq8_vectors
                                    .try_score_idx(i, &normalized_q, q_sum, self.metric)
                            } else {
                                Ok(f32::NEG_INFINITY)
                            }
                        })
                        .collect::<Result<Vec<f32>, SutraError>>()?;
                } else {
                    for i in 0..sq_count {
                        if mask[i] {
                            dense_scores[i] = self.sq8_vectors.try_score_idx(
                                i,
                                &normalized_q,
                                q_sum,
                                self.metric,
                            )?;
                        }
                    }
                }
            } else if !self.vectors_evicted && self.vectors.len() >= 64 {
                use rayon::prelude::*;
                dense_scores = self
                    .vectors
                    .par_iter()
                    .enumerate()
                    .map(|(i, v)| {
                        if mask[i] {
                            compute_vector_score(&normalized_q, v, self.metric, is_cosine)
                        } else {
                            Ok(f32::NEG_INFINITY)
                        }
                    })
                    .collect::<Result<Vec<f32>, SutraError>>()?;
            } else {
                for i in 0..n {
                    if mask[i] {
                        if let Some(v) = self.get_vector(i) {
                            dense_scores[i] = compute_vector_score(
                                &normalized_q,
                                v.as_ref(),
                                self.metric,
                                is_cosine,
                            )?;
                        }
                    }
                }
            }
        }

        let num_modalities = (has_vector as usize) + (has_text as usize) + (has_sparse as usize) + (has_colbert as usize);

        // Fast-path return for pure dense vector query without allocating BM25/Sparse/ColBERT arrays
        if has_vector && (!hybrid || num_modalities < 2) && !has_colbert && !has_sparse {
            let mut valid: Vec<(usize, f32)> = Vec::with_capacity(valid_count.min(n));
            for i in 0..n {
                if mask[i] && dense_scores[i].is_finite() {
                    valid.push((i, dense_scores[i]));
                }
            }
            if valid.len() > top_k {
                valid.select_nth_unstable_by(top_k - 1, |a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.0.cmp(&b.0))
                });
                valid.truncate(top_k);
            }
            valid.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });

            return valid
                .into_iter()
                .map(|(idx, score)| {
                    self.build_search_result(idx, score, Some(score), None, None, None)
                })
                .collect();
        }

        // Fast-path return for pure BM25 lexical query without allocating O(N) score buffers
        if let Some(q_text) = text.filter(|t| !t.trim().is_empty()) {
            if (!hybrid || num_modalities < 2) && !has_vector && !has_colbert && !has_sparse {
                let valid = self.bm25.search_top_k_with_idf(
                    q_text,
                    top_k,
                    Some(&mask),
                    idf_overrides,
                    avg_dl_override,
                );
                return valid
                    .into_iter()
                    .map(|(idx, score)| {
                        self.build_search_result(idx, score, None, Some(score), None, None)
                    })
                    .collect();
            }
        }

        // 3. Score BM25
        let bm25_scores = if let Some(q_text) = text.filter(|t| !t.trim().is_empty()) {
            self.bm25
                .score_query_with_idf(q_text, Some(&mask), idf_overrides, avg_dl_override)
        } else {
            vec![0.0f32; n]
        };

        // 4. Score Neural Sparse Vectors
        let mut sparse_scores = Vec::new();
        let wand_k = top_k
            .saturating_mul(4)
            .max(rerank_k.unwrap_or(top_k))
            .min(n);
        if let Some(sv) = sparse_vector {
            sparse_scores.resize(n, 0.0f32);
            let sparse_hits = self.sparse_index.search(sv, wand_k, Some(&mask));
            for (id, sc) in sparse_hits {
                let idx = id as usize;
                if idx < n {
                    sparse_scores[idx] = sc;
                }
            }
        }

        // 5. Score ColBERT Multi-Vectors
        let mut colbert_scores = Vec::new();
        if let Some(ct) = colbert_tokens {
            colbert_scores.resize(n, 0.0f32);
            let colbert_hits = self.colbert_index.try_query_maxsim(ct, Some(&mask), wand_k)?;
            for (id, sc) in colbert_hits {
                let idx = id as usize;
                if idx < n {
                    colbert_scores[idx] = sc;
                }
            }
        }

        // 6. Fusion or routing
        if hybrid && num_modalities >= 2 {
            let empty_scores;
            let sp_slice = if !sparse_scores.is_empty() {
                &sparse_scores
            } else {
                empty_scores = vec![0.0f32; n];
                &empty_scores
            };
            let cb_empty;
            let cb_slice = if !colbert_scores.is_empty() {
                &colbert_scores
            } else {
                cb_empty = vec![0.0f32; n];
                &cb_empty
            };
            let fused = if has_colbert {
                crate::fusion::quad_modal_reciprocal_rank_fusion(
                    &dense_scores,
                    &bm25_scores,
                    sp_slice,
                    cb_slice,
                    top_k,
                    rrf_constant,
                    dense_weight,
                    bm25_weight,
                    sparse_weight,
                    colbert_weight,
                    Some(&mask),
                )
            } else if has_sparse {
                crate::fusion::tri_modal_reciprocal_rank_fusion(
                    &dense_scores,
                    &bm25_scores,
                    sp_slice,
                    top_k,
                    rrf_constant,
                    dense_weight,
                    bm25_weight,
                    sparse_weight,
                    Some(&mask),
                )
            } else if let Some(a) = alpha {
                linear_score_fusion(&dense_scores, &bm25_scores, a, top_k, Some(&mask))
            } else {
                reciprocal_rank_fusion(
                    &dense_scores,
                    &bm25_scores,
                    top_k,
                    rrf_constant,
                    dense_weight,
                    bm25_weight,
                    Some(&mask),
                )
            };

            return fused
                .into_iter()
                .map(|c| {
                    self.build_search_result(
                        c.doc_idx,
                        c.score,
                        Some(c.dense_score),
                        Some(c.bm25_score),
                        Some(c.sparse_score),
                        Some(c.colbert_score),
                    )
                })
                .collect();
        }

        if has_colbert && !has_vector && !has_text && !has_sparse {
            let mut valid: Vec<(usize, f32)> = (0..n).filter(|&i| mask[i] && colbert_scores[i] > 0.0).map(|i| (i, colbert_scores[i])).collect();
            valid.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            valid.truncate(top_k);

            return valid
                .into_iter()
                .map(|(idx, score)| {
                    self.build_search_result(idx, score, None, None, None, Some(score))
                })
                .collect();
        }

        if has_sparse && !has_vector && !has_text {
            let mut valid: Vec<(usize, f32)> = (0..n).filter(|&i| mask[i] && sparse_scores[i] > 0.0).map(|i| (i, sparse_scores[i])).collect();
            valid.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            valid.truncate(top_k);

            return valid
                .into_iter()
                .map(|(idx, score)| {
                    self.build_search_result(idx, score, None, None, Some(score), None)
                })
                .collect();
        }

        if has_vector {
            let mut valid: Vec<(usize, f32)> = (0..n)
                .filter(|&i| mask[i] && dense_scores[i].is_finite())
                .map(|i| (i, dense_scores[i]))
                .collect();
            valid.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            valid.truncate(top_k);

            return valid
                .into_iter()
                .map(|(idx, score)| {
                    self.build_search_result(idx, score, Some(score), None, None, None)
                })
                .collect();
        }

        if has_text {
            let mut valid: Vec<(usize, f32)> = (0..n).filter(|&i| mask[i] && bm25_scores[i] > 0.0).map(|i| (i, bm25_scores[i])).collect();
            valid.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            valid.truncate(top_k);

            return valid
                .into_iter()
                .map(|(idx, score)| {
                    self.build_search_result(idx, score, None, Some(score), None, None)
                })
                .collect();
        }

        Err(SutraError::InvalidQuery("Query must specify a vector, text, sparse vector, or combination".into()))
    }

    /// Evaluates each requested modality separately (without shard-local RRF) using optional
    /// global BM25 IDF overrides so a coordinator can fuse per-modality rankings globally.
    #[allow(clippy::too_many_arguments)]
    pub fn query_raw_modalities_with_idf(
        &self,
        vector: Option<&[f32]>,
        text: Option<&str>,
        sparse_vector: Option<&crate::sparse::SparseVector>,
        colbert_tokens: Option<&[Vec<f32>]>,
        namespace: Option<&str>,
        filter: Option<&Value>,
        top_k: usize,
        hybrid: bool,
        use_ann: bool,
        rerank_k: Option<usize>,
        idf_overrides: Option<&HashMap<String, f32>>,
        avg_dl_override: Option<f32>,
    ) -> Result<SegmentQueryOutput, SutraError> {
        FilterEngine::validate(filter)?;
        if top_k == 0 {
            return Ok(SegmentQueryOutput {
                direct_hits: Vec::new(),
                dense_candidates: Vec::new(),
                bm25_candidates: Vec::new(),
                sparse_candidates: Vec::new(),
                colbert_candidates: Vec::new(),
            });
        }
        if let Some(q_vec) = vector {
            if q_vec.len() != self.dimension {
                return Err(SutraError::DimensionMismatch {
                    expected: self.dimension,
                    got: q_vec.len(),
                });
            }
        }

        let is_cosine = self.metric == Metric::Cosine;
        if !self.has_sealed_segments() {
            return self.memtable_query_output(
                vector,
                text,
                sparse_vector,
                colbert_tokens,
                namespace,
                filter,
                top_k,
                hybrid,
                use_ann,
                rerank_k,
                idf_overrides,
                avg_dl_override,
                true,
            );
        }

        let sealed_snapshot: Vec<Arc<SealedSegment>> = self
            .sealed
            .read()
            .map_err(|_| SutraError::InvalidQuery("Sealed segments lock poisoned".into()))?
            .clone();
        let normalized_q: Option<Vec<f32>> = vector.map(|q| {
            if is_cosine {
                normalize_copy(q)
            } else {
                q.to_vec()
            }
        });
        let params = SegmentQueryParams {
            normalized_q: normalized_q.as_deref(),
            text,
            sparse_vector,
            colbert_tokens,
            namespace,
            filter,
            top_k,
            rerank_k,
            hybrid,
            use_ann,
            idf_overrides,
            avg_dl_override,
            return_raw_modalities: true,
        };
        let (sealed_results, mem_res) = rayon::join(
            || {
                sealed_snapshot
                    .par_iter()
                    .map(|seg| seg.query_segment(&params))
                    .collect::<Result<Vec<SegmentQueryOutput>, SutraError>>()
            },
            || {
                self.memtable_query_output(
                    vector,
                    text,
                    sparse_vector,
                    colbert_tokens,
                    namespace,
                    filter,
                    top_k,
                    hybrid,
                    use_ann,
                    rerank_k,
                    idf_overrides,
                    avg_dl_override,
                    true,
                )
            },
        );
        let mut all = sealed_results?;
        all.push(mem_res?);
        let mut merged = SegmentQueryOutput {
            direct_hits: Vec::new(),
            dense_candidates: Vec::new(),
            bm25_candidates: Vec::new(),
            sparse_candidates: Vec::new(),
            colbert_candidates: Vec::new(),
        };
        for out in all {
            merged.direct_hits.extend(out.direct_hits);
            merged.dense_candidates.extend(out.dense_candidates);
            merged.bm25_candidates.extend(out.bm25_candidates);
            merged.sparse_candidates.extend(out.sparse_candidates);
            merged.colbert_candidates.extend(out.colbert_candidates);
        }
        Ok(merged)
    }

    #[allow(clippy::too_many_arguments)]
    fn memtable_query_output(
        &self,
        vector: Option<&[f32]>,
        text: Option<&str>,
        sparse_vector: Option<&crate::sparse::SparseVector>,
        colbert_tokens: Option<&[Vec<f32>]>,
        namespace: Option<&str>,
        filter: Option<&Value>,
        top_k: usize,
        hybrid: bool,
        use_ann: bool,
        rerank_k: Option<usize>,
        idf_overrides: Option<&HashMap<String, f32>>,
        avg_dl_override: Option<f32>,
        return_raw_modalities: bool,
    ) -> Result<SegmentQueryOutput, SutraError> {
        let n = self.documents.len();
        if n == 0 || top_k == 0 {
            return Ok(SegmentQueryOutput {
                direct_hits: Vec::new(),
                dense_candidates: Vec::new(),
                bm25_candidates: Vec::new(),
                sparse_candidates: Vec::new(),
                colbert_candidates: Vec::new(),
            });
        }

        let has_vector = vector.is_some();
        let has_text = text.map(|t| !t.trim().is_empty()).unwrap_or(false);
        let has_sparse = sparse_vector.map(|sv| !sv.is_empty()).unwrap_or(false);
        let has_colbert = colbert_tokens.map(|ct| !ct.is_empty()).unwrap_or(false);
        let num_modalities =
            (has_vector as usize) + (has_text as usize) + (has_sparse as usize) + (has_colbert as usize);

        if num_modalities <= 1 || !hybrid {
            let direct_hits = self.query_single_memtable(
                vector,
                text,
                sparse_vector,
                colbert_tokens,
                namespace,
                filter,
                top_k,
                hybrid,
                None,
                60,
                1.0,
                1.0,
                1.0,
                1.0,
                use_ann,
                rerank_k,
                idf_overrides,
                avg_dl_override,
            )?;
            let mut out = SegmentQueryOutput {
                direct_hits: direct_hits.clone(),
                dense_candidates: Vec::new(),
                bm25_candidates: Vec::new(),
                sparse_candidates: Vec::new(),
                colbert_candidates: Vec::new(),
            };
            if return_raw_modalities {
                let cands: Vec<(NativeSearchResult, f32)> =
                    direct_hits.into_iter().map(|r| { let s = r.score; (r, s) }).collect();
                if has_vector && (!hybrid || (!has_text && !has_sparse && !has_colbert)) {
                    out.dense_candidates = cands;
                } else if has_text && (!hybrid || (!has_vector && !has_sparse && !has_colbert)) {
                    out.bm25_candidates = cands;
                } else if has_sparse && (!hybrid || (!has_vector && !has_text && !has_colbert)) {
                    out.sparse_candidates = cands;
                } else if has_colbert {
                    out.colbert_candidates = cands;
                }
            }
            return Ok(out);
        }

        let cand_k = (top_k * 4).max(64).min(n);
        let mut dense_candidates = Vec::new();
        if has_vector {
            for r in self.query_single_memtable(
                vector,
                None,
                None,
                None,
                namespace,
                filter,
                cand_k,
                false,
                None,
                60,
                1.0,
                0.0,
                0.0,
                0.0,
                use_ann,
                rerank_k,
                None,
                None,
            )? {
                let sc = r.dense_score.unwrap_or(r.score);
                dense_candidates.push((r, sc));
            }
        }
        let mut bm25_candidates = Vec::new();
        if has_text {
            for r in self.query_single_memtable(
                None,
                text,
                None,
                None,
                namespace,
                filter,
                cand_k,
                false,
                None,
                60,
                0.0,
                1.0,
                0.0,
                0.0,
                false,
                None,
                idf_overrides,
                avg_dl_override,
            )? {
                let sc = r.bm25_score.unwrap_or(r.score);
                bm25_candidates.push((r, sc));
            }
        }
        let mut sparse_candidates = Vec::new();
        if has_sparse {
            for r in self.query_single_memtable(
                None,
                None,
                sparse_vector,
                None,
                namespace,
                filter,
                cand_k,
                false,
                None,
                60,
                0.0,
                0.0,
                1.0,
                0.0,
                false,
                None,
                None,
                None,
            )? {
                let sc = r.sparse_score.unwrap_or(r.score);
                sparse_candidates.push((r, sc));
            }
        }
        let mut colbert_candidates = Vec::new();
        if has_colbert {
            for r in self.query_single_memtable(
                None,
                None,
                None,
                colbert_tokens,
                namespace,
                filter,
                cand_k,
                false,
                None,
                60,
                0.0,
                0.0,
                0.0,
                1.0,
                false,
                None,
                None,
                None,
            )? {
                let sc = r.colbert_score.unwrap_or(r.score);
                colbert_candidates.push((r, sc));
            }
        }
        Ok(SegmentQueryOutput {
            direct_hits: Vec::new(),
            dense_candidates,
            bm25_candidates,
            sparse_candidates,
            colbert_candidates,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn query_single_memtable(
        &self,
        vector: Option<&[f32]>,
        text: Option<&str>,
        sparse_vector: Option<&crate::sparse::SparseVector>,
        colbert_tokens: Option<&[Vec<f32>]>,
        namespace: Option<&str>,
        filter: Option<&Value>,
        top_k: usize,
        hybrid: bool,
        alpha: Option<f32>,
        rrf_constant: usize,
        dense_weight: f32,
        bm25_weight: f32,
        sparse_weight: f32,
        colbert_weight: f32,
        use_ann: bool,
        rerank_k: Option<usize>,
        idf_overrides: Option<&HashMap<String, f32>>,
        avg_dl_override: Option<f32>,
    ) -> Result<Vec<NativeSearchResult>, SutraError> {
        let n = self.documents.len();
        if n == 0 || top_k == 0 {
            return Ok(Vec::new());
        }
        let has_vector = vector.is_some();
        let has_text = text.map(|t| !t.trim().is_empty()).unwrap_or(false);
        let has_sparse = sparse_vector.map(|sv| !sv.is_empty()).unwrap_or(false);
        let has_colbert = colbert_tokens.map(|ct| !ct.is_empty()).unwrap_or(false);
        let is_cosine = self.metric == Metric::Cosine;

        let mut mask = vec![true; n];
        let mut index_exact = true;
        if let Some((bitmap, is_exact)) = self.metadata_index.evaluate_filter_checked(filter) {
            index_exact = is_exact;
            for (i, m) in mask.iter_mut().enumerate() {
                *m = bitmap.contains(i as u32);
            }
        }
        if !index_exact || filter.is_some_and(crate::filter::has_complex_operators) {
            for (i, m) in mask.iter_mut().enumerate() {
                if *m {
                    *m = self
                        .documents
                        .get(i)
                        .map(|doc| FilterEngine::evaluate(Some(&doc.metadata), filter))
                        .unwrap_or(false);
                }
            }
        }
        for (i, &t) in self.tombstones.iter().enumerate() {
            if t && i < mask.len() {
                mask[i] = false;
            }
        }
        if let Some(ns) = namespace {
            for (i, m) in mask.iter_mut().enumerate() {
                if *m && self.documents.namespace_at(i) != Some(ns) {
                    *m = false;
                }
            }
        }
        let expired_bm = self.metadata_index.expired_bitmap(current_epoch_s() as i64);
        if !expired_bm.is_empty() {
            for doc_id in expired_bm.iter() {
                let idx = doc_id as usize;
                if idx < mask.len() {
                    mask[idx] = false;
                }
            }
        }
        let valid_count = mask.iter().filter(|&&m| m).count();
        if valid_count == 0 {
            return Ok(Vec::new());
        }

        if has_vector && (!hybrid || (!has_text && !has_sparse && !has_colbert)) {
            let q_vec = vector.unwrap();
            let normalized_q = if is_cosine { normalize_copy(q_vec) } else { q_vec.to_vec() };
            let can_use_hnsw = self
                .hnsw
                .as_ref()
                .is_some_and(|h| !self.vectors_evicted || h.quantization != HnswQuantization::Fp32);
            if use_ann && !self.dirty_index && can_use_hnsw {
                if let Some(ref hnsw) = self.hnsw {
                    let bm: RoaringBitmap = mask
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &ok)| if ok { Some(i as u32) } else { None })
                        .collect();
                    let ann = hnsw.search_two_stage(
                        &normalized_q,
                        self.dimension,
                        top_k,
                        rerank_k,
                        self.metric,
                        is_cosine,
                        Some(&bm),
                        Some(&self.vectors),
                        Some(&self.sq8_vectors),
                        Some(&self.bq_vectors),
                        self.bq_centroid.as_deref(),
                        |idx| self.get_vector(idx),
                    )?;
                    return ann
                        .into_iter()
                        .map(|(id, sc)| self.build_search_result(id as usize, sc, Some(sc), None, None, None))
                        .collect();
                }
            }
            let mut valid: Vec<(usize, f32)> = Vec::with_capacity(valid_count);
            for (i, &allowed) in mask.iter().enumerate() {
                if allowed {
                    if let Some(v) = self.get_vector(i) {
                        let sc = compute_vector_score(&normalized_q, v.as_ref(), self.metric, is_cosine)?;
                        if sc.is_finite() {
                            valid.push((i, sc));
                        }
                    }
                }
            }
            valid.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.0.cmp(&b.0)));
            valid.truncate(top_k);
            return valid
                .into_iter()
                .map(|(idx, sc)| self.build_search_result(idx, sc, Some(sc), None, None, None))
                .collect();
        }
        if has_text && (!hybrid || (!has_vector && !has_sparse && !has_colbert)) {
            return self
                .bm25
                .search_top_k_with_idf(text.unwrap(), top_k, Some(&mask), idf_overrides, avg_dl_override)
                .into_iter()
                .map(|(idx, sc)| self.build_search_result(idx, sc, None, Some(sc), None, None))
                .collect();
        }
        if has_sparse && (!hybrid || (!has_vector && !has_text && !has_colbert)) {
            return self
                .sparse_index
                .search(sparse_vector.unwrap(), top_k, Some(&mask))
                .into_iter()
                .map(|(id, sc)| self.build_search_result(id as usize, sc, None, None, Some(sc), None))
                .collect();
        }
        if has_colbert && (!hybrid || (!has_vector && !has_text && !has_sparse)) {
            return self
                .colbert_index
                .try_query_maxsim(colbert_tokens.unwrap(), Some(&mask), top_k)?
                .into_iter()
                .map(|(id, sc)| self.build_search_result(id as usize, sc, None, None, None, Some(sc)))
                .collect();
        }
        let _ = (hybrid, alpha, rrf_constant, dense_weight, bm25_weight, sparse_weight, colbert_weight);
        Ok(Vec::new())
    }

    #[allow(clippy::too_many_arguments)]
    fn query_across_segments(
        &self,
        vector: Option<&[f32]>,
        text: Option<&str>,
        sparse_vector: Option<&crate::sparse::SparseVector>,
        colbert_tokens: Option<&[Vec<f32>]>,
        namespace: Option<&str>,
        filter: Option<&Value>,
        top_k: usize,
        hybrid: bool,
        alpha: Option<f32>,
        rrf_constant: usize,
        dense_weight: f32,
        bm25_weight: f32,
        sparse_weight: f32,
        colbert_weight: f32,
        use_ann: bool,
        rerank_k: Option<usize>,
        idf_overrides: Option<&HashMap<String, f32>>,
        avg_dl_override: Option<f32>,
    ) -> Result<Vec<NativeSearchResult>, SutraError> {
        let sealed_snapshot: Vec<Arc<SealedSegment>> = self
            .sealed
            .read()
            .map_err(|_| SutraError::InvalidQuery("Sealed segments lock poisoned".into()))?
            .clone();

        let is_cosine = self.metric == Metric::Cosine;
        let normalized_q: Option<Vec<f32>> = vector.map(|q| {
            if is_cosine {
                normalize_copy(q)
            } else {
                q.to_vec()
            }
        });

        let computed_idf: Option<(HashMap<String, f32>, f32)> = if idf_overrides.is_none() {
            text.filter(|t| !t.trim().is_empty()).map(|q_text| {
                let (docs, len, dfs) = self.collect_bm25_term_stats(q_text);
                let idf = BM25Index::compute_global_idf(docs, &dfs);
                let avg = (len as f32) / (docs.max(1) as f32);
                (idf, avg)
            })
        } else {
            None
        };
        let eff_idf = idf_overrides.or_else(|| computed_idf.as_ref().map(|(m, _)| m));
        let eff_avg_dl = avg_dl_override.or_else(|| computed_idf.as_ref().map(|(_, a)| *a));

        let params = SegmentQueryParams {
            normalized_q: normalized_q.as_deref(),
            text,
            sparse_vector,
            colbert_tokens,
            namespace,
            filter,
            top_k,
            rerank_k,
            hybrid,
            use_ann,
            idf_overrides: eff_idf,
            avg_dl_override: eff_avg_dl,
            return_raw_modalities: false,
        };

        let (sealed_results, mem_res) = rayon::join(
            || {
                sealed_snapshot
                    .par_iter()
                    .map(|seg| seg.query_segment(&params))
                    .collect::<Result<Vec<SegmentQueryOutput>, SutraError>>()
            },
            || {
                self.memtable_query_output(
                    vector,
                    text,
                    sparse_vector,
                    colbert_tokens,
                    namespace,
                    filter,
                    top_k,
                    hybrid,
                    use_ann,
                    rerank_k,
                    eff_idf,
                    eff_avg_dl,
                    false,
                )
            },
        );

        let mut all_outputs = sealed_results?;
        all_outputs.push(mem_res?);

        let has_vector = vector.is_some();
        let has_text = text.map(|t| !t.trim().is_empty()).unwrap_or(false);
        let has_sparse = sparse_vector.map(|sv| !sv.is_empty()).unwrap_or(false);
        let has_colbert = colbert_tokens.map(|ct| !ct.is_empty()).unwrap_or(false);
        let num_modalities =
            (has_vector as usize) + (has_text as usize) + (has_sparse as usize) + (has_colbert as usize);

        if !hybrid || num_modalities < 2 {
            let mut merged = Vec::new();
            let mut seen_ids = HashSet::new();
            for out in all_outputs.into_iter().rev() {
                for r in out.direct_hits {
                    if seen_ids.insert(r.id.clone()) {
                        merged.push(r);
                    }
                }
            }
            merged.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.id.cmp(&b.id))
            });
            merged.truncate(top_k);
            return Ok(merged);
        }

        Ok(merge_segment_query_outputs(
            all_outputs,
            top_k,
            alpha,
            rrf_constant,
            dense_weight,
            bm25_weight,
            sparse_weight,
            colbert_weight,
        ))
    }

    pub fn query_colbert(
        &self,
        query_tokens: &[Vec<f32>],
        namespace: Option<&str>,
        filter: Option<&Value>,
        top_k: usize,
    ) -> Result<Vec<NativeSearchResult>, SutraError> {
        for tok in query_tokens {
            if tok.len() != self.dimension {
                return Err(SutraError::DimensionMismatch {
                    expected: self.dimension,
                    got: tok.len(),
                });
            }
            if tok.iter().any(|x| !x.is_finite()) {
                return Err(SutraError::InvalidQuery(
                    "Query ColBERT token contains non-finite value (NaN or Inf)".into(),
                ));
            }
        }

        FilterEngine::validate(filter)?;

        if top_k == 0 {
            return Ok(Vec::new());
        }

        let eval_memtable = || -> Result<Vec<NativeSearchResult>, SutraError> {
            let n = self.documents.len();
            if n == 0 {
                return Ok(Vec::new());
            }
            let mut mask = vec![true; n];
            let mut index_exact = true;
            if let Some((bitmap, is_exact)) = self.metadata_index.evaluate_filter_checked(filter) {
                index_exact = is_exact;
                for (i, m) in mask.iter_mut().enumerate() {
                    *m = bitmap.contains(i as u32);
                }
            }
            if !index_exact || filter.is_some_and(crate::filter::has_complex_operators) {
                for (i, m) in mask.iter_mut().enumerate() {
                    if *m {
                        *m = self
                            .documents
                            .get(i)
                            .map(|doc| FilterEngine::evaluate(Some(&doc.metadata), filter))
                            .unwrap_or(false);
                    }
                }
            }
            for (i, &t) in self.tombstones.iter().enumerate() {
                if t && i < mask.len() {
                    mask[i] = false;
                }
            }
            if let Some(ns) = namespace {
                for (i, m) in mask.iter_mut().enumerate() {
                    if *m && self.documents.namespace_at(i) != Some(ns) {
                        *m = false;
                    }
                }
            }
            let expired_bm = self.metadata_index.expired_bitmap(current_epoch_s() as i64);
            if !expired_bm.is_empty() {
                for doc_id in expired_bm.iter() {
                    let idx = doc_id as usize;
                    if idx < mask.len() {
                        mask[idx] = false;
                    }
                }
            }
            let hits = self
                .colbert_index
                .try_query_maxsim(query_tokens, Some(&mask), top_k)?;
            hits.into_iter()
                .map(|(idx, score)| {
                    self.build_search_result(idx as usize, score, None, None, None, Some(score))
                })
                .collect()
        };

        if !self.has_sealed_segments() {
            return eval_memtable();
        }

        let sealed_snapshot: Vec<Arc<SealedSegment>> = self
            .sealed
            .read()
            .map_err(|_| SutraError::InvalidQuery("Sealed segments lock poisoned".into()))?
            .clone();

        let (sealed_res, mem_res) = rayon::join(
            || {
                sealed_snapshot
                    .par_iter()
                    .map(|seg| -> Result<Vec<NativeSearchResult>, SutraError> {
                        let n = seg.doc_count;
                        if n == 0 {
                            return Ok(Vec::new());
                        }
                        let tomb = seg
                            .tombstones
                            .read()
                            .map_err(|_| SutraError::InvalidQuery("Segment tombstone lock poisoned".into()))?
                            .clone();
                        let mut mask = vec![true; n];
                        let mut index_exact = true;
                        if let Some((bitmap, is_exact)) =
                            seg.metadata_index.evaluate_filter_checked(filter)
                        {
                            index_exact = is_exact;
                            for (i, m) in mask.iter_mut().enumerate() {
                                *m = bitmap.contains(i as u32);
                            }
                        }
                        if !index_exact || filter.is_some_and(crate::filter::has_complex_operators) {
                            for (i, m) in mask.iter_mut().enumerate() {
                                if *m && !tomb.contains(i as u32) {
                                    *m = seg
                                        .get_document_raw(i)?
                                        .map(|d| FilterEngine::evaluate(Some(&d.metadata), filter))
                                        .unwrap_or(false);
                                } else {
                                    *m = false;
                                }
                            }
                        } else {
                            for id_u32 in tomb.iter() {
                                if (id_u32 as usize) < n {
                                    mask[id_u32 as usize] = false;
                                }
                            }
                        }
                        if let Some(ns) = namespace {
                            for (i, m) in mask.iter_mut().enumerate() {
                                if *m && seg.namespaces.get(&i).map(|s| s.as_str()) != Some(ns) {
                                    *m = false;
                                }
                            }
                        }
                        let expired_bm = seg.metadata_index.expired_bitmap(current_epoch_s() as i64);
                        if !expired_bm.is_empty() {
                            for doc_id in expired_bm.iter() {
                                let idx = doc_id as usize;
                                if idx < mask.len() {
                                    mask[idx] = false;
                                }
                            }
                        }
                        let hits =
                            seg.colbert_index
                                .try_query_maxsim(query_tokens, Some(&mask), top_k)?;
                        hits.into_iter()
                            .map(|(idx, sc)| {
                                seg.build_search_result(idx as usize, sc, None, None, None, Some(sc))
                            })
                            .collect()
                    })
                    .collect::<Result<Vec<Vec<NativeSearchResult>>, SutraError>>()
            },
            eval_memtable,
        );

        let mut merged = mem_res?;
        let mut seen: HashSet<String> = merged.iter().map(|r| r.id.clone()).collect();
        for batch in sealed_res? {
            for r in batch {
                if seen.insert(r.id.clone()) {
                    merged.push(r);
                }
            }
        }
        merged.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.id.cmp(&b.id))
        });
        merged.truncate(top_k);
        Ok(merged)
    }

    fn reset_memtable_state(&mut self, reinit_hnsw: bool) {
        let saved_analyzer = self.bm25.analyzer.clone();
        let saved_k1 = self.bm25.k1;
        let saved_b = self.bm25.b;
        let hnsw_cfg = self
            .hnsw
            .as_ref()
            .map(|h| h.config.clone())
            .or_else(|| self.last_hnsw_config.clone());
        let hnsw_quant = self
            .hnsw
            .as_ref()
            .map(|h| h.quantization)
            .unwrap_or(self.last_hnsw_quantization);
        self.last_hnsw_quantization = hnsw_quant;
        self.documents.clear();
        self.vectors = VectorArena::new(self.dimension);
        self.mmap_storage = None;
        self.vectors_evicted = false;
        self.sq8_vectors = SQ8Arena::new(self.dimension);
        self.bq_vectors = BQArena::new(self.dimension);
        self.bq_centroid = None;
        self.pq_vectors = PQArena::new(self.pq_codebook.as_ref().map_or(0, |c| c.m));
        self.id_to_index.clear();
        self.tombstones.clear();
        self.memtable_tombstone_count = 0;
        self.bm25 = BM25Index::with_analyzer(saved_k1, saved_b, saved_analyzer);
        self.metadata_index.clear();
        self.sparse_index = crate::sparse::SparseIndex::new();
        self.colbert_index = crate::colbert::ColbertIndex::new(self.dimension);
        self.hnsw = if reinit_hnsw {
            hnsw_cfg.map(|c| HNSWIndex::new_with_quantization(c, hnsw_quant))
        } else {
            None
        };
        self.ivf = None;
        self.dirty_index = false;
    }

    /// Flushes active non-tombstoned memtable documents into a new immutable `SealedSegment`,
    /// atomically persists `MANIFEST.json`, and truncates WAL entries <= `flushed_lsn`.
    pub fn flush_memtable_to_segment(&mut self) -> Result<Option<SegmentMeta>, SutraError> {
        self.flush_memtable_to_segment_internal(true)
    }

    /// Flushes memtable to immutable segment during graceful shutdown without spawning background threads.
    pub fn flush_memtable_for_shutdown(&mut self) -> Result<Option<SegmentMeta>, SutraError> {
        self.flush_memtable_to_segment_internal(false)
    }

    fn flush_memtable_to_segment_internal(
        &mut self,
        allow_auto_compact: bool,
    ) -> Result<Option<SegmentMeta>, SutraError> {
        let Some(ref sp) = self.storage_path.clone() else {
            return Err(SutraError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "In-memory collection cannot flush memtable to disk segments",
            )));
        };

        self.ensure_vectors_accessible()?;
        let mem_active = self.memtable_active_count();
        if mem_active == 0 {
            let had_memtable_slots = !self.documents.is_empty();
            if had_memtable_slots {
                self.doc_locator
                    .retain(|_, loc| !matches!(loc, DocLocation::Memtable(_)));
                self.reset_memtable_state(true);
            }
            let max_lsn = self.current_lsn;
            let lsm_dir = lsm_dir_for_storage(sp);
            let wdir = wal_dir_for(&lsm_dir);
            let mut rot_added: Option<(u64, RotatedWalMeta)> = None;
            if let Some(ref mut wal) = self.wal {
                if wal.pending_records() > 0 || wal.byte_len() > 0 {
                    let seq = Self::next_rotated_wal_seq(self.lsm_manifest.as_ref(), &wdir);
                    if let Some(rot) = wal.rotate_into_dir(&wdir, seq)? {
                        rot_added = Some((seq, rot));
                    }
                }
            }
            if let Some(ref mut manifest) = self.lsm_manifest {
                manifest.flushed_lsn = manifest.flushed_lsn.max(max_lsn);
                if let Some((seq, rot)) = rot_added {
                    manifest.next_wal_seq = manifest.next_wal_seq.max(seq.saturating_add(1));
                    manifest.wal_files.push(rot);
                }
                manifest.bump_generation();
                manifest.ensure_writer_identity();
            }
            self.sync_manifest_disk()?;
            self.prune_safe_rotated_wals()?;
            self.memtable_min_lsn = if max_lsn == 0 {
                0
            } else {
                max_lsn.saturating_add(1)
            };
            if let Some(ref mut wal) = self.wal {
                if max_lsn > 0 {
                    wal.set_min_next_lsn(max_lsn.saturating_add(1));
                } else {
                    wal.clear()?;
                }
            }
            return Ok(None);
        }

        let lsm_dir = lsm_dir_for_storage(sp);
        let segs_dir = segments_dir_for(&lsm_dir);
        let wdir = wal_dir_for(&lsm_dir);
        let mut manifest = self
            .lsm_manifest
            .clone()
            .unwrap_or_else(|| CollectionManifest::new(self.dimension, self.metric.as_str()));
        manifest.dimension = self.dimension;
        manifest.metric = self.metric.as_str().to_string();
        manifest.enable_wal = Some(self.wal.is_some());

        let seg_id = manifest.next_segment_id;
        manifest.next_segment_id = seg_id.saturating_add(1);

        let mut docs = Vec::with_capacity(mem_active);
        let mut flat = Vec::with_capacity(mem_active * self.dimension);
        for i in 0..self.documents.len() {
            if i < self.tombstones.len() && self.tombstones[i] {
                continue;
            }
            if let Some(doc) = self.documents.get(i) {
                let v = self.get_vector(i).ok_or_else(|| {
                    SutraError::InvalidHeader(format!("Missing vector during memtable flush at {}", i))
                })?;
                flat.extend_from_slice(v.as_ref());
                docs.push(doc.into_owned());
            }
        }

        let hnsw_cfg = self
            .hnsw
            .as_ref()
            .map(|h| h.config.clone())
            .or_else(|| self.last_hnsw_config.clone());
        let hnsw_quant = self
            .hnsw
            .as_ref()
            .map(|h| h.quantization)
            .unwrap_or(self.last_hnsw_quantization);
        self.last_hnsw_quantization = hnsw_quant;
        let ivf_cfg = self.ivf.as_ref().map(|iv| iv.config.clone());
        let pq_m = self.pq_codebook.as_ref().map(|cb| cb.m);

        let max_lsn = self.current_lsn;
        let min_lsn = if max_lsn == 0 {
            0
        } else if self.memtable_min_lsn > 0 {
            self.memtable_min_lsn.min(max_lsn)
        } else {
            max_lsn
        };

        let cfg = SegmentBuildConfig {
            segment_id: seg_id,
            min_lsn,
            max_lsn,
            dimension: self.dimension,
            metric: self.metric,
            analyzer: self.bm25.analyzer.clone(),
            hnsw_config: hnsw_cfg,
            hnsw_quantization: hnsw_quant,
            ivf_config: ivf_cfg,
            enable_bq: self.use_bq,
            enable_sq8: self.use_sq8,
            enable_pq: self.use_pq,
            pq_m,
        };

        let (seg, seg_meta) = SealedSegment::write_segment(&segs_dir, docs, flat, cfg)?;
        if let Some(ref mut wal) = self.wal {
            if wal.pending_records() > 0 || wal.byte_len() > 0 {
                let seq = Self::next_rotated_wal_seq(Some(&manifest), &wdir);
                if let Some(rot) = wal.rotate_into_dir(&wdir, seq)? {
                    manifest.next_wal_seq = seq.saturating_add(1);
                    manifest.wal_files.push(rot);
                }
            }
        }
        manifest.flushed_lsn = manifest.flushed_lsn.max(max_lsn);
        manifest.segments.push(seg_meta.clone());
        manifest.bump_generation();
        manifest.ensure_writer_identity();
        manifest.save_atomic(manifest_path_for(&lsm_dir))?;

        {
            let mut guard = self.sealed.write().map_err(|_| {
                SutraError::InvalidQuery("Sealed segments lock poisoned".into())
            })?;
            guard.push(Arc::clone(&seg));
        }

        self.doc_locator
            .retain(|_, loc| !matches!(loc, DocLocation::Memtable(_)));
        for (local_idx, id) in seg.ids.iter().enumerate() {
            self.doc_locator.insert(
                id.clone(),
                DocLocation::Sealed {
                    segment_id: seg_id,
                    local_idx,
                },
            );
        }

        self.reset_memtable_state(true);
        self.memtable_min_lsn = if max_lsn == 0 {
            0
        } else {
            max_lsn.saturating_add(1)
        };
        self.lsm_manifest = Some(manifest);

        if let Some(ref mut wal) = self.wal {
            if max_lsn > 0 {
                wal.set_min_next_lsn(max_lsn.saturating_add(1));
            }
        }
        self.prune_safe_rotated_wals()?;

        if allow_auto_compact && self.should_auto_compact() {
            if let Some(arc) = self.self_handle.as_ref().and_then(|w| w.upgrade()) {
                if let Some(flight_guard) = CompactionFlightGuard::try_acquire(&self.compaction_in_flight) {
                    let _ = Self::spawn_background_compaction_with_guard(arc, Some(0.25), flight_guard);
                }
            } else if !self.managed_async_compaction {
                if let Some(_flight_guard) = CompactionFlightGuard::try_acquire(&self.compaction_in_flight) {
                    let _ = self.compact_segments_unguarded(Some(0.25));
                }
            }
        }

        Ok(Some(seg_meta))
    }

    /// Auto-imports a legacy single-file `.sutra` + `.sutra.idx` snapshot directly into Segment 0 (`seg_000000`),
    /// preserving any unflushed memtable / WAL deltas layered atop it.
    pub fn migrate_legacy_snapshot_to_segment(&mut self) -> Result<Option<SegmentMeta>, SutraError> {
        let Some(ref sp) = self.storage_path.clone() else {
            return Ok(None);
        };
        if !sp.is_file() {
            return Ok(None);
        }
        let lsm_dir = lsm_dir_for_storage(sp);
        let manifest_path = manifest_path_for(&lsm_dir);
        if manifest_path.is_file() {
            return Ok(None);
        }
        let segs_dir = segments_dir_for(&lsm_dir);
        let seg_id = 0u64;
        let (seg, mut seg_meta) = SealedSegment::import_legacy_snapshot(
            &segs_dir,
            seg_id,
            sp,
            &self.bm25.analyzer,
            0,
            0,
        )?;

        let had_loaded_state = !self.documents.is_empty() || self.mmap_storage.is_some();
        let mut deleted_from_seg: Vec<usize> = Vec::new();
        let mut delta_docs: Vec<NativeDocument> = Vec::new();
        let mut delta_vecs: Vec<Vec<f32>> = Vec::new();
        let mut checkpoint_indices: Vec<usize> = Vec::new();

        if had_loaded_state {
            self.ensure_vectors_accessible()?;
            let mut seg_id_to_local: HashMap<&str, usize> = HashMap::with_capacity(seg.ids.len());
            for (local_idx, id) in seg.ids.iter().enumerate() {
                seg_id_to_local.insert(id.as_str(), local_idx);
                let active_idx = self.id_to_index.get(id).copied().filter(|&idx| {
                    idx >= self.tombstones.len() || !self.tombstones[idx]
                });
                let Some(idx) = active_idx else {
                    deleted_from_seg.push(local_idx);
                    continue;
                };
                if let (Ok(Some(base_doc)), Some(mem_doc)) =
                    (seg.get_document_raw(local_idx), self.documents.get(idx))
                {
                    let mem_owned = mem_doc.into_owned();
                    let mem_vec_opt = self.get_vector(idx).map(|v| v.into_owned());
                    let vec_changed = mem_vec_opt
                        .as_deref()
                        .zip(seg.get_vector(local_idx).as_deref())
                        .is_some_and(|(a, b)| a != b);
                    if mem_owned != base_doc || vec_changed {
                        if let Some(vec) = mem_vec_opt {
                            deleted_from_seg.push(local_idx);
                            checkpoint_indices.push(delta_docs.len());
                            delta_docs.push(mem_owned);
                            delta_vecs.push(vec);
                        }
                    }
                }
            }

            // Collect newly inserted active memtable docs not present in legacy seg_000000
            for idx in 0..self.documents.len() {
                if idx < self.tombstones.len() && self.tombstones[idx] {
                    continue;
                }
                if let Some(doc) = self.documents.get(idx) {
                    if !seg_id_to_local.contains_key(doc.id.as_str()) {
                        if let Some(vec) = self.get_vector(idx) {
                            delta_vecs.push(vec.into_owned());
                            delta_docs.push(doc.into_owned());
                        }
                    }
                }
            }
        }

        // Write full promoted WAL checkpoint for any modified base docs BEFORE marking tombstones on disk
        if !checkpoint_indices.is_empty() {
            if let Some(ref mut wal) = self.wal {
                let bin_docs: Vec<BinaryWalDoc<'_>> = checkpoint_indices
                    .iter()
                    .map(|&di| {
                        let d = &delta_docs[di];
                        BinaryWalDoc {
                            id: &d.id,
                            namespace: d.namespace.as_deref(),
                            text: &d.text,
                            metadata: &d.metadata,
                            sparse_vector: d.sparse_vector.as_ref(),
                            colbert_tokens: d.colbert_tokens.as_deref(),
                            vector: &delta_vecs[di],
                        }
                    })
                    .collect();
                let lsn = wal.append_binary_lsn("insert", &bin_docs)?;
                self.current_lsn = self.current_lsn.max(lsn);
            }
        }

        if !deleted_from_seg.is_empty() {
            seg.mark_tombstones_batch(&deleted_from_seg)?;
            seg_meta.tombstone_count = seg.tombstone_count();
        }

        let mut manifest = CollectionManifest::new(seg.dimension, seg.metric.as_str());
        manifest.next_segment_id = 1;
        manifest.enable_wal = Some(self.wal.is_some());
        // seg_000000 came from pre-WAL base snapshot (LSN 0); uncheckpointed WAL records > 0 must still replay
        manifest.flushed_lsn = 0;
        manifest.bump_generation();
        manifest.ensure_writer_identity();
        manifest.segments.push(seg_meta.clone());
        manifest.save_atomic(&manifest_path)?;

        {
            let mut guard = self.sealed.write().map_err(|_| {
                SutraError::InvalidQuery("Sealed segments lock poisoned".into())
            })?;
            guard.insert(0, Arc::clone(&seg));
        }

        self.doc_locator
            .retain(|_, loc| !matches!(loc, DocLocation::Memtable(_)));
        for (local_idx, id) in seg.ids.iter().enumerate() {
            if !seg.is_tombstoned(local_idx) {
                self.doc_locator.insert(
                    id.clone(),
                    DocLocation::Sealed {
                        segment_id: seg_id,
                        local_idx,
                    },
                );
            }
        }

        self.last_hnsw_config = seg.hnsw.as_ref().map(|h| h.config.clone()).or(self.last_hnsw_config.take());
        self.last_hnsw_quantization = seg
            .hnsw
            .as_ref()
            .map(|h| h.quantization)
            .unwrap_or(self.last_hnsw_quantization);
        self.reset_memtable_state(false);
        self.hnsw = self
            .last_hnsw_config
            .clone()
            .map(|c| HNSWIndex::new_with_quantization(c, self.last_hnsw_quantization));
        self.lsm_manifest = Some(manifest);
        if self.current_lsn > 0 && self.memtable_min_lsn == 0 {
            self.memtable_min_lsn = 1;
        }

        if !delta_docs.is_empty() {
            self.insert_internal(delta_docs, delta_vecs, false)?;
        }

        // Clean up superseded legacy .sutra / .sutra.idx files safely after MANIFEST.json is durable.
        for legacy_file in [sp.clone(), index_sidecar_path(sp)] {
            if let Err(e) = std::fs::remove_file(&legacy_file) {
                if e.kind() != std::io::ErrorKind::NotFound {
                    eprintln!(
                        "[SutraDB] Warning: failed to remove migrated legacy file '{}': {}",
                        legacy_file.display(),
                        e
                    );
                }
            }
        }

        Ok(Some(seg_meta))
    }

    /// Builds a lock-free compaction plan if any segment exceeds `tombstone_threshold` (default `0.20`)
    /// or >= 4 small sealed segments can be merged together.
    pub fn prepare_segment_compaction(&mut self, tombstone_threshold: Option<f64>) -> Option<CompactionPlan> {
        let _ = self.expire_stale_documents();
        let sp = self.storage_path.as_ref()?;
        let threshold = tombstone_threshold.unwrap_or(0.20).clamp(0.0, 1.0);
        let guard = self.sealed.read().ok()?;
        if guard.is_empty() {
            return None;
        }

        let mut selected: Vec<Arc<SealedSegment>> = Vec::new();
        for seg in guard.iter() {
            let ratio = if seg.doc_count == 0 {
                1.0
            } else {
                (seg.tombstone_count() as f64) / (seg.doc_count as f64)
            };
            if ratio >= threshold && (seg.tombstone_count() > 0 || seg.doc_count == 0) {
                selected.push(Arc::clone(seg));
            }
        }
        if selected.is_empty() && guard.len() >= 4 {
            let small: Vec<Arc<SealedSegment>> = guard
                .iter()
                .filter(|s| s.active_count() <= 2500)
                .take(8)
                .cloned()
                .collect();
            if small.len() >= 2 {
                selected = small;
            }
        }
        if guard.len() >= 8 && selected.len() < 2 {
            let mut candidates: Vec<Arc<SealedSegment>> = guard
                .iter()
                .filter(|s| !selected.iter().any(|sel| sel.segment_id == s.segment_id))
                .cloned()
                .collect();
            candidates.sort_by_key(|s| (s.active_count(), s.segment_id));
            let need = 8usize.saturating_sub(selected.len());
            selected.extend(candidates.into_iter().take(need));
        }
        drop(guard);

        if selected.is_empty() {
            return None;
        }

        let manifest = self
            .lsm_manifest
            .get_or_insert_with(|| CollectionManifest::new(self.dimension, self.metric.as_str()));
        let new_segment_id = manifest.next_segment_id;
        manifest.next_segment_id = new_segment_id.saturating_add(1);

        let source_metas: Vec<SegmentMeta> = selected.iter().map(|s| s.meta()).collect();
        let hnsw_config = selected
            .iter()
            .find_map(|s| s.hnsw.as_ref().map(|h| h.config.clone()))
            .or_else(|| self.last_hnsw_config.clone())
            .or_else(|| self.hnsw.as_ref().map(|h| h.config.clone()));
        let hnsw_quantization = selected
            .iter()
            .find_map(|s| s.hnsw.as_ref().map(|h| h.quantization))
            .unwrap_or(self.last_hnsw_quantization);
        let ivf_config = selected.iter().find_map(|s| s.ivf.as_ref().map(|i| i.config.clone()));
        let enable_bq = self.use_bq || selected.iter().any(|s| s.use_bq);
        let enable_sq8 = self.use_sq8 || selected.iter().any(|s| s.use_sq8);
        let enable_pq = self.use_pq || selected.iter().any(|s| s.use_pq);
        let pq_m = self
            .pq_codebook
            .as_ref()
            .map(|c| c.m)
            .or_else(|| selected.iter().find_map(|s| s.pq_codebook.as_ref().map(|c| c.m)));

        Some(CompactionPlan {
            lsm_dir: lsm_dir_for_storage(sp),
            dimension: self.dimension,
            metric: self.metric,
            analyzer: self.bm25.analyzer.clone(),
            new_segment_id,
            source_segments: selected,
            source_metas,
            hnsw_config,
            hnsw_quantization,
            ivf_config,
            enable_bq,
            enable_sq8,
            enable_pq,
            pq_m,
        })
    }

    /// Executes heavy segment merge + index rebuild WITHOUT holding any lock on `NativeCollection`.
    pub fn execute_segment_compaction(
        plan: CompactionPlan,
    ) -> Result<CompactionOutput, SutraError> {
        let mut live_docs: Vec<NativeDocument> = Vec::new();
        let mut live_flat: Vec<f32> = Vec::new();
        let mut seen_ids: HashSet<String> = HashSet::new();
        let mut min_lsn = u64::MAX;
        let mut max_lsn = 0u64;

        for (seg, meta) in plan.source_segments.iter().zip(plan.source_metas.iter()).rev() {
            min_lsn = min_lsn.min(meta.min_lsn);
            max_lsn = max_lsn.max(meta.max_lsn);
            let (docs, flat) = seg.collect_live_entries()?;
            for (idx, doc) in docs.into_iter().enumerate() {
                if seen_ids.insert(doc.id.clone()) {
                    let start = idx * plan.dimension;
                    let end = start + plan.dimension;
                    live_flat.extend_from_slice(&flat[start..end]);
                    live_docs.push(doc);
                }
            }
        }
        if min_lsn == u64::MAX {
            min_lsn = 0;
        }
        let replaced_ids: Vec<u64> = plan.source_metas.iter().map(|m| m.segment_id).collect();
        if live_docs.is_empty() {
            return Ok(CompactionOutput {
                built: None,
                replaced_ids,
                lsm_dir: plan.lsm_dir,
            });
        }

        let segs_dir = segments_dir_for(&plan.lsm_dir);
        let cfg = SegmentBuildConfig {
            segment_id: plan.new_segment_id,
            min_lsn,
            max_lsn,
            dimension: plan.dimension,
            metric: plan.metric,
            analyzer: plan.analyzer,
            hnsw_config: plan.hnsw_config,
            hnsw_quantization: plan.hnsw_quantization,
            ivf_config: plan.ivf_config,
            enable_bq: plan.enable_bq,
            enable_sq8: plan.enable_sq8,
            enable_pq: plan.enable_pq,
            pq_m: plan.pq_m,
        };
        let built = SealedSegment::write_segment(&segs_dir, live_docs, live_flat, cfg)?;
        Ok(CompactionOutput {
            built: Some(built),
            replaced_ids,
            lsm_dir: plan.lsm_dir,
        })
    }

    /// Atomically swaps newly merged segment into `MANIFEST.json` + `sealed`, preserving concurrent
    /// memtable writes/deletes and deleting superseded segment directories afterwards.
    pub fn commit_segment_compaction(
        &mut self,
        built: Option<(Arc<SealedSegment>, SegmentMeta)>,
        replaced_ids: &[u64],
    ) -> Result<usize, SutraError> {
        self.commit_segment_compaction_for_dir(built, replaced_ids, None)
    }

    /// Variant of [`Self::commit_segment_compaction`] that also verifies the candidate output
    /// directory still matches the collection's current `lsm_dir` (aborting if `save(Some(new))`
    /// relocated the collection while compaction ran off-lock).
    pub fn commit_segment_compaction_for_dir(
        &mut self,
        built: Option<(Arc<SealedSegment>, SegmentMeta)>,
        replaced_ids: &[u64],
        expected_lsm_dir: Option<&Path>,
    ) -> Result<usize, SutraError> {
        let Some(ref sp) = self.storage_path.clone() else {
            return Ok(0);
        };
        let current_lsm_dir = lsm_dir_for_storage(sp);
        if let Some(target_dir) = expected_lsm_dir {
            if target_dir != current_lsm_dir.as_path() {
                if let Some((ref new_seg, _)) = built {
                    let _ = std::fs::remove_dir_all(&new_seg.dir);
                }
                return Ok(0);
            }
        }
        let replaced_set: HashSet<u64> = replaced_ids.iter().copied().collect();

        // Abort stale compaction commits if another compaction/save already replaced any source segment.
        if let Some(ref cur_manifest) = self.lsm_manifest {
            let all_present = replaced_ids
                .iter()
                .all(|rid| cur_manifest.segments.iter().any(|m| m.segment_id == *rid));
            if !all_present {
                if let Some((ref new_seg, _)) = built {
                    let _ = std::fs::remove_dir_all(&new_seg.dir);
                }
                return Ok(0);
            }
        }

        // Mark any post-snapshot deletes/overwrites on `new_seg` BEFORE persisting manifest or swapping state
        let mut surviving_locs: Vec<(String, usize)> = Vec::new();
        let mut built = built;
        if let Some((ref new_seg, _)) = built {
            let mut post_tombstones: Vec<usize> = Vec::new();
            for (local_idx, id) in new_seg.ids.iter().enumerate() {
                match self.doc_locator.get(id).copied() {
                    Some(DocLocation::Sealed { segment_id, .. }) if replaced_set.contains(&segment_id) => {
                        surviving_locs.push((id.clone(), local_idx));
                    }
                    _ => {
                        post_tombstones.push(local_idx);
                    }
                }
            }
            if surviving_locs.is_empty() {
                // Every doc from the compacted segment was deleted/superseded since snapshot;
                // drop it instead of committing a 100%-tombstoned zombie segment.
                let _ = std::fs::remove_dir_all(&new_seg.dir);
                built = None;
            } else if !post_tombstones.is_empty() {
                new_seg.mark_tombstones_batch(&post_tombstones)?;
            }
        }

        // Persist updated MANIFEST.json BEFORE mutating in-memory `sealed` / `doc_locator` or deleting old dirs
        let lsm_dir = lsm_dir_for_storage(sp);
        let now_s = current_epoch_s();
        let gc_after = now_s.saturating_add(r2_gc_grace_secs());
        let mut manifest_next = self
            .lsm_manifest
            .clone()
            .unwrap_or_else(|| CollectionManifest::new(self.dimension, self.metric.as_str()));
        manifest_next.enable_wal = Some(self.wal.is_some());
        for old_meta in manifest_next
            .segments
            .iter()
            .filter(|m| replaced_set.contains(&m.segment_id))
        {
            if !manifest_next
                .pending_gc_segments
                .iter()
                .any(|g| g.segment_id == old_meta.segment_id)
            {
                manifest_next.pending_gc_segments.push(PendingGcSegment {
                    segment_id: old_meta.segment_id,
                    dir_name: old_meta.dir_name.clone(),
                    gc_after_epoch_s: gc_after,
                });
            }
        }
        if !self.r2_sync_enabled && manifest_next.remote_etag.is_none() {
            manifest_next
                .pending_gc_segments
                .retain(|g| g.gc_after_epoch_s > now_s);
        }
        manifest_next
            .segments
            .retain(|m| !replaced_set.contains(&m.segment_id));
        if let Some((ref new_seg, _)) = built {
            manifest_next.segments.push(new_seg.meta());
            manifest_next.segments.sort_by_key(|m| m.segment_id);
        }
        manifest_next.bump_generation();
        manifest_next.ensure_writer_identity();
        manifest_next.save_atomic(manifest_path_for(&lsm_dir))?;
        self.lsm_manifest = Some(manifest_next);
        if !self.r2_sync_enabled {
            if let Some((ref new_seg, _)) = built {
                let _ = new_seg.prune_tombstones_below(new_seg.tombstone_version());
            }
        }

        let mut old_dirs: Vec<PathBuf> = Vec::new();
        {
            let mut guard = self.sealed.write().map_err(|_| {
                SutraError::InvalidQuery("Sealed segments lock poisoned".into())
            })?;
            guard.retain(|seg| {
                if replaced_set.contains(&seg.segment_id) {
                    old_dirs.push(seg.dir.clone());
                    false
                } else {
                    true
                }
            });
            if let Some((ref new_seg, _)) = built {
                guard.push(Arc::clone(new_seg));
                guard.sort_by_key(|s| s.segment_id);
            }
        }

        if let Some((ref new_seg, _)) = built {
            let new_seg_id = new_seg.segment_id;
            for (id, local_idx) in surviving_locs {
                self.doc_locator.insert(
                    id,
                    DocLocation::Sealed {
                        segment_id: new_seg_id,
                        local_idx,
                    },
                );
            }
        } else {
            self.doc_locator.retain(|_, loc| {
                !matches!(loc, DocLocation::Sealed { segment_id, .. } if replaced_set.contains(segment_id))
            });
        }

        for dir in old_dirs {
            if dir.exists() {
                let _ = std::fs::remove_dir_all(dir);
            }
        }

        Ok(replaced_ids.len())
    }

    fn compact_segments_unguarded(
        &mut self,
        tombstone_threshold: Option<f64>,
    ) -> Result<usize, SutraError> {
        let Some(plan) = self.prepare_segment_compaction(tombstone_threshold) else {
            return Ok(0);
        };
        let output = Self::execute_segment_compaction(plan)?;
        self.commit_segment_compaction_for_dir(
            output.built,
            &output.replaced_ids,
            Some(&output.lsm_dir),
        )
    }

    /// Synchronously compacts eligible sealed segments using the non-blocking prepare/execute/commit protocol.
    /// Returns `Ok(0)` if another compaction is already in flight.
    pub fn compact_segments(&mut self, tombstone_threshold: Option<f64>) -> Result<usize, SutraError> {
        let Some(_flight_guard) = CompactionFlightGuard::try_acquire(&self.compaction_in_flight) else {
            return Ok(0);
        };
        self.compact_segments_unguarded(tombstone_threshold)
    }

    /// Spawns background segment compaction without holding collection locks during heavy merge + HNSW build.
    /// Acquires `CompactionFlightGuard` before spawning so callers never race past the in-flight check.
    pub fn spawn_background_compaction(
        collection: Arc<RwLock<NativeCollection>>,
        tombstone_threshold: Option<f64>,
    ) -> std::thread::JoinHandle<Result<usize, SutraError>> {
        let flight_flag = match collection.read() {
            Ok(guard) => Arc::clone(&guard.compaction_in_flight),
            Err(_) => {
                return std::thread::spawn(|| {
                    Err(SutraError::InvalidQuery("Collection lock poisoned".into()))
                });
            }
        };
        let Some(flight_guard) = CompactionFlightGuard::try_acquire(&flight_flag) else {
            return std::thread::spawn(|| Ok(0));
        };
        Self::spawn_background_compaction_with_guard(collection, tombstone_threshold, flight_guard)
    }

    fn spawn_background_compaction_with_guard(
        collection: Arc<RwLock<NativeCollection>>,
        tombstone_threshold: Option<f64>,
        flight_guard: CompactionFlightGuard,
    ) -> std::thread::JoinHandle<Result<usize, SutraError>> {
        std::thread::spawn(move || {
            let _flight_guard = flight_guard;
            Self::run_background_compaction_locked(collection, tombstone_threshold)
        })
    }

    fn run_background_compaction_locked(
        collection: Arc<RwLock<NativeCollection>>,
        tombstone_threshold: Option<f64>,
    ) -> Result<usize, SutraError> {
        let plan = {
            let mut guard = collection
                .write()
                .map_err(|_| SutraError::InvalidQuery("Collection lock poisoned".into()))?;
            guard.prepare_segment_compaction(tombstone_threshold)
        };
        let Some(plan) = plan else {
            return Ok(0);
        };
        let output = Self::execute_segment_compaction(plan)?;
        let mut guard = collection
            .write()
            .map_err(|_| SutraError::InvalidQuery("Collection lock poisoned".into()))?;
        guard.commit_segment_compaction_for_dir(
            output.built,
            &output.replaced_ids,
            Some(&output.lsm_dir),
        )
    }

    pub fn save<P: AsRef<Path>>(&mut self, path: Option<P>) -> Result<u64, SutraError> {
        validate_collection_name(&self.name)?;
        let p = match path {
            Some(ref path_ref) => path_ref.as_ref().to_path_buf(),
            None => match self.storage_path {
                Some(ref sp) => sp.clone(),
                None => return Err(SutraError::Io(std::io::Error::new(std::io::ErrorKind::NotFound, "No storage path"))),
            },
        };
        if self.dir_lock.is_none() {
            self.dir_lock = Some(CollectionDirLock::acquire(&p)?);
        }

        if self.lsm_manifest.is_some() || self.has_sealed_segments() {
            let new_lsm = lsm_dir_for_storage(&p);
            let old_lsm = self.storage_path.as_ref().map(|sp| lsm_dir_for_storage(sp));
            if old_lsm.as_ref() != Some(&new_lsm) {
                let new_segs_dir = segments_dir_for(&new_lsm);
                std::fs::create_dir_all(&new_segs_dir)?;
                let old_segs: Vec<Arc<SealedSegment>> = self
                    .sealed
                    .read()
                    .map_err(|_| SutraError::InvalidQuery("Sealed segments lock poisoned".into()))?
                    .clone();
                let mut relocated: Vec<Arc<SealedSegment>> = Vec::with_capacity(old_segs.len());
                for seg in &old_segs {
                    let meta = seg.meta();
                    let dst_seg_dir = new_segs_dir.join(&meta.dir_name);
                    if dst_seg_dir.exists() {
                        std::fs::remove_dir_all(&dst_seg_dir)?;
                    }
                    std::fs::create_dir_all(&dst_seg_dir)?;
                    for entry in std::fs::read_dir(&seg.dir)? {
                        let entry = entry?;
                        let ft = entry.file_type()?;
                        if ft.is_file() {
                            std::fs::copy(entry.path(), dst_seg_dir.join(entry.file_name()))?;
                        }
                    }
                    relocated.push(SealedSegment::open(
                        &dst_seg_dir,
                        Some(meta),
                        &self.bm25.analyzer,
                    )?);
                }
                {
                    let mut guard = self.sealed.write().map_err(|_| {
                        SutraError::InvalidQuery("Sealed segments lock poisoned".into())
                    })?;
                    *guard = relocated;
                }
                if self.wal.is_some() {
                    self.wal = Some(WriteAheadLog::open(p.with_extension("wal"))?);
                }
            }
            self.storage_path = Some(p.clone());
            self.flush_memtable_to_segment_internal(false)?;
            if let Some(_flight_guard) =
                CompactionFlightGuard::try_acquire(&self.compaction_in_flight)
            {
                let _ = self.compact_segments_unguarded(None)?;
            }
            self.sync_manifest_disk()?;
            let mpath = manifest_path_for(&new_lsm);
            return Ok(std::fs::metadata(&mpath).map(|m| m.len()).unwrap_or(0));
        }

        // Compact tombstones before saving
        self.compact()?;

        let doc_count_usize = self.documents.len();
        let doc_count = u32::try_from(doc_count_usize)
            .map_err(|_| SutraError::InvalidHeader("Document count exceeds u32::MAX".into()))?;
        let dim = u32::try_from(self.dimension)
            .map_err(|_| SutraError::InvalidHeader("Dimension exceeds u32::MAX".into()))?;

        let meta_base_offset = if self.use_sq8 {
            let params_bytes = doc_count_usize
                .checked_mul(8)
                .ok_or_else(|| SutraError::InvalidHeader("SQ8 params byte size overflow".into()))?;
            let vec_bytes = doc_count_usize
                .checked_mul(self.dimension)
                .ok_or_else(|| SutraError::InvalidHeader("SQ8 vectors byte size overflow".into()))?;
            HEADER_SIZE
                .checked_add(params_bytes)
                .and_then(|v| v.checked_add(vec_bytes))
                .ok_or_else(|| SutraError::InvalidHeader("Metadata base offset overflow".into()))?
        } else {
            let vec_bytes = doc_count_usize
                .checked_mul(self.dimension)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| SutraError::InvalidHeader("Vector block byte size overflow".into()))?;
            HEADER_SIZE
                .checked_add(vec_bytes)
                .ok_or_else(|| SutraError::InvalidHeader("Metadata base offset overflow".into()))?
        };

        let mut meta_bytes = Vec::with_capacity(doc_count_usize * 128 + 2);
        meta_bytes.push(b'[');
        let mut payload_offsets: Vec<(u64, u32)> = Vec::with_capacity(doc_count_usize);
        let mut dir_ids: Vec<String> = Vec::with_capacity(doc_count_usize);
        let mut dir_namespaces: Vec<(u32, String)> = Vec::new();
        let mut multimodal_docs = RoaringBitmap::new();

        for i in 0..doc_count_usize {
            if i > 0 {
                meta_bytes.push(b',');
            }
            let obj_rel_start = meta_bytes.len();
            match &self.documents {
                DocumentStore::Lazy(l) if i < l.ids.len() && !l.overlay.contains_key(&i) => {
                    let &(old_off, old_len) = l.payload_offsets.get(i).ok_or_else(|| {
                        SutraError::InvalidHeader(format!("Lazy doc offset out of bounds: {}", i))
                    })?;
                    let raw_slice = l.mmap.try_get_metadata_slice(old_off, old_len)?;
                    meta_bytes.extend_from_slice(raw_slice);
                    dir_ids.push(l.ids[i].clone());
                    if let Some(ns) = l.namespaces.get(&i) {
                        dir_namespaces.push((i as u32, ns.clone()));
                    }
                    if l.multimodal_docs.contains(i as u32) {
                        multimodal_docs.insert(i as u32);
                    }
                }
                _ => {
                    let doc = self.documents.get(i).ok_or_else(|| {
                        SutraError::InvalidHeader(format!("Document missing at index {}", i))
                    })?;
                    serialize_doc_json(&mut meta_bytes, doc.as_ref())?;
                    dir_ids.push(doc.id.clone());
                    if let Some(ref ns) = doc.namespace {
                        dir_namespaces.push((i as u32, ns.clone()));
                    }
                    if doc.sparse_vector.is_some() || doc.colbert_tokens.is_some() {
                        multimodal_docs.insert(i as u32);
                    }
                }
            }
            let obj_len = u32::try_from(meta_bytes.len() - obj_rel_start)
                .map_err(|_| SutraError::InvalidHeader("Document payload length overflows u32".into()))?;
            let abs_off = u64::try_from(meta_base_offset + obj_rel_start)
                .map_err(|_| SutraError::InvalidHeader("Document payload offset overflows u64".into()))?;
            payload_offsets.push((abs_off, obj_len));
        }
        meta_bytes.push(b']');

        let had_mmap_vectors = !self.use_sq8 && self.vectors.has_mmap_backing();
        let was_lazy_docs = !self.use_sq8 && self.documents.is_lazy();

        let written = if self.use_sq8 {
            if self.sq8_vectors.len() != doc_count_usize {
                return Err(SutraError::DimensionMismatch {
                    expected: doc_count_usize,
                    got: self.sq8_vectors.len(),
                });
            }
            BinaryStorage::write_sq8_v4(
                &p,
                &self.sq8_vectors.params,
                &self.sq8_vectors.data,
                doc_count,
                dim,
                self.metric.as_str(),
                &meta_bytes,
            )?
        } else {
            self.ensure_vectors_accessible()?;
            let written = BinaryStorage::write_f32_from_store(
                &p,
                &self.vectors,
                doc_count,
                dim,
                self.metric.as_str(),
                &meta_bytes,
            )?;
            let new_mmap = Arc::new(MmapVectorStorage::open_lazy(&p)?);
            self.mmap_storage = Some(Arc::clone(&new_mmap));
            if had_mmap_vectors {
                self.vectors = VectorArena::from_mmap(Arc::clone(&new_mmap));
            }
            if was_lazy_docs {
                let ns_map: HashMap<usize, String> = dir_namespaces
                    .iter()
                    .map(|(idx, ns)| (*idx as usize, ns.clone()))
                    .collect();
                self.documents = DocumentStore::Lazy(Box::new(LazyDocState {
                    mmap: new_mmap,
                    ids: dir_ids.clone(),
                    namespaces: ns_map,
                    payload_offsets: payload_offsets.clone(),
                    multimodal_docs: multimodal_docs.clone(),
                    overlay: HashMap::new(),
                    appended: Vec::new(),
                }));
            }
            written
        };

        if let Some(ref mut wal) = self.wal {
            wal.clear()?;
        }

        let parent_crc32 = if let Some(ref mmap) = self.mmap_storage {
            mmap.header().crc32
        } else {
            MmapVectorStorage::open_lazy(&p)?.header().crc32
        };

        let ns_refs: Vec<(u32, &str)> = dir_namespaces
            .iter()
            .map(|(idx, s)| (*idx, s.as_str()))
            .collect();
        let persisted = PersistedIndexes {
            hnsw: self.hnsw.as_ref(),
            ivf: self.ivf.as_ref(),
            bq: if self.use_bq {
                Some((&self.bq_vectors, self.bq_centroid.as_deref()))
            } else {
                None
            },
            pq: if self.use_pq {
                self.pq_codebook
                    .as_ref()
                    .map(|cb| (&self.pq_vectors, cb))
            } else {
                None
            },
            colbert_centroids: self
                .colbert_index
                .centroids
                .as_ref()
                .map(|cc| (self.colbert_index.token_dim, cc)),
            metadata_index: Some(&self.metadata_index),
            bm25: Some(&self.bm25),
            doc_directory: Some(PersistedDocDirectory {
                ids: &dir_ids,
                namespaces: ns_refs,
                payload_offsets: &payload_offsets,
                multimodal_docs: &multimodal_docs,
            }),
            dirty_index: self.dirty_index,
        };
        let _idx_written = IndexStorage::write_for_parent(
            &p,
            doc_count,
            dim,
            parent_crc32,
            &persisted,
        )?;
        if !self.use_sq8 && self.last_hnsw_quantization != HnswQuantization::Fp32 {
            self.maybe_evict_fp32_arena();
        }

        Ok(written)
    }

    pub fn load<P: AsRef<Path>>(&mut self, path: Option<P>) -> Result<usize, SutraError> {
        validate_collection_name(&self.name)?;
        let p = match path {
            Some(ref path_ref) => path_ref.as_ref().to_path_buf(),
            None => match self.storage_path {
                Some(ref sp) => sp.clone(),
                None => return Err(SutraError::Io(std::io::Error::new(std::io::ErrorKind::NotFound, "No storage path"))),
            },
        };
        if self.dir_lock.is_none() {
            self.dir_lock = Some(CollectionDirLock::acquire(&p)?);
        }

        let lsm_dir = lsm_dir_for_storage(&p);
        let manifest_path = manifest_path_for(&lsm_dir);
        if manifest_path.is_file() {
            let manifest = CollectionManifest::load(&manifest_path)?
                .ok_or_else(|| SutraError::InvalidHeader("Missing LSM manifest".into()))?;
            if manifest.dimension > 0 {
                self.dimension = manifest.dimension;
            }
            if !manifest.metric.is_empty() {
                if let Ok(m) = Metric::from_str(&manifest.metric) {
                    self.metric = m;
                }
            }
            let saved_analyzer = self.bm25.analyzer.clone();
            let saved_k1 = self.bm25.k1;
            let saved_b = self.bm25.b;

            self.reset_memtable_state(false);
            self.doc_locator.clear();
            self.bm25 = BM25Index::with_analyzer(saved_k1, saved_b, saved_analyzer.clone());
            self.pq_codebook = None;
            self.use_sq8 = false;
            self.use_bq = false;
            self.use_pq = false;

            let segs_root = segments_dir_for(&lsm_dir);
            let mut loaded_segs = Vec::with_capacity(manifest.segments.len());
            let mut active_seg_dirs: HashSet<String> = HashSet::with_capacity(manifest.segments.len());
            for seg_meta in &manifest.segments {
                active_seg_dirs.insert(seg_meta.dir_name.clone());
                let seg_dir = segs_root.join(&seg_meta.dir_name);
                let seg = SealedSegment::open(&seg_dir, Some(seg_meta.clone()), &saved_analyzer)?;
                self.dimension = seg.dimension;
                self.metric = seg.metric;
                for (local_idx, id) in seg.ids.iter().enumerate() {
                    if !seg.is_tombstoned(local_idx) {
                        if let Some(DocLocation::Sealed {
                            segment_id: prev_sid,
                            local_idx: prev_idx,
                        }) = self.doc_locator.insert(
                            id.clone(),
                            DocLocation::Sealed {
                                segment_id: seg.segment_id,
                                local_idx,
                            },
                        ) {
                            if let Some(prev_seg) = loaded_segs
                                .iter()
                                .find(|s: &&Arc<SealedSegment>| s.segment_id == prev_sid)
                            {
                                let _ = prev_seg.mark_tombstone(prev_idx);
                            }
                        }
                    }
                }
                if let Some(ref h) = seg.hnsw {
                    self.last_hnsw_config = Some(h.config.clone());
                    self.last_hnsw_quantization = h.quantization;
                }
                if seg.use_bq {
                    self.use_bq = true;
                    if let Some(ref c) = seg.bq_centroid {
                        self.bq_centroid = Some(c.clone());
                    }
                }
                if seg.use_sq8 {
                    self.use_sq8 = true;
                }
                if seg.use_pq {
                    self.use_pq = true;
                    if let Some(ref cb) = seg.pq_codebook {
                        self.pq_codebook = Some(cb.clone());
                        self.pq_vectors = PQArena::new(cb.m);
                    }
                }
                loaded_segs.push(seg);
            }

            // Reclaim orphan `.tmp_*` or unreferenced `seg_*` directories left by prior crash mid-flush/compaction
            if segs_root.is_dir() {
                if let Ok(entries) = std::fs::read_dir(&segs_root) {
                    for entry in entries.flatten() {
                        let path = entry.path();
                        let name = entry.file_name().to_string_lossy().into_owned();
                        if path.is_dir() && (name.starts_with(".tmp_") || !active_seg_dirs.contains(&name)) {
                            let _ = std::fs::remove_dir_all(&path);
                        }
                    }
                }
            }

            {
                let mut guard = self.sealed.write().map_err(|_| {
                    SutraError::InvalidQuery("Sealed segments lock poisoned".into())
                })?;
                *guard = loaded_segs;
            }
            if let Some(ref cfg) = self.last_hnsw_config {
                self.hnsw = Some(HNSWIndex::new_with_quantization(
                    cfg.clone(),
                    self.last_hnsw_quantization,
                ));
            }
            self.current_lsn = manifest.flushed_lsn;
            self.memtable_min_lsn = manifest.flushed_lsn.saturating_add(1);
            self.lsm_manifest = Some(manifest);
            self.replay_wal_if_present()?;
            return Ok(self.count());
        }

        let storage = Arc::new(MmapVectorStorage::open_lazy(&p)?);
        let header = storage.header().clone();
        self.dimension = header.dimension as usize;
        self.metric = Metric::from_str(&header.metric)?;

        let mut restored_idx = IndexStorage::read_for_parent(
            &p,
            header.doc_count,
            header.dimension,
            header.crc32,
        )?;

        let doc_count = header.doc_count as usize;
        let saved_analyzer = self.bm25.analyzer.clone();
        let saved_k1 = self.bm25.k1;
        let saved_b = self.bm25.b;

        self.documents.clear();
        self.vectors = VectorArena::new(self.dimension);
        self.mmap_storage = None;
        self.vectors_evicted = false;
        self.id_to_index.clear();
        self.tombstones.clear();
        self.memtable_tombstone_count = 0;
        self.bm25 = BM25Index::with_analyzer(saved_k1, saved_b, saved_analyzer.clone());
        self.metadata_index.clear();
        self.sparse_index = crate::sparse::SparseIndex::new();
        self.colbert_index = crate::colbert::ColbertIndex::new(self.dimension);
        self.sq8_vectors = SQ8Arena::new(self.dimension);
        self.bq_vectors = BQArena::new(self.dimension);
        self.bq_centroid = None;
        self.pq_vectors = PQArena::new(0);
        self.pq_codebook = None;
        self.use_sq8 = false;
        self.use_bq = false;
        self.use_pq = false;
        self.hnsw = None;
        self.ivf = None;
        self.dirty_index = false;

        let mut has_persisted_colbert_centroids = false;
        if let Some(ref mut sidecar) = restored_idx {
            if let Some((token_dim, cc)) = sidecar.colbert_centroids.take() {
                if token_dim == self.dimension {
                    self.colbert_index.centroids = Some(cc);
                    self.colbert_index.is_trained = true;
                    has_persisted_colbert_centroids = true;
                }
            }
        }

        let hnsw_quant_on_disk = restored_idx
            .as_ref()
            .and_then(|s| s.hnsw.as_ref())
            .map(|h| h.quantization)
            .unwrap_or(HnswQuantization::Fp32);

        let is_v4_sq8 = header.magic == *HEADER_MAGIC_V4 && header.quant_mode == 1;
        if is_v4_sq8 {
            self.sq8_vectors.reserve(doc_count);
        }

        let can_use_v2_lazy = match restored_idx.as_ref() {
            Some(sidecar) => {
                sidecar.doc_directory.is_some()
                    && sidecar.metadata_index.is_some()
                    && sidecar
                        .bm25
                        .as_ref()
                        .is_some_and(|b| b.analyzer.config == saved_analyzer.config)
            }
            None => false,
        };

        if can_use_v2_lazy {
            let sidecar = restored_idx.as_mut().unwrap();
            let doc_dir = sidecar.doc_directory.take().unwrap();
            let meta_idx = sidecar.metadata_index.take().unwrap();
            let bm25_restored = sidecar.bm25.take().unwrap();

            if doc_dir.ids.len() != doc_count || doc_dir.payload_offsets.len() != doc_count {
                return Err(SutraError::InvalidHeader(format!(
                    "Sidecar doc directory count mismatch: header={}, ids={}, offsets={}",
                    doc_count,
                    doc_dir.ids.len(),
                    doc_dir.payload_offsets.len()
                )));
            }
            let min_off = storage.metadata_offset() as u64;
            let max_end = storage.payload_end() as u64;
            for &(off, len) in &doc_dir.payload_offsets {
                let end = off
                    .checked_add(len as u64)
                    .ok_or_else(|| SutraError::InvalidHeader("Payload offset overflow".into()))?;
                if off < min_off || end > max_end {
                    return Err(SutraError::InvalidHeader(
                        "Sidecar payload offset outside .sutra metadata region".into(),
                    ));
                }
            }

            if header.quant_mode == 0 {
                self.vectors = VectorArena::from_mmap(Arc::clone(&storage));
            } else if is_v4_sq8 {
                self.vectors.data.reserve(doc_count * self.dimension);
                for i in 0..doc_count {
                    let (min_val, scale) = storage.get_sq8_params(i)?;
                    let data = storage.try_get_vector_sq8(i)?;
                    self.sq8_vectors.push_raw(data, min_val, scale);
                    let mut dequant = Vec::with_capacity(self.dimension);
                    for &b in data {
                        dequant.push(min_val + (b as f32) * scale);
                    }
                    self.vectors.push_slice(&dequant);
                }
                self.use_sq8 = true;
            } else {
                self.vectors.data.reserve(doc_count * self.dimension);
                for i in 0..doc_count {
                    let sq8_slice = storage.try_get_vector_sq8(i)?;
                    let vec: Vec<f32> = sq8_slice.iter().map(|&b| (b as f32) / 255.0).collect();
                    self.vectors.push_slice(&vec);
                }
                self.enable_sq8();
            }

            self.id_to_index.reserve(doc_count);
            for (i, id) in doc_dir.ids.iter().enumerate() {
                self.id_to_index.insert(id.clone(), i);
            }

            for idx_u32 in doc_dir.multimodal_docs.iter() {
                let idx = idx_u32 as usize;
                if idx < doc_count {
                    let (off, len) = doc_dir.payload_offsets[idx];
                    let slice = storage.try_get_metadata_slice(off, len)?;
                    let doc = parse_persisted_doc_slice(slice)?;
                    if let Some(ref sv) = doc.sparse_vector {
                        self.sparse_index.add_document(idx_u32, sv);
                    }
                    if let Some(ref tokens) = doc.colbert_tokens {
                        if has_persisted_colbert_centroids {
                            self.colbert_index.restore_document_tokens(idx_u32, tokens.clone())?;
                        } else {
                            self.colbert_index.try_add_document(idx_u32, tokens.clone())?;
                        }
                    }
                }
            }

            self.documents = DocumentStore::Lazy(Box::new(LazyDocState {
                mmap: Arc::clone(&storage),
                ids: doc_dir.ids,
                namespaces: doc_dir.namespaces,
                payload_offsets: doc_dir.payload_offsets,
                multimodal_docs: doc_dir.multimodal_docs,
                overlay: HashMap::new(),
                appended: Vec::new(),
            }));
            self.tombstones = vec![false; doc_count];
            self.memtable_tombstone_count = 0;
            self.metadata_index = meta_idx;
            self.bm25 = bm25_restored;
        } else {
            let doc_vals: Vec<Value> = serde_json::from_slice(storage.metadata_bytes())
                .map_err(|e| SutraError::Serialization(e.to_string()))?;
            if doc_vals.len() != doc_count {
                return Err(SutraError::InvalidHeader(format!(
                    "Metadata document count mismatch: header={}, metadata={}",
                    doc_count,
                    doc_vals.len()
                )));
            }

            if header.quant_mode == 0 {
                self.vectors = VectorArena::from_mmap(Arc::clone(&storage));
            } else {
                self.vectors.data.reserve(doc_count * self.dimension);
            }

            let mut heap_docs = Vec::with_capacity(doc_count);
            self.id_to_index.reserve(doc_count);
            for (i, d_val) in doc_vals.iter().enumerate() {
                if is_v4_sq8 {
                    let (min_val, scale) = storage.get_sq8_params(i)?;
                    let data = storage.try_get_vector_sq8(i)?;
                    self.sq8_vectors.push_raw(data, min_val, scale);
                    let mut dequant = Vec::with_capacity(self.dimension);
                    for &b in data {
                        dequant.push(min_val + (b as f32) * scale);
                    }
                    self.vectors.push_slice(&dequant);
                } else if header.quant_mode == 1 {
                    let sq8_slice = storage.try_get_vector_sq8(i)?;
                    let vec: Vec<f32> = sq8_slice.iter().map(|&b| (b as f32) / 255.0).collect();
                    self.vectors.push_slice(&vec);
                }

                let doc = parse_doc_from_value(d_val)?;
                if let Some(ref sv) = doc.sparse_vector {
                    self.sparse_index.add_document(i as u32, sv);
                }
                if let Some(ref tokens) = doc.colbert_tokens {
                    if has_persisted_colbert_centroids {
                        self.colbert_index.restore_document_tokens(i as u32, tokens.clone())?;
                    } else {
                        self.colbert_index.try_add_document(i as u32, tokens.clone())?;
                    }
                }

                self.id_to_index.insert(doc.id.clone(), i);
                self.metadata_index.index_document(i as u32, &doc.metadata);
                heap_docs.push(doc);
                self.tombstones.push(false);
            }
            self.documents = DocumentStore::Heap(heap_docs);

            if is_v4_sq8 {
                self.use_sq8 = true;
            } else if header.quant_mode == 1 {
                self.enable_sq8();
            }

            let corpus: Vec<String> = match &self.documents {
                DocumentStore::Heap(v) => v.iter().map(|d| d.text.clone()).collect(),
                DocumentStore::Lazy(_) => unreachable!(),
            };
            self.bm25.add_documents(&corpus);
        }

        if let Some(sidecar) = restored_idx {
            self.hnsw = sidecar.hnsw;
            self.ivf = sidecar.ivf;
            if let Some((bq_arena, centroid)) = sidecar.bq {
                self.bq_vectors = bq_arena;
                self.bq_centroid = centroid;
                self.use_bq = true;
            }
            if let Some((pq_arena, pq_codebook)) = sidecar.pq {
                self.pq_vectors = pq_arena;
                self.pq_codebook = Some(pq_codebook);
                self.use_pq = true;
            }
            self.dirty_index = sidecar.dirty_index;
        }

        self.doc_locator.clear();
        for (id, &idx) in &self.id_to_index {
            self.doc_locator.insert(id.clone(), DocLocation::Memtable(idx));
        }

        if header.quant_mode == 0 {
            self.mmap_storage = Some(Arc::clone(&storage));
        }
        self.last_hnsw_quantization = self
            .hnsw
            .as_ref()
            .map(|h| h.quantization)
            .unwrap_or(hnsw_quant_on_disk);
        // Materialize persisted SQ8 codes BEFORE WAL replay so SQ8-HNSW WAL inserts stay slot-aligned
        if self.last_hnsw_quantization == HnswQuantization::Sq8
            && self.sq8_vectors.len() != doc_count
            && header.quant_mode == 0
        {
            let mut arena = SQ8Arena::new(self.dimension);
            arena.reserve(doc_count);
            for i in 0..doc_count {
                arena.push_vec(storage.try_get_vector_f32(i)?);
            }
            self.sq8_vectors = arena;
        }

        let wal_applied = self.replay_wal_if_present()?;
        if wal_applied == 0 && self.last_hnsw_quantization != HnswQuantization::Fp32 {
            if header.quant_mode == 0 {
                self.maybe_evict_fp32_arena();
            } else {
                self.vectors.clear();
                self.vectors.shrink_to_fit();
                self.vectors_evicted = true;
            }
        }
        Ok(self.count())
    }

    pub fn compact(&mut self) -> Result<(), SutraError> {
        let Some(_flight_guard) = CompactionFlightGuard::try_acquire(&self.compaction_in_flight) else {
            return Ok(());
        };
        let _ = self.expire_stale_documents()?;
        if self.has_sealed_segments() {
            self.compact_segments_unguarded(Some(0.0))?;
        }
        let has_tombstones = self.memtable_tombstone_count > 0;
        if !has_tombstones {
            if let Some(ref mut hnsw) = self.hnsw {
                hnsw.compact_tombstones();
            }
            self.bm25.compact_postings();
            return Ok(());
        }

        self.ensure_vectors_in_ram()?;
        self.mmap_storage = None;

        let prev_hnsw_cfg = self.hnsw.as_ref().map(|h| h.config.clone());
        let prev_hnsw_quant = self
            .hnsw
            .as_ref()
            .map(|h| h.quantization)
            .unwrap_or(self.last_hnsw_quantization);
        let prev_ivf_cfg = self.ivf.as_ref().map(|ivf| ivf.config.clone());

        let old_docs = self.documents.drain_all()?;
        let mut new_docs = Vec::with_capacity(old_docs.len());
        let mut new_vecs = VectorArena::new(self.dimension);
        let mut new_id_map = HashMap::new();
        let mut new_bm25 = BM25Index::with_analyzer(self.bm25.k1, self.bm25.b, self.bm25.analyzer.clone());
        let mut new_meta_idx = crate::filter::SecondaryMetadataIndex::new();
        let mut new_sparse_idx = crate::sparse::SparseIndex::new();
        let mut new_colbert_idx = crate::colbert::ColbertIndex::new(self.colbert_index.token_dim);
        if let Some(ref old_centroids) = self.colbert_index.centroids {
            new_colbert_idx.centroids = Some(crate::colbert::ColbertCentroids {
                centroids: old_centroids.centroids.clone(),
                postings: HashMap::new(),
            });
            new_colbert_idx.is_trained = true;
        }

        for (i, doc) in old_docs.into_iter().enumerate() {
            if i < self.tombstones.len() && self.tombstones[i] {
                continue;
            }
            let idx = new_docs.len();
            new_id_map.insert(doc.id.clone(), idx);
            new_meta_idx.index_document(idx as u32, &doc.metadata);
            if let Some(ref sv) = doc.sparse_vector {
                new_sparse_idx.add_document(idx as u32, sv);
            }
            if let Some(ref tokens) = doc.colbert_tokens {
                new_colbert_idx.try_add_document(idx as u32, tokens.clone())?;
            }
            new_vecs.push_slice(&self.vectors[i]);
            new_docs.push(doc);
        }

        let corpus: Vec<String> = new_docs.iter().map(|d| d.text.clone()).collect();
        new_bm25.add_documents(&corpus);

        self.documents = DocumentStore::Heap(new_docs);
        self.vectors = new_vecs;
        self.id_to_index = new_id_map.clone();
        self.doc_locator.retain(|_, loc| !matches!(loc, DocLocation::Memtable(_)));
        for (id, idx) in new_id_map {
            self.doc_locator.insert(id, DocLocation::Memtable(idx));
        }
        self.tombstones = vec![false; self.documents.len()];
        self.memtable_tombstone_count = 0;
        self.bm25 = new_bm25;
        self.metadata_index = new_meta_idx;
        self.sparse_index = new_sparse_idx;
        self.colbert_index = new_colbert_idx;
        if self.use_sq8 {
            self.sq8_vectors = SQ8Arena::from_flat_f32(&self.vectors.data, self.dimension);
        }
        if self.use_bq {
            self.bq_centroid = self.compute_bq_centroid();
            self.bq_vectors = BQArena::from_flat_f32(
                &self.vectors.data,
                self.dimension,
                self.bq_centroid.as_deref(),
            );
        }
        if self.use_pq {
            if let Some(ref cb) = self.pq_codebook {
                let codes = cb.try_encode_flat(&self.vectors.data, self.documents.len())?;
                self.pq_vectors = PQArena { codes, m: cb.m };
            }
        }
        self.hnsw = None;
        self.ivf = None;
        self.dirty_index = false;
        if let Some(hnsw_cfg) = prev_hnsw_cfg {
            self.build_hnsw_with_quantization(Some(hnsw_cfg), prev_hnsw_quant)?;
        }
        if let Some(ivf_cfg) = prev_ivf_cfg {
            if !self.vectors.is_empty() {
                self.build_ivf(Some(ivf_cfg))?;
            }
        }
        Ok(())
    }

    pub fn stats(&self) -> Value {
        let mem_active = self.memtable_active_count();
        let (
            sealed_count,
            sealed_total_docs,
            sealed_active_docs,
            sealed_vec_bytes,
            sealed_mmap_bytes,
            sealed_quant_bytes,
            sealed_all_evicted,
        ) = if let Ok(guard) = self.sealed.read() {
            let mut tot_docs = 0usize;
            let mut act_docs = 0usize;
            let mut vec_b = 0usize;
            let mut mmap_b = 0usize;
            let mut quant_b = 0usize;
            let mut all_evicted = !guard.is_empty();
            for seg in guard.iter() {
                tot_docs += seg.doc_count;
                act_docs += seg.active_count();
                vec_b += seg.vectors.heap_bytes();
                if seg.mmap.header().quant_mode == 0 {
                    mmap_b += seg.doc_count * seg.dimension * 4;
                }
                if !seg.sq8_vectors.is_empty() {
                    quant_b += seg.sq8_vectors.data.len() + seg.sq8_vectors.params.len() * 8;
                }
                if !seg.bq_vectors.is_empty() {
                    quant_b += seg.bq_vectors.bits.len() * 8;
                }
                if seg.use_pq {
                    quant_b += seg.pq_vectors.codes.len();
                }
                if !seg.vectors_evicted {
                    all_evicted = false;
                }
            }
            (
                guard.len(),
                tot_docs,
                act_docs,
                vec_b,
                mmap_b,
                quant_b,
                all_evicted,
            )
        } else {
            (0, 0, 0, 0, 0, 0, false)
        };

        let active_count = mem_active + sealed_active_docs;
        let total_records = self.documents.len() + sealed_total_docs;
        let vector_bytes = self.vectors.heap_bytes() + sealed_vec_bytes;
        let mem_mmap_bytes = self
            .mmap_storage
            .as_ref()
            .filter(|m| m.header().quant_mode == 0)
            .map(|m| m.doc_count() * self.dimension * 4)
            .unwrap_or_else(|| self.vectors.mmap_count() * self.dimension * 4);
        let vector_mmap_bytes = mem_mmap_bytes + sealed_mmap_bytes;
        let sq8_bytes = if self.use_sq8 || !self.sq8_vectors.is_empty() {
            self.sq8_vectors.data.len() + self.sq8_vectors.params.len() * 8
        } else {
            0
        };
        let bq_bytes = if self.use_bq || !self.bq_vectors.is_empty() {
            self.bq_vectors.bits.len() * 8
        } else {
            0
        };
        let pq_bytes = if self.use_pq { self.pq_vectors.codes.len() } else { 0 };
        let total_vec_bytes = vector_bytes + sq8_bytes + bq_bytes + pq_bytes + sealed_quant_bytes;
        let any_evicted = self.vectors_evicted || sealed_all_evicted;

        let mut stats = serde_json::json!({
            "name": self.name,
            "count": active_count,
            "total_records": total_records,
            "tombstones": total_records.saturating_sub(active_count),
            "segments": sealed_count,
            "sealed_documents": sealed_active_docs,
            "memtable_documents": mem_active,
            "memtable_max_docs": self.memtable_max_docs,
            "flushed_lsn": self.lsm_manifest.as_ref().map(|m| m.flushed_lsn).unwrap_or(0),
            "generation": self.lsm_manifest.as_ref().map(|m| m.generation).unwrap_or(0),
            "remote_synced_lsn": self.lsm_manifest.as_ref().map(|m| m.remote_synced_lsn).unwrap_or(0),
            "current_lsn": self.current_lsn,
            "dimension": self.dimension,
            "metric": self.metric.as_str(),
            "enable_wal": self.wal.is_some(),
            "vector_memory_bytes": total_vec_bytes,
            "vector_memory_mb": ((total_vec_bytes) as f64) / (1024.0 * 1024.0),
            "vector_mmap_bytes": vector_mmap_bytes,
            "vectors_evicted": any_evicted,
            "lazy_documents": self.documents.is_lazy(),
            "quantized_sq8": self.use_sq8,
            "quantized_bq": self.use_bq,
            "quantized_pq": self.use_pq,
            "pq_m": self.pq_codebook.as_ref().map(|cb| cb.m),
            "has_hnsw": self.hnsw.is_some(),
            "has_ivf": self.ivf.is_some(),
            "simd_level": crate::distance::simd::detect_simd_capabilities().to_string(),
            "analyzer": {
                "language": self.bm25.analyzer.config.language,
                "stemmer": self.bm25.analyzer.config.stemmer,
                "stopwords": self.bm25.analyzer.config.stopwords,
                "split_identifiers": self.bm25.analyzer.config.split_identifiers,
                "cjk_bigrams": self.bm25.analyzer.config.cjk_bigrams,
            }
        });
        if let Some(ref ivf) = self.ivf {
            if let Some(obj) = stats.as_object_mut() {
                obj.insert(
                    "ann".to_string(),
                    serde_json::json!({
                        "trained": ivf.is_trained,
                        "n_lists": ivf.centroids.len(),
                        "nprobe": ivf.config.nprobe,
                        "n_vectors": ivf.n_vectors,
                        "dirty": self.dirty_index,
                    }),
                );
            }
        }
        if let Some(ref hnsw) = self.hnsw {
            if let Some(obj) = stats.as_object_mut() {
                let hnsw_bytes = hnsw.memory_bytes();
                obj.insert(
                    "hnsw".to_string(),
                    serde_json::json!({
                        "count": active_count,
                        "layers": hnsw.layers.len(),
                        "m": hnsw.config.m,
                        "ef_construction": hnsw.config.ef_construction,
                        "ef_search": hnsw.config.ef_search,
                        "quantization": hnsw.quantization.as_str(),
                        "dirty": self.dirty_index,
                        "memory_bytes": hnsw_bytes,
                        "memory_mb": (hnsw_bytes as f64) / (1024.0 * 1024.0),
                    }),
                );
            }
        }
        stats
    }
}

impl Drop for NativeCollection {
    fn drop(&mut self) {
        if let Some(ref mut wal) = self.wal {
            let _ = wal.flush();
        }
    }
}

/// Fuses per-modality top-K lists (`dense`, `bm25`, `sparse`, `colbert`) across multiple shards
/// or LSM segments in a single global pass using Reciprocal Rank Fusion (or linear score fusion).
#[allow(clippy::too_many_arguments)]
pub fn merge_segment_query_outputs(
    all_outputs: Vec<SegmentQueryOutput>,
    top_k: usize,
    alpha: Option<f32>,
    rrf_constant: usize,
    dense_weight: f32,
    bm25_weight: f32,
    sparse_weight: f32,
    colbert_weight: f32,
) -> Vec<NativeSearchResult> {
    if top_k == 0 {
        return Vec::new();
    }
    struct MergedCand {
        doc: NativeSearchResult,
        dense: Option<f32>,
        bm25: Option<f32>,
        sparse: Option<f32>,
        colbert: Option<f32>,
    }
    let mut by_id: HashMap<String, MergedCand> = HashMap::new();
    let mut dense_map: HashMap<String, f32> = HashMap::new();
    let mut bm25_map: HashMap<String, f32> = HashMap::new();
    let mut sparse_map: HashMap<String, f32> = HashMap::new();
    let mut colbert_map: HashMap<String, f32> = HashMap::new();

    for out in all_outputs {
        for (r, sc) in out.dense_candidates {
            let id = r.id.clone();
            let entry = by_id.entry(id.clone()).or_insert_with(|| MergedCand {
                doc: r,
                dense: None,
                bm25: None,
                sparse: None,
                colbert: None,
            });
            let prev = dense_map.entry(id).or_insert(f32::NEG_INFINITY);
            if sc > *prev {
                *prev = sc;
                entry.dense = Some(sc);
            }
        }
        for (r, sc) in out.bm25_candidates {
            let id = r.id.clone();
            let entry = by_id.entry(id.clone()).or_insert_with(|| MergedCand {
                doc: r,
                dense: None,
                bm25: None,
                sparse: None,
                colbert: None,
            });
            let prev = bm25_map.entry(id).or_insert(f32::NEG_INFINITY);
            if sc > *prev {
                *prev = sc;
                entry.bm25 = Some(sc);
            }
        }
        for (r, sc) in out.sparse_candidates {
            let id = r.id.clone();
            let entry = by_id.entry(id.clone()).or_insert_with(|| MergedCand {
                doc: r,
                dense: None,
                bm25: None,
                sparse: None,
                colbert: None,
            });
            let prev = sparse_map.entry(id).or_insert(f32::NEG_INFINITY);
            if sc > *prev {
                *prev = sc;
                entry.sparse = Some(sc);
            }
        }
        for (r, sc) in out.colbert_candidates {
            let id = r.id.clone();
            let entry = by_id.entry(id.clone()).or_insert_with(|| MergedCand {
                doc: r,
                dense: None,
                bm25: None,
                sparse: None,
                colbert: None,
            });
            let prev = colbert_map.entry(id).or_insert(f32::NEG_INFINITY);
            if sc > *prev {
                *prev = sc;
                entry.colbert = Some(sc);
            }
        }
    }

    let mut dense_list: Vec<(String, f32)> = dense_map.into_iter().collect();
    let mut bm25_list: Vec<(String, f32)> = bm25_map.into_iter().filter(|&(_, s)| s > 0.0).collect();
    let mut sparse_list: Vec<(String, f32)> = sparse_map.into_iter().filter(|&(_, s)| s > 0.0).collect();
    let mut colbert_list: Vec<(String, f32)> = colbert_map.into_iter().filter(|&(_, s)| s > 0.0).collect();

    let m_bound = (top_k * 4).min(200).max(top_k);
    let sort_desc = |list: &mut Vec<(String, f32)>| {
        list.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        list.truncate(m_bound);
    };
    sort_desc(&mut dense_list);
    sort_desc(&mut bm25_list);
    sort_desc(&mut sparse_list);
    sort_desc(&mut colbert_list);

    let k_const = rrf_constant.max(1) as f32;
    let mut total_scores: HashMap<String, f32> = HashMap::with_capacity(by_id.len());

    if let Some(a) = alpha {
        let a = a.clamp(0.0, 1.0);
        let normalize_minmax = |list: &[(String, f32)], single_val: f32| -> HashMap<String, f32> {
            if list.is_empty() {
                return HashMap::new();
            }
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &(_, s) in list {
                if s.is_finite() {
                    lo = lo.min(s);
                    hi = hi.max(s);
                }
            }
            if hi > lo {
                let span = (hi - lo).max(1e-12);
                list.iter()
                    .map(|(id, s)| (id.clone(), if s.is_finite() { (s - lo) / span } else { 0.0 }))
                    .collect()
            } else if lo.is_finite() {
                list.iter().map(|(id, _)| (id.clone(), single_val)).collect()
            } else {
                HashMap::new()
            }
        };
        let dn = normalize_minmax(&dense_list, 1.0);
        let bn = normalize_minmax(&bm25_list, 0.0);
        for id in by_id.keys() {
            let ds = dn.get(id).copied().unwrap_or(0.0);
            let bs = bn.get(id).copied().unwrap_or(0.0);
            total_scores.insert(id.clone(), a * ds + (1.0 - a) * bs);
        }
    } else {
        let mut apply_rrf_ranks = |list: Vec<(String, f32)>, weight: f32| {
            if weight <= 0.0 || list.is_empty() {
                return;
            }
            let all_non_pos = list.iter().all(|&(_, s)| s <= 0.0);
            let mut rank = 0usize;
            for (id, sc) in list {
                if sc > 0.0 || all_non_pos {
                    rank += 1;
                    *total_scores.entry(id).or_insert(0.0) +=
                        weight / (k_const + (rank as f32));
                }
            }
        };
        apply_rrf_ranks(dense_list, dense_weight);
        apply_rrf_ranks(bm25_list, bm25_weight);
        apply_rrf_ranks(sparse_list, sparse_weight);
        apply_rrf_ranks(colbert_list, colbert_weight);
    }

    let mut ranked: Vec<(String, f32)> = total_scores.into_iter().collect();
    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    ranked.truncate(top_k);

    let mut out = Vec::with_capacity(ranked.len());
    for (id, fused_score) in ranked {
        if let Some(mc) = by_id.remove(&id) {
            let mut res = mc.doc;
            res.score = fused_score;
            res.dense_score = mc.dense;
            res.bm25_score = mc.bm25;
            res.sparse_score = mc.sparse;
            res.colbert_score = mc.colbert;
            out.push(res);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_ttl_hides_expired_docs_and_compact_reclaims_memtable_and_sealed() {
        let dir = tempdir().unwrap();
        let storage = dir.path().join("ttl_col");
        let mut col =
            NativeCollection::new("ttl_col".to_string(), 4, Metric::Cosine, Some(storage), true)
                .unwrap();

        let now_s = current_epoch_s();
        let v = vec![1.0f32, 0.0, 0.0, 0.0];

        col.upsert_with_options(
            vec![
                NativeDocument {
                    id: "d_live".into(),
                    text: "alpha memory item".into(),
                    metadata: serde_json::json!({"tag": "mem"}),
                    namespace: None,
                    sparse_vector: None,
                    colbert_tokens: None,
                },
                NativeDocument {
                    id: "d_past".into(),
                    text: "alpha memory item".into(),
                    metadata: serde_json::json!({"tag": "mem", "expires_at": now_s.saturating_sub(30)}),
                    namespace: None,
                    sparse_vector: None,
                    colbert_tokens: None,
                },
                NativeDocument {
                    id: "d_ttl".into(),
                    text: "alpha memory item".into(),
                    metadata: serde_json::json!({"tag": "mem"}),
                    namespace: None,
                    sparse_vector: None,
                    colbert_tokens: None,
                },
            ],
            vec![v.clone(), v.clone(), v.clone()],
            &[
                UpsertDocMeta::default(),
                UpsertDocMeta::default(),
                UpsertDocMeta {
                    ttl_secs: Some(3600),
                    ..Default::default()
                },
            ],
        )
        .unwrap();

        let d_ttl_doc = col.get_document_by_id("d_ttl").unwrap();
        assert!(
            d_ttl_doc
                .metadata
                .get("expires_at")
                .and_then(|x| x.as_u64())
                .is_some_and(|ts| ts >= now_s + 3500)
        );

        col.build_hnsw(None).unwrap();
        assert_eq!(col.count(), 2);

        // Unfiltered HNSW, exact filtered HNSW, and hybrid BM25+Vector must all hide d_past
        let hits_unfiltered = col
            .query(Some(&v), None, None, None, None, None, 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, true)
            .unwrap();
        assert_eq!(hits_unfiltered.len(), 2);
        assert!(hits_unfiltered.iter().all(|r| r.id != "d_past"));

        let flt = serde_json::json!({"tag": "mem"});
        let hits_filtered = col
            .query(Some(&v), None, None, None, None, Some(&flt), 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, true)
            .unwrap();
        assert_eq!(hits_filtered.len(), 2);
        assert!(hits_filtered.iter().all(|r| r.id != "d_past"));

        let hits_hybrid = col
            .query(
                Some(&v),
                Some("alpha memory"),
                None,
                None,
                None,
                Some(&flt),
                10,
                true,
                None,
                60,
                1.0,
                1.0,
                1.0,
                1.0,
                true,
            )
            .unwrap();
        assert_eq!(hits_hybrid.len(), 2);
        assert!(hits_hybrid.iter().all(|r| r.id != "d_past"));

        col.compact().unwrap();
        assert_eq!(col.count(), 2);
        assert!(col.get_document_by_id("d_past").is_none());

        // Flush to sealed segment and verify sealed segment TTL filtering + compaction reclaim
        col.insert(
            vec![NativeDocument {
                id: "s_past".into(),
                text: "alpha memory item".into(),
                metadata: serde_json::json!({"tag": "seg", "expires_at": now_s.saturating_sub(5)}),
                namespace: None,
                sparse_vector: None,
                colbert_tokens: None,
            }],
            vec![v.clone()],
        )
        .unwrap();
        col.flush_memtable_for_shutdown().unwrap();
        assert_eq!(col.count(), 2);

        let seg_flt = serde_json::json!({"tag": "seg"});
        let seg_hits = col
            .query(Some(&v), Some("alpha"), None, None, None, Some(&seg_flt), 10, true, None, 60, 1.0, 1.0, 1.0, 1.0, true)
            .unwrap();
        assert!(seg_hits.is_empty());

        let all_hits = col
            .query(Some(&v), None, None, None, None, None, 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, true)
            .unwrap();
        assert_eq!(all_hits.len(), 2);
        assert!(all_hits.iter().all(|r| r.id != "s_past"));

        assert!(col.should_auto_compact());
        col.compact().unwrap();
        assert_eq!(col.count(), 2);
        assert!(col.get_document_by_id("s_past").is_none());

        // Auto-compaction on flush reclaims expired docs automatically when >25% stale
        col.insert(
            vec![NativeDocument {
                id: "s_past_auto".into(),
                text: "alpha auto expire".into(),
                metadata: serde_json::json!({"tag": "auto", "expires_at": now_s.saturating_sub(5)}),
                namespace: None,
                sparse_vector: None,
                colbert_tokens: None,
            }],
            vec![v],
        )
        .unwrap();
        col.flush_memtable_to_segment().unwrap();
        assert_eq!(col.count(), 2);
        assert!(col.get_document_by_id("s_past_auto").is_none());
    }

    #[test]
    fn test_upsert_supersedes_id_and_logical_key_atomically() {
        let dir = tempdir().unwrap();
        let storage = dir.path().join("supersede_col");
        let mut col =
            NativeCollection::new("supersede_col".to_string(), 4, Metric::Cosine, Some(storage), true)
                .unwrap();
        let v = vec![1.0f32, 0.0, 0.0, 0.0];

        // Same logical_key in two different namespaces; then flush into a sealed segment
        col.upsert_with_options(
            vec![
                NativeDocument {
                    id: "v1_a".into(),
                    text: "prefers dark mode".into(),
                    metadata: serde_json::json!({}),
                    namespace: Some("ns_a".into()),
                    sparse_vector: None,
                    colbert_tokens: None,
                },
                NativeDocument {
                    id: "v1_b".into(),
                    text: "prefers light mode".into(),
                    metadata: serde_json::json!({}),
                    namespace: Some("ns_b".into()),
                    sparse_vector: None,
                    colbert_tokens: None,
                },
            ],
            vec![v.clone(), v.clone()],
            &[
                UpsertDocMeta {
                    logical_key: Some("theme".into()),
                    ..Default::default()
                },
                UpsertDocMeta {
                    logical_key: Some("theme".into()),
                    ..Default::default()
                },
            ],
        )
        .unwrap();
        col.flush_memtable_to_segment().unwrap();

        // Upsert corrected preference in ns_a -> must retire sealed v1_a without touching ns_b
        col.upsert_with_options(
            vec![NativeDocument {
                id: "v2_a".into(),
                text: "prefers high contrast amber".into(),
                metadata: serde_json::json!({}),
                namespace: Some("ns_a".into()),
                sparse_vector: None,
                colbert_tokens: None,
            }],
            vec![v.clone()],
            &[UpsertDocMeta {
                logical_key: Some("theme".into()),
                ..Default::default()
            }],
        )
        .unwrap();

        assert!(col.get_document_by_id("v1_a").is_none());
        assert!(col.get_document_by_id("v2_a").is_some());
        assert!(col.get_document_by_id("v1_b").is_some());
        assert_eq!(col.count(), 2);

        // Explicit supersedes_id retires v2_a atomically
        col.upsert_with_options(
            vec![NativeDocument {
                id: "v3_a".into(),
                text: "prefers obsidian theme".into(),
                metadata: serde_json::json!({}),
                namespace: Some("ns_a".into()),
                sparse_vector: None,
                colbert_tokens: None,
            }],
            vec![v.clone()],
            &[UpsertDocMeta {
                supersedes_id: Some("v2_a".into()),
                ..Default::default()
            }],
        )
        .unwrap();
        assert!(col.get_document_by_id("v2_a").is_none());
        assert!(col.get_document_by_id("v3_a").is_some());
        assert_eq!(col.count(), 2);

        // Invalid vector dimension must abort before retiring v3_a
        let err = col.upsert_with_options(
            vec![NativeDocument {
                id: "v4_bad".into(),
                text: "broken".into(),
                metadata: serde_json::json!({}),
                namespace: Some("ns_a".into()),
                sparse_vector: None,
                colbert_tokens: None,
            }],
            vec![vec![1.0f32]],
            &[UpsertDocMeta {
                supersedes_id: Some("v3_a".into()),
                ..Default::default()
            }],
        );
        assert!(err.is_err());
        assert!(col.get_document_by_id("v3_a").is_some());
        assert!(col.get_document_by_id("v4_bad").is_none());
    }

    #[test]
    fn test_commit_segment_compaction_aborts_stale_and_drops_zombie() {
        let tmp = tempfile::tempdir().unwrap();
        let sp = tmp.path().join("zombie_race.sutra");
        let mut col = NativeCollection::with_options(
            "zombie_race".into(),
            4,
            Metric::Cosine,
            Some(sp),
            Some(true),
            crate::bm25::Analyzer::default(),
        )
        .unwrap();
        col.insert(
            vec![
                NativeDocument {
                    id: "d1".into(),
                    text: "hello world".into(),
                    metadata: serde_json::json!({}),
                    namespace: None,
                    sparse_vector: None,
                    colbert_tokens: None,
                },
                NativeDocument {
                    id: "d_tmp".into(),
                    text: "temp tombstone".into(),
                    metadata: serde_json::json!({}),
                    namespace: None,
                    sparse_vector: None,
                    colbert_tokens: None,
                },
            ],
            vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]],
        )
        .unwrap();
        col.flush_memtable_to_segment_internal(false).unwrap();
        col.delete(&["d_tmp".to_string()]).unwrap();
        let orig_seg_id = col.lsm_manifest.as_ref().unwrap().segments[0].segment_id;

        // Build a synthetic candidate segment simulating an off-lock background compaction output.
        let plan = col.prepare_segment_compaction(Some(0.0)).unwrap();
        let out = NativeCollection::execute_segment_compaction(plan).unwrap();
        let built_dir = out.built.as_ref().unwrap().0.dir.clone();
        assert!(built_dir.exists());

        // Case 1: Stale replaced_ids (save/compaction already replaced source segment).
        let stale_committed = col.commit_segment_compaction(out.built, &[orig_seg_id + 999]).unwrap();
        assert_eq!(stale_committed, 0);
        assert!(!built_dir.exists(), "stale candidate dir must be cleaned up");
        assert_eq!(col.lsm_manifest.as_ref().unwrap().segments.len(), 1);
        assert_eq!(col.count(), 1);

        // Case 2: All live docs deleted post-snapshot before commit => drop candidate instead of committing zombie segment.
        let plan2 = col.prepare_segment_compaction(Some(0.0)).unwrap();
        let out2 = NativeCollection::execute_segment_compaction(plan2).unwrap();
        let built_dir2 = out2.built.as_ref().unwrap().0.dir.clone();
        col.delete(&["d1".to_string()]).unwrap();
        let _ = col.commit_segment_compaction(out2.built, &out2.replaced_ids).unwrap();
        assert!(!built_dir2.exists(), "100%-tombstoned zombie segment dir must be removed");
        assert!(
            col.lsm_manifest.as_ref().unwrap().segments.is_empty(),
            "no zombie segment should remain in MANIFEST.json"
        );
        assert_eq!(col.count(), 0);
    }

    #[test]
    fn test_compaction_aborts_on_lsm_dir_mismatch_and_wal_update_preserves_fields() {
        let tmp = tempfile::tempdir().unwrap();
        let sp = tmp.path().join("reloc_test.sutra");
        let mut col = NativeCollection::with_options(
            "reloc_test".into(),
            4,
            Metric::Cosine,
            Some(sp.clone()),
            Some(true),
            crate::bm25::Analyzer::default(),
        )
        .unwrap();
        col.insert(
            vec![
                NativeDocument {
                    id: "s1".into(),
                    text: "initial text".into(),
                    metadata: serde_json::json!({"v": 1}),
                    namespace: Some("ns_old".into()),
                    sparse_vector: Some(crate::sparse::SparseVector::new(vec![1], vec![0.5])),
                    colbert_tokens: Some(vec![vec![1.0, 0.0, 0.0, 0.0]]),
                },
                NativeDocument {
                    id: "s2".into(),
                    text: "tombstone target".into(),
                    metadata: serde_json::json!({"v": 0}),
                    namespace: None,
                    sparse_vector: None,
                    colbert_tokens: None,
                },
            ],
            vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]],
        )
        .unwrap();
        col.flush_memtable_to_segment_internal(false).unwrap();
        col.delete(&["s2".to_string()]).unwrap();

        // 1. Mismatched expected_lsm_dir aborts and cleans up candidate dir.
        let plan = col.prepare_segment_compaction(Some(0.0)).unwrap();
        let out = NativeCollection::execute_segment_compaction(plan).unwrap();
        let built_dir = out.built.as_ref().unwrap().0.dir.clone();
        let wrong_dir = tmp.path().join("other.lsm");
        let committed = col
            .commit_segment_compaction_for_dir(out.built, &out.replaced_ids, Some(&wrong_dir))
            .unwrap();
        assert_eq!(committed, 0);
        assert!(!built_dir.exists(), "candidate dir must be cleaned up on lsm_dir mismatch");

        // 2. WAL "update" replay on a sealed doc preserves namespace/sparse/colbert/text/metadata
        //    and rejects invalid vector without tombstoning the sealed doc.
        drop(col);
        let wal_path = sp.with_extension("wal");
        let mut wal = WriteAheadLog::open(&wal_path).unwrap();
        wal.append_lsn(&WalRecord {
            op: "update".into(),
            docs: vec![serde_json::json!({
                "id": "s1",
                "metadata": {"v": 2},
                "namespace": "ns_new",
                "sparse_vector": {"3": 0.9},
                "colbert_tokens": [[0.0, 1.0, 0.0, 0.0]],
                "text": "updated text"
            })],
            ids: Vec::new(),
        })
        .unwrap();
        drop(wal);

        let mut reopened = NativeCollection::new_without_replay(
            "reloc_test".into(),
            4,
            Metric::Cosine,
            Some(sp),
            true,
            crate::bm25::Analyzer::default(),
        )
        .unwrap();
        reopened.load(None::<&std::path::Path>).unwrap();
        let doc = reopened.get_document_by_id("s1").expect("doc must survive replay");
        assert_eq!(doc.metadata, serde_json::json!({"v": 2}));
        assert_eq!(doc.namespace.as_deref(), Some("ns_new"));
        assert_eq!(doc.text, "updated text");
        assert_eq!(doc.sparse_vector.as_ref().unwrap().indices, vec![3]);
        assert_eq!(
            doc.colbert_tokens.as_ref().unwrap(),
            &vec![vec![0.0, 1.0, 0.0, 0.0]]
        );
    }

    #[test]
    fn test_ttl_hidden_from_lookups_count_and_logical_key() {
        let dir = tempdir().unwrap();
        let sp = dir.path().join("ttl_consistency.sutra");
        let mut col =
            NativeCollection::new("ttl_consistency".into(), 4, Metric::Cosine, Some(sp), true)
                .unwrap();
        let now_s = current_epoch_s();
        let v = vec![1.0f32, 0.0, 0.0, 0.0];

        // Memtable: one expired, one live (both sharing logical_key="k1")
        col.insert(
            vec![
                NativeDocument {
                    id: "m_exp".into(),
                    text: "expired mem".into(),
                    metadata: serde_json::json!({
                        "logical_key": "k1",
                        "expires_at": now_s.saturating_sub(60)
                    }),
                    namespace: Some("ns".into()),
                    sparse_vector: None,
                    colbert_tokens: None,
                },
                NativeDocument {
                    id: "m_live".into(),
                    text: "live mem".into(),
                    metadata: serde_json::json!({
                        "logical_key": "k1",
                        "expires_at": now_s + 3600
                    }),
                    namespace: Some("ns".into()),
                    sparse_vector: None,
                    colbert_tokens: None,
                },
            ],
            vec![v.clone(), v.clone()],
        )
        .unwrap();

        assert_eq!(col.count(), 1);
        assert!(col.get_document_by_id("m_exp").is_none());
        assert!(col.get_vector_by_id("m_exp").is_none());
        assert!(col.get_document_by_id("m_live").is_some());
        assert!(col.get_vector_by_id("m_live").is_some());
        assert_eq!(
            col.find_active_ids_by_logical_key(Some("ns"), "k1"),
            vec!["m_live".to_string()]
        );

        // Flush to sealed segment and verify all four paths stay consistent on sealed docs too.
        col.flush_memtable_for_shutdown().unwrap();
        assert_eq!(col.count(), 1);
        assert!(col.get_document_by_id("m_exp").is_none());
        assert!(col.get_vector_by_id("m_exp").is_none());
        assert!(col.get_document_by_id("m_live").is_some());
        assert!(col.get_vector_by_id("m_live").is_some());
        assert_eq!(
            col.find_active_ids_by_logical_key(Some("ns"), "k1"),
            vec!["m_live".to_string()]
        );
    }

    #[test]
    fn test_compaction_flight_guards_and_poisoned_sealed_lookup() {
        let dir = tempdir().unwrap();
        let sp = dir.path().join("guard_test.sutra");
        let mut col =
            NativeCollection::new("guard_test".into(), 4, Metric::Cosine, Some(sp), true).unwrap();
        col.insert(
            vec![
                NativeDocument {
                    id: "g1".into(),
                    text: "doc one".into(),
                    metadata: serde_json::json!({"logical_key": "lk"}),
                    namespace: Some("ns".into()),
                    sparse_vector: None,
                    colbert_tokens: None,
                },
                NativeDocument {
                    id: "g2".into(),
                    text: "doc two".into(),
                    metadata: serde_json::json!({"logical_key": "lk2"}),
                    namespace: Some("ns".into()),
                    sparse_vector: None,
                    colbert_tokens: None,
                },
            ],
            vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]],
        )
        .unwrap();
        col.flush_memtable_to_segment_internal(false).unwrap();
        col.delete(&["g2".to_string()]).unwrap();

        // While flight guard is held, compact_segments() and compact() return early without compacting.
        let held = CompactionFlightGuard::try_acquire(&col.compaction_in_flight)
            .expect("flight guard must be free");
        assert_eq!(col.compact_segments(Some(0.0)).unwrap(), 0);
        col.compact().unwrap();
        assert_eq!(col.sealed_segment_count(), 1);
        drop(held);

        // spawn_background_compaction() acquires the guard before spawning, blocking concurrent callers.
        let col_arc = Arc::new(std::sync::RwLock::new(col));
        let bg = NativeCollection::spawn_background_compaction(Arc::clone(&col_arc), Some(0.0));
        let bg_res = bg.join().unwrap().unwrap();
        assert_eq!(bg_res, 1);

        // Verify find_active_ids_by_logical_key recovers cleanly even if self.sealed is poisoned.
        let sealed_clone = Arc::clone(&col_arc.read().unwrap().sealed);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _w = sealed_clone.write().unwrap();
            panic!("intentional poison for test");
        }));
        assert!(sealed_clone.is_poisoned());
        let ids = col_arc
            .read()
            .unwrap()
            .find_active_ids_by_logical_key(Some("ns"), "lk");
        assert_eq!(ids, vec!["g1".to_string()]);
    }

    #[test]
    fn test_memtable_active_count_counter_invariants() {
        let dir = tempdir().unwrap();
        let sp = dir.path().join("tomb_counter.sutra");
        let mut col =
            NativeCollection::new("tomb_counter".into(), 4, Metric::Cosine, Some(sp.clone()), true)
                .unwrap();
        let make_doc = |id: &str| NativeDocument {
            id: id.into(),
            text: format!("doc {}", id),
            metadata: serde_json::json!({}),
            namespace: None,
            sparse_vector: None,
            colbert_tokens: None,
        };
        let v = vec![1.0f32, 0.0, 0.0, 0.0];

        assert_eq!(col.memtable_active_count(), 0);
        assert_eq!(col.memtable_tombstone_count, 0);

        col.insert(
            vec![make_doc("a"), make_doc("b"), make_doc("c")],
            vec![v.clone(), v.clone(), v.clone()],
        )
        .unwrap();
        assert_eq!(col.memtable_active_count(), 3);
        assert_eq!(col.memtable_tombstone_count, 0);

        // Delete "b" -> count drops to 2
        assert_eq!(col.delete(&["b".to_string()]).unwrap(), 1);
        assert_eq!(col.memtable_active_count(), 2);
        assert_eq!(col.memtable_tombstone_count, 1);

        // Re-delete "b" -> idempotent, counter unchanged
        assert_eq!(col.delete(&["b".to_string()]).unwrap(), 0);
        assert_eq!(col.memtable_active_count(), 2);
        assert_eq!(col.memtable_tombstone_count, 1);

        // Re-insert "b": delete removed id_to_index, so insert appends a new slot;
        // active count returns to 3 while the old tombstoned slot remains until flush/compact.
        col.insert(vec![make_doc("b")], vec![v.clone()]).unwrap();
        assert_eq!(col.memtable_active_count(), 3);
        assert_eq!(col.memtable_tombstone_count, 1);
        assert_eq!(
            col.tombstones.iter().filter(|&&t| t).count(),
            col.memtable_tombstone_count
        );

        // Delete "a" and "c" -> flush resets memtable counter to 0
        assert_eq!(col.delete(&["a".to_string(), "c".to_string()]).unwrap(), 2);
        assert_eq!(col.memtable_active_count(), 1);
        assert_eq!(col.memtable_tombstone_count, 3);
        assert_eq!(
            col.tombstones.iter().filter(|&&t| t).count(),
            col.memtable_tombstone_count
        );

        col.flush_memtable_for_shutdown().unwrap();
        assert_eq!(col.memtable_active_count(), 0);
        assert_eq!(col.memtable_tombstone_count, 0);
        assert_eq!(col.count(), 1);

        // Reload preserves exact counts
        drop(col);
        let mut reopened = NativeCollection::new_without_replay(
            "tomb_counter".into(),
            4,
            Metric::Cosine,
            Some(sp),
            true,
            crate::bm25::Analyzer::default(),
        )
        .unwrap();
        reopened.load(None::<&std::path::Path>).unwrap();
        assert_eq!(reopened.memtable_active_count(), 0);
        assert_eq!(reopened.memtable_tombstone_count, 0);
        assert_eq!(reopened.count(), 1);
    }
}
