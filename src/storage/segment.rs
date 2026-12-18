use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use serde_json::Value;

use crate::bm25::BM25Index;
use crate::collection::{
    parse_doc_from_value, parse_persisted_doc_slice, serialize_doc_json, NativeDocument,
    NativeSearchResult,
};
use crate::colbert::ColbertIndex;
use crate::distance::bq::BQVector;
use crate::distance::pq::PQCodebook;
use crate::distance::simd::{compute_vector_score, normalize_copy, normalize_in_place};
use crate::distance::{BQArena, Metric, PQArena, SQ8Arena, VectorArena};
use crate::error::SutraError;
use crate::filter::{FilterEngine, SecondaryMetadataIndex};
use crate::index::hnsw::{
    exact_scan_filtered_indices, should_bypass_ann_for_filter, truncate_and_sort_topk, BqHnswSource,
    HNSWConfig, HNSWIndex, HnswQuantization, Sq8HnswSource,
};
use crate::index::ivf::{IVFConfig, IVFIndex};
use crate::sparse::SparseIndex;
use crate::storage::index_file::index_sidecar_path;
use crate::storage::manifest::{CollectionManifest, SegmentMeta};
use crate::storage::{
    atomic_write_with, bytes_crc32, file_crc32, sync_dir, BinaryStorage, IndexStorage,
    MmapVectorStorage, PersistedDocDirectory, PersistedIndexes, HEADER_MAGIC_V4, HEADER_SIZE,
};

pub const TOMBSTONE_MAGIC: [u8; 4] = *b"STRB";

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub(crate) fn now_epoch_s_i64() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

pub fn tombstone_file_name(version: u64) -> String {
    format!("tombstones_v{:04}.rb", version)
}

fn tombstones_path_for(seg_dir: &Path) -> PathBuf {
    seg_dir.join("tombstones.rb")
}

fn versioned_tombstones_path_for(seg_dir: &Path, version: u64) -> PathBuf {
    seg_dir.join(tombstone_file_name(version))
}

fn parse_tombstone_version_filename(fname: &str) -> Option<u64> {
    let stem = fname.strip_prefix("tombstones_v")?.strip_suffix(".rb")?;
    if stem.is_empty() || !stem.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    stem.parse::<u64>().ok()
}

pub fn parse_and_verify_versioned_tombstones(bytes: &[u8]) -> Result<(RoaringBitmap, u32), SutraError> {
    if bytes.len() < 8 {
        return Err(SutraError::InvalidHeader(
            "Truncated versioned tombstone file (< 8 bytes)".into(),
        ));
    }
    if bytes[0..4] != TOMBSTONE_MAGIC {
        return Err(SutraError::InvalidHeader(
            "Invalid tombstone magic header (expected STRB)".into(),
        ));
    }
    let stored_crc = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let payload = &bytes[8..];
    let computed_crc = bytes_crc32(payload);
    if stored_crc != computed_crc {
        return Err(SutraError::InvalidHeader(format!(
            "Tombstone CRC32 mismatch (stored={:#010x}, computed={:#010x})",
            stored_crc, computed_crc
        )));
    }
    let bm = RoaringBitmap::deserialize_from(payload).map_err(|e| {
        SutraError::InvalidHeader(format!("Corrupt versioned tombstone roaring payload: {}", e))
    })?;
    Ok((bm, stored_crc))
}

fn save_versioned_tombstones_atomic(path: &Path, bm: &RoaringBitmap) -> Result<u32, SutraError> {
    let mut rb_bytes = Vec::with_capacity(bm.serialized_size().max(16));
    bm.serialize_into(&mut rb_bytes)
        .map_err(|e| SutraError::Serialization(e.to_string()))?;
    let crc = bytes_crc32(&rb_bytes);
    atomic_write_with(path, 64 * 1024, |writer| {
        writer.write_all(&TOMBSTONE_MAGIC)?;
        writer.write_all(&crc.to_le_bytes())?;
        writer.write_all(&rb_bytes)?;
        Ok(())
    })?;
    Ok(crc)
}

fn load_legacy_roaring(path: &Path) -> Result<RoaringBitmap, SutraError> {
    let bytes = std::fs::read(path)?;
    RoaringBitmap::deserialize_from(&bytes[..]).map_err(|e| {
        SutraError::InvalidHeader(format!("Corrupt segment tombstones '{}': {}", path.display(), e))
    })
}

fn load_segment_tombstones(
    seg_dir: &Path,
    meta: Option<&SegmentMeta>,
) -> Result<(RoaringBitmap, u64, u32), SutraError> {
    if let Some(m) = meta {
        if m.tombstone_version > 0 {
            let p = versioned_tombstones_path_for(seg_dir, m.tombstone_version);
            let bytes = std::fs::read(&p)?;
            let (bm, crc) = parse_and_verify_versioned_tombstones(&bytes).map_err(|e| {
                SutraError::InvalidHeader(format!("{}: {}", p.display(), e))
            })?;
            if m.tombstone_crc32 != 0 && crc != m.tombstone_crc32 {
                return Err(SutraError::InvalidHeader(format!(
                    "Segment {} tombstones_v{:04}.rb CRC32 ({:#010x}) disagrees with MANIFEST ({:#010x})",
                    m.segment_id, m.tombstone_version, crc, m.tombstone_crc32
                )));
            }
            return Ok((bm, m.tombstone_version, crc));
        }

        let v0_path = versioned_tombstones_path_for(seg_dir, 0);
        if v0_path.is_file() {
            let bytes = std::fs::read(&v0_path)?;
            let (bm, crc) = parse_and_verify_versioned_tombstones(&bytes).map_err(|e| {
                SutraError::InvalidHeader(format!("{}: {}", v0_path.display(), e))
            })?;
            if m.tombstone_crc32 != 0 && crc != m.tombstone_crc32 {
                return Err(SutraError::InvalidHeader(format!(
                    "Segment {} tombstones_v0000.rb CRC32 ({:#010x}) disagrees with MANIFEST ({:#010x})",
                    m.segment_id, crc, m.tombstone_crc32
                )));
            }
            return Ok((bm, 0, crc));
        }

        let legacy = tombstones_path_for(seg_dir);
        if legacy.is_file() {
            let bm = load_legacy_roaring(&legacy)?;
            return Ok((bm, 0, 0));
        }

        if m.tombstone_crc32 != 0 {
            return Err(SutraError::Io(std::io::Error::new(
                ErrorKind::NotFound,
                format!("Missing tombstone file for segment {}", m.dir_name),
            )));
        }
        return Ok((RoaringBitmap::new(), 0, 0));
    }

    // `meta == None`: inspect segment directory for highest versioned tombstone file or legacy `tombstones.rb`
    let mut max_ver: Option<(u64, PathBuf)> = None;
    if let Ok(entries) = std::fs::read_dir(seg_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() {
                if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
                    if let Some(v) = parse_tombstone_version_filename(fname) {
                        if max_ver.as_ref().is_none_or(|(best, _)| v > *best) {
                            max_ver = Some((v, p));
                        }
                    }
                }
            }
        }
    }
    if let Some((ver, p)) = max_ver {
        let bytes = std::fs::read(&p)?;
        let (bm, crc) = parse_and_verify_versioned_tombstones(&bytes)?;
        return Ok((bm, ver, crc));
    }
    let legacy = tombstones_path_for(seg_dir);
    if legacy.is_file() {
        let bm = load_legacy_roaring(&legacy)?;
        return Ok((bm, 0, 0));
    }
    Ok((RoaringBitmap::new(), 0, 0))
}

/// Verifies all CRC32 checksums recorded in `SegmentMeta` against files in `seg_dir`.
pub fn verify_segment_files_crc(seg_dir: &Path, meta: &SegmentMeta) -> Result<(), SutraError> {
    if meta.sutra_crc32 != 0 {
        let actual = file_crc32(&seg_dir.join("segment.sutra"))?;
        if actual != meta.sutra_crc32 {
            return Err(SutraError::InvalidHeader(format!(
                "Segment {} segment.sutra CRC32 mismatch (expected={:#010x}, actual={:#010x})",
                meta.dir_name, meta.sutra_crc32, actual
            )));
        }
    }
    if meta.idx_crc32 != 0 {
        let actual = file_crc32(&seg_dir.join("segment.sutra.idx"))?;
        if actual != meta.idx_crc32 {
            return Err(SutraError::InvalidHeader(format!(
                "Segment {} segment.sutra.idx CRC32 mismatch (expected={:#010x}, actual={:#010x})",
                meta.dir_name, meta.idx_crc32, actual
            )));
        }
    }
    let _ = load_segment_tombstones(seg_dir, Some(meta))?;
    Ok(())
}

fn copy_file_synced(src: &Path, dst: &Path) -> Result<(), SutraError> {
    std::fs::copy(src, dst)?;
    let f = File::open(dst)?;
    f.sync_data()?;
    Ok(())
}

/// Configuration for building a new immutable sealed segment on disk.
pub struct SegmentBuildConfig {
    pub segment_id: u64,
    pub min_lsn: u64,
    pub max_lsn: u64,
    pub dimension: usize,
    pub metric: Metric,
    pub analyzer: crate::bm25::Analyzer,
    pub hnsw_config: Option<HNSWConfig>,
    pub hnsw_quantization: HnswQuantization,
    pub ivf_config: Option<IVFConfig>,
    pub enable_bq: bool,
    pub enable_sq8: bool,
    pub enable_pq: bool,
    pub pq_m: Option<usize>,
}

/// Per-segment query parameters passed from `NativeCollection::query`.
pub struct SegmentQueryParams<'a> {
    pub normalized_q: Option<&'a [f32]>,
    pub text: Option<&'a str>,
    pub sparse_vector: Option<&'a crate::sparse::SparseVector>,
    pub colbert_tokens: Option<&'a [Vec<f32>]>,
    pub namespace: Option<&'a str>,
    pub filter: Option<&'a Value>,
    pub top_k: usize,
    pub rerank_k: Option<usize>,
    pub hybrid: bool,
    pub use_ann: bool,
    pub idf_overrides: Option<&'a HashMap<String, f32>>,
    pub avg_dl_override: Option<f32>,
    pub return_raw_modalities: bool,
}

/// Per-segment query output supporting exact single-modality merge and global hybrid fusion.
pub struct SegmentQueryOutput {
    pub direct_hits: Vec<NativeSearchResult>,
    pub dense_candidates: Vec<(NativeSearchResult, f32)>,
    pub bm25_candidates: Vec<(NativeSearchResult, f32)>,
    pub sparse_candidates: Vec<(NativeSearchResult, f32)>,
    pub colbert_candidates: Vec<(NativeSearchResult, f32)>,
}

/// Immutable on-disk mmap-backed LSM segment (`segments/seg_NNNNNN/`) with atomic `tombstones.rb`.
pub struct SealedSegment {
    pub segment_id: u64,
    pub dir_name: String,
    pub dir: PathBuf,
    pub metric: Metric,
    pub dimension: usize,
    pub doc_count: usize,
    pub min_lsn: u64,
    pub max_lsn: u64,
    pub created_at_ms: u64,
    pub mmap: Arc<MmapVectorStorage>,
    pub vectors: VectorArena,
    pub vectors_evicted: bool,
    pub sq8_vectors: SQ8Arena,
    pub use_sq8: bool,
    pub bq_vectors: BQArena,
    pub bq_centroid: Option<Vec<f32>>,
    pub use_bq: bool,
    pub pq_codebook: Option<PQCodebook>,
    pub pq_vectors: PQArena,
    pub use_pq: bool,
    pub ids: Vec<String>,
    pub namespaces: HashMap<usize, String>,
    pub payload_offsets: Vec<(u64, u32)>,
    pub multimodal_docs: RoaringBitmap,
    pub fallback_docs: Option<Vec<NativeDocument>>,
    pub hnsw: Option<HNSWIndex>,
    pub ivf: Option<IVFIndex>,
    pub metadata_index: SecondaryMetadataIndex,
    pub bm25: BM25Index,
    pub sparse_index: SparseIndex,
    pub colbert_index: ColbertIndex,
    pub tombstones: RwLock<RoaringBitmap>,
    pub sutra_crc32: u32,
    pub idx_crc32: u32,
    pub tombstone_version: AtomicU64,
    pub tombstone_crc32: AtomicU32,
    pub dirty_index: bool,
}

impl SealedSegment {
    /// Builds and atomically publishes a sealed segment directory (`segments/seg_NNNNNN/`).
    pub fn write_segment(
        segments_root: &Path,
        docs: Vec<NativeDocument>,
        mut flat_vectors: Vec<f32>,
        cfg: SegmentBuildConfig,
    ) -> Result<(Arc<Self>, SegmentMeta), SutraError> {
        let dim = cfg.dimension;
        let doc_count = docs.len();
        let doc_count_u32 = u32::try_from(doc_count)
            .map_err(|_| SutraError::InvalidHeader("Segment doc_count overflows u32".into()))?;
        let dim_u32 = u32::try_from(dim)
            .map_err(|_| SutraError::InvalidHeader("Segment dimension overflows u32".into()))?;
        let expected_flat = doc_count
            .checked_mul(dim)
            .ok_or_else(|| SutraError::InvalidHeader("Segment doc_count * dim overflows usize".into()))?;
        if flat_vectors.len() != expected_flat {
            return Err(SutraError::DimensionMismatch {
                expected: expected_flat,
                got: flat_vectors.len(),
            });
        }
        if cfg.hnsw_quantization == HnswQuantization::Bq && cfg.metric == Metric::Euclidean {
            return Err(SutraError::InvalidQuery(
                "BQ quantized HNSW is not supported for Euclidean metric".into(),
            ));
        }

        let meta_base_offset = if cfg.enable_sq8 {
            let params_bytes = doc_count
                .checked_mul(8)
                .ok_or_else(|| SutraError::InvalidHeader("Segment SQ8 params overflow".into()))?;
            let vec_bytes = doc_count
                .checked_mul(dim)
                .ok_or_else(|| SutraError::InvalidHeader("Segment SQ8 vectors overflow".into()))?;
            HEADER_SIZE
                .checked_add(params_bytes)
                .and_then(|v| v.checked_add(vec_bytes))
                .ok_or_else(|| SutraError::InvalidHeader("Segment SQ8 offset overflow".into()))?
        } else {
            let vec_bytes = doc_count
                .checked_mul(dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| SutraError::InvalidHeader("Segment vector byte size overflow".into()))?;
            HEADER_SIZE
                .checked_add(vec_bytes)
                .ok_or_else(|| SutraError::InvalidHeader("Segment vector offset overflow".into()))?
        };

        std::fs::create_dir_all(segments_root)?;
        let dir_name = CollectionManifest::segment_dir_name(cfg.segment_id);
        let staging_dir = segments_root.join(format!(".tmp_{}", dir_name));
        let final_dir = segments_root.join(&dir_name);

        if staging_dir.exists() {
            let _ = std::fs::remove_dir_all(&staging_dir);
        }
        std::fs::create_dir_all(&staging_dir)?;
        let mut published = false;

        let result = (|| -> Result<(Arc<Self>, SegmentMeta), SutraError> {
            let is_cosine = cfg.metric == Metric::Cosine;
            if is_cosine && dim > 0 {
                for row in flat_vectors.chunks_exact_mut(dim) {
                    normalize_in_place(row);
                }
            }

            let mut meta_bytes = Vec::with_capacity(doc_count.saturating_mul(128).saturating_add(2));
            meta_bytes.push(b'[');
            let mut payload_offsets: Vec<(u64, u32)> = Vec::with_capacity(doc_count);
            let mut dir_ids: Vec<String> = Vec::with_capacity(doc_count);
            let mut dir_namespaces: Vec<(u32, String)> = Vec::new();
            let mut ns_map: HashMap<usize, String> = HashMap::new();
            let mut multimodal_docs = RoaringBitmap::new();

            let mut metadata_index = SecondaryMetadataIndex::new();
            let mut bm25 = BM25Index::with_analyzer(1.5, 0.75, cfg.analyzer.clone());
            let mut sparse_index = SparseIndex::new();
            let mut colbert_index = ColbertIndex::new(dim);
            let mut corpus = Vec::with_capacity(doc_count);

            for (i, doc) in docs.iter().enumerate() {
                if i > 0 {
                    meta_bytes.push(b',');
                }
                let obj_rel_start = meta_bytes.len();
                serialize_doc_json(&mut meta_bytes, doc)?;
                let obj_len = u32::try_from(meta_bytes.len() - obj_rel_start)
                    .map_err(|_| SutraError::InvalidHeader("Document payload length overflow".into()))?;
                let abs_usize = meta_base_offset
                    .checked_add(obj_rel_start)
                    .ok_or_else(|| SutraError::InvalidHeader("Document payload offset overflow".into()))?;
                let abs_off = u64::try_from(abs_usize)
                    .map_err(|_| SutraError::InvalidHeader("Document payload offset overflows u64".into()))?;
                payload_offsets.push((abs_off, obj_len));
                dir_ids.push(doc.id.clone());
                if let Some(ref ns) = doc.namespace {
                    dir_namespaces.push((i as u32, ns.clone()));
                    ns_map.insert(i, ns.clone());
                }
                metadata_index.index_document(i as u32, &doc.metadata);
                if doc.sparse_vector.is_some() || doc.colbert_tokens.is_some() {
                    multimodal_docs.insert(i as u32);
                }
                if let Some(ref sv) = doc.sparse_vector {
                    sparse_index.add_document(i as u32, sv);
                }
                if let Some(ref tokens) = doc.colbert_tokens {
                    colbert_index.try_add_document(i as u32, tokens.clone())?;
                }
                corpus.push(doc.text.clone());
            }
            meta_bytes.push(b']');
            bm25.add_documents(&corpus);

            let sutra_path = staging_dir.join("segment.sutra");
            let need_sq8 = cfg.enable_sq8 || cfg.hnsw_quantization == HnswQuantization::Sq8;
            let sq8_arena = if cfg.enable_sq8 {
                let sq = SQ8Arena::from_flat_f32(&flat_vectors, dim);
                BinaryStorage::write_sq8_v4(
                    &sutra_path,
                    &sq.params,
                    &sq.data,
                    doc_count_u32,
                    dim_u32,
                    cfg.metric.as_str(),
                    &meta_bytes,
                )?;
                Some(sq)
            } else {
                BinaryStorage::write_f32(
                    &sutra_path,
                    &flat_vectors,
                    doc_count_u32,
                    dim_u32,
                    cfg.metric.as_str(),
                    &meta_bytes,
                )?;
                if need_sq8 && !flat_vectors.is_empty() {
                    Some(SQ8Arena::from_flat_f32(&flat_vectors, dim))
                } else {
                    None
                }
            };

            let need_bq = cfg.enable_bq || cfg.hnsw_quantization == HnswQuantization::Bq;
            let bq_data = if need_bq && !flat_vectors.is_empty() {
                let mut sum = vec![0.0f32; dim];
                for chunk in flat_vectors.chunks_exact(dim) {
                    for (acc, &v) in sum.iter_mut().zip(chunk.iter()) {
                        *acc += v;
                    }
                }
                let inv = 1.0 / (doc_count as f32);
                for acc in &mut sum {
                    *acc *= inv;
                }
                let centroid = if is_cosine {
                    Some(normalize_copy(&sum))
                } else {
                    Some(sum)
                };
                let bq = BQArena::from_flat_f32(&flat_vectors, dim, centroid.as_deref());
                Some((bq, centroid))
            } else {
                None
            };

            let pq_data = if cfg.enable_pq && !flat_vectors.is_empty() {
                let m = cfg.pq_m.unwrap_or_else(|| {
                    [8usize, 4, 2, 1]
                        .into_iter()
                        .find(|&cand| dim.is_multiple_of(cand))
                        .unwrap_or(1)
                });
                let pq_cfg = crate::distance::pq::PQConfig {
                    m,
                    k: 256.min(doc_count).max(1),
                    kmeans_iters: 15,
                    seed: 42,
                };
                let train_rows: Vec<Vec<f32>> =
                    flat_vectors.chunks_exact(dim).map(|c| c.to_vec()).collect();
                let cb = PQCodebook::train(&train_rows, dim, pq_cfg)?;
                let codes = cb.try_encode_flat(&flat_vectors, doc_count)?;
                Some((PQArena { codes, m: cb.m }, cb))
            } else {
                None
            };

            let vectors_ram = VectorArena::from_flat(flat_vectors, dim);
            let hnsw = if let Some(ref hcfg) = cfg.hnsw_config {
                if doc_count > 0 {
                    let mut idx =
                        HNSWIndex::new_with_quantization(hcfg.clone(), cfg.hnsw_quantization);
                    let active_ids: Vec<u32> = (0..doc_count as u32).collect();
                    match cfg.hnsw_quantization {
                        HnswQuantization::Fp32 => {
                            idx.build_batch(&active_ids, &vectors_ram, cfg.metric, is_cosine)?;
                        }
                        HnswQuantization::Sq8 => {
                            let sq = sq8_arena.as_ref().ok_or_else(|| {
                                SutraError::InvalidQuery("SQ8 arena missing during segment build".into())
                            })?;
                            let src = Sq8HnswSource {
                                arena: sq,
                                metric: cfg.metric,
                            };
                            idx.build_batch_source(&active_ids, &src)?;
                        }
                        HnswQuantization::Bq => {
                            let (bq, cent) = bq_data.as_ref().ok_or_else(|| {
                                SutraError::InvalidQuery("BQ arena missing during segment build".into())
                            })?;
                            let src = BqHnswSource {
                                arena: bq,
                                centroid: cent.as_deref(),
                                metric: cfg.metric,
                            };
                            idx.build_batch_source(&active_ids, &src)?;
                        }
                    }
                    Some(idx)
                } else {
                    Some(HNSWIndex::new_with_quantization(
                        hcfg.clone(),
                        cfg.hnsw_quantization,
                    ))
                }
            } else {
                None
            };

            let ivf = if let Some(ref icfg) = cfg.ivf_config {
                if doc_count > 0 {
                    let mut idx = IVFIndex::with_metric(icfg.clone(), cfg.metric);
                    idx.train_store(&vectors_ram, dim)?;
                    for (i, v) in vectors_ram.iter().enumerate() {
                        idx.add(i as u32, v)?;
                    }
                    Some(idx)
                } else {
                    None
                }
            } else {
                None
            };

            let mmap = Arc::new(MmapVectorStorage::open_lazy(&sutra_path)?);
            let parent_crc32 = mmap.header().crc32;
            let ns_refs: Vec<(u32, &str)> = dir_namespaces
                .iter()
                .map(|(i, s)| (*i, s.as_str()))
                .collect();
            let persisted = PersistedIndexes {
                hnsw: hnsw.as_ref(),
                ivf: ivf.as_ref(),
                bq: bq_data
                    .as_ref()
                    .map(|(arena, cent)| (arena, cent.as_deref())),
                pq: pq_data.as_ref().map(|(arena, cb)| (arena, cb)),
                colbert_centroids: colbert_index
                    .centroids
                    .as_ref()
                    .map(|cc| (colbert_index.token_dim, cc)),
                metadata_index: Some(&metadata_index),
                bm25: Some(&bm25),
                doc_directory: Some(PersistedDocDirectory {
                    ids: &dir_ids,
                    namespaces: ns_refs,
                    payload_offsets: &payload_offsets,
                    multimodal_docs: &multimodal_docs,
                }),
                dirty_index: false,
            };
            IndexStorage::write_for_parent(
                &sutra_path,
                doc_count_u32,
                dim_u32,
                parent_crc32,
                &persisted,
            )?;

            let tomb_crc = save_versioned_tombstones_atomic(
                &versioned_tombstones_path_for(&staging_dir, 0),
                &RoaringBitmap::new(),
            )?;
            let sutra_crc32 = file_crc32(&sutra_path)?;
            let idx_staging = staging_dir.join("segment.sutra.idx");
            let idx_crc32 = if idx_staging.is_file() {
                file_crc32(&idx_staging)?
            } else {
                0
            };
            sync_dir(&staging_dir)?;
            if final_dir.exists() {
                std::fs::remove_dir_all(&final_dir)?;
            }
            std::fs::rename(&staging_dir, &final_dir)?;
            published = true;
            sync_dir(segments_root)?;

            let final_sutra = final_dir.join("segment.sutra");
            let final_mmap = Arc::new(MmapVectorStorage::open_lazy(&final_sutra)?);
            let vectors_evicted = cfg.hnsw_quantization != HnswQuantization::Fp32;
            let arena = if vectors_evicted {
                VectorArena::new(dim)
            } else if !cfg.enable_sq8 {
                VectorArena::from_mmap(Arc::clone(&final_mmap))
            } else {
                vectors_ram
            };
            let use_bq_seg = bq_data.is_some();
            let created_at_ms = now_epoch_ms();
            let meta = SegmentMeta {
                segment_id: cfg.segment_id,
                dir_name: dir_name.clone(),
                doc_count,
                tombstone_count: 0,
                min_lsn: cfg.min_lsn,
                max_lsn: cfg.max_lsn,
                created_at_ms,
                tombstone_version: 0,
                sutra_crc32,
                idx_crc32,
                tombstone_crc32: tomb_crc,
            };

            let seg = Arc::new(Self {
                segment_id: cfg.segment_id,
                dir_name,
                dir: final_dir.clone(),
                metric: cfg.metric,
                dimension: dim,
                doc_count,
                min_lsn: cfg.min_lsn,
                max_lsn: cfg.max_lsn,
                created_at_ms,
                mmap: final_mmap,
                vectors: arena,
                vectors_evicted,
                sq8_vectors: sq8_arena.unwrap_or_else(|| SQ8Arena::new(dim)),
                use_sq8: cfg.enable_sq8,
                bq_vectors: bq_data
                    .as_ref()
                    .map(|(a, _)| a.clone())
                    .unwrap_or_else(|| BQArena::new(dim)),
                bq_centroid: bq_data.and_then(|(_, c)| c),
                use_bq: use_bq_seg,
                pq_codebook: pq_data.as_ref().map(|(_, cb)| cb.clone()),
                pq_vectors: pq_data
                    .map(|(a, _)| a)
                    .unwrap_or_else(|| PQArena::new(0)),
                use_pq: cfg.enable_pq,
                ids: dir_ids,
                namespaces: ns_map,
                payload_offsets,
                multimodal_docs,
                fallback_docs: None,
                hnsw,
                ivf,
                metadata_index,
                bm25,
                sparse_index,
                colbert_index,
                tombstones: RwLock::new(RoaringBitmap::new()),
                sutra_crc32,
                idx_crc32,
                tombstone_version: AtomicU64::new(0),
                tombstone_crc32: AtomicU32::new(tomb_crc),
                dirty_index: false,
            });
            Ok((seg, meta))
        })();

        if result.is_err() {
            if staging_dir.exists() {
                let _ = std::fs::remove_dir_all(&staging_dir);
            }
            if published && final_dir.exists() {
                let _ = std::fs::remove_dir_all(&final_dir);
            }
        }
        result
    }

    /// Imports an existing legacy `v5.6` `.sutra` + optional `.sutra.idx` file directly into `segments/seg_NNNNNN/`.
    pub fn import_legacy_snapshot(
        segments_root: &Path,
        segment_id: u64,
        src_sutra_path: &Path,
        expected_analyzer: &crate::bm25::Analyzer,
        min_lsn: u64,
        max_lsn: u64,
    ) -> Result<(Arc<Self>, SegmentMeta), SutraError> {
        std::fs::create_dir_all(segments_root)?;
        let dir_name = CollectionManifest::segment_dir_name(segment_id);
        let staging_dir = segments_root.join(format!(".tmp_import_{}", dir_name));
        let final_dir = segments_root.join(&dir_name);
        if staging_dir.exists() {
            let _ = std::fs::remove_dir_all(&staging_dir);
        }
        std::fs::create_dir_all(&staging_dir)?;
        let mut published = false;

        let res = (|| -> Result<(Arc<Self>, SegmentMeta), SutraError> {
            let dst_sutra = staging_dir.join("segment.sutra");
            copy_file_synced(src_sutra_path, &dst_sutra)?;
            let sutra_crc32 = file_crc32(&dst_sutra)?;
            let src_idx = index_sidecar_path(src_sutra_path);
            let idx_crc32 = if src_idx.is_file() {
                let dst_idx = staging_dir.join("segment.sutra.idx");
                copy_file_synced(&src_idx, &dst_idx)?;
                file_crc32(&dst_idx)?
            } else {
                0
            };
            let tomb_crc = save_versioned_tombstones_atomic(
                &versioned_tombstones_path_for(&staging_dir, 0),
                &RoaringBitmap::new(),
            )?;
            sync_dir(&staging_dir)?;
            if final_dir.exists() {
                std::fs::remove_dir_all(&final_dir)?;
            }
            std::fs::rename(&staging_dir, &final_dir)?;
            published = true;
            sync_dir(segments_root)?;
            let meta_seed = SegmentMeta {
                segment_id,
                dir_name: dir_name.clone(),
                doc_count: 0,
                tombstone_count: 0,
                min_lsn,
                max_lsn,
                created_at_ms: now_epoch_ms(),
                tombstone_version: 0,
                sutra_crc32,
                idx_crc32,
                tombstone_crc32: tomb_crc,
            };
            let seg = Self::open(&final_dir, Some(meta_seed), expected_analyzer)?;
            let meta = seg.meta();
            Ok((seg, meta))
        })();

        if res.is_err() {
            if staging_dir.exists() {
                let _ = std::fs::remove_dir_all(&staging_dir);
            }
            if published && final_dir.exists() {
                let _ = std::fs::remove_dir_all(&final_dir);
            }
        }
        res
    }

    /// Opens an existing sealed segment directory using zero-copy mmap + `SUTRAIDX v2` lazy loading.
    pub fn open(
        seg_dir: &Path,
        meta: Option<SegmentMeta>,
        expected_analyzer: &crate::bm25::Analyzer,
    ) -> Result<Arc<Self>, SutraError> {
        let sutra_path = seg_dir.join("segment.sutra");
        let mmap = Arc::new(MmapVectorStorage::open_lazy(&sutra_path)?);
        let header = mmap.header().clone();
        let dim = header.dimension as usize;
        let metric = Metric::from_str(&header.metric)?;
        let doc_count = header.doc_count as usize;

        let (tombstones, tombstone_ver, tombstone_crc) = load_segment_tombstones(seg_dir, meta.as_ref())?;
        if let Some(max_tomb) = tombstones.max() {
            if (max_tomb as usize) >= doc_count {
                return Err(SutraError::InvalidHeader(format!(
                    "Segment tombstones ID {} out of bounds (doc_count={})",
                    max_tomb, doc_count
                )));
            }
        }
        let mut restored_idx = IndexStorage::read_for_parent(
            &sutra_path,
            header.doc_count,
            header.dimension,
            header.crc32,
        )?;

        let mut colbert_index = ColbertIndex::new(dim);
        let mut has_persisted_cb_centroids = false;
        if let Some(ref mut sidecar) = restored_idx {
            if let Some((token_dim, cc)) = sidecar.colbert_centroids.take() {
                if token_dim == dim {
                    colbert_index.centroids = Some(cc);
                    colbert_index.is_trained = true;
                    has_persisted_cb_centroids = true;
                }
            }
        }

        let hnsw_quant = restored_idx
            .as_ref()
            .and_then(|s| s.hnsw.as_ref())
            .map(|h| h.quantization)
            .unwrap_or(HnswQuantization::Fp32);
        let is_v4_sq8 = header.magic == *HEADER_MAGIC_V4 && header.quant_mode == 1;
        let mut sq8_vectors = SQ8Arena::new(dim);
        let mut use_sq8 = false;
        let mut sparse_index = SparseIndex::new();
        let mut metadata_index = SecondaryMetadataIndex::new();
        let mut bm25 = BM25Index::with_analyzer(1.5, 0.75, expected_analyzer.clone());
        let mut vectors = VectorArena::new(dim);

        let can_use_v2_lazy = match restored_idx.as_ref() {
            Some(sidecar) => {
                sidecar.doc_directory.is_some()
                    && sidecar.metadata_index.is_some()
                    && sidecar
                        .bm25
                        .as_ref()
                        .is_some_and(|b| b.analyzer.config == expected_analyzer.config)
            }
            None => false,
        };

        let (ids, namespaces, payload_offsets, multimodal_docs, fallback_docs) = if can_use_v2_lazy {
            let sidecar = restored_idx.as_mut().ok_or_else(|| {
                SutraError::InvalidHeader("Segment sidecar missing".into())
            })?;
            let doc_dir = sidecar.doc_directory.take().ok_or_else(|| {
                SutraError::InvalidHeader("Segment sidecar doc_directory missing".into())
            })?;
            metadata_index = sidecar.metadata_index.take().ok_or_else(|| {
                SutraError::InvalidHeader("Segment sidecar metadata_index missing".into())
            })?;
            bm25 = sidecar.bm25.take().ok_or_else(|| {
                SutraError::InvalidHeader("Segment sidecar bm25 missing".into())
            })?;

            if doc_dir.ids.len() != doc_count || doc_dir.payload_offsets.len() != doc_count {
                return Err(SutraError::InvalidHeader(
                    "Segment sidecar doc_directory count mismatch".into(),
                ));
            }
            let min_off = mmap.metadata_offset() as u64;
            let max_end = mmap.payload_end() as u64;
            for &(off, len) in &doc_dir.payload_offsets {
                let end = off
                    .checked_add(len as u64)
                    .ok_or_else(|| SutraError::InvalidHeader("Segment payload offset overflow".into()))?;
                if off < min_off || end > max_end {
                    return Err(SutraError::InvalidHeader(
                        "Segment sidecar payload offset out of bounds".into(),
                    ));
                }
            }

            if header.quant_mode == 0 {
                if hnsw_quant == HnswQuantization::Fp32 {
                    vectors = VectorArena::from_mmap(Arc::clone(&mmap));
                }
            } else if is_v4_sq8 {
                sq8_vectors.reserve(doc_count);
                if hnsw_quant == HnswQuantization::Fp32 {
                    let cap = doc_count.checked_mul(dim).ok_or_else(|| {
                        SutraError::InvalidHeader("Segment vector reserve overflow".into())
                    })?;
                    vectors.data.reserve(cap);
                }
                for i in 0..doc_count {
                    let (min_val, scale) = mmap.get_sq8_params(i)?;
                    let data = mmap.try_get_vector_sq8(i)?;
                    sq8_vectors.push_raw(data, min_val, scale);
                    if hnsw_quant == HnswQuantization::Fp32 {
                        let dequant: Vec<f32> = data
                            .iter()
                            .map(|&b| min_val + (b as f32) * scale)
                            .collect();
                        vectors.push_slice(&dequant);
                    }
                }
                use_sq8 = true;
            } else {
                let cap = doc_count.checked_mul(dim).ok_or_else(|| {
                    SutraError::InvalidHeader("Segment vector reserve overflow".into())
                })?;
                vectors.data.reserve(cap);
                for i in 0..doc_count {
                    let sq8_slice = mmap.try_get_vector_sq8(i)?;
                    let dequant: Vec<f32> = sq8_slice.iter().map(|&b| (b as f32) / 255.0).collect();
                    vectors.push_slice(&dequant);
                }
                sq8_vectors = SQ8Arena::from_flat_f32(&vectors.data, dim);
                if hnsw_quant != HnswQuantization::Fp32 {
                    vectors.clear();
                    vectors.shrink_to_fit();
                }
                use_sq8 = true;
            }

            for idx_u32 in doc_dir.multimodal_docs.iter() {
                let idx = idx_u32 as usize;
                if idx < doc_count {
                    let (off, len) = doc_dir.payload_offsets[idx];
                    let slice = mmap.try_get_metadata_slice(off, len)?;
                    let doc = parse_persisted_doc_slice(slice)?;
                    if let Some(ref sv) = doc.sparse_vector {
                        sparse_index.add_document(idx_u32, sv);
                    }
                    if let Some(ref tokens) = doc.colbert_tokens {
                        if has_persisted_cb_centroids {
                            colbert_index.restore_document_tokens(idx_u32, tokens.clone())?;
                        } else {
                            colbert_index.try_add_document(idx_u32, tokens.clone())?;
                        }
                    }
                }
            }

            (
                doc_dir.ids,
                doc_dir.namespaces,
                doc_dir.payload_offsets,
                doc_dir.multimodal_docs,
                None,
            )
        } else {
            let doc_vals: Vec<Value> = serde_json::from_slice(mmap.metadata_bytes())
                .map_err(|e| SutraError::Serialization(e.to_string()))?;
            if doc_vals.len() != doc_count {
                return Err(SutraError::InvalidHeader(
                    "Segment metadata document count mismatch".into(),
                ));
            }
            if header.quant_mode == 0 {
                if hnsw_quant == HnswQuantization::Fp32 {
                    vectors = VectorArena::from_mmap(Arc::clone(&mmap));
                }
            } else if hnsw_quant == HnswQuantization::Fp32 || !is_v4_sq8 {
                let cap = doc_count.checked_mul(dim).ok_or_else(|| {
                    SutraError::InvalidHeader("Segment vector reserve overflow".into())
                })?;
                vectors.data.reserve(cap);
            }
            let mut docs_vec = Vec::with_capacity(doc_count);
            let mut ids_vec = Vec::with_capacity(doc_count);
            let mut ns_map = HashMap::new();
            let mut mm_bm = RoaringBitmap::new();
            let mut corpus = Vec::with_capacity(doc_count);

            for (i, d_val) in doc_vals.iter().enumerate() {
                if is_v4_sq8 {
                    let (min_val, scale) = mmap.get_sq8_params(i)?;
                    let data = mmap.try_get_vector_sq8(i)?;
                    sq8_vectors.push_raw(data, min_val, scale);
                    if hnsw_quant == HnswQuantization::Fp32 {
                        let dequant: Vec<f32> = data
                            .iter()
                            .map(|&b| min_val + (b as f32) * scale)
                            .collect();
                        vectors.push_slice(&dequant);
                    }
                } else if header.quant_mode == 1 {
                    let sq8_slice = mmap.try_get_vector_sq8(i)?;
                    let dequant: Vec<f32> = sq8_slice.iter().map(|&b| (b as f32) / 255.0).collect();
                    vectors.push_slice(&dequant);
                }
                let doc = parse_doc_from_value(d_val)?;
                if doc.sparse_vector.is_some() || doc.colbert_tokens.is_some() {
                    mm_bm.insert(i as u32);
                }
                if let Some(ref sv) = doc.sparse_vector {
                    sparse_index.add_document(i as u32, sv);
                }
                if let Some(ref tokens) = doc.colbert_tokens {
                    if has_persisted_cb_centroids {
                        colbert_index.restore_document_tokens(i as u32, tokens.clone())?;
                    } else {
                        colbert_index.try_add_document(i as u32, tokens.clone())?;
                    }
                }
                metadata_index.index_document(i as u32, &doc.metadata);
                ids_vec.push(doc.id.clone());
                if let Some(ref ns) = doc.namespace {
                    ns_map.insert(i, ns.clone());
                }
                corpus.push(doc.text.clone());
                docs_vec.push(doc);
            }
            if is_v4_sq8 {
                use_sq8 = true;
            } else if header.quant_mode == 1 {
                sq8_vectors = SQ8Arena::from_flat_f32(&vectors.data, dim);
                if hnsw_quant != HnswQuantization::Fp32 {
                    vectors.clear();
                    vectors.shrink_to_fit();
                }
                use_sq8 = true;
            }
            bm25.add_documents(&corpus);
            (ids_vec, ns_map, Vec::new(), mm_bm, Some(docs_vec))
        };

        let (hnsw, ivf, bq_opt, pq_opt, dirty_index) = if let Some(s) = restored_idx {
            (s.hnsw, s.ivf, s.bq, s.pq, s.dirty_index)
        } else {
            (None, None, None, None, false)
        };

        if hnsw_quant == HnswQuantization::Sq8 && sq8_vectors.len() != doc_count && header.quant_mode == 0 {
            sq8_vectors.reserve(doc_count);
            for i in 0..doc_count {
                sq8_vectors.push_vec(mmap.try_get_vector_f32(i)?);
            }
        }
        let vectors_evicted = hnsw_quant != HnswQuantization::Fp32;

        let (bq_vectors, bq_centroid, use_bq) = match bq_opt {
            Some((a, c)) => (a, c, true),
            None => (BQArena::new(dim), None, false),
        };
        let (pq_vectors, pq_codebook, use_pq) = match pq_opt {
            Some((a, cb)) => (a, Some(cb), true),
            None => (PQArena::new(0), None, false),
        };

        let dir_name = meta
            .as_ref()
            .map(|m| m.dir_name.clone())
            .unwrap_or_else(|| {
                seg_dir
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("seg_000001")
                    .to_string()
            });
        let seg_id = meta.as_ref().map(|m| m.segment_id).unwrap_or_else(|| {
            dir_name
                .strip_prefix("seg_")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(1)
        });
        let min_lsn = meta.as_ref().map(|m| m.min_lsn).unwrap_or(0);
        let max_lsn = meta.as_ref().map(|m| m.max_lsn).unwrap_or(0);
        let created_at_ms = meta
            .as_ref()
            .map(|m| m.created_at_ms)
            .filter(|&t| t > 0)
            .unwrap_or_else(now_epoch_ms);

        let sutra_crc32 = meta.as_ref().map(|m| m.sutra_crc32).unwrap_or(0);
        let idx_crc32 = meta.as_ref().map(|m| m.idx_crc32).unwrap_or(0);
        Ok(Arc::new(Self {
            segment_id: seg_id,
            dir_name,
            dir: seg_dir.to_path_buf(),
            metric,
            dimension: dim,
            doc_count,
            min_lsn,
            max_lsn,
            created_at_ms,
            mmap,
            vectors,
            vectors_evicted,
            sq8_vectors,
            use_sq8,
            bq_vectors,
            bq_centroid,
            use_bq,
            pq_codebook,
            pq_vectors,
            use_pq,
            ids,
            namespaces,
            payload_offsets,
            multimodal_docs,
            fallback_docs,
            hnsw,
            ivf,
            metadata_index,
            bm25,
            sparse_index,
            colbert_index,
            tombstones: RwLock::new(tombstones),
            sutra_crc32,
            idx_crc32,
            tombstone_version: AtomicU64::new(tombstone_ver),
            tombstone_crc32: AtomicU32::new(tombstone_crc),
            dirty_index,
        }))
    }

    pub fn tombstone_count(&self) -> usize {
        self.tombstones.read().map(|t| t.len() as usize).unwrap_or(0)
    }

    pub fn tombstone_version(&self) -> u64 {
        self.tombstone_version.load(Ordering::Acquire)
    }

    pub fn tombstone_crc32(&self) -> u32 {
        self.tombstone_crc32.load(Ordering::Acquire)
    }

    pub fn active_count(&self) -> usize {
        self.doc_count.saturating_sub(self.tombstone_count())
    }

    pub fn is_tombstoned(&self, local_idx: usize) -> bool {
        if local_idx >= self.doc_count {
            return true;
        }
        self.tombstones
            .read()
            .map(|t| t.contains(local_idx as u32))
            .unwrap_or(true)
    }

    /// Returns local slot indices of non-tombstoned documents whose `expires_at <= now_epoch_s`.
    pub fn collect_expired_local_indices(&self, now_epoch_s: i64) -> Vec<usize> {
        let mut expired = self.metadata_index.expired_bitmap(now_epoch_s);
        if expired.is_empty() {
            return Vec::new();
        }
        if let Ok(tomb) = self.tombstones.read() {
            if !tomb.is_empty() {
                expired -= &*tomb;
            }
        }
        expired
            .iter()
            .filter_map(|id| {
                let idx = id as usize;
                (idx < self.doc_count).then_some(idx)
            })
            .collect()
    }

    /// Returns the number of non-tombstoned documents currently expired at `now_epoch_s`.
    pub fn expired_active_count(&self, now_epoch_s: i64) -> usize {
        let mut expired = self.metadata_index.expired_bitmap(now_epoch_s);
        if expired.is_empty() {
            return 0;
        }
        if let Ok(tomb) = self.tombstones.read() {
            if !tomb.is_empty() {
                expired -= &*tomb;
            }
        }
        expired.len() as usize
    }

    pub fn meta(&self) -> SegmentMeta {
        SegmentMeta {
            segment_id: self.segment_id,
            dir_name: self.dir_name.clone(),
            doc_count: self.doc_count,
            tombstone_count: self.tombstone_count(),
            min_lsn: self.min_lsn,
            max_lsn: self.max_lsn,
            created_at_ms: self.created_at_ms,
            tombstone_version: self.tombstone_version.load(Ordering::Acquire),
            sutra_crc32: self.sutra_crc32,
            idx_crc32: self.idx_crc32,
            tombstone_crc32: self.tombstone_crc32.load(Ordering::Acquire),
        }
    }

    /// Marks `local_idx` as deleted in memory and writes an immutable `tombstones_v<N+1>.rb`.
    pub fn mark_tombstone(&self, local_idx: usize) -> Result<bool, SutraError> {
        if local_idx >= self.doc_count {
            return Ok(false);
        }
        let idx_u32 = u32::try_from(local_idx)
            .map_err(|_| SutraError::InvalidHeader("Segment doc index overflows u32".into()))?;
        let mut guard = self
            .tombstones
            .write()
            .map_err(|_| SutraError::InvalidQuery("Segment tombstone lock poisoned".into()))?;
        let inserted = guard.insert(idx_u32);
        if inserted {
            let next_ver = self.tombstone_version.load(Ordering::Acquire).saturating_add(1).max(1);
            let next_path = versioned_tombstones_path_for(&self.dir, next_ver);
            let next_crc = match save_versioned_tombstones_atomic(&next_path, &guard) {
                Ok(c) => c,
                Err(e) => {
                    guard.remove(idx_u32);
                    return Err(e);
                }
            };
            self.tombstone_version.store(next_ver, Ordering::Release);
            self.tombstone_crc32.store(next_crc, Ordering::Release);
        }
        Ok(inserted)
    }

    /// Marks multiple local indices as deleted and persists `tombstones_v<N+1>.rb` atomically.
    pub fn mark_tombstones_batch(&self, local_indices: &[usize]) -> Result<usize, SutraError> {
        if local_indices.is_empty() {
            return Ok(0);
        }
        let mut guard = self
            .tombstones
            .write()
            .map_err(|_| SutraError::InvalidQuery("Segment tombstone lock poisoned".into()))?;
        let mut added = Vec::new();
        for &local_idx in local_indices {
            if local_idx < self.doc_count {
                if let Ok(idx_u32) = u32::try_from(local_idx) {
                    if guard.insert(idx_u32) {
                        added.push(idx_u32);
                    }
                }
            }
        }
        if !added.is_empty() {
            let next_ver = self.tombstone_version.load(Ordering::Acquire).saturating_add(1).max(1);
            let next_path = versioned_tombstones_path_for(&self.dir, next_ver);
            let next_crc = match save_versioned_tombstones_atomic(&next_path, &guard) {
                Ok(c) => c,
                Err(e) => {
                    for id in added {
                        guard.remove(id);
                    }
                    return Err(e);
                }
            };
            self.tombstone_version.store(next_ver, Ordering::Release);
            self.tombstone_crc32.store(next_crc, Ordering::Release);
        }
        Ok(added.len())
    }

    /// Safely unlinks older local tombstone files strictly `< min_keep_version` and `< current_version`.
    pub fn prune_tombstones_below(&self, min_keep_version: u64) -> usize {
        let cur_ver = self.tombstone_version.load(Ordering::Acquire);
        let safe_bound = min_keep_version.min(cur_ver);
        if safe_bound == 0 {
            return 0;
        }
        let mut removed = 0usize;
        if let Ok(entries) = std::fs::read_dir(&self.dir) {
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
                } else if let Some(v) = parse_tombstone_version_filename(fname) {
                    if v < safe_bound && std::fs::remove_file(&p).is_ok() {
                        removed += 1;
                    }
                }
            }
        }
        removed
    }

    pub fn get_document_raw(&self, local_idx: usize) -> Result<Option<NativeDocument>, SutraError> {
        if local_idx >= self.doc_count {
            return Ok(None);
        }
        if let Some(ref docs) = self.fallback_docs {
            return Ok(docs.get(local_idx).cloned());
        }
        let Some(&(off, len)) = self.payload_offsets.get(local_idx) else {
            return Ok(None);
        };
        let slice = self.mmap.try_get_metadata_slice(off, len)?;
        parse_persisted_doc_slice(slice).map(Some)
    }

    pub fn get_document(&self, local_idx: usize) -> Result<Option<NativeDocument>, SutraError> {
        if self.is_tombstoned(local_idx) {
            return Ok(None);
        }
        self.get_document_raw(local_idx)
    }

    pub fn get_vector(&self, local_idx: usize) -> Option<Cow<'_, [f32]>> {
        if local_idx >= self.doc_count {
            return None;
        }
        if !self.vectors_evicted {
            return self.vectors.get(local_idx).map(Cow::Borrowed);
        }
        if self.mmap.header().quant_mode == 0 {
            if let Ok(slice) = self.mmap.try_get_vector_f32(local_idx) {
                return Some(Cow::Borrowed(slice));
            }
        }
        if self.use_sq8 && local_idx < self.sq8_vectors.len() {
            return Some(Cow::Owned(self.sq8_vectors.dequantize(local_idx)));
        }
        None
    }

    pub fn build_search_result(
        &self,
        local_idx: usize,
        score: f32,
        dense_score: Option<f32>,
        bm25_score: Option<f32>,
        sparse_score: Option<f32>,
        colbert_score: Option<f32>,
    ) -> Result<NativeSearchResult, SutraError> {
        let doc = self.get_document_raw(local_idx)?.ok_or_else(|| {
            SutraError::InvalidHeader(format!(
                "Segment {} doc missing at slot {}",
                self.segment_id, local_idx
            ))
        })?;
        Ok(NativeSearchResult {
            id: doc.id,
            score,
            text: doc.text,
            metadata: doc.metadata,
            dense_score,
            bm25_score,
            sparse_score,
            colbert_score,
            namespace: doc.namespace,
        })
    }

    /// Collects all non-tombstoned `(NativeDocument, Vec<f32>)` pairs for compaction.
    pub fn collect_live_entries(&self) -> Result<(Vec<NativeDocument>, Vec<f32>), SutraError> {
        let tomb = self
            .tombstones
            .read()
            .map_err(|_| SutraError::InvalidQuery("Segment tombstone lock poisoned".into()))?
            .clone();
        let live_cap = self.doc_count.saturating_sub(tomb.len() as usize);
        let flat_cap = live_cap
            .checked_mul(self.dimension)
            .ok_or_else(|| SutraError::InvalidHeader("Segment live entries capacity overflow".into()))?;
        let mut docs = Vec::with_capacity(live_cap);
        let mut flat = Vec::with_capacity(flat_cap);
        for i in 0..self.doc_count {
            if tomb.contains(i as u32) {
                continue;
            }
            if let Some(doc) = self.get_document_raw(i)? {
                let vec = self.get_vector(i).ok_or_else(|| {
                    SutraError::InvalidHeader(format!(
                        "Segment {} missing vector at slot {}",
                        self.segment_id, i
                    ))
                })?;
                flat.extend_from_slice(vec.as_ref());
                docs.push(doc);
            }
        }
        Ok((docs, flat))
    }

    /// Executes filtered/vector/BM25/sparse/ColBERT retrieval over this immutable segment.
    pub fn query_segment(&self, params: &SegmentQueryParams<'_>) -> Result<SegmentQueryOutput, SutraError> {
        FilterEngine::validate(params.filter)?;
        if let Some(q) = params.normalized_q {
            if q.len() != self.dimension {
                return Err(SutraError::DimensionMismatch {
                    expected: self.dimension,
                    got: q.len(),
                });
            }
        }
        let n = self.doc_count;
        if n == 0 || params.top_k == 0 {
            return Ok(SegmentQueryOutput {
                direct_hits: Vec::new(),
                dense_candidates: Vec::new(),
                bm25_candidates: Vec::new(),
                sparse_candidates: Vec::new(),
                colbert_candidates: Vec::new(),
            });
        }

        let tomb = self
            .tombstones
            .read()
            .map_err(|_| SutraError::InvalidQuery("Segment tombstone lock poisoned".into()))?
            .clone();
        let is_cosine = self.metric == Metric::Cosine;
        let has_vector = params.normalized_q.is_some();
        let has_text = params.text.map(|t| !t.trim().is_empty()).unwrap_or(false);
        let has_sparse = params.sparse_vector.map(|sv| !sv.is_empty()).unwrap_or(false);
        let has_colbert = params.colbert_tokens.map(|ct| !ct.is_empty()).unwrap_or(false);
        let num_modalities =
            (has_vector as usize) + (has_text as usize) + (has_sparse as usize) + (has_colbert as usize);

        let expired_bm = self.metadata_index.expired_bitmap(now_epoch_s_i64());
        let eval_res = self
            .metadata_index
            .evaluate_filter_checked(params.filter)
            .map(|(mut bm, exact)| {
                if !expired_bm.is_empty() {
                    bm -= &expired_bm;
                }
                (bm, exact)
            });
        let dead_estimate = if expired_bm.is_empty() {
            tomb.len() as usize
        } else {
            (tomb.len() as usize)
                .saturating_add(expired_bm.len() as usize)
                .min(n)
        };
        let active_total = n.saturating_sub(dead_estimate).max(1);
        let has_complex = params.filter.is_some_and(crate::filter::has_complex_operators);
        let exact_live_bm: Option<RoaringBitmap> = if !has_complex && params.namespace.is_none() {
            match eval_res {
                Some((ref bm, true)) => {
                    let mut b = bm.clone();
                    if !tomb.is_empty() {
                        b -= &tomb;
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

        // Fast-path 1: Direct Roaring bitmap exact SIMD scan before allocating O(N) masks
        if let Some(normalized_q) = params.normalized_q {
            if !has_text && !has_sparse && !has_colbert && !has_complex {
                let live_cow: Option<Cow<'_, RoaringBitmap>> = if let Some(ref bm) = exact_live_bm {
                    Some(Cow::Borrowed(bm))
                } else if let Some((ref bitmap, true)) = eval_res {
                    let mut b = bitmap.clone();
                    if !tomb.is_empty() {
                        b -= &tomb;
                    }
                    Some(Cow::Owned(b))
                } else {
                    None
                };

                if let Some(live_bm) = live_cow {
                    let bm_count = live_bm.len() as usize;
                    if bm_count == 0 {
                        return Ok(SegmentQueryOutput {
                            direct_hits: Vec::new(),
                            dense_candidates: Vec::new(),
                            bm25_candidates: Vec::new(),
                            sparse_candidates: Vec::new(),
                            colbert_candidates: Vec::new(),
                        });
                    }
                    if should_bypass_ann_for_filter(bm_count, active_total, tight_cutoff, false) {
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
                                if let Some(ns) = params.namespace {
                                    if self.namespaces.get(&idx).map(|s| s.as_str()) != Some(ns) {
                                        continue;
                                    }
                                }
                                indices.push(idx);
                            }
                            exact_scan_filtered_indices(
                                &self.vectors,
                                &indices,
                                normalized_q,
                                self.metric,
                                is_cosine,
                                params.top_k,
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
                                if let Some(ns) = params.namespace {
                                    if self.namespaces.get(&idx).map(|s| s.as_str()) != Some(ns) {
                                        continue;
                                    }
                                }
                                let score = if !self.vectors_evicted {
                                    if let Some(v) = self.vectors.get(idx) {
                                        compute_vector_score(
                                            normalized_q,
                                            v,
                                            self.metric,
                                            is_cosine,
                                        )?
                                    } else {
                                        continue;
                                    }
                                } else if self.mmap.header().quant_mode == 1
                                    && self.use_sq8
                                    && idx < self.sq8_vectors.len()
                                {
                                    self.sq8_vectors.try_score_idx(
                                        idx,
                                        normalized_q,
                                        q_sum,
                                        self.metric,
                                    )?
                                } else if let Some(v) = self.get_vector(idx) {
                                    compute_vector_score(
                                        normalized_q,
                                        v.as_ref(),
                                        self.metric,
                                        is_cosine,
                                    )?
                                } else {
                                    continue;
                                };
                                if score.is_finite() {
                                    tmp.push((idx, score));
                                }
                            }
                            truncate_and_sort_topk(&mut tmp, params.top_k);
                            tmp
                        };
                        let hits = scored
                            .into_iter()
                            .map(|(idx, sc)| {
                                self.build_search_result(idx, sc, Some(sc), None, None, None)
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        let dense_candidates = if params.return_raw_modalities {
                            hits.iter().map(|r| (r.clone(), r.score)).collect()
                        } else {
                            Vec::new()
                        };
                        return Ok(SegmentQueryOutput {
                            direct_hits: hits,
                            dense_candidates,
                            bm25_candidates: Vec::new(),
                            sparse_candidates: Vec::new(),
                            colbert_candidates: Vec::new(),
                        });
                    }
                }
            }
        }

        let is_filtered = params.filter.is_some() || params.namespace.is_some();
        let hnsw_is_quantized = self
            .hnsw
            .as_ref()
            .is_some_and(|h| h.quantization != HnswQuantization::Fp32);
        let can_use_hnsw = self
            .hnsw
            .as_ref()
            .is_some_and(|h| !self.vectors_evicted || h.quantization != HnswQuantization::Fp32);

        // Fast-path 2: Pure-vector HNSW with exact bitmap (or unfiltered with no tombstones)
        // skips allocating O(N) boolean masks and dense_scores buffers completely.
        if let Some(normalized_q) = params.normalized_q {
            if params.use_ann
                && (!has_text && !has_sparse && !has_colbert || !params.hybrid)
                && !self.dirty_index
                && can_use_hnsw
                && (exact_live_bm.is_some()
                    || (params.filter.is_none()
                        && params.namespace.is_none()
                        && tomb.is_empty()
                        && expired_bm.is_empty()))
            {
                let fast_valid = exact_live_bm
                    .as_ref()
                    .map(|b| b.len() as usize)
                    .unwrap_or(active_total);
                if fast_valid == 0 {
                    return Ok(SegmentQueryOutput {
                        direct_hits: Vec::new(),
                        dense_candidates: Vec::new(),
                        bm25_candidates: Vec::new(),
                        sparse_candidates: Vec::new(),
                        colbert_candidates: Vec::new(),
                    });
                }
                if !should_bypass_ann_for_filter(
                    fast_valid,
                    active_total,
                    tight_cutoff,
                    hnsw_is_quantized && !is_filtered,
                ) {
                    if let Some(ref hnsw) = self.hnsw {
                        let ann_res = hnsw.search_two_stage(
                            normalized_q,
                            self.dimension,
                            params.top_k,
                            params.rerank_k,
                            self.metric,
                            is_cosine,
                            exact_live_bm.as_ref(),
                            Some(&self.vectors),
                            Some(&self.sq8_vectors),
                            Some(&self.bq_vectors),
                            self.bq_centroid.as_deref(),
                            |idx| self.get_vector(idx),
                        )?;
                        let hits = ann_res
                            .into_iter()
                            .map(|(id, sc)| {
                                self.build_search_result(id as usize, sc, Some(sc), None, None, None)
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        let dense_candidates = if params.return_raw_modalities && num_modalities == 1 {
                            hits.iter().map(|r| (r.clone(), r.score)).collect()
                        } else {
                            Vec::new()
                        };
                        return Ok(SegmentQueryOutput {
                            direct_hits: hits,
                            dense_candidates,
                            bm25_candidates: Vec::new(),
                            sparse_candidates: Vec::new(),
                            colbert_candidates: Vec::new(),
                        });
                    }
                }
            }
        }

        // Build per-segment boolean mask & allowed Roaring bitmap
        let mut mask = if eval_res.is_some() {
            vec![false; n]
        } else {
            vec![true; n]
        };
        let mut index_exact = true;
        let mut exact_bitmap: Option<RoaringBitmap> = exact_live_bm;
        if let Some((bitmap, is_exact)) = eval_res {
            index_exact = is_exact;
            if let Some(ref bm) = exact_bitmap {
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
                if is_exact && !has_complex && params.namespace.is_none() {
                    let mut bm = bitmap;
                    bm -= &tomb;
                    exact_bitmap = Some(bm);
                }
            }
        }

        if !index_exact || has_complex {
            for (i, m) in mask.iter_mut().enumerate() {
                if *m && !tomb.contains(i as u32) {
                    *m = self
                        .get_document_raw(i)?
                        .map(|doc| FilterEngine::evaluate(Some(&doc.metadata), params.filter))
                        .unwrap_or(false);
                } else {
                    *m = false;
                }
            }
        } else if exact_bitmap.is_none() {
            for id_u32 in tomb.iter() {
                let idx = id_u32 as usize;
                if idx < n {
                    mask[idx] = false;
                }
            }
        }

        if let Some(ns) = params.namespace {
            for (i, m) in mask.iter_mut().enumerate() {
                if *m && self.namespaces.get(&i).map(|s| s.as_str()) != Some(ns) {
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
            if let Some(ref mut bm) = exact_bitmap {
                *bm -= &expired_bm;
            }
        }

        let valid_count = mask.iter().filter(|&&m| m).count();
        if valid_count == 0 {
            return Ok(SegmentQueryOutput {
                direct_hits: Vec::new(),
                dense_candidates: Vec::new(),
                bm25_candidates: Vec::new(),
                sparse_candidates: Vec::new(),
                colbert_candidates: Vec::new(),
            });
        }

        let should_bypass_hnsw = should_bypass_ann_for_filter(
            valid_count,
            active_total,
            tight_cutoff,
            hnsw_is_quantized && !is_filtered,
        );
        let can_use_ivf = !self.vectors_evicted && self.ivf.is_some();
        let cand_k = if params.hybrid && num_modalities >= 2 {
            params.top_k.saturating_mul(4).max(64).min(n)
        } else {
            params.top_k
        };

        let mut dense_scores = if has_vector {
            vec![f32::NEG_INFINITY; n]
        } else {
            vec![0.0f32; n]
        };

        if let Some(normalized_q) = params.normalized_q {
            let mut ann_filled = false;
            if params.use_ann
                && ((!has_text && !has_sparse && !has_colbert) || (params.hybrid && num_modalities >= 2))
                && !self.dirty_index
                && !should_bypass_hnsw
                && (can_use_hnsw || can_use_ivf)
            {
                if can_use_hnsw {
                    if let Some(ref hnsw) = self.hnsw {
                        let owned_bm: Option<RoaringBitmap> = if exact_bitmap.is_some() {
                            None
                        } else if params.filter.is_some()
                            || params.namespace.is_some()
                            || !tomb.is_empty()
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
                        let filter_bm = exact_bitmap.as_ref().or(owned_bm.as_ref());
                        let ann_res = hnsw.search_two_stage(
                            normalized_q,
                            self.dimension,
                            cand_k,
                            params.rerank_k,
                            self.metric,
                            is_cosine,
                            filter_bm,
                            Some(&self.vectors),
                            Some(&self.sq8_vectors),
                            Some(&self.bq_vectors),
                            self.bq_centroid.as_deref(),
                            |idx| self.get_vector(idx),
                        )?;
                        if num_modalities == 1 || !params.hybrid {
                            let hits = ann_res
                                .into_iter()
                                .map(|(id, sc)| {
                                    self.build_search_result(id as usize, sc, Some(sc), None, None, None)
                                })
                                .collect::<Result<Vec<_>, _>>()?;
                            let dense_candidates = if params.return_raw_modalities && num_modalities == 1 {
                                hits.iter().map(|r| (r.clone(), r.score)).collect()
                            } else {
                                Vec::new()
                            };
                            return Ok(SegmentQueryOutput {
                                direct_hits: hits,
                                dense_candidates,
                                bm25_candidates: Vec::new(),
                                sparse_candidates: Vec::new(),
                                colbert_candidates: Vec::new(),
                            });
                        }
                        for (id, sc) in ann_res {
                            let idx = id as usize;
                            if idx < n && mask[idx] {
                                dense_scores[idx] = sc;
                            }
                        }
                        ann_filled = true;
                    }
                } else if can_use_ivf {
                    if let Some(ref ivf) = self.ivf {
                        let ann_res = ivf.search(
                            normalized_q,
                            &self.vectors,
                            cand_k,
                            self.metric,
                            is_cosine,
                            Some(&mask),
                        )?;
                        if num_modalities == 1 || !params.hybrid {
                            let hits = ann_res
                                .into_iter()
                                .map(|(id, sc)| {
                                    self.build_search_result(id as usize, sc, Some(sc), None, None, None)
                                })
                                .collect::<Result<Vec<_>, _>>()?;
                            let dense_candidates = if params.return_raw_modalities && num_modalities == 1 {
                                hits.iter().map(|r| (r.clone(), r.score)).collect()
                            } else {
                                Vec::new()
                            };
                            return Ok(SegmentQueryOutput {
                                direct_hits: hits,
                                dense_candidates,
                                bm25_candidates: Vec::new(),
                                sparse_candidates: Vec::new(),
                                colbert_candidates: Vec::new(),
                            });
                        }
                        for (id, sc) in ann_res {
                            let idx = id as usize;
                            if idx < n && mask[idx] {
                                dense_scores[idx] = sc;
                            }
                        }
                        ann_filled = true;
                    }
                }
            }

            // If dense_scores weren't filled via ANN branch, run exact/quantized dense scan
            if !ann_filled {
                if self.use_pq {
                    if let Some(ref cb) = self.pq_codebook {
                        let lut = cb.try_compute_lut(normalized_q, self.metric)?;
                        let pq_len = self.pq_vectors.len();
                        let mut cands = Vec::with_capacity(valid_count);
                        for (i, &allowed) in mask.iter().enumerate().take(n.min(pq_len)) {
                            if allowed {
                                let sc = cb.try_score_adc_slice(
                                    self.pq_vectors.code_slice(i),
                                    &lut,
                                    self.metric,
                                )?;
                                cands.push((i, sc));
                            }
                        }
                        let rerank_count = params.top_k.saturating_mul(20).max(200).min(cands.len());
                        if cands.len() > rerank_count && rerank_count > 0 {
                            cands.select_nth_unstable_by(rerank_count - 1, |a, b| {
                                b.1.partial_cmp(&a.1)
                                    .unwrap_or(std::cmp::Ordering::Equal)
                                    .then_with(|| a.0.cmp(&b.0))
                            });
                        }
                        for &(idx, adc_score) in cands.iter().take(rerank_count) {
                            if let Some(vec_ref) = self.get_vector(idx) {
                                dense_scores[idx] = compute_vector_score(
                                    normalized_q,
                                    vec_ref.as_ref(),
                                    self.metric,
                                    is_cosine,
                                )?;
                            } else {
                                dense_scores[idx] = adc_score;
                            }
                        }
                    }
                } else if self.use_bq && self.metric != Metric::Euclidean {
                    let q_bq = match self.bq_centroid {
                        Some(ref centroid) => BQVector::quantize_centered(normalized_q, centroid),
                        None => BQVector::quantize(normalized_q),
                    };
                    let bq_len = self.bq_vectors.len();
                    let mut cands: Vec<(usize, u32)> = (0..n.min(bq_len))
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
                        .collect::<Result<Vec<_>, _>>()?;
                    let base_rerank = if self.vectors_evicted || self.dimension >= 384 {
                        params.top_k.saturating_mul(20).max(200)
                    } else {
                        params.top_k.saturating_mul(150).max(1500)
                    };
                    let rerank_count = base_rerank.min(cands.len());
                    if cands.len() > rerank_count && rerank_count > 0 {
                        cands.select_nth_unstable_by(rerank_count - 1, |&(ia, da), &(ib, db)| {
                            da.cmp(&db).then_with(|| ia.cmp(&ib))
                        });
                    }
                    let q_sum: f32 = if self.use_sq8 { normalized_q.iter().sum() } else { 0.0 };
                    for &(idx, _) in cands.iter().take(rerank_count) {
                        if self.use_sq8 && idx < self.sq8_vectors.len() {
                            dense_scores[idx] = self.sq8_vectors.try_score_idx(
                                idx,
                                normalized_q,
                                q_sum,
                                self.metric,
                            )?;
                        } else if let Some(vec_ref) = self.get_vector(idx) {
                            dense_scores[idx] = compute_vector_score(
                                normalized_q,
                                vec_ref.as_ref(),
                                self.metric,
                                is_cosine,
                            )?;
                        }
                    }
                } else if self.use_sq8 {
                    let q_sum: f32 = normalized_q.iter().sum();
                    let sq8_len = self.sq8_vectors.len();
                    dense_scores = (0..n)
                        .into_par_iter()
                        .map(|i| {
                            if i < mask.len() && mask[i] && i < sq8_len {
                                self.sq8_vectors
                                    .try_score_idx(i, normalized_q, q_sum, self.metric)
                            } else {
                                Ok(f32::NEG_INFINITY)
                            }
                        })
                        .collect::<Result<Vec<f32>, SutraError>>()?;
                } else if !self.vectors_evicted && self.vectors.len() >= n && n >= 64 {
                    dense_scores = (0..n)
                        .into_par_iter()
                        .map(|i| {
                            if i < mask.len() && mask[i] {
                                if let Some(v) = self.vectors.get(i) {
                                    compute_vector_score(normalized_q, v, self.metric, is_cosine)
                                } else {
                                    Ok(f32::NEG_INFINITY)
                                }
                            } else {
                                Ok(f32::NEG_INFINITY)
                            }
                        })
                        .collect::<Result<Vec<f32>, SutraError>>()?;
                } else {
                    for (i, allowed) in mask.iter().enumerate() {
                        if *allowed {
                            if let Some(v) = self.get_vector(i) {
                                dense_scores[i] = compute_vector_score(
                                    normalized_q,
                                    v.as_ref(),
                                    self.metric,
                                    is_cosine,
                                )?;
                            }
                        }
                    }
                }
            }
        }

        // Single-modality (or non-hybrid) fast returns
        if has_vector && (!params.hybrid || num_modalities < 2) {
            let mut valid: Vec<(usize, f32)> = (0..n)
                .filter(|&i| mask[i] && dense_scores[i].is_finite())
                .map(|i| (i, dense_scores[i]))
                .collect();
            truncate_and_sort_topk(&mut valid, params.top_k);
            let hits = valid
                .into_iter()
                .map(|(idx, sc)| self.build_search_result(idx, sc, Some(sc), None, None, None))
                .collect::<Result<Vec<_>, _>>()?;
            if params.return_raw_modalities && num_modalities == 1 {
                let cands = hits.iter().map(|r| (r.clone(), r.score)).collect();
                return Ok(SegmentQueryOutput {
                    direct_hits: hits,
                    dense_candidates: cands,
                    bm25_candidates: Vec::new(),
                    sparse_candidates: Vec::new(),
                    colbert_candidates: Vec::new(),
                });
            }
            return Ok(SegmentQueryOutput {
                direct_hits: hits,
                dense_candidates: Vec::new(),
                bm25_candidates: Vec::new(),
                sparse_candidates: Vec::new(),
                colbert_candidates: Vec::new(),
            });
        }

        if let Some(q_text) = params.text.filter(|t| !t.trim().is_empty()) {
            if (!params.hybrid || num_modalities < 2) && !has_vector {
                let hits = self
                    .bm25
                    .search_top_k_with_idf(
                        q_text,
                        params.top_k,
                        Some(&mask),
                        params.idf_overrides,
                        params.avg_dl_override,
                    )
                    .into_iter()
                    .map(|(idx, sc)| self.build_search_result(idx, sc, None, Some(sc), None, None))
                    .collect::<Result<Vec<_>, _>>()?;
                if params.return_raw_modalities && num_modalities == 1 {
                    let cands = hits.iter().map(|r| (r.clone(), r.score)).collect();
                    return Ok(SegmentQueryOutput {
                        direct_hits: hits,
                        dense_candidates: Vec::new(),
                        bm25_candidates: cands,
                        sparse_candidates: Vec::new(),
                        colbert_candidates: Vec::new(),
                    });
                }
                return Ok(SegmentQueryOutput {
                    direct_hits: hits,
                    dense_candidates: Vec::new(),
                    bm25_candidates: Vec::new(),
                    sparse_candidates: Vec::new(),
                    colbert_candidates: Vec::new(),
                });
            }
        }

        if has_sparse && (!params.hybrid || num_modalities < 2) && !has_vector && !has_text {
            let hits = self
                .sparse_index
                .search(params.sparse_vector.unwrap(), params.top_k, Some(&mask))
                .into_iter()
                .map(|(id, sc)| self.build_search_result(id as usize, sc, None, None, Some(sc), None))
                .collect::<Result<Vec<_>, _>>()?;
            if params.return_raw_modalities && num_modalities == 1 {
                let cands = hits.iter().map(|r| (r.clone(), r.score)).collect();
                return Ok(SegmentQueryOutput {
                    direct_hits: hits,
                    dense_candidates: Vec::new(),
                    bm25_candidates: Vec::new(),
                    sparse_candidates: cands,
                    colbert_candidates: Vec::new(),
                });
            }
            return Ok(SegmentQueryOutput {
                direct_hits: hits,
                dense_candidates: Vec::new(),
                bm25_candidates: Vec::new(),
                sparse_candidates: Vec::new(),
                colbert_candidates: Vec::new(),
            });
        }

        if has_colbert && (!params.hybrid || num_modalities < 2) && !has_vector && !has_text && !has_sparse {
            let hits = self
                .colbert_index
                .try_query_maxsim(params.colbert_tokens.unwrap(), Some(&mask), params.top_k)?
                .into_iter()
                .map(|(id, sc)| self.build_search_result(id as usize, sc, None, None, None, Some(sc)))
                .collect::<Result<Vec<_>, _>>()?;
            if params.return_raw_modalities {
                let cands = hits.iter().map(|r| (r.clone(), r.score)).collect();
                return Ok(SegmentQueryOutput {
                    direct_hits: hits,
                    dense_candidates: Vec::new(),
                    bm25_candidates: Vec::new(),
                    sparse_candidates: Vec::new(),
                    colbert_candidates: cands,
                });
            }
            return Ok(SegmentQueryOutput {
                direct_hits: hits,
                dense_candidates: Vec::new(),
                bm25_candidates: Vec::new(),
                sparse_candidates: Vec::new(),
                colbert_candidates: Vec::new(),
            });
        }

        // Hybrid candidate extraction for cross-segment fusion
        let mut dense_candidates = Vec::new();
        if has_vector {
            let mut valid: Vec<(usize, f32)> = (0..n)
                .filter(|&i| mask[i] && dense_scores[i].is_finite())
                .map(|i| (i, dense_scores[i]))
                .collect();
            if valid.len() > cand_k {
                valid.select_nth_unstable_by(cand_k - 1, |a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.0.cmp(&b.0))
                });
                valid.truncate(cand_k);
            }
            for (idx, sc) in valid {
                let res = self.build_search_result(idx, sc, Some(sc), None, None, None)?;
                dense_candidates.push((res, sc));
            }
        }

        let mut bm25_candidates = Vec::new();
        if let Some(q_text) = params.text.filter(|t| !t.trim().is_empty()) {
            for (idx, sc) in self.bm25.search_top_k_with_idf(
                q_text,
                cand_k,
                Some(&mask),
                params.idf_overrides,
                params.avg_dl_override,
            ) {
                let res = self.build_search_result(idx, sc, None, Some(sc), None, None)?;
                bm25_candidates.push((res, sc));
            }
        }

        let mut sparse_candidates = Vec::new();
        if let Some(sv) = params.sparse_vector {
            for (id, sc) in self.sparse_index.search(sv, cand_k, Some(&mask)) {
                let res = self.build_search_result(id as usize, sc, None, None, Some(sc), None)?;
                sparse_candidates.push((res, sc));
            }
        }

        let mut colbert_candidates = Vec::new();
        if let Some(ct) = params.colbert_tokens {
            for (id, sc) in self.colbert_index.try_query_maxsim(ct, Some(&mask), cand_k)? {
                let res = self.build_search_result(id as usize, sc, None, None, None, Some(sc))?;
                colbert_candidates.push((res, sc));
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tempfile::tempdir;

    fn sample_docs(n: usize) -> Vec<NativeDocument> {
        (0..n)
            .map(|i| NativeDocument {
                id: format!("doc_{}", i),
                namespace: None,
                text: format!("segment test document {}", i),
                metadata: json!({"bucket": i % 3}),
                sparse_vector: None,
                colbert_tokens: None,
            })
            .collect()
    }

    fn base_cfg(segment_id: u64, dim: usize, metric: Metric) -> SegmentBuildConfig {
        SegmentBuildConfig {
            segment_id,
            min_lsn: 1,
            max_lsn: 10,
            dimension: dim,
            metric,
            analyzer: crate::bm25::Analyzer::default(),
            hnsw_config: Some(HNSWConfig::default()),
            hnsw_quantization: HnswQuantization::Fp32,
            ivf_config: None,
            enable_bq: false,
            enable_sq8: false,
            enable_pq: false,
            pq_m: None,
        }
    }

    #[test]
    fn write_segment_validates_geometry_and_cleans_up_on_error() {
        let dir = tempdir().unwrap();
        let segs_root = dir.path().join("segments");

        // Mismatched flat_vectors length must fail without creating seg_000001 or .tmp dir
        let res = SealedSegment::write_segment(
            &segs_root,
            sample_docs(2),
            vec![1.0, 0.0], // expected 2 * 4 = 8 floats
            base_cfg(1, 4, Metric::Cosine),
        );
        assert!(res.is_err());
        assert!(!segs_root.join("seg_000001").exists());
        assert!(!segs_root.join(".tmp_seg_000001").exists());

        // BQ + Euclidean must fail cleanly without leaving staging dir
        let mut bq_euc = base_cfg(2, 4, Metric::Euclidean);
        bq_euc.hnsw_quantization = HnswQuantization::Bq;
        let res2 = SealedSegment::write_segment(
            &segs_root,
            sample_docs(2),
            vec![1.0; 8],
            bq_euc,
        );
        assert!(res2.is_err());
        assert!(!segs_root.join("seg_000002").exists());
        assert!(!segs_root.join(".tmp_seg_000002").exists());
    }

    #[test]
    fn segment_open_rejects_oob_tombstones_and_import_cleans_up_corrupt_sidecar() {
        let dir = tempdir().unwrap();
        let segs_root = dir.path().join("segments");
        let (seg, _meta) = SealedSegment::write_segment(
            &segs_root,
            sample_docs(3),
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            base_cfg(1, 4, Metric::Cosine),
        )
        .unwrap();

        // Tamper versioned tombstones_v0001.rb to contain an out-of-bounds slot ID (>= doc_count=3)
        let mut bad_bm = RoaringBitmap::new();
        bad_bm.insert(99);
        save_versioned_tombstones_atomic(&versioned_tombstones_path_for(&seg.dir, 1), &bad_bm).unwrap();
        assert!(SealedSegment::open(&seg.dir, None, &crate::bm25::Analyzer::default()).is_err());
        let _ = std::fs::remove_file(versioned_tombstones_path_for(&seg.dir, 1));

        // Corrupt CRC in versioned tombstones must also be rejected
        let mut corrupt_bytes = Vec::new();
        corrupt_bytes.extend_from_slice(&TOMBSTONE_MAGIC);
        corrupt_bytes.extend_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        RoaringBitmap::new().serialize_into(&mut corrupt_bytes).unwrap();
        std::fs::write(versioned_tombstones_path_for(&seg.dir, 2), corrupt_bytes).unwrap();
        assert!(SealedSegment::open(&seg.dir, None, &crate::bm25::Analyzer::default()).is_err());

        // Legacy import with corrupt .sutra.idx must fail and leave no orphan seg_000000 dir
        let legacy_sutra = dir.path().join("legacy.sutra");
        BinaryStorage::write_f32(&legacy_sutra, &[1.0, 0.0, 0.0, 0.0], 1, 4, "cosine", br#"[{"id":"a"}]"#).unwrap();
        std::fs::write(index_sidecar_path(&legacy_sutra), b"CORRUPT_IDX_HEADER").unwrap();
        let imp = SealedSegment::import_legacy_snapshot(
            &segs_root,
            0,
            &legacy_sutra,
            &crate::bm25::Analyzer::default(),
            0,
            0,
        );
        assert!(imp.is_err());
        assert!(!segs_root.join("seg_000000").exists());
        assert!(!segs_root.join(".tmp_import_seg_000000").exists());
    }

    #[test]
    fn segment_query_raw_modalities_non_hybrid_and_batch_tombstones() {
        let dir = tempdir().unwrap();
        let segs_root = dir.path().join("segments");
        let mut cfg = base_cfg(1, 4, Metric::Cosine);
        cfg.enable_sq8 = true;
        cfg.hnsw_quantization = HnswQuantization::Sq8;

        let docs = sample_docs(4);
        let vecs = vec![
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let (seg, _) = SealedSegment::write_segment(&segs_root, docs, vecs, cfg).unwrap();

        // 1. Batch tombstone persistence across reopen
        assert_eq!(seg.mark_tombstones_batch(&[1, 3, 99]).unwrap(), 2);
        let reopened = SealedSegment::open(&seg.dir, None, &crate::bm25::Analyzer::default()).unwrap();
        assert_eq!(reopened.segment_id, 1);
        assert_eq!(reopened.tombstone_count(), 2);
        assert_eq!(reopened.active_count(), 2);

        // 2. return_raw_modalities on Roaring filter fast-path populates dense_candidates
        let q = [1.0f32, 0.0, 0.0, 0.0];
        let flt = json!({"bucket": 0});
        let raw_out = reopened
            .query_segment(&SegmentQueryParams {
                normalized_q: Some(&q),
                text: None,
                sparse_vector: None,
                colbert_tokens: None,
                namespace: None,
                filter: Some(&flt),
                top_k: 4,
                rerank_k: None,
                hybrid: false,
                use_ann: true,
                idf_overrides: None,
                avg_dl_override: None,
                return_raw_modalities: true,
            })
            .unwrap();
        assert_eq!(raw_out.direct_hits.len(), 1);
        assert_eq!(raw_out.dense_candidates.len(), 1);
        assert_eq!(raw_out.direct_hits[0].id, "doc_0");

        // 3. Non-hybrid multi-modality query (vector + text, hybrid=false) returns direct_hits instead of empty
        let non_hybrid = reopened
            .query_segment(&SegmentQueryParams {
                normalized_q: Some(&q),
                text: Some("document"),
                sparse_vector: None,
                colbert_tokens: None,
                namespace: None,
                filter: None,
                top_k: usize::MAX, // also verifies saturating_mul doesn't overflow
                rerank_k: None,
                hybrid: false,
                use_ann: true,
                idf_overrides: None,
                avg_dl_override: None,
                return_raw_modalities: false,
            })
            .unwrap();
        assert_eq!(non_hybrid.direct_hits.len(), 2);
        assert_eq!(non_hybrid.direct_hits[0].id, "doc_0");
    }

    #[test]
    fn test_segment_filtered_search_selectivity_tiers() {
        let dir = tempfile::tempdir().unwrap();
        let segs_root = dir.path().join("segments");
        let n = 5000usize;
        let dim = 32usize;
        let mut docs = Vec::with_capacity(n);
        let mut vecs = Vec::with_capacity(n * dim);

        for i in 0..n {
            let mut v = vec![0.0f32; dim];
            v[i % dim] = 1.0;
            v[(i * 7 + 3) % dim] += 0.25;
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
            for x in &mut v {
                *x /= norm;
            }
            vecs.extend_from_slice(&v);
            docs.push(NativeDocument {
                id: format!("d_{:04}", i),
                text: format!("doc {}", i),
                metadata: serde_json::json!({
                    "b100": format!("v_{:02}", i % 100),
                    "b20": format!("v_{:02}", i % 20),
                    "b5": format!("v_{:02}", i % 5),
                }),
                namespace: None,
                sparse_vector: None,
                colbert_tokens: None,
            });
        }

        let cfg = SegmentBuildConfig {
            segment_id: 1,
            min_lsn: 1,
            max_lsn: n as u64,
            dimension: dim,
            metric: Metric::Cosine,
            analyzer: crate::bm25::Analyzer::default(),
            hnsw_config: Some(HNSWConfig {
                m: 16,
                m0: 32,
                ef_construction: 100,
                ef_search: 128,
                ml: 1.0 / (16.0f64).ln(),
                seed: 42,
            }),
            hnsw_quantization: HnswQuantization::Fp32,
            ivf_config: None,
            enable_bq: false,
            enable_sq8: false,
            enable_pq: false,
            pq_m: None,
        };
        let (seg, _) = SealedSegment::write_segment(&segs_root, docs, vecs, cfg).unwrap();

        let q = {
            let mut v = vec![0.0f32; dim];
            v[0] = 1.0;
            v[3] += 0.25;
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            for x in &mut v {
                *x /= norm;
            }
            v
        };

        for (field, modulus) in [("b100", 100usize), ("b20", 20usize), ("b5", 5usize)] {
            let flt = serde_json::json!({ field: "v_00" });
            let out = seg
                .query_segment(&SegmentQueryParams {
                    normalized_q: Some(&q),
                    text: None,
                    sparse_vector: None,
                    colbert_tokens: None,
                    namespace: None,
                    filter: Some(&flt),
                    top_k: 10,
                    rerank_k: None,
                    hybrid: false,
                    use_ann: true,
                    idf_overrides: None,
                    avg_dl_override: None,
                    return_raw_modalities: false,
                })
                .unwrap();
            assert_eq!(out.direct_hits.len(), 10);
            for hit in &out.direct_hits {
                let idx: usize = hit.id.strip_prefix("d_").unwrap().parse().unwrap();
                assert_eq!(idx % modulus, 0, "filter violation for {}", field);
            }
            // Ground truth exact similarity for doc_0 is 1.0 because q == doc_0
            assert_eq!(out.direct_hits[0].id, "d_0000");
        }
    }
}
