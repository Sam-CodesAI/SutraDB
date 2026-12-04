use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::str::FromStr;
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
use crate::index::hnsw::{BqHnswSource, HNSWConfig, HNSWIndex, HnswQuantization, Sq8HnswSource};
use crate::index::ivf::{IVFConfig, IVFIndex};
use crate::sparse::SparseIndex;
use crate::storage::index_file::index_sidecar_path;
use crate::storage::manifest::{CollectionManifest, SegmentMeta};
use crate::storage::{
    BinaryStorage, IndexStorage, MmapVectorStorage, PersistedDocDirectory, PersistedIndexes,
    HEADER_MAGIC_V4, HEADER_SIZE,
};

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn tombstones_path_for(seg_dir: &Path) -> PathBuf {
    seg_dir.join("tombstones.rb")
}

fn save_roaring_atomic(path: &Path, bm: &RoaringBitmap) -> Result<(), SutraError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut bytes = Vec::with_capacity(bm.serialized_size().max(16));
    bm.serialize_into(&mut bytes)
        .map_err(|e| SutraError::Serialization(e.to_string()))?;
    let tmp = path.with_extension("rb.tmp");
    {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp)?;
        f.write_all(&bytes)?;
        f.flush()?;
        f.sync_data()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn load_roaring(path: &Path) -> Result<RoaringBitmap, SutraError> {
    if !path.exists() {
        return Ok(RoaringBitmap::new());
    }
    let bytes = std::fs::read(path)?;
    RoaringBitmap::deserialize_from(&bytes[..]).map_err(|e| {
        SutraError::InvalidHeader(format!("Corrupt segment tombstones '{}': {}", path.display(), e))
    })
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
        std::fs::create_dir_all(segments_root)?;
        let dim = cfg.dimension;
        let doc_count = docs.len();
        let dir_name = CollectionManifest::segment_dir_name(cfg.segment_id);
        let staging_dir = segments_root.join(format!(".tmp_{}", dir_name));
        let final_dir = segments_root.join(&dir_name);

        if staging_dir.exists() {
            let _ = std::fs::remove_dir_all(&staging_dir);
        }
        std::fs::create_dir_all(&staging_dir)?;

        let result = (|| -> Result<(Arc<Self>, SegmentMeta), SutraError> {
            let is_cosine = cfg.metric == Metric::Cosine;
            if is_cosine && dim > 0 {
                for row in flat_vectors.chunks_exact_mut(dim) {
                    normalize_in_place(row);
                }
            }

            let meta_base_offset = if cfg.enable_sq8 {
                HEADER_SIZE
                    .checked_add(doc_count * 8)
                    .and_then(|v| v.checked_add(doc_count * dim))
                    .ok_or_else(|| SutraError::InvalidHeader("Segment SQ8 offset overflow".into()))?
            } else {
                HEADER_SIZE
                    .checked_add(doc_count * dim * 4)
                    .ok_or_else(|| SutraError::InvalidHeader("Segment vector offset overflow".into()))?
            };

            let mut meta_bytes = Vec::with_capacity(doc_count * 128 + 2);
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
                let abs_off = u64::try_from(meta_base_offset + obj_rel_start)
                    .map_err(|_| SutraError::InvalidHeader("Document payload offset overflow".into()))?;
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

            if cfg.hnsw_quantization == HnswQuantization::Bq && cfg.metric == Metric::Euclidean {
                return Err(SutraError::InvalidQuery(
                    "BQ quantized HNSW is not supported for Euclidean metric".into(),
                ));
            }
            let sutra_path = staging_dir.join("segment.sutra");
            let need_sq8 = cfg.enable_sq8 || cfg.hnsw_quantization == HnswQuantization::Sq8;
            let sq8_arena = if cfg.enable_sq8 {
                let sq = SQ8Arena::from_flat_f32(&flat_vectors, dim);
                BinaryStorage::write_sq8_v4(
                    &sutra_path,
                    &sq.params,
                    &sq.data,
                    doc_count as u32,
                    dim as u32,
                    cfg.metric.as_str(),
                    &meta_bytes,
                )?;
                Some(sq)
            } else {
                BinaryStorage::write_f32(
                    &sutra_path,
                    &flat_vectors,
                    doc_count as u32,
                    dim as u32,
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
                doc_count as u32,
                dim as u32,
                parent_crc32,
                &persisted,
            )?;

            save_roaring_atomic(&tombstones_path_for(&staging_dir), &RoaringBitmap::new())?;
            if final_dir.exists() {
                std::fs::remove_dir_all(&final_dir)?;
            }
            std::fs::rename(&staging_dir, &final_dir)?;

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
            };

            let seg = Arc::new(Self {
                segment_id: cfg.segment_id,
                dir_name,
                dir: final_dir,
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
                dirty_index: false,
            });
            Ok((seg, meta))
        })();

        if result.is_err() && staging_dir.exists() {
            let _ = std::fs::remove_dir_all(&staging_dir);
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

        let res = (|| -> Result<(Arc<Self>, SegmentMeta), SutraError> {
            let dst_sutra = staging_dir.join("segment.sutra");
            std::fs::copy(src_sutra_path, &dst_sutra)?;
            let src_idx = index_sidecar_path(src_sutra_path);
            if src_idx.is_file() {
                let _ = std::fs::copy(&src_idx, staging_dir.join("segment.sutra.idx"));
            }
            save_roaring_atomic(&tombstones_path_for(&staging_dir), &RoaringBitmap::new())?;
            if final_dir.exists() {
                std::fs::remove_dir_all(&final_dir)?;
            }
            std::fs::rename(&staging_dir, &final_dir)?;
            let meta_seed = SegmentMeta {
                segment_id,
                dir_name: dir_name.clone(),
                doc_count: 0,
                tombstone_count: 0,
                min_lsn,
                max_lsn,
                created_at_ms: now_epoch_ms(),
            };
            let seg = Self::open(&final_dir, Some(meta_seed), expected_analyzer)?;
            let meta = seg.meta();
            Ok((seg, meta))
        })();

        if res.is_err() && staging_dir.exists() {
            let _ = std::fs::remove_dir_all(&staging_dir);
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

        let tombstones = load_roaring(&tombstones_path_for(seg_dir))?;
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
            let sidecar = restored_idx.as_mut().unwrap();
            let doc_dir = sidecar.doc_directory.take().unwrap();
            metadata_index = sidecar.metadata_index.take().unwrap();
            bm25 = sidecar.bm25.take().unwrap();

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
                    vectors.data.reserve(doc_count * dim);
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
                vectors.data.reserve(doc_count * dim);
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
                vectors.data.reserve(doc_count * dim);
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
        let seg_id = meta.as_ref().map(|m| m.segment_id).unwrap_or(1);
        let min_lsn = meta.as_ref().map(|m| m.min_lsn).unwrap_or(0);
        let max_lsn = meta.as_ref().map(|m| m.max_lsn).unwrap_or(0);
        let created_at_ms = meta
            .as_ref()
            .map(|m| m.created_at_ms)
            .filter(|&t| t > 0)
            .unwrap_or_else(now_epoch_ms);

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
            dirty_index,
        }))
    }

    pub fn tombstone_count(&self) -> usize {
        self.tombstones.read().map(|t| t.len() as usize).unwrap_or(0)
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

    pub fn meta(&self) -> SegmentMeta {
        SegmentMeta {
            segment_id: self.segment_id,
            dir_name: self.dir_name.clone(),
            doc_count: self.doc_count,
            tombstone_count: self.tombstone_count(),
            min_lsn: self.min_lsn,
            max_lsn: self.max_lsn,
            created_at_ms: self.created_at_ms,
        }
    }

    /// Marks `local_idx` as deleted in memory and atomically persists `tombstones.rb`.
    pub fn mark_tombstone(&self, local_idx: usize) -> Result<bool, SutraError> {
        if local_idx >= self.doc_count {
            return Ok(false);
        }
        let mut guard = self
            .tombstones
            .write()
            .map_err(|_| SutraError::InvalidQuery("Segment tombstone lock poisoned".into()))?;
        let inserted = guard.insert(local_idx as u32);
        if inserted {
            save_roaring_atomic(&tombstones_path_for(&self.dir), &guard)?;
        }
        Ok(inserted)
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
        let mut docs = Vec::with_capacity(live_cap);
        let mut flat = Vec::with_capacity(live_cap * self.dimension);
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

        let eval_res = self.metadata_index.evaluate_filter_checked(params.filter);

        // Fast-path 1: Low-selectivity Roaring bitmap exact SIMD scan before allocating O(N) masks
        if let Some(normalized_q) = params.normalized_q {
            if !has_text && !has_sparse && !has_colbert {
                if let Some((ref bitmap, is_exact)) = eval_res {
                    if is_exact && !params.filter.is_some_and(crate::filter::has_complex_operators) {
                        let mut live_bm = bitmap.clone();
                        live_bm -= &tomb;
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
                        let active_total = n.saturating_sub(tomb.len() as usize).max(1);
                        let valid_ratio = (bm_count as f64) / (active_total as f64);
                        if bm_count <= 2048 || (valid_ratio < 0.03 && bm_count <= 4096) {
                            let q_sum: f32 = if self.use_sq8 && self.vectors_evicted {
                                normalized_q.iter().sum()
                            } else {
                                0.0
                            };
                            let mut scored: Vec<(usize, f32)> = Vec::with_capacity(bm_count);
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
                                    compute_vector_score(
                                        normalized_q,
                                        &self.vectors[idx],
                                        self.metric,
                                        is_cosine,
                                    )?
                                } else if let Some(v) = self.get_vector(idx) {
                                    compute_vector_score(
                                        normalized_q,
                                        v.as_ref(),
                                        self.metric,
                                        is_cosine,
                                    )?
                                } else if self.use_sq8 && idx < self.sq8_vectors.len() {
                                    self.sq8_vectors.try_score_idx(
                                        idx,
                                        normalized_q,
                                        q_sum,
                                        self.metric,
                                    )?
                                } else {
                                    continue;
                                };
                                if score.is_finite() {
                                    scored.push((idx, score));
                                }
                            }
                            if scored.len() > params.top_k {
                                scored.select_nth_unstable_by(params.top_k - 1, |a, b| {
                                    b.1.partial_cmp(&a.1)
                                        .unwrap_or(std::cmp::Ordering::Equal)
                                        .then_with(|| a.0.cmp(&b.0))
                                });
                                scored.truncate(params.top_k);
                            }
                            scored.sort_by(|a, b| {
                                b.1.partial_cmp(&a.1)
                                    .unwrap_or(std::cmp::Ordering::Equal)
                                    .then_with(|| a.0.cmp(&b.0))
                            });
                            let hits = scored
                                .into_iter()
                                .map(|(idx, sc)| {
                                    self.build_search_result(idx, sc, Some(sc), None, None, None)
                                })
                                .collect::<Result<Vec<_>, _>>()?;
                            return Ok(SegmentQueryOutput {
                                direct_hits: hits,
                                dense_candidates: Vec::new(),
                                bm25_candidates: Vec::new(),
                                sparse_candidates: Vec::new(),
                                colbert_candidates: Vec::new(),
                            });
                        }
                    }
                }
            }
        }

        // Build per-segment boolean mask & allowed Roaring bitmap
        let mut mask = vec![true; n];
        let mut index_exact = true;
        let mut exact_bitmap: Option<RoaringBitmap> = None;
        if let Some((bitmap, is_exact)) = eval_res {
            index_exact = is_exact;
            for (i, m) in mask.iter_mut().enumerate() {
                *m = bitmap.contains(i as u32);
            }
            if is_exact
                && !params.filter.is_some_and(crate::filter::has_complex_operators)
                && params.namespace.is_none()
            {
                let mut bm = bitmap;
                bm -= &tomb;
                exact_bitmap = Some(bm);
            }
        }

        if !index_exact || params.filter.is_some_and(crate::filter::has_complex_operators) {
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
        } else {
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

        let active_total = n.saturating_sub(tomb.len() as usize).max(1);
        let valid_ratio = (valid_count as f64) / (active_total as f64);
        let is_filtered = params.filter.is_some() || params.namespace.is_some();
        let hnsw_is_quantized = self
            .hnsw
            .as_ref()
            .is_some_and(|h| h.quantization != HnswQuantization::Fp32);
        let should_bypass_hnsw = if hnsw_is_quantized && !is_filtered {
            valid_count <= 64
        } else {
            valid_count <= 2048 || (valid_ratio < 0.03 && valid_count <= 4096)
        };
        let can_use_hnsw = self
            .hnsw
            .as_ref()
            .is_some_and(|h| !self.vectors_evicted || h.quantization != HnswQuantization::Fp32);
        let can_use_ivf = !self.vectors_evicted && self.ivf.is_some();
        let cand_k = if params.hybrid && num_modalities >= 2 {
            (params.top_k * 4).max(64).min(n)
        } else {
            params.top_k
        };

        let mut dense_scores = if has_vector {
            vec![f32::NEG_INFINITY; n]
        } else {
            vec![0.0f32; n]
        };

        if let Some(normalized_q) = params.normalized_q {
            if params.use_ann
                && (!has_text && !has_sparse && !has_colbert || (params.hybrid && num_modalities >= 2))
                && !self.dirty_index
                && !should_bypass_hnsw
                && (can_use_hnsw || can_use_ivf)
            {
                if let Some(ref hnsw) = self.hnsw {
                    let owned_bm: Option<RoaringBitmap> = if exact_bitmap.is_some() {
                        None
                    } else if params.filter.is_some() || params.namespace.is_some() || !tomb.is_empty() {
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
                        return Ok(SegmentQueryOutput {
                            direct_hits: hits,
                            dense_candidates: Vec::new(),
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
                } else if let Some(ref ivf) = self.ivf {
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
                        return Ok(SegmentQueryOutput {
                            direct_hits: hits,
                            dense_candidates: Vec::new(),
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
                }
            }

            // If dense_scores weren't filled via ANN branch, run exact/quantized dense scan
            let ann_filled = params.use_ann
                && !self.dirty_index
                && !should_bypass_hnsw
                && (can_use_hnsw || can_use_ivf);
            if !ann_filled {
                if self.use_pq {
                    if let Some(ref cb) = self.pq_codebook {
                        let lut = cb.try_compute_lut(normalized_q, self.metric)?;
                        let mut cands = Vec::with_capacity(valid_count);
                        for (i, &allowed) in mask.iter().enumerate().take(n) {
                            if allowed {
                                let sc = cb.try_score_adc_slice(
                                    self.pq_vectors.code_slice(i),
                                    &lut,
                                    self.metric,
                                )?;
                                cands.push((i, sc));
                            }
                        }
                        let rerank_count = (params.top_k * 20).max(200).min(cands.len());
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
                    let mut cands: Vec<(usize, u32)> = (0..n)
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
                        (params.top_k * 20).max(200)
                    } else {
                        (params.top_k * 150).max(1500)
                    };
                    let rerank_count = base_rerank.min(cands.len());
                    if cands.len() > rerank_count && rerank_count > 0 {
                        cands.select_nth_unstable_by(rerank_count - 1, |&(ia, da), &(ib, db)| {
                            da.cmp(&db).then_with(|| ia.cmp(&ib))
                        });
                    }
                    let q_sum: f32 = if self.use_sq8 { normalized_q.iter().sum() } else { 0.0 };
                    for &(idx, _) in cands.iter().take(rerank_count) {
                        if self.use_sq8 && (self.vectors_evicted || idx < self.sq8_vectors.len()) {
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
                    dense_scores = (0..self.sq8_vectors.len())
                        .into_par_iter()
                        .map(|i| {
                            if i < mask.len() && mask[i] {
                                self.sq8_vectors
                                    .try_score_idx(i, normalized_q, q_sum, self.metric)
                            } else {
                                Ok(f32::NEG_INFINITY)
                            }
                        })
                        .collect::<Result<Vec<f32>, SutraError>>()?;
                } else if !self.vectors_evicted && self.vectors.len() >= 64 {
                    dense_scores = self
                        .vectors
                        .par_iter()
                        .enumerate()
                        .map(|(i, v)| {
                            if i < mask.len() && mask[i] {
                                compute_vector_score(normalized_q, v, self.metric, is_cosine)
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

        // Single-modality fast returns
        if has_vector && (!params.hybrid || num_modalities < 2) && !has_colbert && !has_sparse {
            let mut valid: Vec<(usize, f32)> = (0..n)
                .filter(|&i| mask[i] && dense_scores[i].is_finite())
                .map(|i| (i, dense_scores[i]))
                .collect();
            if valid.len() > params.top_k {
                valid.select_nth_unstable_by(params.top_k - 1, |a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.0.cmp(&b.0))
                });
                valid.truncate(params.top_k);
            }
            valid.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            let hits = valid
                .into_iter()
                .map(|(idx, sc)| self.build_search_result(idx, sc, Some(sc), None, None, None))
                .collect::<Result<Vec<_>, _>>()?;
            if params.return_raw_modalities {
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
            if (!params.hybrid || num_modalities < 2) && !has_vector && !has_colbert && !has_sparse {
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
                if params.return_raw_modalities {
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

        if has_sparse && !has_vector && !has_text && !has_colbert {
            let hits = self
                .sparse_index
                .search(params.sparse_vector.unwrap(), params.top_k, Some(&mask))
                .into_iter()
                .map(|(id, sc)| self.build_search_result(id as usize, sc, None, None, Some(sc), None))
                .collect::<Result<Vec<_>, _>>()?;
            if params.return_raw_modalities {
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

        if has_colbert && !has_vector && !has_text && !has_sparse {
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
