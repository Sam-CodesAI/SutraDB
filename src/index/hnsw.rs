use std::borrow::Cow;
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::sync::{Mutex, RwLock};
use rand::prelude::*;
use rayon::prelude::*;
use roaring::RoaringBitmap;
use crate::distance::bq::BQVector;
use crate::distance::simd::compute_vector_score;
use crate::distance::{BQArena, Metric, SQ8Arena, VectorStore};
use crate::error::SutraError;

#[inline(always)]
fn prefetch_slice<T>(slice: &[T]) {
    if slice.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        let ptr = slice.as_ptr() as *const i8;
        let byte_len = std::mem::size_of_val(slice);
        let mut off = 0usize;
        while off < byte_len && off < 256 {
            _mm_prefetch(ptr.add(off), _MM_HINT_T0);
            off += 64;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = slice;
}

/// Cost-based planner gate: returns true when exact SIMD scoring over `valid_count`
/// matches is cheaper than filtered HNSW graph traversal.
#[inline]
pub(crate) fn should_bypass_ann_for_filter(
    valid_count: usize,
    active_total: usize,
    tight_cutoff: bool,
    is_quantized_hnsw_unfiltered: bool,
) -> bool {
    if is_quantized_hnsw_unfiltered {
        return valid_count <= 64;
    }
    let valid_ratio = (valid_count as f64) / (active_total.max(1) as f64);
    if tight_cutoff {
        valid_count <= 2048 || (valid_ratio < 0.03 && valid_count <= 4096)
    } else {
        valid_count <= 4096 || (valid_ratio <= 0.10 && valid_count <= 8192)
    }
}

#[inline]
pub(crate) fn truncate_and_sort_topk(scored: &mut Vec<(usize, f32)>, top_k: usize) {
    if top_k == 0 {
        scored.clear();
        return;
    }
    if scored.len() > top_k {
        scored.select_nth_unstable_by(top_k - 1, |a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        scored.truncate(top_k);
    }
    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
}

fn score_indices_chunk<V: VectorStore + ?Sized>(
    vectors: &V,
    chunk: &[usize],
    normalized_q: &[f32],
    metric: Metric,
    is_cosine: bool,
) -> Result<Vec<(usize, f32)>, SutraError> {
    let v_len = vectors.vec_len();
    let mut out = Vec::with_capacity(chunk.len());
    if chunk.is_empty() {
        return Ok(out);
    }
    if chunk[0] < v_len {
        prefetch_slice(vectors.vec_slice(chunk[0]));
    }
    if chunk.len() > 1 && chunk[1] < v_len {
        prefetch_slice(vectors.vec_slice(chunk[1]));
    }
    for (pos, &idx) in chunk.iter().enumerate() {
        if pos + 2 < chunk.len() {
            let next_idx = chunk[pos + 2];
            if next_idx < v_len {
                prefetch_slice(vectors.vec_slice(next_idx));
            }
        }
        if idx >= v_len {
            continue;
        }
        let score = compute_vector_score(normalized_q, vectors.vec_slice(idx), metric, is_cosine)?;
        if score.is_finite() {
            out.push((idx, score));
        }
    }
    Ok(out)
}

/// Exact prefetched SIMD scoring over a filtered list of resident vector indices.
pub(crate) fn exact_scan_filtered_indices<V: VectorStore + Sync + ?Sized>(
    vectors: &V,
    indices: &[usize],
    normalized_q: &[f32],
    metric: Metric,
    is_cosine: bool,
    top_k: usize,
) -> Result<Vec<(usize, f32)>, SutraError> {
    if indices.is_empty() || top_k == 0 {
        return Ok(Vec::new());
    }
    let mut scored = if indices.len() >= 1024 {
        let chunk_results = indices
            .par_chunks(256)
            .map(|chunk| -> Result<Vec<(usize, f32)>, SutraError> {
                let mut local = score_indices_chunk(vectors, chunk, normalized_q, metric, is_cosine)?;
                truncate_and_sort_topk(&mut local, top_k);
                Ok(local)
            })
            .collect::<Result<Vec<Vec<(usize, f32)>>, SutraError>>()?;
        let mut merged = Vec::with_capacity(chunk_results.len() * top_k.min(256));
        for part in chunk_results {
            merged.extend(part);
        }
        merged
    } else {
        score_indices_chunk(vectors, indices, normalized_q, metric, is_cosine)?
    };
    truncate_and_sort_topk(&mut scored, top_k);
    Ok(scored)
}

/// Vector scoring precision used for HNSW graph construction and traversal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HnswQuantization {
    #[default]
    Fp32,
    Sq8,
    Bq,
}

impl HnswQuantization {
    pub fn from_str_opt(s: Option<&str>) -> Result<Self, SutraError> {
        match s.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("fp32") | Some("none") | Some("f32") => Ok(Self::Fp32),
            Some("sq8") | Some("int8") => Ok(Self::Sq8),
            Some("bq") | Some("binary") | Some("1bit") => Ok(Self::Bq),
            Some(other) => Err(SutraError::InvalidQuery(format!(
                "Unsupported HNSW quantization '{}'; expected 'fp32', 'sq8', or 'bq'",
                other
            ))),
        }
    }

    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Sq8 => "sq8",
            Self::Bq => "bq",
        }
    }

    #[inline]
    pub fn to_u8(self) -> u8 {
        match self {
            Self::Fp32 => 0,
            Self::Sq8 => 1,
            Self::Bq => 2,
        }
    }

    #[inline]
    pub fn from_u8(v: u8) -> Result<Self, SutraError> {
        match v {
            0 => Ok(Self::Fp32),
            1 => Ok(Self::Sq8),
            2 => Ok(Self::Bq),
            _ => Err(SutraError::InvalidHeader(format!(
                "Unsupported HNSW quantization tag {}",
                v
            ))),
        }
    }

    /// Computes Stage-1 over-fetch factor for two-stage Quantized HNSW + Mmap FP32 reranking.
    #[inline]
    pub fn resolve_rerank_k(self, top_k: usize, dim: usize, explicit: Option<usize>) -> usize {
        if let Some(rk) = explicit {
            return rk.max(top_k);
        }
        match self {
            Self::Fp32 => top_k,
            Self::Sq8 => top_k.saturating_mul(10).max(100),
            Self::Bq => {
                if dim >= 384 {
                    top_k.saturating_mul(20).max(200)
                } else {
                    top_k.saturating_mul(30).max(300)
                }
            }
        }
    }
}

/// Abstract vector scorer enabling HNSW construction and search over FP32, SQ8, or BQ slabs.
pub trait HnswVectorSource: Sync {
    type NodeQuery<'q>: Sync;

    fn vec_len(&self) -> usize;
    fn prefetch(&self, idx: usize);
    fn metric(&self) -> Metric;
    fn prepare_query<'q>(&self, query: &'q [f32]) -> Result<Self::NodeQuery<'q>, SutraError>;
    fn prepare_node(&self, idx: usize) -> Self::NodeQuery<'_>;
    fn score_query(&self, q: &Self::NodeQuery<'_>, idx: usize) -> Result<f32, SutraError>;
}

/// Full-precision FP32 vector source backed by any `VectorStore` (`VectorArena`, mmap, or `Vec<Vec<f32>>`).
pub struct Fp32HnswSource<'a, V: VectorStore + Sync + ?Sized> {
    pub vectors: &'a V,
    pub metric: Metric,
    pub is_normalized: bool,
}

impl<'a, V: VectorStore + Sync + ?Sized> HnswVectorSource for Fp32HnswSource<'a, V> {
    type NodeQuery<'q> = &'q [f32];

    #[inline]
    fn vec_len(&self) -> usize {
        self.vectors.vec_len()
    }

    #[inline]
    fn prefetch(&self, idx: usize) {
        prefetch_slice(self.vectors.vec_slice(idx));
    }

    #[inline]
    fn metric(&self) -> Metric {
        self.metric
    }

    #[inline]
    fn prepare_query<'q>(&self, query: &'q [f32]) -> Result<Self::NodeQuery<'q>, SutraError> {
        if self.vectors.vec_len() > 0 {
            let expected = self.vectors.vec_slice(0).len();
            if query.len() != expected {
                return Err(SutraError::DimensionMismatch {
                    expected,
                    got: query.len(),
                });
            }
        }
        Ok(query)
    }

    #[inline]
    fn prepare_node(&self, idx: usize) -> Self::NodeQuery<'_> {
        self.vectors.vec_slice(idx)
    }

    #[inline]
    fn score_query(&self, q: &Self::NodeQuery<'_>, idx: usize) -> Result<f32, SutraError> {
        compute_vector_score(q, self.vectors.vec_slice(idx), self.metric, self.is_normalized)
    }
}

/// Prepared query representation for asymmetric SIMD SQ8 HNSW scoring.
pub struct Sq8PreparedQuery<'a> {
    pub vec: Cow<'a, [f32]>,
    pub sum: f32,
}

/// 4x compressed SQ8 HNSW vector source using asymmetric SIMD scoring in RAM.
pub struct Sq8HnswSource<'a> {
    pub arena: &'a SQ8Arena,
    pub metric: Metric,
}

impl<'a> HnswVectorSource for Sq8HnswSource<'a> {
    type NodeQuery<'q> = Sq8PreparedQuery<'q>;

    #[inline]
    fn vec_len(&self) -> usize {
        self.arena.len()
    }

    #[inline]
    fn prefetch(&self, idx: usize) {
        if idx < self.arena.len() {
            prefetch_slice(self.arena.data_slice(idx));
        }
    }

    #[inline]
    fn metric(&self) -> Metric {
        self.metric
    }

    #[inline]
    fn prepare_query<'q>(&self, query: &'q [f32]) -> Result<Self::NodeQuery<'q>, SutraError> {
        if query.len() != self.arena.dim {
            return Err(SutraError::DimensionMismatch {
                expected: self.arena.dim,
                got: query.len(),
            });
        }
        let sum = query.iter().sum();
        Ok(Sq8PreparedQuery {
            vec: Cow::Borrowed(query),
            sum,
        })
    }

    #[inline]
    fn prepare_node(&self, idx: usize) -> Self::NodeQuery<'_> {
        let v = self.arena.dequantize(idx);
        let sum = v.iter().sum();
        Sq8PreparedQuery {
            vec: Cow::Owned(v),
            sum,
        }
    }

    #[inline]
    fn score_query(&self, q: &Self::NodeQuery<'_>, idx: usize) -> Result<f32, SutraError> {
        self.arena
            .try_score_idx(idx, q.vec.as_ref(), q.sum, self.metric)
    }
}

/// 32x compressed 1-bit Binary Quantization HNSW vector source using mean-centered POPCNT Hamming distance.
pub struct BqHnswSource<'a> {
    pub arena: &'a BQArena,
    pub centroid: Option<&'a [f32]>,
    pub metric: Metric,
}

impl<'a> HnswVectorSource for BqHnswSource<'a> {
    type NodeQuery<'q> = Cow<'q, [u64]>;

    #[inline]
    fn vec_len(&self) -> usize {
        self.arena.len()
    }

    #[inline]
    fn prefetch(&self, idx: usize) {
        if idx < self.arena.len() {
            prefetch_slice(self.arena.word_slice(idx));
        }
    }

    #[inline]
    fn metric(&self) -> Metric {
        self.metric
    }

    #[inline]
    fn prepare_query<'q>(&self, query: &'q [f32]) -> Result<Self::NodeQuery<'q>, SutraError> {
        if query.len() != self.arena.dim {
            return Err(SutraError::DimensionMismatch {
                expected: self.arena.dim,
                got: query.len(),
            });
        }
        if let Some(c) = self.centroid {
            if c.len() != self.arena.dim {
                return Err(SutraError::DimensionMismatch {
                    expected: self.arena.dim,
                    got: c.len(),
                });
            }
        }
        if self.metric == Metric::Euclidean {
            return Err(SutraError::InvalidQuery(
                "BQ quantized HNSW is not supported for Euclidean metric".into(),
            ));
        }
        let bq = match self.centroid {
            Some(c) => BQVector::quantize_centered(query, c),
            None => BQVector::quantize(query),
        };
        Ok(Cow::Owned(bq.bits))
    }

    #[inline]
    fn prepare_node(&self, idx: usize) -> Self::NodeQuery<'_> {
        Cow::Borrowed(self.arena.word_slice(idx))
    }

    #[inline]
    fn score_query(&self, q: &Self::NodeQuery<'_>, idx: usize) -> Result<f32, SutraError> {
        let dist = self.arena.try_hamming_idx(idx, q.as_ref())?;
        let dim = self.arena.dim.max(1) as f32;
        Ok((dim - 2.0 * (dist as f32)) / dim)
    }
}

#[derive(Debug, Clone)]
pub struct HNSWConfig {
    pub m: usize,               // Max links per node (e.g. 16)
    pub m0: usize,              // Max links on layer 0 (e.g. 32)
    pub ef_construction: usize, // Beam width during construction (e.g. 200)
    pub ef_search: usize,       // Beam width during search (e.g. 64)
    pub ml: f64,                // Normalization factor 1 / ln(m)
    pub seed: u64,
}

impl Default for HNSWConfig {
    fn default() -> Self {
        let m = 16;
        Self {
            m,
            m0: m * 2,
            ef_construction: 200,
            ef_search: 64,
            ml: 1.0 / (m as f64).ln(),
            seed: 42,
        }
    }
}

#[derive(Copy, Clone, PartialEq)]
struct Candidate {
    id: u32,
    score: f32, // Similarity score (higher = closer)
}

impl Eq for Candidate {}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .partial_cmp(&other.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.id.cmp(&self.id))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Abstract filter predicate evaluated inside HNSW Layer-0 traversal before inserting into `ef` results.
#[derive(Copy, Clone)]
enum FilterMask<'a> {
    None,
    Slice(&'a [bool]),
    Bitmap(&'a RoaringBitmap),
}

impl<'a> FilterMask<'a> {
    #[inline]
    fn contains(&self, id: u32) -> bool {
        match self {
            FilterMask::None => true,
            FilterMask::Slice(m) => {
                let idx = id as usize;
                idx < m.len() && m[idx]
            }
            FilterMask::Bitmap(bm) => bm.contains(id),
        }
    }

    fn is_filtered(&self) -> bool {
        !matches!(self, FilterMask::None)
    }
}

/// Fast visited tracker backed by a compact bitset for dense vector IDs.
struct VisitedTracker {
    bits: Vec<u64>,
    overflow: HashSet<u32>,
}

impl VisitedTracker {
    fn new(capacity: usize) -> Self {
        Self {
            bits: vec![0u64; capacity.div_ceil(64)],
            overflow: HashSet::new(),
        }
    }

    fn reset(&mut self, capacity: usize) {
        let needed = capacity.div_ceil(64);
        if self.bits.len() < needed {
            self.bits.resize(needed, 0u64);
        }
        self.bits[..needed].fill(0u64);
        self.overflow.clear();
    }

    #[inline]
    fn insert(&mut self, id: u32) -> bool {
        let idx = id as usize;
        let word = idx >> 6;
        if word < self.bits.len() {
            let mask = 1u64 << (idx & 63);
            let prev = self.bits[word];
            if (prev & mask) != 0 {
                return false;
            }
            self.bits[word] = prev | mask;
            true
        } else {
            self.overflow.insert(id)
        }
    }
}

struct SearchScratch {
    visited: VisitedTracker,
    results: BinaryHeap<std::cmp::Reverse<Candidate>>,
    candidates: BinaryHeap<Candidate>,
    nbr_buf: Vec<u32>,
    unvisited_buf: Vec<u32>,
    layer_out: Vec<Candidate>,
    filtered_cands: Vec<Candidate>,
    selected_buf: Vec<u32>,
    discarded_buf: Vec<u32>,
    scored_nbrs: Vec<Candidate>,
    enter_pts: Vec<u32>,
}

impl SearchScratch {
    fn new(capacity: usize, ef: usize) -> Self {
        Self {
            visited: VisitedTracker::new(capacity),
            results: BinaryHeap::with_capacity(ef + 1),
            candidates: BinaryHeap::with_capacity(ef * 2),
            nbr_buf: Vec::with_capacity(64),
            unvisited_buf: Vec::with_capacity(64),
            layer_out: Vec::with_capacity(ef + 1),
            filtered_cands: Vec::with_capacity(ef + 1),
            selected_buf: Vec::with_capacity(64),
            discarded_buf: Vec::with_capacity(ef + 1),
            scored_nbrs: Vec::with_capacity(64),
            enter_pts: Vec::with_capacity(ef + 1),
        }
    }
}

thread_local! {
    static QUERY_SCRATCH: RefCell<SearchScratch> = RefCell::new(SearchScratch::new(1024, 128));
}

trait NeighborSource {
    fn node_len(&self) -> usize;
    fn read_neighbors<'a>(&'a self, id: u32, scratch: &'a mut Vec<u32>) -> &'a [u32];
}

impl NeighborSource for [Vec<u32>] {
    #[inline]
    fn node_len(&self) -> usize {
        self.len()
    }

    #[inline]
    fn read_neighbors<'a>(&'a self, id: u32, _scratch: &'a mut Vec<u32>) -> &'a [u32] {
        self.get(id as usize).map(Vec::as_slice).unwrap_or(&[])
    }
}

impl NeighborSource for [RwLock<Vec<u32>>] {
    #[inline]
    fn node_len(&self) -> usize {
        self.len()
    }

    #[inline]
    fn read_neighbors<'a>(&'a self, id: u32, scratch: &'a mut Vec<u32>) -> &'a [u32] {
        scratch.clear();
        if let Some(lock) = self.get(id as usize) {
            let guard = lock.read().unwrap_or_else(|p| p.into_inner());
            scratch.extend_from_slice(&guard);
        }
        scratch.as_slice()
    }
}

/// Hierarchical Navigable Small World (HNSW) graph index.
/// Uses flat `Vec<Vec<Vec<u32>>>` adjacency arrays indexed directly by dense `u32` node IDs
/// and `RoaringBitmap` tombstones for O(1) logical deletion.
#[derive(Debug, Clone)]
pub struct HNSWIndex {
    pub config: HNSWConfig,
    pub quantization: HnswQuantization,
    pub entry_point: Option<u32>,
    pub max_level: usize,
    /// `layers[level][node_id] -> neighbor node IDs`
    pub layers: Vec<Vec<Vec<u32>>>,
    /// Assigned max level per dense node ID (`None` if slot unused / purged)
    pub node_levels: Vec<Option<usize>>,
    /// O(1) deleted-node tombstones cleaned up during `compact()` / `compact_tombstones()`
    pub tombstones: RoaringBitmap,
    rng: StdRng,
}

impl HNSWIndex {
    pub fn new(config: HNSWConfig) -> Self {
        Self::new_with_quantization(config, HnswQuantization::Fp32)
    }

    pub fn new_with_quantization(config: HNSWConfig, quantization: HnswQuantization) -> Self {
        let rng = StdRng::seed_from_u64(config.seed);
        Self {
            config,
            quantization,
            entry_point: None,
            max_level: 0,
            layers: Vec::new(),
            node_levels: Vec::new(),
            tombstones: RoaringBitmap::new(),
            rng,
        }
    }

    /// Reconstructs an `HNSWIndex` directly from persisted `.sutra.idx` state.
    pub fn from_persisted(
        config: HNSWConfig,
        entry_point: Option<u32>,
        max_level: usize,
        layers: Vec<Vec<Vec<u32>>>,
        node_levels: Vec<Option<usize>>,
        tombstones: RoaringBitmap,
    ) -> Self {
        Self::from_persisted_with_quantization(
            config,
            HnswQuantization::Fp32,
            entry_point,
            max_level,
            layers,
            node_levels,
            tombstones,
        )
    }

    /// Reconstructs an `HNSWIndex` with its persisted `HnswQuantization` mode.
    pub fn from_persisted_with_quantization(
        config: HNSWConfig,
        quantization: HnswQuantization,
        entry_point: Option<u32>,
        max_level: usize,
        layers: Vec<Vec<Vec<u32>>>,
        node_levels: Vec<Option<usize>>,
        tombstones: RoaringBitmap,
    ) -> Self {
        let rng = StdRng::seed_from_u64(config.seed);
        Self {
            config,
            quantization,
            entry_point,
            max_level,
            layers,
            node_levels,
            tombstones,
            rng,
        }
    }

    /// Approximate heap bytes occupied by HNSW adjacency lists and level metadata.
    pub fn memory_bytes(&self) -> usize {
        let levels_bytes = self.node_levels.capacity() * std::mem::size_of::<Option<usize>>();
        let layers_outer = self.layers.capacity() * std::mem::size_of::<Vec<Vec<u32>>>();
        let adj_bytes: usize = self
            .layers
            .iter()
            .map(|layer| {
                layer.capacity() * std::mem::size_of::<Vec<u32>>()
                    + layer.iter().map(|v| v.capacity() * 4).sum::<usize>()
            })
            .sum();
        levels_bytes + layers_outer + adj_bytes
    }

    /// Number of currently active (non-tombstoned) nodes in the graph.
    #[inline]
    pub fn active_count(&self) -> usize {
        self.node_levels
            .iter()
            .enumerate()
            .filter(|&(i, lvl)| lvl.is_some() && !self.tombstones.contains(i as u32))
            .count()
    }

    /// Returns assigned max level for `node_id` if present and active.
    #[inline]
    pub fn node_level(&self, node_id: u32) -> Option<usize> {
        if self.tombstones.contains(node_id) {
            return None;
        }
        self.node_levels.get(node_id as usize).copied().flatten()
    }

    /// Returns true if `node_id` is active on `level`.
    #[inline]
    pub fn contains_node(&self, level: usize, node_id: u32) -> bool {
        match self.node_level(node_id) {
            Some(max_l) => level <= max_l && level < self.layers.len() && (node_id as usize) < self.layers[level].len(),
            None => false,
        }
    }

    #[inline]
    fn neighbors_at(&self, level: usize, node_id: u32) -> &[u32] {
        self.layers
            .get(level)
            .and_then(|l| l.get(node_id as usize))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    fn ensure_node_capacity(&mut self, max_idx: usize) {
        if self.node_levels.len() <= max_idx {
            self.node_levels.resize(max_idx + 1, None);
        }
        for layer in &mut self.layers {
            if layer.len() <= max_idx {
                layer.resize_with(max_idx + 1, Vec::new);
            }
        }
    }

    /// Generates a random maximum level for a newly inserted node.
    fn random_level(&mut self) -> usize {
        let r: f64 = self.rng.gen();
        let level = (-r.ln() * self.config.ml).floor() as usize;
        level.min(16)
    }

    /// Maps monotonic similarity score (higher = closer) to true non-negative distance
    /// (lower = closer) so HNSW Algorithm 4 distance comparisons are metric-consistent.
    #[inline]
    fn score_to_distance(score: f32, metric: Metric) -> f32 {
        match metric {
            Metric::Cosine | Metric::DotProduct => 1.0 - score,
            Metric::Euclidean => {
                if score > 0.0 {
                    (1.0 / score) - 1.0
                } else {
                    f32::INFINITY
                }
            }
        }
    }

    /// HNSW Algorithm 4 diversity heuristic in distance space:
    /// prunes candidate `e` only if it is strictly closer to an already-selected
    /// neighbor `r` (`dist(e, r) < dist(q, e)`) than to the base node `q`.
    fn select_neighbors_heuristic_into<S: HnswVectorSource + ?Sized>(
        candidates: &[Candidate],
        m_max: usize,
        source: &S,
        selected: &mut Vec<u32>,
        discarded: &mut Vec<u32>,
    ) {
        let metric = source.metric();
        selected.clear();
        discarded.clear();
        if candidates.len() <= m_max {
            selected.extend(candidates.iter().map(|c| c.id));
            return;
        }
        selected.reserve(m_max);
        let c_len = candidates.len();
        if c_len > 0 {
            source.prefetch(candidates[0].id as usize);
        }
        for (j, cand) in candidates.iter().enumerate() {
            if selected.len() >= m_max {
                break;
            }
            if j + 1 < c_len {
                source.prefetch(candidates[j + 1].id as usize);
            }
            if selected.is_empty() {
                selected.push(cand.id);
                continue;
            }
            let dist_q = Self::score_to_distance(cand.score, metric);
            let cand_q = source.prepare_node(cand.id as usize);
            let mut closer_to_existing = false;
            let sel_len = selected.len();
            if sel_len > 0 {
                source.prefetch(selected[0] as usize);
            }
            for (k, &sel_id) in selected.iter().enumerate() {
                if k + 1 < sel_len {
                    source.prefetch(selected[k + 1] as usize);
                }
                let sim_r = source
                    .score_query(&cand_q, sel_id as usize)
                    .unwrap_or(f32::NEG_INFINITY);
                let dist_r = Self::score_to_distance(sim_r, metric);
                if dist_r < dist_q {
                    closer_to_existing = true;
                    break;
                }
            }
            if !closer_to_existing {
                selected.push(cand.id);
            } else {
                discarded.push(cand.id);
            }
        }
        for &id in discarded.iter() {
            if selected.len() >= m_max {
                break;
            }
            selected.push(id);
        }
    }

    fn select_neighbors_heuristic_source<S: HnswVectorSource + ?Sized>(
        candidates: &[Candidate],
        m_max: usize,
        source: &S,
    ) -> Vec<u32> {
        let mut selected = Vec::with_capacity(m_max);
        let mut discarded = Vec::new();
        Self::select_neighbors_heuristic_into(
            candidates,
            m_max,
            source,
            &mut selected,
            &mut discarded,
        );
        selected
    }

    /// Dynamically inserts a document vector into the flat HNSW graph.
    pub fn insert<V: VectorStore + Sync + ?Sized>(
        &mut self,
        doc_id: u32,
        vector: &[f32],
        all_vectors: &V,
        metric: Metric,
        is_normalized: bool,
    ) -> Result<(), SutraError> {
        let source = Fp32HnswSource {
            vectors: all_vectors,
            metric,
            is_normalized,
        };
        let q = source.prepare_query(vector)?;
        self.insert_with_prepared(doc_id, &q, &source)
    }

    /// Dynamically inserts an indexed node using an explicit quantized/FP32 `HnswVectorSource`.
    pub fn insert_with_source<S: HnswVectorSource + ?Sized>(
        &mut self,
        doc_id: u32,
        source: &S,
    ) -> Result<(), SutraError> {
        let q = source.prepare_node(doc_id as usize);
        self.insert_with_prepared(doc_id, &q, source)
    }

    fn insert_with_prepared<S: HnswVectorSource + ?Sized>(
        &mut self,
        doc_id: u32,
        vector_q: &S::NodeQuery<'_>,
        source: &S,
    ) -> Result<(), SutraError> {
        let idx = doc_id as usize;
        if idx < self.node_levels.len() && self.node_levels[idx].is_some() && !self.tombstones.contains(doc_id) {
            self.delete_node_id(doc_id);
        }
        self.tombstones.remove(doc_id);

        let node_level = self.random_level();
        let node_cap = self.node_levels.len().max(idx + 1).max(source.vec_len());
        while self.layers.len() <= node_level {
            self.layers.push(vec![Vec::new(); node_cap]);
        }
        self.ensure_node_capacity(node_cap - 1);
        for layer in self.layers.iter_mut().take(node_level + 1) {
            layer[idx].clear();
        }
        self.node_levels[idx] = Some(node_level);

        let curr_ep = match self.entry_point {
            Some(ep) if !self.tombstones.contains(ep) => ep,
            _ => {
                self.entry_point = Some(doc_id);
                self.max_level = node_level;
                return Ok(());
            }
        };

        let mut curr_obj = curr_ep;
        let mut curr_score = source.score_query(vector_q, curr_obj as usize)?;

        // Top-down greedy routing above `node_level`
        for l in (node_level + 1..=self.max_level).rev() {
            let mut changed = true;
            while changed {
                changed = false;
                for &nbr in self.neighbors_at(l, curr_obj) {
                    let score = source.score_query(vector_q, nbr as usize)?;
                    if score > curr_score {
                        curr_score = score;
                        curr_obj = nbr;
                        changed = true;
                    }
                }
            }
        }

        // Insert at layers min(node_level, max_level) down to 0
        let mut enter_pts = vec![curr_obj];
        let insert_top = node_level.min(self.max_level);

        for l in (0..=insert_top).rev() {
            let m_max = if l == 0 { self.config.m0 } else { self.config.m };
            let candidates = self.search_layer_with_source(
                vector_q,
                &enter_pts,
                self.config.ef_construction,
                l,
                source,
                FilterMask::None,
            )?;

            let filtered_cands: Vec<Candidate> = candidates
                .iter()
                .copied()
                .filter(|c| c.id != doc_id && !self.tombstones.contains(c.id))
                .collect();
            let neighbors = Self::select_neighbors_heuristic_source(
                &filtered_cands,
                self.config.m,
                source,
            );
            self.layers[l][idx] = neighbors.clone();

            for &nbr in &neighbors {
                let nbr_idx = nbr as usize;
                let nbr_neighbors = &mut self.layers[l][nbr_idx];
                if !nbr_neighbors.contains(&doc_id) {
                    nbr_neighbors.push(doc_id);
                    if nbr_neighbors.len() > m_max {
                        let nbr_q = source.prepare_node(nbr_idx);
                        let mut scored_nbrs: Vec<Candidate> = nbr_neighbors
                            .iter()
                            .filter(|&&n| !self.tombstones.contains(n))
                            .map(|&n| {
                                let s = source
                                    .score_query(&nbr_q, n as usize)
                                    .unwrap_or(f32::NEG_INFINITY);
                                Candidate { id: n, score: s }
                            })
                            .collect();
                        scored_nbrs.sort_by(|a, b| b.cmp(a));
                        self.layers[l][nbr_idx] = Self::select_neighbors_heuristic_source(
                            &scored_nbrs,
                            m_max,
                            source,
                        );
                    }
                }
            }

            if let Some(best) = candidates.first() {
                enter_pts = vec![best.id];
            }
        }

        if node_level > self.max_level {
            self.max_level = node_level;
            self.entry_point = Some(doc_id);
        }

        Ok(())
    }

    /// Inserts an already level-assigned node into `self` sequentially (used for bootstrap).
    fn insert_preassigned_seq_source<S: HnswVectorSource + ?Sized>(
        &mut self,
        doc_id: u32,
        node_level: usize,
        source: &S,
        scratch: &mut SearchScratch,
    ) -> Result<(), SutraError> {
        let idx = doc_id as usize;
        let vector_q = source.prepare_node(idx);
        let curr_ep = match self.entry_point {
            Some(ep) if !self.tombstones.contains(ep) => ep,
            _ => {
                self.entry_point = Some(doc_id);
                self.max_level = node_level;
                return Ok(());
            }
        };

        let mut curr_obj = curr_ep;
        let mut curr_score = source.score_query(&vector_q, curr_obj as usize)?;

        for l in (node_level + 1..=self.max_level).rev() {
            let mut changed = true;
            while changed {
                changed = false;
                for &nbr in self.neighbors_at(l, curr_obj) {
                    let score = source.score_query(&vector_q, nbr as usize)?;
                    if score > curr_score {
                        curr_score = score;
                        curr_obj = nbr;
                        changed = true;
                    }
                }
            }
        }

        let mut enter_pts = vec![curr_obj];
        let insert_top = node_level.min(self.max_level);
        for l in (0..=insert_top).rev() {
            let m_max = if l == 0 { self.config.m0 } else { self.config.m };
            let m_select = self.config.m;
            Self::search_layer_source(
                self.layers[l].as_slice(),
                &self.tombstones,
                &vector_q,
                &enter_pts,
                self.config.ef_construction,
                source,
                FilterMask::None,
                scratch,
            )?;

            scratch.filtered_cands.clear();
            for &c in &scratch.layer_out {
                if c.id != doc_id && !self.tombstones.contains(c.id) {
                    scratch.filtered_cands.push(c);
                }
            }
            Self::select_neighbors_heuristic_into(
                &scratch.filtered_cands,
                m_select,
                source,
                &mut scratch.selected_buf,
                &mut scratch.discarded_buf,
            );
            let neighbors = scratch.selected_buf.clone();
            self.layers[l][idx] = neighbors.clone();

            for &nbr in &neighbors {
                let nbr_idx = nbr as usize;
                let nbr_neighbors = &mut self.layers[l][nbr_idx];
                if !nbr_neighbors.contains(&doc_id) {
                    nbr_neighbors.push(doc_id);
                    if nbr_neighbors.len() > m_max {
                        let nbr_q = source.prepare_node(nbr_idx);
                        scratch.scored_nbrs.clear();
                        for &n in nbr_neighbors.iter() {
                            if !self.tombstones.contains(n) {
                                let s = source
                                    .score_query(&nbr_q, n as usize)
                                    .unwrap_or(f32::NEG_INFINITY);
                                scratch.scored_nbrs.push(Candidate { id: n, score: s });
                            }
                        }
                        scratch.scored_nbrs.sort_by(|a, b| b.cmp(a));
                        Self::select_neighbors_heuristic_into(
                            &scratch.scored_nbrs,
                            m_max,
                            source,
                            &mut scratch.selected_buf,
                            &mut scratch.discarded_buf,
                        );
                        nbr_neighbors.clear();
                        nbr_neighbors.extend_from_slice(&scratch.selected_buf);
                    }
                }
            }

            if let Some(best) = scratch.layer_out.first() {
                enter_pts.clear();
                enter_pts.push(best.id);
            }
        }

        if node_level > self.max_level {
            self.max_level = node_level;
            self.entry_point = Some(doc_id);
        }
        Ok(())
    }

    /// Parallel batch HNSW graph construction across CPU cores via Rayon using FP32 `VectorStore`.
    pub fn build_batch<V: VectorStore + Sync + ?Sized>(
        &mut self,
        doc_ids: &[u32],
        all_vectors: &V,
        metric: Metric,
        is_normalized: bool,
    ) -> Result<(), SutraError> {
        let source = Fp32HnswSource {
            vectors: all_vectors,
            metric,
            is_normalized,
        };
        self.build_batch_source(doc_ids, &source)
    }

    /// Parallel batch HNSW graph construction across CPU cores over any `HnswVectorSource` (FP32, SQ8, or BQ).
    pub fn build_batch_source<S: HnswVectorSource + ?Sized>(
        &mut self,
        doc_ids: &[u32],
        source: &S,
    ) -> Result<(), SutraError> {
        if doc_ids.is_empty() {
            return Ok(());
        }

        for &doc_id in doc_ids {
            let idx = doc_id as usize;
            if idx < self.node_levels.len()
                && self.node_levels[idx].is_some()
                && !self.tombstones.contains(doc_id)
            {
                self.delete_node_id(doc_id);
            }
            self.tombstones.remove(doc_id);
        }

        let max_id = doc_ids.iter().copied().max().unwrap_or(0) as usize;
        let cap = (max_id + 1)
            .max(source.vec_len())
            .max(self.node_levels.len());

        let mut assignments = Vec::with_capacity(doc_ids.len());
        let mut batch_max_level = self.max_level;
        for &doc_id in doc_ids {
            let lvl = self.random_level();
            if lvl > batch_max_level {
                batch_max_level = lvl;
            }
            assignments.push((doc_id, lvl));
        }

        while self.layers.len() <= batch_max_level {
            self.layers.push(vec![Vec::new(); cap]);
        }
        self.ensure_node_capacity(cap - 1);
        for &(doc_id, lvl) in &assignments {
            let idx = doc_id as usize;
            for layer in self.layers.iter_mut().take(lvl + 1) {
                layer[idx].clear();
            }
            self.node_levels[idx] = Some(lvl);
        }

        let bootstrap_len = assignments.len().min(64);
        let mut boot_scratch = SearchScratch::new(cap, self.config.ef_construction);
        for &(doc_id, lvl) in &assignments[..bootstrap_len] {
            self.insert_preassigned_seq_source(doc_id, lvl, source, &mut boot_scratch)?;
        }

        if bootstrap_len == assignments.len() {
            return Ok(());
        }

        let raw_layers = std::mem::take(&mut self.layers);
        let locked_layers: Vec<Vec<RwLock<Vec<u32>>>> = raw_layers
            .into_iter()
            .map(|layer| layer.into_iter().map(RwLock::new).collect())
            .collect();

        let ep_state = RwLock::new((self.entry_point, self.max_level));
        let ep_bump_mutex = Mutex::new(());
        let tombs = &self.tombstones;
        let m = self.config.m;
        let m0 = self.config.m0;
        let ef_construction = self.config.ef_construction;

        let par_result: Result<(), SutraError> = assignments[bootstrap_len..]
            .par_iter()
            .try_for_each_init(
                || SearchScratch::new(cap, ef_construction),
                |scratch, &(doc_id, node_level)| -> Result<(), SutraError> {
                    let idx = doc_id as usize;
                    let vector_q = source.prepare_node(idx);

                    // Serialize only the O(log N) nodes that raise global `max_level`
                    // so upper-layer hubs never fragment concurrently.
                    let _rare_guard = if node_level > ep_state.read().unwrap_or_else(|p| p.into_inner()).1 {
                        Some(ep_bump_mutex.lock().unwrap_or_else(|p| p.into_inner()))
                    } else {
                        None
                    };

                    let (ep_opt, top_level) = *ep_state.read().unwrap_or_else(|p| p.into_inner());
                    let curr_ep = match ep_opt {
                        Some(ep) => ep,
                        None => return Ok(()),
                    };

                    let mut curr_obj = curr_ep;
                    let mut curr_score = source.score_query(&vector_q, curr_obj as usize)?;

                    for l in (node_level + 1..=top_level).rev() {
                        let layer_slice = locked_layers[l].as_slice();
                        let mut changed = true;
                        while changed {
                            changed = false;
                            let nbrs = layer_slice.read_neighbors(curr_obj, &mut scratch.nbr_buf);
                            for &nbr in nbrs {
                                let score = source.score_query(&vector_q, nbr as usize)?;
                                if score > curr_score {
                                    curr_score = score;
                                    curr_obj = nbr;
                                    changed = true;
                                }
                            }
                        }
                    }

                    let insert_top = node_level.min(top_level);
                    scratch.enter_pts.clear();
                    scratch.enter_pts.push(curr_obj);
                    let mut selected_by_level: Vec<(usize, usize, Vec<u32>)> =
                        Vec::with_capacity(insert_top + 1);

                    for l in (0..=insert_top).rev() {
                        let m_max = if l == 0 { m0 } else { m };
                        let enter_copy: [u32; 1] = [scratch.enter_pts[0]];
                        Self::search_layer_source(
                            locked_layers[l].as_slice(),
                            tombs,
                            &vector_q,
                            &enter_copy,
                            ef_construction,
                            source,
                            FilterMask::None,
                            scratch,
                        )?;

                        scratch.filtered_cands.clear();
                        for &c in &scratch.layer_out {
                            if c.id != doc_id && !tombs.contains(c.id) {
                                scratch.filtered_cands.push(c);
                            }
                        }
                        Self::select_neighbors_heuristic_into(
                            &scratch.filtered_cands,
                            m,
                            source,
                            &mut scratch.selected_buf,
                            &mut scratch.discarded_buf,
                        );
                        let neighbors = scratch.selected_buf.clone();
                        *locked_layers[l][idx].write().unwrap_or_else(|p| p.into_inner()) =
                            neighbors.clone();
                        selected_by_level.push((l, m_max, neighbors));

                        if let Some(best) = scratch.layer_out.first() {
                            scratch.enter_pts[0] = best.id;
                        }
                    }

                    // Publish backward edges only after `doc_id`'s own adjacency lists across all
                    // inserted layers are populated so concurrent traversals never see an empty node.
                    for (l, m_max, neighbors) in selected_by_level {
                        let layer_slice = locked_layers[l].as_slice();
                        for nbr in neighbors {
                            let nbr_idx = nbr as usize;
                            let mut nbr_guard =
                                layer_slice[nbr_idx].write().unwrap_or_else(|p| p.into_inner());
                            if !nbr_guard.contains(&doc_id) {
                                nbr_guard.push(doc_id);
                                if nbr_guard.len() > m_max {
                                    let nbr_q = source.prepare_node(nbr_idx);
                                    scratch.scored_nbrs.clear();
                                    let guard_len = nbr_guard.len();
                                    if guard_len > 0 {
                                        source.prefetch(nbr_guard[0] as usize);
                                    }
                                    for (k, &n) in nbr_guard.iter().enumerate() {
                                        if k + 1 < guard_len {
                                            source.prefetch(nbr_guard[k + 1] as usize);
                                        }
                                        if !tombs.contains(n) {
                                            let s = source
                                                .score_query(&nbr_q, n as usize)
                                                .unwrap_or(f32::NEG_INFINITY);
                                            scratch.scored_nbrs.push(Candidate { id: n, score: s });
                                        }
                                    }
                                    scratch.scored_nbrs.sort_by(|a, b| b.cmp(a));
                                    Self::select_neighbors_heuristic_into(
                                        &scratch.scored_nbrs,
                                        m_max,
                                        source,
                                        &mut scratch.selected_buf,
                                        &mut scratch.discarded_buf,
                                    );
                                    *nbr_guard = scratch.selected_buf.clone();
                                }
                            }
                        }
                    }

                    if node_level > ep_state.read().unwrap_or_else(|p| p.into_inner()).1 {
                        *ep_state.write().unwrap_or_else(|p| p.into_inner()) =
                            (Some(doc_id), node_level);
                    }

                    Ok(())
                },
            );

        self.layers = locked_layers
            .into_iter()
            .map(|layer| {
                layer
                    .into_iter()
                    .map(|lock| lock.into_inner().unwrap_or_else(|p| p.into_inner()))
                    .collect()
            })
            .collect();
        let (final_ep, final_max_lvl) = ep_state.into_inner().unwrap_or_else(|p| p.into_inner());
        self.entry_point = final_ep;
        self.max_level = final_max_lvl;

        par_result
    }

    /// Marks `doc_id` deleted in O(1) without touching vector storage.
    pub fn delete_node_id(&mut self, doc_id: u32) -> bool {
        let idx = doc_id as usize;
        if idx >= self.node_levels.len()
            || self.node_levels[idx].is_none()
            || self.tombstones.contains(doc_id)
        {
            return false;
        }

        self.tombstones.insert(doc_id);

        if self.entry_point == Some(doc_id) {
            let best = self
                .node_levels
                .iter()
                .enumerate()
                .filter_map(|(i, lvl_opt)| {
                    let id = i as u32;
                    if !self.tombstones.contains(id) {
                        lvl_opt.map(|lvl| (id, lvl))
                    } else {
                        None
                    }
                })
                .max_by_key(|&(_, lvl)| lvl);

            if let Some((new_ep, lvl)) = best {
                self.entry_point = Some(new_ep);
                self.max_level = lvl;
            } else {
                self.entry_point = None;
                self.max_level = 0;
            }
        }

        true
    }

    /// Marks `doc_id` deleted in O(1) via `RoaringBitmap` tombstones instead of scanning
    /// all graph adjacency lists in O(N). Dangling edges are scrubbed during `compact()`.
    pub fn delete_node<V: VectorStore + ?Sized>(
        &mut self,
        doc_id: u32,
        _all_vectors: &V,
        _metric: Metric,
        _is_normalized: bool,
    ) -> bool {
        self.delete_node_id(doc_id)
    }

    /// Scrubs all tombstoned node IDs and incoming references across every flat graph layer.
    pub fn compact_tombstones(&mut self) {
        if self.tombstones.is_empty() {
            return;
        }
        let tombs = &self.tombstones;
        for layer in &mut self.layers {
            for (node_idx, nbrs) in layer.iter_mut().enumerate() {
                if tombs.contains(node_idx as u32) {
                    nbrs.clear();
                } else {
                    nbrs.retain(|&n| !tombs.contains(n));
                }
            }
        }
        for id in tombs.iter() {
            let idx = id as usize;
            if idx < self.node_levels.len() {
                self.node_levels[idx] = None;
            }
        }
        self.tombstones.clear();
    }

    #[allow(clippy::too_many_arguments)]
    fn search_layer_source<S: HnswVectorSource + ?Sized, L: NeighborSource + ?Sized>(
        layer_vecs: &L,
        tombstones: &RoaringBitmap,
        query: &S::NodeQuery<'_>,
        enter_points: &[u32],
        ef: usize,
        source: &S,
        filter: FilterMask<'_>,
        scratch: &mut SearchScratch,
    ) -> Result<(), SutraError> {
        let is_valid = |id: u32| -> bool { !tombstones.contains(id) && filter.contains(id) };

        scratch
            .visited
            .reset(source.vec_len().max(layer_vecs.node_len()));
        scratch.results.clear();
        scratch.candidates.clear();
        scratch.layer_out.clear();

        let vec_len = source.vec_len();
        for &ep in enter_points {
            if (ep as usize) >= vec_len {
                continue;
            }
            if !scratch.visited.insert(ep) {
                continue;
            }
            let score = source.score_query(query, ep as usize)?;
            let cand = Candidate { id: ep, score };
            scratch.candidates.push(cand);
            if is_valid(ep) {
                scratch.results.push(std::cmp::Reverse(cand));
                if scratch.results.len() > ef {
                    scratch.results.pop();
                }
            }
        }

        while let Some(current) = scratch.candidates.pop() {
            if scratch.results.len() >= ef {
                if let Some(worst_result) = scratch.results.peek() {
                    if current.score < worst_result.0.score {
                        break;
                    }
                }
            }

            scratch.unvisited_buf.clear();
            {
                let nbrs = layer_vecs.read_neighbors(current.id, &mut scratch.nbr_buf);
                for &nbr in nbrs {
                    if (nbr as usize) < vec_len && scratch.visited.insert(nbr) {
                        scratch.unvisited_buf.push(nbr);
                    }
                }
            }

            let unvis_len = scratch.unvisited_buf.len();
            if unvis_len > 0 {
                source.prefetch(scratch.unvisited_buf[0] as usize);
                if unvis_len > 1 {
                    source.prefetch(scratch.unvisited_buf[1] as usize);
                }
            }

            for i in 0..unvis_len {
                if i + 2 < unvis_len {
                    source.prefetch(scratch.unvisited_buf[i + 2] as usize);
                }
                let nbr = scratch.unvisited_buf[i];
                let score = source.score_query(query, nbr as usize)?;
                let cand = Candidate { id: nbr, score };
                let worst = scratch
                    .results
                    .peek()
                    .map(|r| r.0.score)
                    .unwrap_or(f32::NEG_INFINITY);

                // Traverse masked-out / tombstoned nodes in `candidates` to preserve graph connectivity;
                // filter & tombstone checks run BEFORE inserting into `results`.
                if score > worst || scratch.results.len() < ef {
                    scratch.candidates.push(cand);
                    if is_valid(nbr) {
                        scratch.results.push(std::cmp::Reverse(cand));
                        if scratch.results.len() > ef {
                            scratch.results.pop();
                        }
                    }
                }
            }
        }

        scratch.layer_out.extend(scratch.results.drain().map(|r| r.0));
        scratch.layer_out.sort_by(|a, b| b.cmp(a));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn search_layer_with_source<S: HnswVectorSource + ?Sized>(
        &self,
        query: &S::NodeQuery<'_>,
        enter_points: &[u32],
        ef: usize,
        level: usize,
        source: &S,
        filter: FilterMask<'_>,
    ) -> Result<Vec<Candidate>, SutraError> {
        let layer_vecs = self.layers[level].as_slice();
        QUERY_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                Self::search_layer_source(
                    layer_vecs,
                    &self.tombstones,
                    query,
                    enter_points,
                    ef,
                    source,
                    filter,
                    &mut scratch,
                )?;
                Ok(std::mem::take(&mut scratch.layer_out))
            } else {
                let mut fallback =
                    SearchScratch::new(source.vec_len().max(layer_vecs.len()), ef);
                Self::search_layer_source(
                    layer_vecs,
                    &self.tombstones,
                    query,
                    enter_points,
                    ef,
                    source,
                    filter,
                    &mut fallback,
                )?;
                Ok(fallback.layer_out)
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn search_internal_source<S: HnswVectorSource + ?Sized>(
        &self,
        query: &[f32],
        source: &S,
        k: usize,
        ef_search: usize,
        filter: FilterMask<'_>,
    ) -> Result<Vec<(u32, f32)>, SutraError> {
        if k == 0 || self.layers.is_empty() {
            return Ok(Vec::new());
        }
        let ep = match self.entry_point {
            Some(ep) => ep,
            None => return Ok(Vec::new()),
        };

        let q = source.prepare_query(query)?;
        let vec_len = source.vec_len();
        if (ep as usize) >= vec_len {
            return Err(SutraError::InvalidHeader(format!(
                "HNSW entry point {} out of bounds for vector source len {}",
                ep, vec_len
            )));
        }
        let mut curr_obj = ep;
        let mut curr_score = source.score_query(&q, curr_obj as usize)?;

        for l in (1..=self.max_level).rev() {
            let mut changed = true;
            while changed {
                changed = false;
                for &nbr in self.neighbors_at(l, curr_obj) {
                    if (nbr as usize) >= vec_len {
                        continue;
                    }
                    let score = source.score_query(&q, nbr as usize)?;
                    if score > curr_score {
                        curr_score = score;
                        curr_obj = nbr;
                        changed = true;
                    }
                }
            }
        }

        let total_nodes = self.node_levels.len().max(1);
        let mut enter_pts = vec![curr_obj];
        let mut effective_ef = ef_search.max(k);

        // Filtered HNSW: `search_layer_source` already checks `is_valid(nbr)` before pushing to
        // `scratch.results`, so `effective_ef` bounds matching results rather than total visits.
        // Avoid inflating `effective_ef` by `1 / selectivity` (which causes O(1 / selectivity^2)
        // graph floods) and avoid collecting all filtered IDs into a temporary Vec.
        let mut valid_est = total_nodes;
        if filter.is_filtered() {
            let layer0_len = self.layers[0].len();
            valid_est = match filter {
                FilterMask::Bitmap(bm) => bm.len() as usize,
                FilterMask::Slice(m) => m
                    .iter()
                    .enumerate()
                    .take(layer0_len)
                    .filter(|&(idx, &ok)| ok && !self.tombstones.contains(idx as u32))
                    .count(),
                FilterMask::None => layer0_len,
            };
            if valid_est == 0 {
                return Ok(Vec::new());
            }

            let selectivity = (valid_est as f32) / (total_nodes as f32);
            if selectivity < 0.25 {
                for vid in self.collect_strided_valid_ids(filter, 16, valid_est) {
                    if vid != curr_obj {
                        enter_pts.push(vid);
                    }
                }
                if selectivity < 0.20 {
                    let min_valid_ef = k.saturating_mul(4).max(32).min(effective_ef);
                    let scaled = ((effective_ef as f32) * (selectivity / 0.20)).ceil() as usize;
                    effective_ef = scaled.clamp(min_valid_ef, effective_ef);
                }
            }
        }

        let mut candidates = self.search_layer_with_source(
            &q,
            &enter_pts,
            effective_ef,
            0,
            source,
            filter,
        )?;

        if candidates.len() < k && filter.is_filtered() {
            let sample_cap = effective_ef.max(64).min(valid_est);
            let valid_eps = self.collect_strided_valid_ids(filter, sample_cap, valid_est);
            if !valid_eps.is_empty() {
                let extra = self.search_layer_with_source(
                    &q,
                    &valid_eps,
                    effective_ef,
                    0,
                    source,
                    filter,
                )?;
                let mut seen: HashSet<u32> = candidates.iter().map(|c| c.id).collect();
                for c in extra {
                    if seen.insert(c.id) {
                        candidates.push(c);
                    }
                }
                candidates.sort_by(|a, b| b.cmp(a));
            }
        }

        let mut results = Vec::with_capacity(k.min(candidates.len()));
        for c in candidates.into_iter().take(k) {
            results.push((c.id, c.score));
        }

        Ok(results)
    }

    fn collect_strided_valid_ids(
        &self,
        filter: FilterMask<'_>,
        limit: usize,
        approx_valid: usize,
    ) -> Vec<u32> {
        if limit == 0 || approx_valid == 0 || self.layers.is_empty() {
            return Vec::new();
        }
        let layer0_len = self.layers[0].len();
        let step = (approx_valid / limit).max(1);
        let mut out = Vec::with_capacity(limit.min(approx_valid));
        match filter {
            FilterMask::Bitmap(bm) => {
                for id in bm.iter().step_by(step) {
                    let idx = id as usize;
                    if idx < layer0_len
                        && self.node_levels.get(idx).copied().flatten().is_some()
                        && !self.tombstones.contains(id)
                    {
                        out.push(id);
                        if out.len() >= limit {
                            break;
                        }
                    }
                }
                if out.is_empty() {
                    for id in bm.iter() {
                        let idx = id as usize;
                        if idx < layer0_len
                            && self.node_levels.get(idx).copied().flatten().is_some()
                            && !self.tombstones.contains(id)
                        {
                            out.push(id);
                            if out.len() >= limit {
                                break;
                            }
                        }
                    }
                }
            }
            FilterMask::Slice(m) => {
                let mut matched = 0usize;
                for (idx, &ok) in m.iter().enumerate().take(layer0_len) {
                    let id = idx as u32;
                    if ok
                        && self.node_levels.get(idx).copied().flatten().is_some()
                        && !self.tombstones.contains(id)
                    {
                        if matched.is_multiple_of(step) {
                            out.push(id);
                            if out.len() >= limit {
                                break;
                            }
                        }
                        matched += 1;
                    }
                }
            }
            FilterMask::None => {}
        }
        out
    }

    /// Queries the HNSW graph using any `HnswVectorSource` (FP32, SQ8, or BQ) and a `RoaringBitmap` filter mask.
    pub fn search_with_bitmap_source<S: HnswVectorSource + ?Sized>(
        &self,
        query: &[f32],
        source: &S,
        k: usize,
        ef_search: usize,
        filter_bitmap: Option<&RoaringBitmap>,
    ) -> Result<Vec<(u32, f32)>, SutraError> {
        let filter = match filter_bitmap {
            Some(bm) => FilterMask::Bitmap(bm),
            None => FilterMask::None,
        };
        self.search_internal_source(query, source, k, ef_search, filter)
    }

    /// Queries the HNSW graph using a dense boolean slice filter.
    #[allow(clippy::too_many_arguments)]
    pub fn search<V: VectorStore + Sync + ?Sized>(
        &self,
        query: &[f32],
        all_vectors: &V,
        k: usize,
        ef_search: usize,
        metric: Metric,
        is_normalized: bool,
        mask: Option<&[bool]>,
    ) -> Result<Vec<(u32, f32)>, SutraError> {
        let filter = match mask {
            Some(m) => FilterMask::Slice(m),
            None => FilterMask::None,
        };
        let source = Fp32HnswSource {
            vectors: all_vectors,
            metric,
            is_normalized,
        };
        self.search_internal_source(query, &source, k, ef_search, filter)
    }

    /// Queries the HNSW graph directly with a pre-evaluated `RoaringBitmap` filter mask.
    #[allow(clippy::too_many_arguments)]
    pub fn search_with_bitmap<V: VectorStore + Sync + ?Sized>(
        &self,
        query: &[f32],
        all_vectors: &V,
        k: usize,
        ef_search: usize,
        metric: Metric,
        is_normalized: bool,
        filter_bitmap: Option<&RoaringBitmap>,
    ) -> Result<Vec<(u32, f32)>, SutraError> {
        let filter = match filter_bitmap {
            Some(bm) => FilterMask::Bitmap(bm),
            None => FilterMask::None,
        };
        let source = Fp32HnswSource {
            vectors: all_vectors,
            metric,
            is_normalized,
        };
        self.search_internal_source(query, &source, k, ef_search, filter)
    }

    /// Executes single-stage FP32 or two-stage Quantized HNSW + exact FP32 reranking.
    ///
    /// When `self.quantization` is `Sq8` or `Bq`, Stage 1 traverses the quantized HNSW graph in
    /// RAM to collect `rerank_k` candidates and Stage 2 scores ONLY those candidates against
    /// `fetch_fp32(doc_idx)` (e.g. disk-backed `mmap`).
    #[allow(clippy::too_many_arguments)]
    pub fn search_two_stage<'a, V, F>(
        &self,
        normalized_q: &[f32],
        dim: usize,
        k: usize,
        rerank_k: Option<usize>,
        metric: Metric,
        is_cosine: bool,
        filter_bitmap: Option<&RoaringBitmap>,
        fp32_vectors: Option<&V>,
        sq8_arena: Option<&SQ8Arena>,
        bq_arena: Option<&BQArena>,
        bq_centroid: Option<&[f32]>,
        fetch_fp32: F,
    ) -> Result<Vec<(u32, f32)>, SutraError>
    where
        V: VectorStore + Sync + ?Sized,
        F: Fn(usize) -> Option<Cow<'a, [f32]>>,
    {
        if k == 0 {
            return Ok(Vec::new());
        }
        match self.quantization {
            HnswQuantization::Fp32 => {
                let vectors = fp32_vectors.ok_or_else(|| {
                    SutraError::InvalidQuery("FP32 vectors unavailable for FP32 HNSW search".into())
                })?;
                let ef = self.config.ef_search.max(k);
                self.search_with_bitmap(
                    normalized_q,
                    vectors,
                    k,
                    ef,
                    metric,
                    is_cosine,
                    filter_bitmap,
                )
            }
            HnswQuantization::Sq8 => {
                let arena = sq8_arena.ok_or_else(|| {
                    SutraError::InvalidQuery("SQ8 arena unavailable for SQ8-HNSW search".into())
                })?;
                let stage1_k = self.quantization.resolve_rerank_k(k, dim, rerank_k);
                let ef = self.config.ef_search.max(stage1_k);
                let src = Sq8HnswSource { arena, metric };
                let stage1 = self.search_with_bitmap_source(
                    normalized_q,
                    &src,
                    stage1_k,
                    ef,
                    filter_bitmap,
                )?;
                Self::rerank_stage2(normalized_q, k, metric, is_cosine, stage1, fetch_fp32)
            }
            HnswQuantization::Bq => {
                let arena = bq_arena.ok_or_else(|| {
                    SutraError::InvalidQuery("BQ arena unavailable for BQ-HNSW search".into())
                })?;
                let stage1_k = self.quantization.resolve_rerank_k(k, dim, rerank_k);
                let ef = self.config.ef_search.max(stage1_k.saturating_mul(2));
                let src = BqHnswSource {
                    arena,
                    centroid: bq_centroid,
                    metric,
                };
                let stage1 = self.search_with_bitmap_source(
                    normalized_q,
                    &src,
                    stage1_k,
                    ef,
                    filter_bitmap,
                )?;
                Self::rerank_stage2(normalized_q, k, metric, is_cosine, stage1, fetch_fp32)
            }
        }
    }

    fn rerank_stage2<'a, F>(
        normalized_q: &[f32],
        k: usize,
        metric: Metric,
        is_cosine: bool,
        stage1: Vec<(u32, f32)>,
        fetch_fp32: F,
    ) -> Result<Vec<(u32, f32)>, SutraError>
    where
        F: Fn(usize) -> Option<Cow<'a, [f32]>>,
    {
        let mut reranked: Vec<(u32, f32)> = Vec::with_capacity(stage1.len());
        for (id, approx_score) in stage1 {
            let exact_score = if let Some(vec_ref) = fetch_fp32(id as usize) {
                compute_vector_score(normalized_q, vec_ref.as_ref(), metric, is_cosine)?
            } else {
                approx_score
            };
            if exact_score.is_finite() {
                reranked.push((id, exact_score));
            }
        }
        reranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        reranked.truncate(k);
        Ok(reranked)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hnsw_insert_delete_and_heal() {
        let mut index = HNSWIndex::new(HNSWConfig::default());
        let vectors = vec![
            vec![1.0, 0.0],
            vec![0.9, 0.1],
            vec![0.0, 1.0],
            vec![0.1, 0.9],
            vec![0.5, 0.5],
        ];

        for (i, v) in vectors.iter().enumerate() {
            index.insert(i as u32, v, &vectors, Metric::Cosine, true).unwrap();
        }

        assert_eq!(index.active_count(), 5);
        assert!(index.entry_point.is_some());

        let q = vec![1.0, 0.0];
        let res = index.search(&q, &vectors, 2, 16, Metric::Cosine, true, None).unwrap();
        assert!(!res.is_empty());
        assert_eq!(res[0].0, 0);

        let ep = index.entry_point.unwrap();
        let deleted = index.delete_node(ep, &vectors, Metric::Cosine, true);
        assert!(deleted);
        assert!(index.tombstones.contains(ep));
        assert!(index.entry_point.is_some());
        assert_ne!(index.entry_point.unwrap(), ep);

        let res2 = index.search(&q, &vectors, 2, 16, Metric::Cosine, true, None).unwrap();
        assert!(!res2.is_empty());
        assert_ne!(res2[0].0, ep);

        index.compact_tombstones();
        assert!(index.tombstones.is_empty());
        assert!(index.node_level(ep).is_none());
    }

    #[test]
    fn test_hnsw_filtered_recall_1_5_20_pct() {
        // Build 4,000 normalized 64-d clustered vectors (20 clusters) and measure Recall@10 across 1%, 5%, 20%.
        let n = 4000usize;
        let dim = 64usize;
        let clusters = 20usize;
        let mut rng = StdRng::seed_from_u64(42);

        let mut centroids = Vec::with_capacity(clusters);
        for _ in 0..clusters {
            let mut c: Vec<f32> = (0..dim).map(|_| rng.gen::<f32>() - 0.5).collect();
            let norm = c.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
            for v in &mut c {
                *v /= norm;
            }
            centroids.push(c);
        }

        let mut vectors = Vec::with_capacity(n);
        for i in 0..n {
            let c = &centroids[i % clusters];
            let mut v: Vec<f32> = c
                .iter()
                .map(|&x| x + 0.05 * (rng.gen::<f32>() - 0.5))
                .collect();
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
            for x in &mut v {
                *x /= norm;
            }
            vectors.push(v);
        }

        let mut index = HNSWIndex::new(HNSWConfig {
            m: 16,
            m0: 32,
            ef_construction: 100,
            ef_search: 128,
            ml: 1.0 / (16.0f64).ln(),
            seed: 42,
        });
        let ids: Vec<u32> = (0..n as u32).collect();
        index.build_batch(&ids, &vectors, Metric::Cosine, true).unwrap();

        for mod_bucket in [100usize, 20usize, 5usize] {
            let mut bm = RoaringBitmap::new();
            for i in (0..n).step_by(mod_bucket) {
                bm.insert(i as u32);
            }

            let mut total_hits = 0usize;
            let queries = 20usize;
            let top_k = 10usize;
            for q_idx in 0..queries {
                let q = &vectors[q_idx * 7 + 1];
                let mut exact: Vec<(u32, f32)> = bm
                    .iter()
                    .map(|id| {
                        let sc = compute_vector_score(q, &vectors[id as usize], Metric::Cosine, true)
                            .unwrap();
                        (id, sc)
                    })
                    .collect();
                exact.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
                let truth: HashSet<u32> = exact.iter().take(top_k).map(|&(id, _)| id).collect();

                let ann = index
                    .search_with_bitmap(q, &vectors, top_k, 128, Metric::Cosine, true, Some(&bm))
                    .unwrap();
                assert_eq!(ann.len(), top_k);
                total_hits += ann.iter().filter(|&&(id, _)| truth.contains(&id)).count();
            }
            let recall = total_hits as f64 / (queries * top_k) as f64;
            assert!(
                recall >= 0.98,
                "Expected filtered HNSW Recall@10 >= 0.98 for mod_bucket={}, got {:.3}",
                mod_bucket,
                recall
            );
        }

        // Verify cost-based planner cutoff boundaries across 50K and 500K simulated totals:
        // Resident FP32 (`tight_cutoff=false`): 1% (500) and 5% (2,500) of 50K bypass HNSW,
        // while 20% (10,000) of 50K and 5% (25,000) of 500K route through filtered HNSW.
        assert!(should_bypass_ann_for_filter(500, 50_000, false, false));
        assert!(should_bypass_ann_for_filter(2_500, 50_000, false, false));
        assert!(!should_bypass_ann_for_filter(10_000, 50_000, false, false));
        assert!(!should_bypass_ann_for_filter(25_000, 500_000, false, false));
    }
}
