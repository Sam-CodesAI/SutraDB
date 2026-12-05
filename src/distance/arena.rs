use std::collections::HashMap;
use std::ops::Index;
use std::sync::Arc;
use rayon::prelude::*;

use super::bq::{quantize_bq_into_words, try_hamming_distance_words};
use super::sq8::{quantize_sq8_into, sq8_score_slice};
use super::Metric;
use crate::error::SutraError;
use crate::storage::MmapVectorStorage;

/// Abstract read-only view over either a legacy `Vec<Vec<f32>>` or a contiguous `VectorArena`.
pub trait VectorStore: Sync {
    fn vec_len(&self) -> usize;
    fn vec_slice(&self, idx: usize) -> &[f32];
}

impl VectorStore for [Vec<f32>] {
    #[inline]
    fn vec_len(&self) -> usize {
        self.len()
    }

    #[inline]
    fn vec_slice(&self, idx: usize) -> &[f32] {
        &self[idx]
    }
}

impl VectorStore for Vec<Vec<f32>> {
    #[inline]
    fn vec_len(&self) -> usize {
        self.len()
    }

    #[inline]
    fn vec_slice(&self, idx: usize) -> &[f32] {
        &self[idx]
    }
}

/// Iterator over rows in `VectorArena` (covering both mmap-backed and delta-heap segments).
pub struct VectorArenaIter<'a> {
    arena: &'a VectorArena,
    idx: usize,
    total: usize,
}

impl<'a> Iterator for VectorArenaIter<'a> {
    type Item = &'a [f32];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.idx >= self.total {
            return None;
        }
        let s = self.arena.vec_slice(self.idx);
        self.idx += 1;
        Some(s)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.total.saturating_sub(self.idx);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for VectorArenaIter<'_> {}

/// Hybrid zero-copy float32 vector store:
/// - Indices `0..mmap_count` read directly from the OS page-cached `MmapVectorStorage`
///   (unless sparsely overridden in `mmap_overrides`).
/// - Indices `>= mmap_count` (or all indices for fresh in-memory collections) live in contiguous `data`.
#[derive(Clone, Default)]
pub struct VectorArena {
    pub data: Vec<f32>,
    pub dim: usize,
    mmap: Option<Arc<MmapVectorStorage>>,
    mmap_count: usize,
    mmap_overrides: HashMap<usize, Vec<f32>>,
}

impl std::fmt::Debug for VectorArena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VectorArena")
            .field("dim", &self.dim)
            .field("len", &self.len())
            .field("mmap_count", &self.mmap_count)
            .field("delta_floats", &self.data.len())
            .field("overrides", &self.mmap_overrides.len())
            .finish()
    }
}

impl VectorArena {
    pub fn new(dim: usize) -> Self {
        Self {
            data: Vec::new(),
            dim,
            mmap: None,
            mmap_count: 0,
            mmap_overrides: HashMap::new(),
        }
    }

    pub fn from_flat(data: Vec<f32>, dim: usize) -> Self {
        Self {
            data,
            dim,
            mmap: None,
            mmap_count: 0,
            mmap_overrides: HashMap::new(),
        }
    }

    /// Creates a zero-copy mmap-backed `VectorArena` over an open FP32 `.sutra` file.
    pub fn from_mmap(mmap: Arc<MmapVectorStorage>) -> Self {
        let dim = mmap.header().dimension as usize;
        let mmap_count = mmap.doc_count();
        Self {
            data: Vec::new(),
            dim,
            mmap: Some(mmap),
            mmap_count,
            mmap_overrides: HashMap::new(),
        }
    }

    #[inline]
    pub fn has_mmap_backing(&self) -> bool {
        self.mmap.is_some()
    }

    #[inline]
    pub fn mmap_count(&self) -> usize {
        self.mmap_count
    }

    #[inline]
    pub fn has_overrides(&self) -> bool {
        !self.mmap_overrides.is_empty()
    }

    #[inline]
    pub fn delta_len(&self) -> usize {
        self.data.len().checked_div(self.dim).unwrap_or(0)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.mmap_count + self.delta_len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.mmap_count == 0 && self.data.is_empty()
    }

    #[inline]
    pub fn heap_bytes(&self) -> usize {
        self.data.len() * 4
            + self
                .mmap_overrides
                .values()
                .map(|v| v.len() * 4)
                .sum::<usize>()
    }

    pub fn clear(&mut self) {
        self.data.clear();
        self.mmap = None;
        self.mmap_count = 0;
        self.mmap_overrides.clear();
    }

    pub fn shrink_to_fit(&mut self) {
        self.data.shrink_to_fit();
        self.mmap_overrides.shrink_to_fit();
    }

    pub fn reserve_delta(&mut self, additional_docs: usize) {
        self.data.reserve(additional_docs.saturating_mul(self.dim));
    }

    #[inline]
    pub fn get(&self, idx: usize) -> Option<&[f32]> {
        if idx < self.mmap_count {
            if let Some(ov) = self.mmap_overrides.get(&idx) {
                return Some(ov.as_slice());
            }
            return self
                .mmap
                .as_ref()
                .and_then(|m| m.try_get_vector_f32(idx).ok());
        }
        if self.dim == 0 {
            let delta = idx - self.mmap_count;
            return if delta < self.len() - self.mmap_count {
                Some(&[])
            } else {
                None
            };
        }
        let delta_idx = idx - self.mmap_count;
        let start = delta_idx.checked_mul(self.dim)?;
        let end = start.checked_add(self.dim)?;
        self.data.get(start..end)
    }

    #[inline]
    pub fn push_slice(&mut self, v: &[f32]) {
        self.data.extend_from_slice(v);
    }

    #[inline]
    pub fn set_slice(&mut self, idx: usize, v: &[f32]) {
        if idx < self.mmap_count {
            self.mmap_overrides.insert(idx, v.to_vec());
            return;
        }
        let delta_idx = idx - self.mmap_count;
        let start = delta_idx * self.dim;
        let end = start + self.dim;
        self.data[start..end].copy_from_slice(v);
    }

    /// Materializes all rows (mmap + overrides + delta) into a flat contiguous `Vec<f32>`.
    pub fn materialize_flat(&self) -> Vec<f32> {
        if !self.has_mmap_backing() {
            return self.data.clone();
        }
        let n = self.len();
        let mut flat = Vec::with_capacity(n * self.dim);
        for i in 0..n {
            flat.extend_from_slice(self.vec_slice(i));
        }
        flat
    }

    /// Materializes any mmap-backed rows into heap `self.data` and detaches the mmap handle.
    pub fn materialize_in_place(&mut self) {
        if !self.has_mmap_backing() {
            return;
        }
        let n = self.len();
        let mut flat = Vec::with_capacity(n * self.dim);
        for i in 0..n {
            flat.extend_from_slice(self.vec_slice(i));
        }
        self.data = flat;
        self.mmap = None;
        self.mmap_count = 0;
        self.mmap_overrides.clear();
    }

    #[inline]
    pub fn as_flat_slice(&self) -> &[f32] {
        debug_assert!(
            !self.has_mmap_backing(),
            "as_flat_slice called on mmap-backed VectorArena"
        );
        &self.data
    }

    #[inline]
    pub fn iter(&self) -> VectorArenaIter<'_> {
        VectorArenaIter {
            arena: self,
            idx: 0,
            total: self.len(),
        }
    }

    #[inline]
    pub fn par_iter(&self) -> impl IndexedParallelIterator<Item = &[f32]> + '_ {
        (0..self.len()).into_par_iter().map(|i| self.vec_slice(i))
    }
}

impl Index<usize> for VectorArena {
    type Output = [f32];

    #[inline]
    fn index(&self, idx: usize) -> &Self::Output {
        self.get(idx).expect("VectorArena index out of bounds")
    }
}

impl VectorStore for VectorArena {
    #[inline]
    fn vec_len(&self) -> usize {
        self.len()
    }

    #[inline]
    fn vec_slice(&self, idx: usize) -> &[f32] {
        self.get(idx).expect("VectorArena index out of bounds")
    }
}

/// Contiguous single-slab 8-bit Scalar Quantization arena (`u8` bytes + per-vector `(min_val, scale)`).
#[derive(Debug, Clone, Default)]
pub struct SQ8Arena {
    pub data: Vec<u8>,
    pub params: Vec<(f32, f32)>,
    pub dim: usize,
}

impl SQ8Arena {
    pub fn new(dim: usize) -> Self {
        Self {
            data: Vec::new(),
            params: Vec::new(),
            dim,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.params.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.params.is_empty()
    }

    pub fn clear(&mut self) {
        self.data.clear();
        self.params.clear();
    }

    pub fn reserve(&mut self, additional: usize) {
        self.data.reserve(additional * self.dim);
        self.params.reserve(additional);
    }

    #[inline]
    pub fn push_vec(&mut self, v: &[f32]) {
        let (min_val, scale) = quantize_sq8_into(v, &mut self.data);
        self.params.push((min_val, scale));
    }

    #[inline]
    pub fn push_raw(&mut self, bytes: &[u8], min_val: f32, scale: f32) {
        self.data.extend_from_slice(bytes);
        self.params.push((min_val, scale));
    }

    #[inline]
    pub fn set_vec(&mut self, idx: usize, v: &[f32]) {
        let mut scratch = Vec::with_capacity(self.dim);
        let (min_val, scale) = quantize_sq8_into(v, &mut scratch);
        let start = idx * self.dim;
        self.data[start..start + self.dim].copy_from_slice(&scratch);
        self.params[idx] = (min_val, scale);
    }

    #[inline]
    pub fn data_slice(&self, idx: usize) -> &[u8] {
        let start = idx * self.dim;
        &self.data[start..start + self.dim]
    }

    #[inline]
    pub fn dequantize(&self, idx: usize) -> Vec<f32> {
        let (min_val, scale) = self.params[idx];
        self.data_slice(idx)
            .iter()
            .map(|&b| min_val + (b as f32) * scale)
            .collect()
    }

    #[inline]
    pub fn try_score_idx(
        &self,
        idx: usize,
        query: &[f32],
        query_sum: f32,
        metric: Metric,
    ) -> Result<f32, SutraError> {
        let Some(&(min_val, scale)) = self.params.get(idx) else {
            return Err(SutraError::InvalidHeader(format!(
                "SQ8Arena index {} out of bounds (len={})",
                idx,
                self.params.len()
            )));
        };
        let start = idx.saturating_mul(self.dim);
        let end = start.saturating_add(self.dim);
        let Some(slice) = self.data.get(start..end) else {
            return Err(SutraError::InvalidHeader(format!(
                "SQ8Arena data slice {}..{} out of bounds (data_len={})",
                start,
                end,
                self.data.len()
            )));
        };
        sq8_score_slice(slice, min_val, scale, query, query_sum, metric)
    }

    /// Quantizes all rows of a contiguous FP32 arena directly into the flat SQ8 slab.
    pub fn from_flat_f32(flat_f32: &[f32], dim: usize) -> Self {
        if dim == 0 || flat_f32.is_empty() {
            return Self::new(dim);
        }
        let n = flat_f32.len() / dim;
        let mut arena = Self {
            data: Vec::with_capacity(n * dim),
            params: Vec::with_capacity(n),
            dim,
        };
        for row in flat_f32.chunks_exact(dim) {
            arena.push_vec(row);
        }
        arena
    }

    /// Quantizes all rows of any `VectorStore` directly into the flat SQ8 slab.
    pub fn from_store<V: VectorStore + ?Sized>(vectors: &V, dim: usize) -> Self {
        let n = vectors.vec_len();
        if dim == 0 || n == 0 {
            return Self::new(dim);
        }
        let mut arena = Self {
            data: Vec::with_capacity(n * dim),
            params: Vec::with_capacity(n),
            dim,
        };
        for i in 0..n {
            arena.push_vec(vectors.vec_slice(i));
        }
        arena
    }
}

/// Contiguous single-slab 1-bit Binary Quantization arena (`u64` words packed consecutively).
#[derive(Debug, Clone, Default)]
pub struct BQArena {
    pub bits: Vec<u64>,
    pub dim: usize,
    pub words_per_vec: usize,
}

impl BQArena {
    pub fn new(dim: usize) -> Self {
        Self {
            bits: Vec::new(),
            dim,
            words_per_vec: dim.div_ceil(64),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.bits.len().checked_div(self.words_per_vec).unwrap_or(0)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bits.is_empty()
    }

    pub fn clear(&mut self) {
        self.bits.clear();
    }

    #[inline]
    pub fn push_vec(&mut self, v: &[f32], centroid: Option<&[f32]>) {
        let start = self.bits.len();
        self.bits.resize(start + self.words_per_vec, 0u64);
        quantize_bq_into_words(v, centroid, &mut self.bits[start..start + self.words_per_vec]);
    }

    #[inline]
    pub fn set_vec(&mut self, idx: usize, v: &[f32], centroid: Option<&[f32]>) {
        let start = idx * self.words_per_vec;
        let end = start + self.words_per_vec;
        quantize_bq_into_words(v, centroid, &mut self.bits[start..end]);
    }

    #[inline]
    pub fn word_slice(&self, idx: usize) -> &[u64] {
        let start = idx * self.words_per_vec;
        &self.bits[start..start + self.words_per_vec]
    }

    #[inline]
    pub fn try_hamming_idx(&self, idx: usize, query_words: &[u64]) -> Result<u32, SutraError> {
        let start = idx.saturating_mul(self.words_per_vec);
        let end = start.saturating_add(self.words_per_vec);
        let Some(slice) = self.bits.get(start..end) else {
            return Err(SutraError::InvalidHeader(format!(
                "BQArena index {} out of bounds (len={})",
                idx,
                self.len()
            )));
        };
        try_hamming_distance_words(slice, query_words)
    }

    pub fn from_flat_f32(flat_f32: &[f32], dim: usize, centroid: Option<&[f32]>) -> Self {
        let words_per_vec = dim.div_ceil(64);
        if dim == 0 || flat_f32.is_empty() {
            return Self::new(dim);
        }
        let n = flat_f32.len() / dim;
        let mut bits = vec![0u64; n * words_per_vec];
        bits.par_chunks_exact_mut(words_per_vec)
            .zip(flat_f32.par_chunks_exact(dim))
            .for_each(|(out_words, vec_slice)| {
                quantize_bq_into_words(vec_slice, centroid, out_words);
            });
        Self {
            bits,
            dim,
            words_per_vec,
        }
    }

    pub fn from_store<V: VectorStore + ?Sized>(
        vectors: &V,
        dim: usize,
        centroid: Option<&[f32]>,
    ) -> Self {
        let words_per_vec = dim.div_ceil(64);
        let n = vectors.vec_len();
        if dim == 0 || n == 0 {
            return Self::new(dim);
        }
        let mut bits = vec![0u64; n * words_per_vec];
        bits.par_chunks_exact_mut(words_per_vec)
            .enumerate()
            .for_each(|(i, out_words)| {
                quantize_bq_into_words(vectors.vec_slice(i), centroid, out_words);
            });
        Self {
            bits,
            dim,
            words_per_vec,
        }
    }
}

/// Contiguous single-slab Product Quantization arena (`u8` codes packed `m` bytes per vector).
#[derive(Debug, Clone, Default)]
pub struct PQArena {
    pub codes: Vec<u8>,
    pub m: usize,
}

impl PQArena {
    pub fn new(m: usize) -> Self {
        Self {
            codes: Vec::new(),
            m,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.codes.len().checked_div(self.m).unwrap_or(0)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.codes.is_empty()
    }

    pub fn clear(&mut self) {
        self.codes.clear();
    }

    #[inline]
    pub fn push_codes(&mut self, c: &[u8]) {
        self.codes.extend_from_slice(c);
    }

    #[inline]
    pub fn set_codes(&mut self, idx: usize, c: &[u8]) {
        let start = idx * self.m;
        self.codes[start..start + self.m].copy_from_slice(c);
    }

    #[inline]
    pub fn code_slice(&self, idx: usize) -> &[u8] {
        let start = idx * self.m;
        &self.codes[start..start + self.m]
    }
}
