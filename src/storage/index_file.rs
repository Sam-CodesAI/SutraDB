use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use crc32fast::Hasher;
use roaring::RoaringBitmap;

use crate::bm25::{Analyzer, AnalyzerConfig, BM25Index};
use crate::colbert::ColbertCentroids;
use crate::distance::pq::PQCodebook;
use crate::distance::{BQArena, Metric, PQArena};
use crate::error::SutraError;
use crate::filter::SecondaryMetadataIndex;
use crate::index::hnsw::{HNSWConfig, HNSWIndex, HnswQuantization};
use crate::index::ivf::{IVFConfig, IVFIndex};

pub const IDX_MAGIC: &[u8; 8] = b"SUTRAIDX";
pub const IDX_VERSION_V1: u32 = 1;
pub const IDX_VERSION: u32 = 2;
pub const IDX_HEADER_SIZE: usize = 64;

const SECTION_HNSW: u8 = 1;
const SECTION_IVF: u8 = 2;
const SECTION_BQ: u8 = 3;
const SECTION_PQ: u8 = 4;
const SECTION_COLBERT_CENTROIDS: u8 = 5;
const SECTION_METADATA_INDEX: u8 = 6;
const SECTION_BM25: u8 = 7;
const SECTION_DOC_DIRECTORY: u8 = 8;

/// Returns the canonical index sidecar path `<primary>.idx` (e.g. `foo.sutra.idx`).
pub fn index_sidecar_path<P: AsRef<Path>>(primary_path: P) -> PathBuf {
    let mut os = primary_path.as_ref().as_os_str().to_os_string();
    os.push(".idx");
    PathBuf::from(os)
}

fn temp_sidecar_path(idx_path: &Path) -> PathBuf {
    let mut os = idx_path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

/// Borrowed document directory metadata for lazy mmap `.sutra` payload decoding.
pub struct PersistedDocDirectory<'a> {
    pub ids: &'a [String],
    pub namespaces: Vec<(u32, &'a str)>,
    pub payload_offsets: &'a [(u64, u32)],
    pub multimodal_docs: &'a RoaringBitmap,
}

/// Owned document directory restored from `SUTRAIDX v2`.
pub struct DocDirectory {
    pub ids: Vec<String>,
    pub namespaces: HashMap<usize, String>,
    pub payload_offsets: Vec<(u64, u32)>,
    pub multimodal_docs: RoaringBitmap,
}

/// Borrowed references to all optional built/trained indexes for persistence.
pub struct PersistedIndexes<'a> {
    pub hnsw: Option<&'a HNSWIndex>,
    pub ivf: Option<&'a IVFIndex>,
    pub bq: Option<(&'a BQArena, Option<&'a [f32]>)>,
    pub pq: Option<(&'a PQArena, &'a PQCodebook)>,
    pub colbert_centroids: Option<(usize, &'a ColbertCentroids)>,
    pub metadata_index: Option<&'a SecondaryMetadataIndex>,
    pub bm25: Option<&'a BM25Index>,
    pub doc_directory: Option<PersistedDocDirectory<'a>>,
    pub dirty_index: bool,
}

impl<'a> PersistedIndexes<'a> {
    pub fn is_empty(&self) -> bool {
        self.hnsw.is_none()
            && self.ivf.is_none()
            && self.bq.is_none()
            && self.pq.is_none()
            && self.colbert_centroids.is_none()
            && self.metadata_index.is_none()
            && self.bm25.is_none()
            && self.doc_directory.is_none()
    }
}

/// Owned index structures restored directly from `.sutra.idx`.
pub struct RestoredIndexes {
    pub hnsw: Option<HNSWIndex>,
    pub ivf: Option<IVFIndex>,
    pub bq: Option<(BQArena, Option<Vec<f32>>)>,
    pub pq: Option<(PQArena, PQCodebook)>,
    pub colbert_centroids: Option<(usize, ColbertCentroids)>,
    pub metadata_index: Option<SecondaryMetadataIndex>,
    pub bm25: Option<BM25Index>,
    pub doc_directory: Option<DocDirectory>,
    pub dirty_index: bool,
}

struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_exact(&mut self, len: usize) -> Result<&'a [u8], SutraError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| SutraError::InvalidHeader("Index section length overflow".into()))?;
        if end > self.buf.len() {
            return Err(SutraError::InvalidHeader(
                "Truncated index section payload".into(),
            ));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, SutraError> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, SutraError> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes(b.try_into().unwrap()))
    }

    fn read_i32(&mut self) -> Result<i32, SutraError> {
        let b = self.read_exact(4)?;
        Ok(i32::from_le_bytes(b.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64, SutraError> {
        let b = self.read_exact(8)?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }

    fn read_f64(&mut self) -> Result<f64, SutraError> {
        let b = self.read_exact(8)?;
        Ok(f64::from_le_bytes(b.try_into().unwrap()))
    }

    fn read_f32(&mut self) -> Result<f32, SutraError> {
        let b = self.read_exact(4)?;
        Ok(f32::from_le_bytes(b.try_into().unwrap()))
    }

    fn read_string(&mut self) -> Result<String, SutraError> {
        let len = self.read_usize_checked()?;
        let bytes = self.read_exact(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_string)
            .map_err(|_| SutraError::InvalidHeader("Invalid UTF-8 string in index section".into()))
    }

    fn read_usize_checked(&mut self) -> Result<usize, SutraError> {
        usize::try_from(self.read_u32()?)
            .map_err(|_| SutraError::InvalidHeader("u32 length overflows usize".into()))
    }

    fn read_bounded_count(
        &mut self,
        min_bytes_per_item: usize,
        label: &str,
    ) -> Result<usize, SutraError> {
        let count = self.read_usize_checked()?;
        let min_bytes = count.checked_mul(min_bytes_per_item).ok_or_else(|| {
            SutraError::InvalidHeader(format!("{} count overflows remaining payload bytes", label))
        })?;
        if min_bytes > self.remaining() {
            return Err(SutraError::InvalidHeader(format!(
                "{} count ({}) exceeds remaining payload bytes ({})",
                label,
                count,
                self.remaining()
            )));
        }
        Ok(count)
    }

    fn read_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, SutraError> {
        let byte_len = count
            .checked_mul(4)
            .ok_or_else(|| SutraError::InvalidHeader("f32 vector byte length overflow".into()))?;
        let raw = self.read_exact(byte_len)?;
        let (chunks, _) = raw.as_chunks::<4>();
        let mut out = Vec::with_capacity(count);
        for &chunk in chunks {
            out.push(f32::from_le_bytes(chunk));
        }
        Ok(out)
    }

    fn read_u32_vec(&mut self, count: usize) -> Result<Vec<u32>, SutraError> {
        let byte_len = count
            .checked_mul(4)
            .ok_or_else(|| SutraError::InvalidHeader("u32 vector byte length overflow".into()))?;
        let raw = self.read_exact(byte_len)?;
        let (chunks, _) = raw.as_chunks::<4>();
        let mut out = Vec::with_capacity(count);
        for &chunk in chunks {
            out.push(u32::from_le_bytes(chunk));
        }
        Ok(out)
    }
}

fn push_u32_slice(out: &mut Vec<u8>, slice: &[u32]) {
    out.reserve(slice.len() * 4);
    for &v in slice {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_f32_slice(out: &mut Vec<u8>, slice: &[f32]) {
    out.reserve(slice.len() * 4);
    for &v in slice {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn encode_hnsw(hnsw: &HNSWIndex) -> Result<Vec<u8>, SutraError> {
    let mut out = Vec::with_capacity(1024);
    out.extend_from_slice(&(hnsw.config.m as u32).to_le_bytes());
    out.extend_from_slice(&(hnsw.config.m0 as u32).to_le_bytes());
    out.extend_from_slice(&(hnsw.config.ef_construction as u32).to_le_bytes());
    out.extend_from_slice(&(hnsw.config.ef_search as u32).to_le_bytes());
    out.extend_from_slice(&hnsw.config.ml.to_le_bytes());
    out.extend_from_slice(&hnsw.config.seed.to_le_bytes());

    match hnsw.entry_point {
        Some(ep) => {
            out.push(1);
            out.extend_from_slice(&ep.to_le_bytes());
        }
        None => {
            out.push(0);
            out.extend_from_slice(&0u32.to_le_bytes());
        }
    }
    out.extend_from_slice(&(hnsw.max_level as u32).to_le_bytes());

    out.extend_from_slice(&(hnsw.node_levels.len() as u32).to_le_bytes());
    for lvl_opt in &hnsw.node_levels {
        let encoded: i32 = match lvl_opt {
            Some(l) => i32::try_from(*l)
                .map_err(|_| SutraError::InvalidHeader("HNSW node level overflows i32".into()))?,
            None => -1,
        };
        out.extend_from_slice(&encoded.to_le_bytes());
    }

    out.extend_from_slice(&(hnsw.layers.len() as u32).to_le_bytes());
    for layer in &hnsw.layers {
        out.extend_from_slice(&(layer.len() as u32).to_le_bytes());
        for nbrs in layer {
            out.extend_from_slice(&(nbrs.len() as u32).to_le_bytes());
            push_u32_slice(&mut out, nbrs);
        }
    }

    let mut bitmap_bytes = Vec::with_capacity(hnsw.tombstones.serialized_size());
    hnsw.tombstones
        .serialize_into(&mut bitmap_bytes)
        .map_err(|e| SutraError::Serialization(e.to_string()))?;
    out.extend_from_slice(&(bitmap_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&bitmap_bytes);
    out.push(hnsw.quantization.to_u8());
    Ok(out)
}

fn decode_hnsw(payload: &[u8]) -> Result<HNSWIndex, SutraError> {
    let mut r = ByteReader::new(payload);
    let m = r.read_usize_checked()?;
    let m0 = r.read_usize_checked()?;
    let ef_construction = r.read_usize_checked()?;
    let ef_search = r.read_usize_checked()?;
    let ml = r.read_f64()?;
    let seed = r.read_u64()?;
    let config = HNSWConfig {
        m,
        m0,
        ef_construction,
        ef_search,
        ml,
        seed,
    };

    let has_ep = r.read_u8()?;
    let ep_val = r.read_u32()?;
    let entry_point = if has_ep != 0 { Some(ep_val) } else { None };
    let max_level = r.read_usize_checked()?;

    let node_levels_len = r.read_bounded_count(4, "HNSW node_levels")?;
    let mut node_levels = Vec::with_capacity(node_levels_len);
    for _ in 0..node_levels_len {
        let v = r.read_i32()?;
        if v < -1 {
            return Err(SutraError::InvalidHeader(format!(
                "Invalid HNSW node level encoding: {}",
                v
            )));
        }
        node_levels.push(if v < 0 { None } else { Some(v as usize) });
    }

    let num_layers = r.read_bounded_count(4, "HNSW layers")?;
    let mut layers = Vec::with_capacity(num_layers);
    for _ in 0..num_layers {
        let num_nodes = r.read_bounded_count(4, "HNSW layer nodes")?;
        let mut layer = Vec::with_capacity(num_nodes);
        for _ in 0..num_nodes {
            let deg = r.read_usize_checked()?;
            layer.push(r.read_u32_vec(deg)?);
        }
        layers.push(layer);
    }

    let tomb_len = r.read_usize_checked()?;
    let tomb_bytes = r.read_exact(tomb_len)?;
    let tombstones = RoaringBitmap::deserialize_from(tomb_bytes)
        .map_err(|e| SutraError::InvalidHeader(format!("Corrupt HNSW tombstones: {}", e)))?;

    let quantization = if r.remaining() == 0 {
        HnswQuantization::Fp32
    } else if r.remaining() == 1 {
        HnswQuantization::from_u8(r.read_u8()?)?
    } else {
        return Err(SutraError::InvalidHeader(
            "Trailing bytes in HNSW index section".into(),
        ));
    };

    if let Some(ep) = entry_point {
        if (ep as usize) >= node_levels.len() || layers.is_empty() || max_level >= layers.len() {
            return Err(SutraError::InvalidHeader(
                "HNSW entry_point or max_level out of bounds".into(),
            ));
        }
    }
    for layer in &layers {
        if layer.len() != node_levels.len() {
            return Err(SutraError::InvalidHeader(
                "HNSW layer node count mismatch".into(),
            ));
        }
        for nbrs in layer {
            for &nbr in nbrs {
                if (nbr as usize) >= node_levels.len() {
                    return Err(SutraError::InvalidHeader(
                        "HNSW neighbor ID out of bounds".into(),
                    ));
                }
            }
        }
    }

    Ok(HNSWIndex::from_persisted_with_quantization(
        config,
        quantization,
        entry_point,
        max_level,
        layers,
        node_levels,
        tombstones,
    ))
}

fn encode_ivf(ivf: &IVFIndex) -> Vec<u8> {
    let mut out = Vec::with_capacity(512);
    out.extend_from_slice(&(ivf.config.n_lists as u32).to_le_bytes());
    out.extend_from_slice(&(ivf.config.nprobe as u32).to_le_bytes());
    out.extend_from_slice(&(ivf.config.kmeans_iters as u32).to_le_bytes());
    out.extend_from_slice(&ivf.config.seed.to_le_bytes());
    out.push(ivf.metric.to_u8());
    out.push(u8::from(ivf.is_trained));
    out.extend_from_slice(&(ivf.n_vectors as u32).to_le_bytes());

    let num_centroids = ivf.centroids.len() as u32;
    let centroid_dim = ivf.centroids.first().map_or(0, Vec::len) as u32;
    out.extend_from_slice(&num_centroids.to_le_bytes());
    out.extend_from_slice(&centroid_dim.to_le_bytes());
    for c in &ivf.centroids {
        push_f32_slice(&mut out, c);
    }

    let mut list_entries: Vec<(&usize, &Vec<u32>)> = ivf.inverted_lists.iter().collect();
    list_entries.sort_by_key(|(&k, _)| k);
    out.extend_from_slice(&(list_entries.len() as u32).to_le_bytes());
    for (&list_id, docs) in list_entries {
        out.extend_from_slice(&(list_id as u32).to_le_bytes());
        out.extend_from_slice(&(docs.len() as u32).to_le_bytes());
        push_u32_slice(&mut out, docs);
    }
    out
}

fn decode_ivf(payload: &[u8]) -> Result<IVFIndex, SutraError> {
    let mut r = ByteReader::new(payload);
    let config = IVFConfig {
        n_lists: r.read_usize_checked()?,
        nprobe: r.read_usize_checked()?,
        kmeans_iters: r.read_usize_checked()?,
        seed: r.read_u64()?,
    };
    let metric = Metric::from_u8(r.read_u8()?)?;
    let is_trained = r.read_u8()? != 0;
    let n_vectors = r.read_usize_checked()?;

    let num_centroids = r.read_usize_checked()?;
    let centroid_dim = r.read_usize_checked()?;
    let min_cent_bytes = num_centroids
        .checked_mul(centroid_dim)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| SutraError::InvalidHeader("IVF centroids byte size overflow".into()))?;
    if min_cent_bytes > r.remaining() {
        return Err(SutraError::InvalidHeader(
            "IVF centroids exceed remaining payload bytes".into(),
        ));
    }
    let mut centroids = Vec::with_capacity(num_centroids);
    for _ in 0..num_centroids {
        centroids.push(r.read_f32_vec(centroid_dim)?);
    }

    let num_lists = r.read_bounded_count(8, "IVF inverted_lists")?;
    let mut inverted_lists = HashMap::with_capacity(num_lists);
    for _ in 0..num_lists {
        let list_id = r.read_usize_checked()?;
        let len = r.read_usize_checked()?;
        inverted_lists.insert(list_id, r.read_u32_vec(len)?);
    }

    if r.remaining() != 0 {
        return Err(SutraError::InvalidHeader(
            "Trailing bytes in IVF index section".into(),
        ));
    }

    Ok(IVFIndex {
        config,
        metric,
        centroids,
        inverted_lists,
        is_trained,
        n_vectors,
    })
}

fn encode_bq(arena: &BQArena, centroid: Option<&[f32]>) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + arena.bits.len() * 8);
    out.extend_from_slice(&(arena.dim as u32).to_le_bytes());
    out.extend_from_slice(&(arena.words_per_vec as u32).to_le_bytes());
    out.extend_from_slice(&(arena.bits.len() as u64).to_le_bytes());
    for &w in &arena.bits {
        out.extend_from_slice(&w.to_le_bytes());
    }
    match centroid {
        Some(c) => {
            out.push(1);
            out.extend_from_slice(&(c.len() as u32).to_le_bytes());
            push_f32_slice(&mut out, c);
        }
        None => {
            out.push(0);
        }
    }
    out
}

fn decode_bq(payload: &[u8]) -> Result<(BQArena, Option<Vec<f32>>), SutraError> {
    let mut r = ByteReader::new(payload);
    let dim = r.read_usize_checked()?;
    let words_per_vec = r.read_usize_checked()?;
    let num_words = usize::try_from(r.read_u64()?)
        .map_err(|_| SutraError::InvalidHeader("BQ word count overflows usize".into()))?;
    let raw_words_bytes = num_words
        .checked_mul(8)
        .ok_or_else(|| SutraError::InvalidHeader("BQ byte length overflow".into()))?;
    let words_slice = r.read_exact(raw_words_bytes)?;
    let (word_chunks, _) = words_slice.as_chunks::<8>();
    let mut bits = Vec::with_capacity(num_words);
    for &chunk in word_chunks {
        bits.push(u64::from_le_bytes(chunk));
    }

    let has_centroid = r.read_u8()?;
    let centroid = if has_centroid != 0 {
        let len = r.read_usize_checked()?;
        Some(r.read_f32_vec(len)?)
    } else {
        None
    };

    if r.remaining() != 0 {
        return Err(SutraError::InvalidHeader(
            "Trailing bytes in BQ index section".into(),
        ));
    }

    Ok((
        BQArena {
            bits,
            dim,
            words_per_vec,
        },
        centroid,
    ))
}

fn encode_pq(arena: &PQArena, cb: &PQCodebook) -> Vec<u8> {
    let codebook_floats: usize = cb.centroids.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(32 + codebook_floats * 4 + arena.codes.len());
    out.extend_from_slice(&(cb.dimension as u32).to_le_bytes());
    out.extend_from_slice(&(cb.m as u32).to_le_bytes());
    out.extend_from_slice(&(cb.k as u32).to_le_bytes());
    out.extend_from_slice(&(cb.sub_dim as u32).to_le_bytes());
    out.extend_from_slice(&(cb.centroids.len() as u32).to_le_bytes());
    for sub in &cb.centroids {
        out.extend_from_slice(&(sub.len() as u32).to_le_bytes());
        push_f32_slice(&mut out, sub);
    }
    out.extend_from_slice(&(arena.m as u32).to_le_bytes());
    out.extend_from_slice(&(arena.codes.len() as u64).to_le_bytes());
    out.extend_from_slice(&arena.codes);
    out
}

fn decode_pq(payload: &[u8]) -> Result<(PQArena, PQCodebook), SutraError> {
    let mut r = ByteReader::new(payload);
    let dimension = r.read_usize_checked()?;
    let m = r.read_usize_checked()?;
    let k = r.read_usize_checked()?;
    let sub_dim = r.read_usize_checked()?;
    let num_subs = r.read_bounded_count(4, "PQ centroids")?;
    let mut centroids = Vec::with_capacity(num_subs);
    for _ in 0..num_subs {
        let len = r.read_usize_checked()?;
        centroids.push(r.read_f32_vec(len)?);
    }
    let arena_m = r.read_usize_checked()?;
    let codes_len = usize::try_from(r.read_u64()?)
        .map_err(|_| SutraError::InvalidHeader("PQ codes length overflows usize".into()))?;
    let codes = r.read_exact(codes_len)?.to_vec();

    if r.remaining() != 0 {
        return Err(SutraError::InvalidHeader(
            "Trailing bytes in PQ index section".into(),
        ));
    }

    if m == 0 || k == 0 || k > 256 || sub_dim == 0 || num_subs != m || arena_m != m || dimension != m.saturating_mul(sub_dim) {
        return Err(SutraError::InvalidHeader(
            "Invalid PQ codebook geometry".into(),
        ));
    }
    let expected_sub_len = k.checked_mul(sub_dim).ok_or_else(|| {
        SutraError::InvalidHeader("PQ codebook subvector table overflow".into())
    })?;
    for sub in &centroids {
        if sub.len() != expected_sub_len {
            return Err(SutraError::InvalidHeader(
                "PQ codebook subvector length mismatch".into(),
            ));
        }
    }
    if !codes.len().is_multiple_of(arena_m) {
        return Err(SutraError::InvalidHeader(
            "PQ codes length is not a multiple of m".into(),
        ));
    }

    Ok((
        PQArena { codes, m: arena_m },
        PQCodebook {
            dimension,
            m,
            k,
            sub_dim,
            centroids,
        },
    ))
}

fn encode_colbert_centroids(token_dim: usize, cc: &ColbertCentroids) -> Vec<u8> {
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(&(token_dim as u32).to_le_bytes());
    let num_centroids = cc.centroids.len() as u32;
    let centroid_dim = cc.centroids.first().map_or(0, Vec::len) as u32;
    out.extend_from_slice(&num_centroids.to_le_bytes());
    out.extend_from_slice(&centroid_dim.to_le_bytes());
    for c in &cc.centroids {
        push_f32_slice(&mut out, c);
    }
    let mut postings_entries: Vec<(&usize, &Vec<u32>)> = cc.postings.iter().collect();
    postings_entries.sort_by_key(|(&k, _)| k);
    out.extend_from_slice(&(postings_entries.len() as u32).to_le_bytes());
    for (&c_idx, docs) in postings_entries {
        out.extend_from_slice(&(c_idx as u32).to_le_bytes());
        out.extend_from_slice(&(docs.len() as u32).to_le_bytes());
        push_u32_slice(&mut out, docs);
    }
    out
}

fn decode_colbert_centroids(payload: &[u8]) -> Result<(usize, ColbertCentroids), SutraError> {
    let mut r = ByteReader::new(payload);
    let token_dim = r.read_usize_checked()?;
    let num_centroids = r.read_usize_checked()?;
    let centroid_dim = r.read_usize_checked()?;
    let min_cent_bytes = num_centroids
        .checked_mul(centroid_dim)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| SutraError::InvalidHeader("ColBERT centroids byte size overflow".into()))?;
    if min_cent_bytes > r.remaining() {
        return Err(SutraError::InvalidHeader(
            "ColBERT centroids exceed remaining payload bytes".into(),
        ));
    }
    let mut centroids = Vec::with_capacity(num_centroids);
    for _ in 0..num_centroids {
        centroids.push(r.read_f32_vec(centroid_dim)?);
    }
    let num_postings = r.read_bounded_count(8, "ColBERT postings")?;
    let mut postings = HashMap::with_capacity(num_postings);
    for _ in 0..num_postings {
        let c_idx = r.read_usize_checked()?;
        let len = r.read_usize_checked()?;
        postings.insert(c_idx, r.read_u32_vec(len)?);
    }

    if r.remaining() != 0 {
        return Err(SutraError::InvalidHeader(
            "Trailing bytes in ColBERT centroids section".into(),
        ));
    }

    Ok((
        token_dim,
        ColbertCentroids {
            centroids,
            postings,
        },
    ))
}

fn push_string(out: &mut Vec<u8>, s: &str) -> Result<(), SutraError> {
    let bytes = s.as_bytes();
    let len = u32::try_from(bytes.len())
        .map_err(|_| SutraError::InvalidHeader("String length overflows u32".into()))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(bytes);
    Ok(())
}

fn push_roaring(out: &mut Vec<u8>, bm: &RoaringBitmap) -> Result<(), SutraError> {
    let len_pos = out.len();
    out.extend_from_slice(&0u32.to_le_bytes());
    bm.serialize_into(&mut *out)
        .map_err(|e| SutraError::Serialization(e.to_string()))?;
    let payload_len = u32::try_from(out.len() - len_pos - 4)
        .map_err(|_| SutraError::InvalidHeader("RoaringBitmap length overflows u32".into()))?;
    out[len_pos..len_pos + 4].copy_from_slice(&payload_len.to_le_bytes());
    Ok(())
}

fn read_roaring(r: &mut ByteReader<'_>) -> Result<RoaringBitmap, SutraError> {
    let len = r.read_usize_checked()?;
    let bytes = r.read_exact(len)?;
    RoaringBitmap::deserialize_from(bytes)
        .map_err(|e| SutraError::InvalidHeader(format!("Corrupt RoaringBitmap: {}", e)))
}

fn encode_metadata_index(idx: &SecondaryMetadataIndex) -> Result<Vec<u8>, SutraError> {
    let mut out = Vec::with_capacity(4096);
    let doc_count = u32::try_from(idx.doc_count())
        .map_err(|_| SutraError::InvalidHeader("Metadata index doc_count overflows u32".into()))?;
    out.extend_from_slice(&doc_count.to_le_bytes());
    push_roaring(&mut out, idx.all_docs())?;

    let cat = idx.categorical_map();
    out.extend_from_slice(&(cat.len() as u32).to_le_bytes());
    for (field, val_map) in cat {
        push_string(&mut out, field)?;
        out.extend_from_slice(&(val_map.len() as u32).to_le_bytes());
        for (val, bm) in val_map {
            push_string(&mut out, val)?;
            push_roaring(&mut out, bm)?;
        }
    }

    let num = idx.numerical_map();
    out.extend_from_slice(&(num.len() as u32).to_le_bytes());
    for (field, btree) in num {
        push_string(&mut out, field)?;
        out.extend_from_slice(&(btree.len() as u32).to_le_bytes());
        for (&sort_key, bm) in btree {
            out.extend_from_slice(&sort_key.to_le_bytes());
            push_roaring(&mut out, bm)?;
        }
    }

    let exists = idx.field_exists_map();
    out.extend_from_slice(&(exists.len() as u32).to_le_bytes());
    for (field, bm) in exists {
        push_string(&mut out, field)?;
        push_roaring(&mut out, bm)?;
    }

    Ok(out)
}

fn decode_metadata_index(payload: &[u8]) -> Result<SecondaryMetadataIndex, SutraError> {
    let mut r = ByteReader::new(payload);
    let doc_count = r.read_usize_checked()?;
    let all_docs = read_roaring(&mut r)?;

    let cat_fields = r.read_bounded_count(8, "Metadata categorical fields")?;
    let mut categorical = HashMap::with_capacity(cat_fields);
    for _ in 0..cat_fields {
        let field = r.read_string()?;
        let val_count = r.read_bounded_count(8, "Metadata categorical values")?;
        let mut val_map = HashMap::with_capacity(val_count);
        for _ in 0..val_count {
            let val = r.read_string()?;
            let bm = read_roaring(&mut r)?;
            val_map.insert(val, bm);
        }
        categorical.insert(field, val_map);
    }

    let num_fields = r.read_bounded_count(8, "Metadata numerical fields")?;
    let mut numerical = HashMap::with_capacity(num_fields);
    for _ in 0..num_fields {
        let field = r.read_string()?;
        let key_count = r.read_bounded_count(12, "Metadata numerical keys")?;
        let mut btree = BTreeMap::new();
        for _ in 0..key_count {
            let sort_key = r.read_u64()?;
            let bm = read_roaring(&mut r)?;
            btree.insert(sort_key, bm);
        }
        numerical.insert(field, btree);
    }

    let exists_fields = r.read_bounded_count(8, "Metadata exists fields")?;
    let mut field_exists = HashMap::with_capacity(exists_fields);
    for _ in 0..exists_fields {
        let field = r.read_string()?;
        let bm = read_roaring(&mut r)?;
        field_exists.insert(field, bm);
    }

    if r.remaining() != 0 {
        return Err(SutraError::InvalidHeader(
            "Trailing bytes in metadata index section".into(),
        ));
    }

    Ok(SecondaryMetadataIndex::from_persisted(
        categorical,
        numerical,
        field_exists,
        all_docs,
        doc_count,
    ))
}

fn encode_bm25(bm25: &BM25Index) -> Result<Vec<u8>, SutraError> {
    let mut out = Vec::with_capacity(8192);
    out.extend_from_slice(&bm25.k1.to_le_bytes());
    out.extend_from_slice(&bm25.b.to_le_bytes());

    let cfg = &bm25.analyzer.config;
    out.push(u8::from(cfg.lowercase));
    out.push(u8::from(cfg.stemmer));
    out.push(u8::from(cfg.stopwords));
    out.push(u8::from(cfg.split_identifiers));
    out.push(u8::from(cfg.cjk_bigrams));
    push_string(&mut out, &cfg.language)?;

    out.extend_from_slice(&bm25.doc_count.to_le_bytes());
    out.extend_from_slice(&bm25.total_length.to_le_bytes());
    out.extend_from_slice(&(bm25.stale_postings() as u64).to_le_bytes());

    let slots = bm25.doc_lengths.len();
    if bm25.doc_active.len() != slots || bm25.doc_generations.len() != slots {
        return Err(SutraError::InvalidHeader("BM25 parallel array length mismatch".into()));
    }
    let slots_u32 = u32::try_from(slots)
        .map_err(|_| SutraError::InvalidHeader("BM25 slot_count overflows u32".into()))?;
    out.extend_from_slice(&slots_u32.to_le_bytes());
    push_u32_slice(&mut out, &bm25.doc_lengths);
    push_u32_slice(&mut out, &bm25.doc_generations);

    let packed_len = slots.div_ceil(8);
    let active_start = out.len();
    out.resize(active_start + packed_len, 0u8);
    for (i, &active) in bm25.doc_active.iter().enumerate() {
        if active {
            out[active_start + (i >> 3)] |= 1u8 << (i & 7);
        }
    }

    push_roaring(&mut out, &bm25.tombstones)?;

    let term_count = u32::try_from(bm25.inverted_index.len())
        .map_err(|_| SutraError::InvalidHeader("BM25 term count overflows u32".into()))?;
    out.extend_from_slice(&term_count.to_le_bytes());
    for (term, postings) in &bm25.inverted_index {
        push_string(&mut out, term)?;
        let df = *bm25.doc_frequencies.get(term).unwrap_or(&0);
        out.extend_from_slice(&df.to_le_bytes());
        let p_len = u32::try_from(postings.len())
            .map_err(|_| SutraError::InvalidHeader("BM25 postings length overflows u32".into()))?;
        out.extend_from_slice(&p_len.to_le_bytes());
        out.reserve(postings.len() * 12);
        for &(doc_idx, tf, gen) in postings {
            out.extend_from_slice(&doc_idx.to_le_bytes());
            out.extend_from_slice(&tf.to_le_bytes());
            out.extend_from_slice(&gen.to_le_bytes());
        }
    }

    // Encode any doc_frequencies entry absent from inverted_index (edge consistency)
    let mut extra_dfs: Vec<(&String, u32)> = Vec::new();
    for (term, &df) in &bm25.doc_frequencies {
        if !bm25.inverted_index.contains_key(term) {
            extra_dfs.push((term, df));
        }
    }
    out.extend_from_slice(&(extra_dfs.len() as u32).to_le_bytes());
    for (term, df) in extra_dfs {
        push_string(&mut out, term)?;
        out.extend_from_slice(&df.to_le_bytes());
    }

    Ok(out)
}

fn decode_bm25(payload: &[u8]) -> Result<BM25Index, SutraError> {
    let mut r = ByteReader::new(payload);
    let k1 = r.read_f32()?;
    let b = r.read_f32()?;

    let lowercase = r.read_u8()? != 0;
    let stemmer = r.read_u8()? != 0;
    let stopwords = r.read_u8()? != 0;
    let split_identifiers = r.read_u8()? != 0;
    let cjk_bigrams = r.read_u8()? != 0;
    let language = r.read_string()?;
    let analyzer = Analyzer::new(AnalyzerConfig {
        lowercase,
        stemmer,
        stopwords,
        language,
        split_identifiers,
        cjk_bigrams,
    });

    let doc_count = r.read_u32()?;
    let total_length = r.read_u64()?;
    let stale_postings = usize::try_from(r.read_u64()?)
        .map_err(|_| SutraError::InvalidHeader("BM25 stale_postings overflows usize".into()))?;

    let slots = r.read_usize_checked()?;
    let doc_lengths = r.read_u32_vec(slots)?;
    let doc_generations = r.read_u32_vec(slots)?;
    let packed_bytes = r.read_exact(slots.div_ceil(8))?;
    let mut doc_active = Vec::with_capacity(slots);
    for i in 0..slots {
        doc_active.push(((packed_bytes[i >> 3] >> (i & 7)) & 1) != 0);
    }

    let tombstones = read_roaring(&mut r)?;

    let term_count = r.read_bounded_count(12, "BM25 terms")?;
    let mut inverted_index = HashMap::with_capacity(term_count);
    let mut doc_frequencies = HashMap::with_capacity(term_count);
    for _ in 0..term_count {
        let term = r.read_string()?;
        let df = r.read_u32()?;
        let p_len = r.read_usize_checked()?;
        let raw_bytes = r.read_exact(
            p_len
                .checked_mul(12)
                .ok_or_else(|| SutraError::InvalidHeader("BM25 postings byte len overflow".into()))?,
        )?;
        let mut postings = Vec::with_capacity(p_len);
        let (chunks, _) = raw_bytes.as_chunks::<12>();
        for &chunk in chunks {
            let doc_idx = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
            let tf = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
            let gen = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
            postings.push((doc_idx, tf, gen));
        }
        if df > 0 {
            doc_frequencies.insert(term.clone(), df);
        }
        inverted_index.insert(term, postings);
    }

    let extra_df_count = r.read_usize_checked()?;
    for _ in 0..extra_df_count {
        let term = r.read_string()?;
        let df = r.read_u32()?;
        doc_frequencies.insert(term, df);
    }

    if r.remaining() != 0 {
        return Err(SutraError::InvalidHeader(
            "Trailing bytes in BM25 section".into(),
        ));
    }

    Ok(BM25Index::from_persisted(
        k1,
        b,
        doc_count,
        doc_lengths,
        doc_active,
        doc_generations,
        tombstones,
        total_length,
        analyzer,
        inverted_index,
        doc_frequencies,
        stale_postings,
    ))
}

fn encode_doc_directory(dir: &PersistedDocDirectory<'_>) -> Result<Vec<u8>, SutraError> {
    if dir.ids.len() != dir.payload_offsets.len() {
        return Err(SutraError::InvalidHeader(
            "Document directory IDs and payload_offsets length mismatch".into(),
        ));
    }
    let count = u32::try_from(dir.ids.len())
        .map_err(|_| SutraError::InvalidHeader("Doc directory count overflows u32".into()))?;

    let mut out = Vec::with_capacity(dir.ids.len() * 28 + 64);
    out.extend_from_slice(&count.to_le_bytes());

    for &(off, len) in dir.payload_offsets {
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
    }

    for id in dir.ids {
        push_string(&mut out, id)?;
    }

    let ns_count = u32::try_from(dir.namespaces.len())
        .map_err(|_| SutraError::InvalidHeader("Namespace count overflows u32".into()))?;
    out.extend_from_slice(&ns_count.to_le_bytes());
    for &(doc_idx, ns) in &dir.namespaces {
        out.extend_from_slice(&doc_idx.to_le_bytes());
        push_string(&mut out, ns)?;
    }

    push_roaring(&mut out, dir.multimodal_docs)?;
    Ok(out)
}

fn decode_doc_directory(payload: &[u8]) -> Result<DocDirectory, SutraError> {
    let mut r = ByteReader::new(payload);
    let doc_count = r.read_usize_checked()?;

    let off_bytes_len = doc_count
        .checked_mul(12)
        .ok_or_else(|| SutraError::InvalidHeader("Doc directory offsets byte len overflow".into()))?;
    let raw_offsets = r.read_exact(off_bytes_len)?;
    let mut payload_offsets = Vec::with_capacity(doc_count);
    let (chunks, _) = raw_offsets.as_chunks::<12>();
    for &chunk in chunks {
        let off = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
        let len = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
        payload_offsets.push((off, len));
    }

    let mut ids = Vec::with_capacity(doc_count);
    for _ in 0..doc_count {
        ids.push(r.read_string()?);
    }

    let ns_count = r.read_bounded_count(8, "Doc directory namespaces")?;
    let mut namespaces = HashMap::with_capacity(ns_count);
    for _ in 0..ns_count {
        let idx = r.read_usize_checked()?;
        if idx >= doc_count {
            return Err(SutraError::InvalidHeader(
                "Doc directory namespace index out of bounds".into(),
            ));
        }
        let ns = r.read_string()?;
        namespaces.insert(idx, ns);
    }

    let multimodal_docs = read_roaring(&mut r)?;

    if r.remaining() != 0 {
        return Err(SutraError::InvalidHeader(
            "Trailing bytes in doc directory section".into(),
        ));
    }

    Ok(DocDirectory {
        ids,
        namespaces,
        payload_offsets,
        multimodal_docs,
    })
}

fn write_section(writer: &mut impl Write, tag: u8, payload: &[u8]) -> Result<(), SutraError> {
    let mut hasher = Hasher::new();
    hasher.update(payload);
    let payload_crc = hasher.finalize();

    let mut framing = [0u8; 16];
    framing[0] = tag;
    // bytes 1..4 reserved
    framing[4..12].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    framing[12..16].copy_from_slice(&payload_crc.to_le_bytes());

    writer.write_all(&framing)?;
    writer.write_all(payload)?;
    Ok(())
}

/// Atomic writer/reader for versioned `.sutra.idx` sidecars with header + per-section CRC32.
pub struct IndexStorage;

impl IndexStorage {
    /// Atomically persists built/trained indexes alongside `primary_path` (or removes any stale sidecar if empty).
    pub fn write_for_parent<P: AsRef<Path>>(
        primary_path: P,
        doc_count: u32,
        dimension: u32,
        parent_crc32: u32,
        indexes: &PersistedIndexes<'_>,
    ) -> Result<u64, SutraError> {
        let idx_path = index_sidecar_path(&primary_path);
        if indexes.is_empty() {
            if idx_path.exists() {
                std::fs::remove_file(&idx_path)?;
            }
            return Ok(0);
        }

        let mut sections: Vec<(u8, Vec<u8>)> = Vec::new();
        if let Some(hnsw) = indexes.hnsw {
            sections.push((SECTION_HNSW, encode_hnsw(hnsw)?));
        }
        if let Some(ivf) = indexes.ivf {
            sections.push((SECTION_IVF, encode_ivf(ivf)));
        }
        if let Some((arena, centroid)) = indexes.bq {
            sections.push((SECTION_BQ, encode_bq(arena, centroid)));
        }
        if let Some((arena, cb)) = indexes.pq {
            sections.push((SECTION_PQ, encode_pq(arena, cb)));
        }
        if let Some((token_dim, cc)) = indexes.colbert_centroids {
            sections.push((SECTION_COLBERT_CENTROIDS, encode_colbert_centroids(token_dim, cc)));
        }
        if let Some(meta_idx) = indexes.metadata_index {
            sections.push((SECTION_METADATA_INDEX, encode_metadata_index(meta_idx)?));
        }
        if let Some(bm25) = indexes.bm25 {
            sections.push((SECTION_BM25, encode_bm25(bm25)?));
        }
        if let Some(ref doc_dir) = indexes.doc_directory {
            sections.push((SECTION_DOC_DIRECTORY, encode_doc_directory(doc_dir)?));
        }

        let mut header = [0u8; IDX_HEADER_SIZE];
        header[0..8].copy_from_slice(IDX_MAGIC);
        header[8..12].copy_from_slice(&IDX_VERSION.to_le_bytes());
        header[12..16].copy_from_slice(&doc_count.to_le_bytes());
        header[16..20].copy_from_slice(&dimension.to_le_bytes());
        header[20..24].copy_from_slice(&parent_crc32.to_le_bytes());
        header[24..28].copy_from_slice(&(sections.len() as u32).to_le_bytes());
        header[28] = u8::from(indexes.dirty_index);

        let mut h_hasher = Hasher::new();
        h_hasher.update(&header[0..60]);
        let h_crc = h_hasher.finalize();
        header[60..64].copy_from_slice(&h_crc.to_le_bytes());

        if let Some(parent) = idx_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let temp_path = temp_sidecar_path(&idx_path);
        {
            let file = File::create(&temp_path)?;
            let mut writer = BufWriter::with_capacity(256 * 1024, file);
            writer.write_all(&header)?;
            for (tag, payload) in &sections {
                write_section(&mut writer, *tag, payload)?;
            }
            writer.flush()?;
            writer.get_ref().sync_data()?;
        }

        std::fs::rename(&temp_path, &idx_path)?;
        Ok(std::fs::metadata(&idx_path)?.len())
    }

    /// Reads and verifies `.sutra.idx` if present and matching `primary_path`'s header.
    /// Returns `Ok(None)` when no sidecar exists or when a valid sidecar belongs to an older/external
    /// `.sutra` rewrite (graceful V2/V3/V4 fallback). Returns `Err` on corrupted header/section CRC32.
    pub fn read_for_parent<P: AsRef<Path>>(
        primary_path: P,
        expected_doc_count: u32,
        expected_dimension: u32,
        expected_parent_crc32: u32,
    ) -> Result<Option<RestoredIndexes>, SutraError> {
        let idx_path = index_sidecar_path(&primary_path);
        if !idx_path.exists() {
            return Ok(None);
        }

        let file = File::open(&idx_path)?;
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        if mmap.len() < IDX_HEADER_SIZE {
            return Err(SutraError::InvalidHeader(
                "Index sidecar smaller than 64-byte header".into(),
            ));
        }

        if &mmap[0..8] != IDX_MAGIC {
            return Err(SutraError::InvalidHeader(
                "Invalid index sidecar magic".into(),
            ));
        }

        let stored_hcrc = u32::from_le_bytes(mmap[60..64].try_into().unwrap());
        let mut h_hasher = Hasher::new();
        h_hasher.update(&mmap[0..60]);
        let computed_hcrc = h_hasher.finalize();
        if computed_hcrc != stored_hcrc {
            return Err(SutraError::InvalidHeader(format!(
                "Index sidecar header CRC32 mismatch: expected {}, got {}",
                stored_hcrc, computed_hcrc
            )));
        }

        let version = u32::from_le_bytes(mmap[8..12].try_into().unwrap());
        if version != IDX_VERSION_V1 && version != IDX_VERSION {
            return Err(SutraError::InvalidHeader(format!(
                "Unsupported index sidecar version: {}",
                version
            )));
        }

        let doc_count = u32::from_le_bytes(mmap[12..16].try_into().unwrap());
        let dimension = u32::from_le_bytes(mmap[16..20].try_into().unwrap());
        let parent_crc32 = u32::from_le_bytes(mmap[20..24].try_into().unwrap());
        let section_count = u32::from_le_bytes(mmap[24..28].try_into().unwrap()) as usize;
        let dirty_index = mmap[28] != 0;

        // If the parent .sutra file was rewritten externally without updating .sutra.idx, ignore stale sidecar cleanly.
        if doc_count != expected_doc_count
            || dimension != expected_dimension
            || parent_crc32 != expected_parent_crc32
        {
            return Ok(None);
        }

        let mut restored = RestoredIndexes {
            hnsw: None,
            ivf: None,
            bq: None,
            pq: None,
            colbert_centroids: None,
            metadata_index: None,
            bm25: None,
            doc_directory: None,
            dirty_index,
        };

        let mut offset = IDX_HEADER_SIZE;
        for _ in 0..section_count {
            let hdr_end = offset
                .checked_add(16)
                .ok_or_else(|| SutraError::InvalidHeader("Section offset overflow".into()))?;
            if hdr_end > mmap.len() {
                return Err(SutraError::InvalidHeader(
                    "Truncated index sidecar section header".into(),
                ));
            }
            let tag = mmap[offset];
            let payload_len = usize::try_from(u64::from_le_bytes(
                mmap[offset + 4..offset + 12].try_into().unwrap(),
            ))
            .map_err(|_| SutraError::InvalidHeader("Section payload length overflow".into()))?;
            let stored_crc = u32::from_le_bytes(mmap[offset + 12..offset + 16].try_into().unwrap());

            let payload_end = hdr_end
                .checked_add(payload_len)
                .ok_or_else(|| SutraError::InvalidHeader("Section payload end overflow".into()))?;
            if payload_end > mmap.len() {
                return Err(SutraError::InvalidHeader(
                    "Truncated index sidecar section payload".into(),
                ));
            }

            let payload = &mmap[hdr_end..payload_end];
            let mut hasher = Hasher::new();
            hasher.update(payload);
            let computed_crc = hasher.finalize();
            if computed_crc != stored_crc {
                return Err(SutraError::InvalidHeader(format!(
                    "Index sidecar section {} CRC32 mismatch: expected {}, got {}",
                    tag, stored_crc, computed_crc
                )));
            }

            match tag {
                SECTION_HNSW => restored.hnsw = Some(decode_hnsw(payload)?),
                SECTION_IVF => restored.ivf = Some(decode_ivf(payload)?),
                SECTION_BQ => restored.bq = Some(decode_bq(payload)?),
                SECTION_PQ => restored.pq = Some(decode_pq(payload)?),
                SECTION_COLBERT_CENTROIDS => {
                    restored.colbert_centroids = Some(decode_colbert_centroids(payload)?)
                }
                SECTION_METADATA_INDEX => {
                    restored.metadata_index = Some(decode_metadata_index(payload)?)
                }
                SECTION_BM25 => restored.bm25 = Some(decode_bm25(payload)?),
                SECTION_DOC_DIRECTORY => {
                    restored.doc_directory = Some(decode_doc_directory(payload)?)
                }
                unknown => {
                    return Err(SutraError::InvalidHeader(format!(
                        "Unknown index sidecar section tag: {}",
                        unknown
                    )));
                }
            }

            offset = payload_end;
        }

        if offset != mmap.len() {
            return Err(SutraError::InvalidHeader(
                "Trailing bytes in index sidecar file".into(),
            ));
        }

        Ok(Some(restored))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corrupt_huge_element_counts_fail_without_oom_or_panic() {
        let mut hnsw_bad = Vec::new();
        for _ in 0..4 {
            hnsw_bad.extend_from_slice(&16u32.to_le_bytes());
        }
        hnsw_bad.extend_from_slice(&0.5f64.to_le_bytes());
        hnsw_bad.extend_from_slice(&42u64.to_le_bytes());
        hnsw_bad.push(0u8);
        hnsw_bad.extend_from_slice(&0u32.to_le_bytes());
        hnsw_bad.extend_from_slice(&0u32.to_le_bytes());
        hnsw_bad.extend_from_slice(&u32::MAX.to_le_bytes()); // node_levels_len = 4B on tiny slice
        assert!(decode_hnsw(&hnsw_bad).is_err());

        let mut ivf_bad = Vec::new();
        for _ in 0..3 {
            ivf_bad.extend_from_slice(&4u32.to_le_bytes());
        }
        ivf_bad.extend_from_slice(&1u64.to_le_bytes());
        ivf_bad.push(0u8);
        ivf_bad.push(1u8);
        ivf_bad.extend_from_slice(&0u32.to_le_bytes());
        ivf_bad.extend_from_slice(&u32::MAX.to_le_bytes()); // num_centroids
        ivf_bad.extend_from_slice(&128u32.to_le_bytes());
        assert!(decode_ivf(&ivf_bad).is_err());

        let mut dir_bad = Vec::new();
        dir_bad.extend_from_slice(&u32::MAX.to_le_bytes()); // doc_count
        assert!(decode_doc_directory(&dir_bad).is_err());
    }
}
