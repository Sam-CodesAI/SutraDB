use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, RwLock};

use napi::bindgen_prelude::{Either, Float32Array};
use napi::{Error, Result, Status};
use napi_derive::napi;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use _sutradb::bm25::{Analyzer, AnalyzerConfig};
use _sutradb::collection::{NativeCollection, NativeDocument, NativeSearchResult};
use _sutradb::distance::simd::detect_simd_capabilities;
use _sutradb::distance::Metric;
use _sutradb::error::SutraError;
use _sutradb::index::hnsw::{HNSWConfig, HnswQuantization};
use _sutradb::index::ivf::IVFConfig;
use _sutradb::sparse::SparseVector;
use _sutradb::storage::{index_sidecar_path, validate_collection_name, MmapVectorStorage, WriteAheadLog};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CollectionManifest {
    name: String,
    dimension: usize,
    metric: String,
    enable_wal: bool,
}

const INSERT_CHUNK_SIZE: usize = 2048;

fn sutra_err_to_napi(err: SutraError) -> Error {
    let status = match &err {
        SutraError::DimensionMismatch { .. }
        | SutraError::InvalidHeader(_)
        | SutraError::InvalidQuery(_)
        | SutraError::CollectionAlreadyExists(_)
        | SutraError::IndexNotTrained(_)
        | SutraError::Serialization(_) => Status::InvalidArg,
        _ => Status::GenericFailure,
    };
    Error::new(status, err.to_string())
}

#[inline]
fn sparse_key_to_u32(key: &str) -> u32 {
    if let Ok(idx) = key.parse::<u32>() {
        return idx;
    }
    // Deterministic 32-bit FNV-1a hash with high bit set so string keys never collide with integer indices.
    let mut h: u32 = 0x811c9dc5;
    for &b in key.as_bytes() {
        h ^= b as u32;
        h = h.wrapping_mul(0x01000193);
    }
    h | 0x8000_0000
}

fn sparse_map_to_native(map: Option<HashMap<String, f64>>) -> Result<Option<SparseVector>> {
    let Some(entries) = map else {
        return Ok(None);
    };
    let mut pairs: Vec<(u32, f32)> = Vec::with_capacity(entries.len());
    for (k, v) in entries {
        if !v.is_finite() {
            return Err(Error::new(
                Status::InvalidArg,
                "sparseVector values must be finite numbers",
            ));
        }
        let f = v as f32;
        if !f.is_finite() {
            return Err(Error::new(
                Status::InvalidArg,
                "sparseVector value overflows f32",
            ));
        }
        let idx = if let Ok(parsed) = k.parse::<i64>() {
            if parsed < 0 || parsed > u32::MAX as i64 {
                return Err(Error::new(
                    Status::InvalidArg,
                    "sparseVector integer key out of u32 range",
                ));
            }
            parsed as u32
        } else {
            sparse_key_to_u32(&k)
        };
        pairs.push((idx, f));
    }
    pairs.sort_by_key(|p| p.0);
    let idxs = pairs.iter().map(|p| p.0).collect();
    let vals = pairs.iter().map(|p| p.1).collect();
    SparseVector::try_new(idxs, vals)
        .map(Some)
        .map_err(sutra_err_to_napi)
}

fn f64_vec_to_f32(vals: Vec<f64>) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(vals.len());
    for v in vals {
        if !v.is_finite() {
            return Err(Error::new(
                Status::InvalidArg,
                "Vector contains non-finite value (NaN or Inf)",
            ));
        }
        let f = v as f32;
        if !f.is_finite() {
            return Err(Error::new(
                Status::InvalidArg,
                "Vector value overflows IEEE-754 f32 range",
            ));
        }
        out.push(f);
    }
    Ok(out)
}

fn colbert_f64_to_f32(tokens: Option<Vec<Vec<f64>>>) -> Result<Option<Vec<Vec<f32>>>> {
    let Some(toks) = tokens else {
        return Ok(None);
    };
    let mut out = Vec::with_capacity(toks.len());
    for t in toks {
        out.push(f64_vec_to_f32(t)?);
    }
    Ok(Some(out))
}

fn build_analyzer(opts: Option<AnalyzerOptions>) -> Analyzer {
    let mut config = AnalyzerConfig::default();
    if let Some(a) = opts {
        if let Some(v) = a.lowercase {
            config.lowercase = v;
        }
        if let Some(v) = a.stemmer {
            config.stemmer = v;
        }
        if let Some(v) = a.stopwords {
            config.stopwords = v;
        }
        if let Some(v) = a.language {
            config.language = v;
        }
        if let Some(v) = a.split_identifiers {
            config.split_identifiers = v;
        }
        if let Some(v) = a.cjk_bigrams {
            config.cjk_bigrams = v;
        }
    }
    Analyzer::new(config)
}

fn search_results_to_js(results: Vec<NativeSearchResult>) -> Vec<SearchResult> {
    results
        .into_iter()
        .map(|r| SearchResult {
            id: r.id,
            score: r.score as f64,
            text: r.text,
            dense_score: r.dense_score.map(|x| x as f64),
            bm25_score: r.bm25_score.map(|x| x as f64),
            sparse_score: r.sparse_score.map(|x| x as f64),
            colbert_score: r.colbert_score.map(|x| x as f64),
            namespace: r.namespace,
            metadata: r.metadata,
        })
        .collect()
}

fn native_doc_to_js(doc: &NativeDocument, vec: Option<&[f32]>) -> DocumentRecord {
    let sparse_vector = doc.sparse_vector.as_ref().map(|sv| {
        let mut map = HashMap::with_capacity(sv.indices.len());
        for (&k, &v) in sv.indices.iter().zip(sv.values.iter()) {
            map.insert(k.to_string(), v as f64);
        }
        map
    });
    let colbert_tokens = doc.colbert_tokens.as_ref().map(|toks| {
        toks.iter()
            .map(|row| row.iter().map(|&x| x as f64).collect())
            .collect()
    });
    DocumentRecord {
        id: doc.id.clone(),
        text: doc.text.clone(),
        namespace: doc.namespace.clone(),
        metadata: doc.metadata.clone(),
        vector: vec.map(|s| Float32Array::new(s.to_vec())),
        sparse_vector,
        colbert_tokens,
    }
}

fn resolve_storage_paths(persist_dir: &Path, name: &str) -> Result<(PathBuf, PathBuf, PathBuf)> {
    validate_collection_name(name).map_err(sutra_err_to_napi)?;
    let sutra_path = persist_dir.join(format!("{name}.sutra"));
    let wal_path = persist_dir.join(format!("{name}.wal"));
    let meta_path = persist_dir.join(format!("{name}.meta.json"));
    Ok((sutra_path, wal_path, meta_path))
}

fn write_manifest(
    meta_path: &Path,
    name: &str,
    dimension: usize,
    metric: &str,
    enable_wal: bool,
) -> Result<()> {
    if let Some(parent) = meta_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
    }
    let manifest = CollectionManifest {
        name: name.to_string(),
        dimension,
        metric: metric.to_string(),
        enable_wal,
    };
    let bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
    std::fs::write(meta_path, bytes)
        .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
    Ok(())
}

fn infer_wal_dimension(wal_path: &Path) -> Result<Option<usize>> {
    let mut wal = WriteAheadLog::open(wal_path).map_err(sutra_err_to_napi)?;
    let records = wal.replay().map_err(sutra_err_to_napi)?;
    for rec in records {
        if rec.op == "insert" {
            for doc in rec.docs {
                if let Some(arr) = doc.get("vector").and_then(|v| v.as_array()) {
                    if !arr.is_empty() {
                        return Ok(Some(arr.len()));
                    }
                }
            }
        }
    }
    Ok(None)
}

#[napi(object)]
#[derive(Debug, Clone, Default)]
pub struct AnalyzerOptions {
    pub lowercase: Option<bool>,
    pub stemmer: Option<bool>,
    pub stopwords: Option<bool>,
    pub language: Option<String>,
    pub split_identifiers: Option<bool>,
    pub cjk_bigrams: Option<bool>,
}

#[napi(object)]
#[derive(Debug, Clone, Default)]
pub struct CreateCollectionOptions {
    pub metric: Option<String>,
    pub enable_wal: Option<bool>,
    pub storage_path: Option<String>,
    pub analyzer: Option<AnalyzerOptions>,
}

#[napi(object)]
pub struct DocumentInput {
    pub id: Option<String>,
    pub vector: Either<Float32Array, Vec<f64>>,
    pub text: Option<String>,
    pub metadata: Option<Value>,
    pub namespace: Option<String>,
    pub sparse_vector: Option<HashMap<String, f64>>,
    pub colbert_tokens: Option<Vec<Vec<f64>>>,
}

#[napi(object)]
pub struct QueryOptions {
    pub vector: Option<Either<Float32Array, Vec<f64>>>,
    pub text: Option<String>,
    pub sparse_vector: Option<HashMap<String, f64>>,
    pub colbert_tokens: Option<Vec<Vec<f64>>>,
    pub filter: Option<Value>,
    pub namespace: Option<String>,
    pub top_k: Option<u32>,
    pub hybrid: Option<bool>,
    pub rrf_constant: Option<u32>,
    pub dense_weight: Option<f64>,
    pub bm25_weight: Option<f64>,
    pub sparse_weight: Option<f64>,
    pub colbert_weight: Option<f64>,
    pub alpha: Option<f64>,
    pub use_ann: Option<bool>,
    pub rerank_k: Option<u32>,
}

#[napi(object)]
pub struct SearchResult {
    pub id: String,
    pub score: f64,
    pub text: String,
    pub dense_score: Option<f64>,
    pub bm25_score: Option<f64>,
    pub sparse_score: Option<f64>,
    pub colbert_score: Option<f64>,
    pub namespace: Option<String>,
    pub metadata: Value,
}

#[napi(object)]
pub struct DocumentRecord {
    pub id: String,
    pub text: String,
    pub namespace: Option<String>,
    pub metadata: Value,
    pub vector: Option<Float32Array>,
    pub sparse_vector: Option<HashMap<String, f64>>,
    pub colbert_tokens: Option<Vec<Vec<f64>>>,
}

#[napi(object)]
#[derive(Debug, Clone, Default)]
pub struct HnswOptions {
    pub m: Option<u32>,
    pub ef_construction: Option<u32>,
    pub ef_search: Option<u32>,
    pub quantization: Option<String>,
}

#[napi(object)]
#[derive(Debug, Clone, Default)]
pub struct IvfOptions {
    pub n_lists: Option<u32>,
    pub nprobe: Option<u32>,
}

#[napi(object)]
#[derive(Debug, Clone, Default)]
pub struct TrainPqOptions {
    pub m: Option<u32>,
    pub max_samples: Option<u32>,
}

#[napi(object)]
#[derive(Debug, Clone, Default)]
pub struct ColbertQueryOptions {
    pub namespace: Option<String>,
    pub filter: Option<Value>,
    pub top_k: Option<u32>,
}

/// Returns the active SIMD instruction level detected on the host CPU.
#[napi]
pub fn detect_simd() -> String {
    detect_simd_capabilities().to_string()
}

/// In-process Rust SIMD hybrid vector + lexical collection.
#[napi]
pub struct Collection {
    inner: Arc<RwLock<NativeCollection>>,
}

#[napi]
impl Collection {
    #[napi(constructor)]
    pub fn new(
        name: String,
        dimension: u32,
        options: Option<CreateCollectionOptions>,
    ) -> Result<Self> {
        if dimension == 0 {
            return Err(Error::new(
                Status::InvalidArg,
                "Collection dimension must be > 0",
            ));
        }
        let opts = options.unwrap_or_default();
        let metric_str = opts.metric.as_deref().unwrap_or("cosine");
        let metric = Metric::from_str(metric_str).map_err(sutra_err_to_napi)?;
        let storage_path = opts.storage_path.map(PathBuf::from);
        let analyzer = build_analyzer(opts.analyzer);

        let col = NativeCollection::with_options(
            name,
            dimension as usize,
            metric,
            storage_path,
            opts.enable_wal,
            analyzer,
        )
        .map_err(sutra_err_to_napi)?;

        Ok(Self {
            inner: Arc::new(RwLock::new(col)),
        })
    }

    /// Zero-copy batch ingest from a flat row-major `Float32Array` (`ids.length * dimension`).
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn insert_batch(
        &self,
        vectors: Float32Array,
        ids: Vec<String>,
        texts: Vec<String>,
        metadatas: Option<Vec<Option<Value>>>,
        namespaces: Option<Vec<Option<String>>>,
        sparse_vectors: Option<Vec<Option<HashMap<String, f64>>>>,
        colbert_tokens: Option<Vec<Option<Vec<Vec<f64>>>>>,
    ) -> Result<u32> {
        let rows = ids.len();
        if rows != texts.len() {
            return Err(Error::new(
                Status::InvalidArg,
                format!("Batch length mismatch: ids={}, texts={}", rows, texts.len()),
            ));
        }
        if let Some(ref m) = metadatas {
            if !m.is_empty() && m.len() != rows {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("Batch length mismatch: ids={}, metadatas={}", rows, m.len()),
                ));
            }
        }
        if let Some(ref ns) = namespaces {
            if !ns.is_empty() && ns.len() != rows {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("Batch length mismatch: ids={}, namespaces={}", rows, ns.len()),
                ));
            }
        }
        if let Some(ref sp) = sparse_vectors {
            if !sp.is_empty() && sp.len() != rows {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("Batch length mismatch: ids={}, sparseVectors={}", rows, sp.len()),
                ));
            }
        }
        if let Some(ref cb) = colbert_tokens {
            if !cb.is_empty() && cb.len() != rows {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("Batch length mismatch: ids={}, colbertTokens={}", rows, cb.len()),
                ));
            }
        }

        let flat_slice: &[f32] = vectors.as_ref();
        if flat_slice.iter().any(|x| !x.is_finite()) {
            return Err(Error::new(
                Status::InvalidArg,
                "Vector contains non-finite value (NaN or Inf)",
            ));
        }

        if rows == 0 {
            let guard = self
                .inner
                .read()
                .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
            return Ok(guard.count() as u32);
        }

        if !flat_slice.len().is_multiple_of(rows) {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "Flat vector buffer length {} is not divisible by batch size {}",
                    flat_slice.len(),
                    rows
                ),
            ));
        }
        let cols = flat_slice.len() / rows;

        let mut final_count = 0usize;
        for start in (0..rows).step_by(INSERT_CHUNK_SIZE) {
            let end = (start + INSERT_CHUNK_SIZE).min(rows);
            let chunk_len = end - start;
            let mut native_docs = Vec::with_capacity(chunk_len);
            for i in start..end {
                if ids[i].trim().is_empty() {
                    return Err(Error::new(
                        Status::InvalidArg,
                        format!("Document id at batch index {} cannot be empty", i),
                    ));
                }
                let metadata = match metadatas.as_ref().and_then(|m| m.get(i)) {
                    Some(Some(val)) => {
                        if !val.is_object() && !val.is_null() {
                            return Err(Error::new(
                                Status::InvalidArg,
                                format!("Document '{}' metadata must be an object", ids[i]),
                            ));
                        }
                        if val.is_null() {
                            Value::Object(serde_json::Map::new())
                        } else {
                            val.clone()
                        }
                    }
                    _ => Value::Object(serde_json::Map::new()),
                };
                let namespace = namespaces.as_ref().and_then(|n| n.get(i)).cloned().flatten();
                let sparse_vector = match sparse_vectors.as_ref().and_then(|s| s.get(i)) {
                    Some(Some(sp_map)) => sparse_map_to_native(Some(sp_map.clone()))?,
                    _ => None,
                };
                let cb_toks = match colbert_tokens.as_ref().and_then(|c| c.get(i)) {
                    Some(Some(toks)) => colbert_f64_to_f32(Some(toks.clone()))?,
                    _ => None,
                };

                native_docs.push(NativeDocument {
                    id: ids[i].clone(),
                    namespace,
                    text: texts[i].clone(),
                    metadata,
                    sparse_vector,
                    colbert_tokens: cb_toks,
                });
            }

            let chunk_flat = flat_slice[start * cols..end * cols].to_vec();
            let mut guard = self
                .inner
                .write()
                .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
            final_count = guard
                .insert_flat(native_docs, chunk_flat)
                .map_err(sutra_err_to_napi)?;
        }
        Ok(final_count as u32)
    }

    #[napi]
    pub fn insert(&self, documents: Vec<DocumentInput>) -> Result<u32> {
        if documents.is_empty() {
            let guard = self
                .inner
                .read()
                .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
            return Ok(guard.count() as u32);
        }

        let mut iter = documents.into_iter();
        let mut final_count = 0usize;
        while iter.len() > 0 {
            let take = iter.len().min(INSERT_CHUNK_SIZE);
            let mut native_docs = Vec::with_capacity(take);
            let mut vecs: Vec<Vec<f32>> = Vec::with_capacity(take);

            for doc in iter.by_ref().take(take) {
                let id = doc
                    .id
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
                let vec_f32 = match doc.vector {
                    Either::A(arr) => {
                        let s: &[f32] = arr.as_ref();
                        if s.iter().any(|x| !x.is_finite()) {
                            return Err(Error::new(
                                Status::InvalidArg,
                                "Vector contains non-finite value (NaN or Inf)",
                            ));
                        }
                        s.to_vec()
                    }
                    Either::B(vals) => f64_vec_to_f32(vals)?,
                };
                let metadata = match doc.metadata {
                    Some(v) if !v.is_null() => {
                        if !v.is_object() {
                            return Err(Error::new(
                                Status::InvalidArg,
                                format!("Document '{}' metadata must be an object", id),
                            ));
                        }
                        v
                    }
                    _ => Value::Object(serde_json::Map::new()),
                };
                let sparse_vector = sparse_map_to_native(doc.sparse_vector)?;
                let colbert_tokens = colbert_f64_to_f32(doc.colbert_tokens)?;

                native_docs.push(NativeDocument {
                    id,
                    namespace: doc.namespace,
                    text: doc.text.unwrap_or_default(),
                    metadata,
                    sparse_vector,
                    colbert_tokens,
                });
                vecs.push(vec_f32);
            }

            let mut guard = self
                .inner
                .write()
                .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
            final_count = guard
                .insert(native_docs, vecs)
                .map_err(sutra_err_to_napi)?;
        }
        Ok(final_count as u32)
    }

    #[napi]
    pub fn upsert(&self, documents: Vec<DocumentInput>) -> Result<u32> {
        self.insert(documents)
    }

    #[napi]
    pub fn get(&self, doc_id: String) -> Result<Option<DocumentRecord>> {
        let guard = self
            .inner
            .read()
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        let Some(doc) = guard.get_document_by_id(&doc_id) else {
            return Ok(None);
        };
        let vec = guard.get_vector_by_id(&doc_id);
        Ok(Some(native_doc_to_js(&doc, vec.as_deref())))
    }

    #[napi]
    pub fn get_all(&self, include_vectors: Option<bool>) -> Result<Vec<DocumentRecord>> {
        let include_vecs = include_vectors.unwrap_or(true);
        let guard = self
            .inner
            .read()
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        let (_, active_docs) = guard.list_active_documents(0, usize::MAX);
        let mut out = Vec::with_capacity(active_docs.len());
        for doc in active_docs {
            let vec = if include_vecs {
                guard.get_vector_by_id(&doc.id)
            } else {
                None
            };
            out.push(native_doc_to_js(&doc, vec.as_deref()));
        }
        Ok(out)
    }

    #[napi]
    pub fn delete(&self, ids: Either<String, Vec<String>>) -> Result<u32> {
        let id_list = match ids {
            Either::A(single) => vec![single],
            Either::B(many) => many,
        };
        let mut guard = self
            .inner
            .write()
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        let deleted = guard.delete(&id_list).map_err(sutra_err_to_napi)?;
        Ok(deleted as u32)
    }

    #[napi]
    pub fn update_metadata(&self, doc_id: String, metadata: Value) -> Result<bool> {
        if !metadata.is_object() {
            return Err(Error::new(
                Status::InvalidArg,
                "metadata must be a JSON object",
            ));
        }
        let mut guard = self
            .inner
            .write()
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        guard
            .update_metadata(&doc_id, metadata)
            .map_err(sutra_err_to_napi)
    }

    #[napi]
    pub fn query(&self, options: QueryOptions) -> Result<Vec<SearchResult>> {
        // Borrow Float32Array slice directly with zero copy when possible.
        let mut owned_vec: Option<Vec<f32>> = None;
        let borrowed_f32: Option<&Float32Array> = match &options.vector {
            Some(Either::A(arr)) => Some(arr),
            Some(Either::B(vals)) => {
                owned_vec = Some(f64_vec_to_f32(vals.clone())?);
                None
            }
            None => None,
        };
        let q_vec_slice: Option<&[f32]> = match (borrowed_f32, &owned_vec) {
            (Some(arr), _) => Some(arr.as_ref()),
            (None, Some(v)) => Some(v.as_slice()),
            (None, None) => None,
        };

        let sparse_vec = sparse_map_to_native(options.sparse_vector)?;
        let colbert_tokens = colbert_f64_to_f32(options.colbert_tokens)?;
        let top_k = options.top_k.unwrap_or(10) as usize;
        let hybrid = options.hybrid.unwrap_or(true);
        let rrf_constant = options.rrf_constant.unwrap_or(60).max(1) as usize;
        let dense_weight = options.dense_weight.unwrap_or(1.0) as f32;
        let bm25_weight = options.bm25_weight.unwrap_or(1.0) as f32;
        let sparse_weight = options.sparse_weight.unwrap_or(1.0) as f32;
        let colbert_weight = options.colbert_weight.unwrap_or(1.0) as f32;
        let alpha = options.alpha.map(|a| a as f32);
        let rerank_k = options.rerank_k.map(|k| k.max(1) as usize);

        let guard = self
            .inner
            .read()
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        let results = guard
            .query_with_options(
                q_vec_slice,
                options.text.as_deref(),
                sparse_vec.as_ref(),
                colbert_tokens.as_deref(),
                options.namespace.as_deref(),
                options.filter.as_ref(),
                top_k,
                hybrid,
                alpha,
                rrf_constant,
                dense_weight,
                bm25_weight,
                sparse_weight,
                colbert_weight,
                options.use_ann,
                rerank_k,
            )
            .map_err(sutra_err_to_napi)?;
        Ok(search_results_to_js(results))
    }

    #[napi]
    pub fn query_colbert(
        &self,
        query_tokens: Vec<Vec<f64>>,
        options: Option<ColbertQueryOptions>,
    ) -> Result<Vec<SearchResult>> {
        let opts = options.unwrap_or_default();
        let tokens = colbert_f64_to_f32(Some(query_tokens))?.unwrap_or_default();
        let top_k = opts.top_k.unwrap_or(10) as usize;

        let guard = self
            .inner
            .read()
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        let results = guard
            .query_colbert(
                &tokens,
                opts.namespace.as_deref(),
                opts.filter.as_ref(),
                top_k,
            )
            .map_err(sutra_err_to_napi)?;
        Ok(search_results_to_js(results))
    }

    #[napi]
    pub fn build_hnsw(&self, options: Option<HnswOptions>) -> Result<()> {
        let opts = options.unwrap_or_default();
        let quant = HnswQuantization::from_str_opt(opts.quantization.as_deref())
            .map_err(sutra_err_to_napi)?;
        let m = opts.m.unwrap_or(16).max(2) as usize;
        let ef_construction = opts.ef_construction.unwrap_or(200).max(4) as usize;
        let ef_search = opts.ef_search.unwrap_or(64).max(1) as usize;
        let cfg = HNSWConfig {
            m,
            m0: m * 2,
            ef_construction,
            ef_search,
            ml: 1.0 / (m as f64).ln(),
            seed: 42,
        };

        let mut guard = self
            .inner
            .write()
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        guard
            .build_hnsw_with_quantization(Some(cfg), quant)
            .map_err(sutra_err_to_napi)
    }

    #[napi]
    pub fn build_ivf(&self, options: Option<IvfOptions>) -> Result<()> {
        let opts = options.unwrap_or_default();
        let cfg = opts.n_lists.map(|nl| IVFConfig {
            n_lists: nl.max(1) as usize,
            nprobe: opts.nprobe.unwrap_or(16).max(1) as usize,
            kmeans_iters: 25,
            seed: 42,
        });
        let mut guard = self
            .inner
            .write()
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        guard.build_ivf(cfg).map_err(sutra_err_to_napi)
    }

    #[napi]
    pub fn enable_bq(&self) -> Result<()> {
        let mut guard = self
            .inner
            .write()
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        guard.enable_bq();
        Ok(())
    }

    #[napi]
    pub fn enable_sq8(&self) -> Result<()> {
        let mut guard = self
            .inner
            .write()
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        guard.enable_sq8();
        Ok(())
    }

    #[napi]
    pub fn train_pq(&self, options: Option<TrainPqOptions>) -> Result<()> {
        let opts = options.unwrap_or_default();
        let m = opts.m.map(|v| v as usize);
        let max_samples = opts.max_samples.map(|v| v as usize);
        let mut guard = self
            .inner
            .write()
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        guard.train_pq(m, max_samples).map_err(sutra_err_to_napi)
    }

    #[napi]
    pub fn enable_pq(&self) -> Result<()> {
        let mut guard = self
            .inner
            .write()
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        guard.enable_pq().map_err(sutra_err_to_napi)
    }

    #[napi]
    pub fn compact(&self) -> Result<u32> {
        let mut guard = self
            .inner
            .write()
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        let before = guard.documents.len();
        guard.compact().map_err(sutra_err_to_napi)?;
        let after = guard.documents.len();
        Ok(before.saturating_sub(after) as u32)
    }

    #[napi]
    pub fn save(&self, path: Option<String>) -> Result<i64> {
        let mut guard = self
            .inner
            .write()
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        let bytes = guard.save(path.as_deref()).map_err(sutra_err_to_napi)?;
        Ok(bytes as i64)
    }

    #[napi]
    pub fn load(&self, path: Option<String>) -> Result<u32> {
        let mut guard = self
            .inner
            .write()
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        let count = guard.load(path.as_deref()).map_err(sutra_err_to_napi)?;
        Ok(count as u32)
    }

    #[napi]
    pub fn verify_checksum(&self, path: Option<String>) -> Result<()> {
        let guard = self
            .inner
            .read()
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        let target = match path {
            Some(p) => PathBuf::from(p),
            None => guard.storage_path.clone().ok_or_else(|| {
                Error::new(Status::InvalidArg, "No storage path configured for collection")
            })?,
        };
        let storage = MmapVectorStorage::open_lazy(&target).map_err(sutra_err_to_napi)?;
        storage.verify_checksum().map_err(sutra_err_to_napi)
    }

    #[napi]
    pub fn stats(&self) -> Result<Value> {
        let guard = self
            .inner
            .read()
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        Ok(guard.stats())
    }

    #[napi]
    pub fn count(&self) -> Result<u32> {
        let guard = self
            .inner
            .read()
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        Ok(guard.count() as u32)
    }
}

/// Top-level embedded database manager for disk-backed or in-memory collections.
#[napi(js_name = "SutraDB")]
pub struct SutraDB {
    persist_dir: Option<PathBuf>,
    collections: Arc<RwLock<HashMap<String, Arc<RwLock<NativeCollection>>>>>,
}

#[napi]
impl SutraDB {
    #[napi(constructor)]
    pub fn new(data_dir: Option<String>) -> Result<Self> {
        let persist_dir = match data_dir {
            Some(dir) if !dir.trim().is_empty() => {
                let p = PathBuf::from(dir);
                std::fs::create_dir_all(&p)
                    .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
                Some(p)
            }
            _ => None,
        };
        Ok(Self {
            persist_dir,
            collections: Arc::new(RwLock::new(HashMap::new())),
        })
    }

    #[napi]
    pub fn create_collection(
        &self,
        name: String,
        dimension: Option<u32>,
        options: Option<CreateCollectionOptions>,
    ) -> Result<Collection> {
        validate_collection_name(&name).map_err(sutra_err_to_napi)?;
        let dim = dimension.unwrap_or(384);
        if dim == 0 {
            return Err(Error::new(
                Status::InvalidArg,
                "Collection dimension must be > 0",
            ));
        }
        let opts = options.unwrap_or_default();
        let metric_str = opts.metric.as_deref().unwrap_or("cosine");
        let metric = Metric::from_str(metric_str).map_err(sutra_err_to_napi)?;
        let analyzer = build_analyzer(opts.analyzer);

        let mut map = self
            .collections
            .write()
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        if map.contains_key(&name) {
            return Err(sutra_err_to_napi(SutraError::CollectionAlreadyExists(name)));
        }

        let (storage_path, enable_wal) = if let Some(ref dir) = self.persist_dir {
            let (sutra_path, wal_path, meta_path) = resolve_storage_paths(dir, &name)?;
            if sutra_path.is_file() || wal_path.is_file() || meta_path.is_file() {
                return Err(sutra_err_to_napi(SutraError::CollectionAlreadyExists(name)));
            }
            let ew = opts.enable_wal.unwrap_or(true);
            write_manifest(&meta_path, &name, dim as usize, metric_str, ew)?;
            (Some(sutra_path), ew)
        } else {
            let sp = opts.storage_path.map(PathBuf::from);
            let ew = opts.enable_wal.unwrap_or_else(|| sp.is_some());
            (sp, ew)
        };

        let col = NativeCollection::with_options(
            name.clone(),
            dim as usize,
            metric,
            storage_path,
            Some(enable_wal),
            analyzer,
        )
        .map_err(sutra_err_to_napi)?;
        let arc = Arc::new(RwLock::new(col));
        map.insert(name, Arc::clone(&arc));
        Ok(Collection { inner: arc })
    }

    #[napi]
    pub fn get_collection(&self, name: String) -> Result<Collection> {
        validate_collection_name(&name).map_err(sutra_err_to_napi)?;
        {
            let map = self
                .collections
                .read()
                .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
            if let Some(arc) = map.get(&name) {
                return Ok(Collection {
                    inner: Arc::clone(arc),
                });
            }
        }

        let Some(ref dir) = self.persist_dir else {
            return Err(sutra_err_to_napi(SutraError::CollectionNotFound(name)));
        };

        let (sutra_path, wal_path, meta_path) = resolve_storage_paths(dir, &name)?;
        let manifest: Option<CollectionManifest> = if meta_path.is_file() {
            std::fs::read(&meta_path)
                .ok()
                .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        } else {
            None
        };

        let lsm_dir = _sutradb::storage::lsm_dir_for_storage(&sutra_path);
        let lsm_manifest_path = _sutradb::storage::manifest_path_for(&lsm_dir);

        let loaded_col = if lsm_manifest_path.is_file() {
            let lsm_m = _sutradb::storage::CollectionManifest::load(&lsm_manifest_path)
                .map_err(sutra_err_to_napi)?
                .ok_or_else(|| sutra_err_to_napi(SutraError::CollectionNotFound(name.clone())))?;
            let dim = if lsm_m.dimension > 0 {
                lsm_m.dimension
            } else {
                manifest.as_ref().map(|m| m.dimension).unwrap_or(1)
            };
            let metric_str = if !lsm_m.metric.is_empty() {
                lsm_m.metric.as_str()
            } else {
                manifest.as_ref().map(|m| m.metric.as_str()).unwrap_or("cosine")
            };
            let metric = Metric::from_str(metric_str).map_err(sutra_err_to_napi)?;
            let enable_wal = manifest
                .as_ref()
                .map(|m| m.enable_wal)
                .unwrap_or_else(|| wal_path.is_file());
            let mut col = NativeCollection::new(
                name.clone(),
                dim,
                metric,
                Some(sutra_path.clone()),
                enable_wal,
            )
            .map_err(sutra_err_to_napi)?;
            col.load(Some(&sutra_path)).map_err(sutra_err_to_napi)?;
            col
        } else if sutra_path.is_file() {
            let storage = MmapVectorStorage::open_lazy(&sutra_path).map_err(sutra_err_to_napi)?;
            let header = storage.header().clone();
            let dim = header.dimension as usize;
            let metric = Metric::from_str(&header.metric).map_err(sutra_err_to_napi)?;
            drop(storage);

            let enable_wal = manifest
                .as_ref()
                .map(|m| m.enable_wal)
                .unwrap_or_else(|| wal_path.is_file());
            let mut col = NativeCollection::new(
                name.clone(),
                dim,
                metric,
                Some(sutra_path.clone()),
                enable_wal,
            )
            .map_err(sutra_err_to_napi)?;
            col.load(Some(&sutra_path)).map_err(sutra_err_to_napi)?;
            col
        } else if let Some(ref m) = manifest {
            if m.dimension == 0 {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("Collection '{}' manifest has dimension 0", name),
                ));
            }
            let metric = Metric::from_str(&m.metric).map_err(sutra_err_to_napi)?;
            let mut col = NativeCollection::new(
                name.clone(),
                m.dimension,
                metric,
                Some(sutra_path),
                m.enable_wal || wal_path.is_file(),
            )
            .map_err(sutra_err_to_napi)?;
            if wal_path.is_file() {
                col.replay_wal_file(&wal_path).map_err(sutra_err_to_napi)?;
            }
            col
        } else if wal_path.is_file() {
            let Some(dim) = infer_wal_dimension(&wal_path)? else {
                return Err(sutra_err_to_napi(SutraError::CollectionNotFound(name)));
            };
            let mut col = NativeCollection::new(
                name.clone(),
                dim,
                Metric::Cosine,
                Some(sutra_path),
                true,
            )
            .map_err(sutra_err_to_napi)?;
            col.replay_wal_file(&wal_path).map_err(sutra_err_to_napi)?;
            col
        } else {
            return Err(sutra_err_to_napi(SutraError::CollectionNotFound(name)));
        };

        let mut map = self
            .collections
            .write()
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        if let Some(existing) = map.get(&name) {
            return Ok(Collection {
                inner: Arc::clone(existing),
            });
        }
        let arc = Arc::new(RwLock::new(loaded_col));
        map.insert(name, Arc::clone(&arc));
        Ok(Collection { inner: arc })
    }

    #[napi]
    pub fn get_or_create_collection(
        &self,
        name: String,
        dimension: Option<u32>,
        options: Option<CreateCollectionOptions>,
    ) -> Result<Collection> {
        match self.get_collection(name.clone()) {
            Ok(col) => Ok(col),
            Err(_) => self.create_collection(name, dimension, options),
        }
    }

    #[napi]
    pub fn list_collections(&self) -> Result<Vec<String>> {
        let mut names = BTreeSet::new();
        {
            let map = self
                .collections
                .read()
                .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
            for k in map.keys() {
                names.insert(k.clone());
            }
        }
        if let Some(ref dir) = self.persist_dir {
            if dir.is_dir() {
                if let Ok(entries) = std::fs::read_dir(dir) {
                    for entry in entries.flatten() {
                        let path = entry.path();
                        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                            continue;
                        };
                        let candidate = if path.is_dir() {
                            fname.strip_suffix(".lsm")
                        } else if path.is_file() {
                            fname
                                .strip_suffix(".sutra")
                                .or_else(|| fname.strip_suffix(".wal"))
                                .or_else(|| fname.strip_suffix(".meta.json"))
                        } else {
                            None
                        };
                        if let Some(stem) = candidate {
                            if validate_collection_name(stem).is_ok() {
                                names.insert(stem.to_string());
                            }
                        }
                    }
                }
            }
        }
        Ok(names.into_iter().collect())
    }

    #[napi]
    pub fn drop_collection(&self, name: String) -> Result<bool> {
        validate_collection_name(&name).map_err(sutra_err_to_napi)?;
        let removed = {
            let mut map = self
                .collections
                .write()
                .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
            map.remove(&name).is_some()
        };
        let mut dropped = removed;

        if let Some(ref dir) = self.persist_dir {
            let (sutra_path, wal_path, meta_path) = resolve_storage_paths(dir, &name)?;
            let idx_path = index_sidecar_path(&sutra_path);
            for path in [&sutra_path, &idx_path, &wal_path, &meta_path] {
                if path.is_file() {
                    std::fs::remove_file(path)
                        .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
                    dropped = true;
                }
            }
            let lsm_dir = _sutradb::storage::lsm_dir_for_storage(&sutra_path);
            if lsm_dir.is_dir() {
                std::fs::remove_dir_all(&lsm_dir)
                    .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
                dropped = true;
            }
        }

        Ok(dropped)
    }
}
