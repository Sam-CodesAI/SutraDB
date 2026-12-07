use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;
use serde_json::Value;
use tonic::metadata::MetadataValue;
use tonic::transport::{Channel, Endpoint};

use crate::bm25::BM25Index;
use crate::collection::{
    merge_segment_query_outputs, NativeCollection, NativeDocument, NativeSearchResult,
};
use crate::cluster::hash_ring::{hash_key, ConsistentHashRing};
use crate::error::SutraError;
use crate::grpc::proto;
use crate::grpc::proto::sutra_service_client::SutraServiceClient;
use crate::storage::SegmentQueryOutput;

/// Shard descriptor holding local collection instance and replica metadata.
pub struct Shard {
    pub shard_id: String,
    pub collection_name: String,
    pub collection: Arc<Mutex<NativeCollection>>,
}

/// Remote shard endpoint reachable over Tonic gRPC.
#[derive(Debug, Clone)]
pub struct RemoteShard {
    pub shard_id: String,
    pub collection_name: String,
    pub endpoint: String,
    pub bearer_token: Option<String>,
    pub api_key: Option<String>,
}

type PartitionedBatches = HashMap<String, (Vec<NativeDocument>, Vec<Vec<f32>>)>;

fn normalize_grpc_endpoint(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_string()
    } else {
        format!("http://{}", trimmed)
    }
}

fn validate_query_inputs(
    vector: Option<&[f32]>,
    sparse_vector: Option<&crate::sparse::SparseVector>,
    colbert_tokens: Option<&[Vec<f32>]>,
) -> Result<(), SutraError> {
    if let Some(v) = vector {
        if v.iter().any(|x| !x.is_finite()) {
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
            if tok.is_empty() || tok.iter().any(|x| !x.is_finite()) {
                return Err(SutraError::InvalidQuery(
                    "Query ColBERT tokens must be non-empty and finite".into(),
                ));
            }
        }
    }
    Ok(())
}

fn native_doc_to_proto(doc: NativeDocument, vector: Vec<f32>) -> proto::Document {
    let metadata_json = if doc.metadata.is_null() {
        None
    } else {
        serde_json::to_string(&doc.metadata).ok()
    };
    let sparse_vector = doc.sparse_vector.map(|sv| proto::SparseVector {
        indices: sv.indices,
        values: sv.values,
    });
    let colbert_tokens = doc.colbert_tokens.map(|tokens| proto::MultiVector {
        vectors: tokens
            .into_iter()
            .map(|values| proto::Vector { values })
            .collect(),
    });
    proto::Document {
        id: doc.id,
        vector,
        text: if doc.text.is_empty() {
            None
        } else {
            Some(doc.text)
        },
        sparse_vector,
        metadata_json,
        namespace: doc.namespace,
        colbert_tokens,
    }
}

fn proto_result_to_native(r: proto::SearchResult) -> NativeSearchResult {
    let metadata = r
        .metadata_json
        .as_deref()
        .and_then(|s| serde_json::from_str::<Value>(s).ok())
        .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
    NativeSearchResult {
        id: r.id,
        score: r.score,
        text: r.text.unwrap_or_default(),
        metadata,
        dense_score: r.dense_score,
        bm25_score: r.bm25_score,
        sparse_score: r.sparse_score,
        colbert_score: r.colbert_score,
        namespace: r.namespace,
    }
}

fn proto_response_to_segment_output(resp: proto::QueryResponse) -> SegmentQueryOutput {
    let direct_hits = resp.results.into_iter().map(proto_result_to_native).collect();
    let dense_candidates = resp
        .dense_candidates
        .into_iter()
        .map(|r| {
            let nr = proto_result_to_native(r);
            let sc = nr.dense_score.unwrap_or(nr.score);
            (nr, sc)
        })
        .collect();
    let bm25_candidates = resp
        .bm25_candidates
        .into_iter()
        .map(|r| {
            let nr = proto_result_to_native(r);
            let sc = nr.bm25_score.unwrap_or(nr.score);
            (nr, sc)
        })
        .collect();
    let sparse_candidates = resp
        .sparse_candidates
        .into_iter()
        .map(|r| {
            let nr = proto_result_to_native(r);
            let sc = nr.sparse_score.unwrap_or(nr.score);
            (nr, sc)
        })
        .collect();
    let colbert_candidates = resp
        .colbert_candidates
        .into_iter()
        .map(|r| {
            let nr = proto_result_to_native(r);
            let sc = nr.colbert_score.unwrap_or(nr.score);
            (nr, sc)
        })
        .collect();
    SegmentQueryOutput {
        direct_hits,
        dense_candidates,
        bm25_candidates,
        sparse_candidates,
        colbert_candidates,
    }
}

/// Coordinates distributed multi-shard writes and scatter-gather hybrid queries across
/// both local in-process shards and networked remote Tonic gRPC shards.
pub struct ClusterCoordinator {
    pub node_id: String,
    pub hash_ring: Arc<RwLock<ConsistentHashRing>>,
    pub shards: Arc<RwLock<HashMap<String, Shard>>>,
    pub remote_shards: Arc<RwLock<HashMap<String, RemoteShard>>>,
    remote_clients: Arc<tokio::sync::RwLock<HashMap<String, SutraServiceClient<Channel>>>>,
    connect_timeout: Duration,
    request_timeout: Duration,
}

impl ClusterCoordinator {
    pub fn new(node_id: &str, vnodes_per_node: usize) -> Self {
        Self::with_timeouts(
            node_id,
            vnodes_per_node,
            Duration::from_secs(5),
            Duration::from_secs(30),
        )
    }

    pub fn with_timeouts(
        node_id: &str,
        vnodes_per_node: usize,
        connect_timeout: Duration,
        request_timeout: Duration,
    ) -> Self {
        // Do NOT add the coordinator's own node_id to the hash ring.
        // Only actual shard nodes should be ring members so that routing
        // never lands on the coordinator itself (which holds no data).
        let ring = ConsistentHashRing::new(vnodes_per_node);

        Self {
            node_id: node_id.to_string(),
            hash_ring: Arc::new(RwLock::new(ring)),
            shards: Arc::new(RwLock::new(HashMap::new())),
            remote_shards: Arc::new(RwLock::new(HashMap::new())),
            remote_clients: Arc::new(tokio::sync::RwLock::new(HashMap::new())),
            connect_timeout: connect_timeout.max(Duration::from_millis(50)),
            request_timeout: request_timeout.max(Duration::from_millis(50)),
        }
    }

    /// Registers a new local in-process logical shard on this coordinator.
    pub fn register_shard(&self, shard_id: &str, collection: NativeCollection) {
        let col_name = collection.name.clone();
        let shard = Shard {
            shard_id: shard_id.to_string(),
            collection_name: col_name,
            collection: Arc::new(Mutex::new(collection)),
        };

        let mut shards = self.shards.write().unwrap_or_else(|p| p.into_inner());
        shards.insert(shard_id.to_string(), shard);

        let mut ring = self.hash_ring.write().unwrap_or_else(|p| p.into_inner());
        ring.add_node(shard_id);
    }

    /// Registers a remote shard reachable over Tonic gRPC (`http://host:port`),
    /// optionally propagating `Authorization: Bearer <token>` and `x-api-key` headers.
    pub fn register_remote_shard(
        &self,
        shard_id: &str,
        collection_name: &str,
        endpoint: &str,
        bearer_token: Option<&str>,
        api_key: Option<&str>,
    ) {
        let remote = RemoteShard {
            shard_id: shard_id.to_string(),
            collection_name: collection_name.to_string(),
            endpoint: normalize_grpc_endpoint(endpoint),
            bearer_token: bearer_token.map(|s| s.to_string()),
            api_key: api_key.map(|s| s.to_string()),
        };

        let mut remotes = self
            .remote_shards
            .write()
            .unwrap_or_else(|p| p.into_inner());
        remotes.insert(shard_id.to_string(), remote);

        let mut ring = self.hash_ring.write().unwrap_or_else(|p| p.into_inner());
        ring.add_node(shard_id);
    }

    async fn get_remote_client(
        &self,
        endpoint: &str,
    ) -> Result<SutraServiceClient<Channel>, SutraError> {
        {
            let guard = self.remote_clients.read().await;
            if let Some(client) = guard.get(endpoint) {
                return Ok(client.clone());
            }
        }
        let ep = Endpoint::from_shared(endpoint.to_string())
            .map_err(|e| SutraError::InvalidQuery(format!("Invalid shard URI '{}': {}", endpoint, e)))?
            .connect_timeout(self.connect_timeout)
            .timeout(self.request_timeout)
            .tcp_keepalive(Some(Duration::from_secs(30)))
            .http2_keep_alive_interval(Duration::from_secs(15))
            .keep_alive_timeout(Duration::from_secs(5));
        let channel = ep
            .connect()
            .await
            .map_err(|e| SutraError::Io(std::io::Error::new(std::io::ErrorKind::ConnectionRefused, e.to_string())))?;
        let client = SutraServiceClient::new(channel);
        let mut guard = self.remote_clients.write().await;
        Ok(guard
            .entry(endpoint.to_string())
            .or_insert_with(|| client)
            .clone())
    }

    fn build_request<T>(
        &self,
        payload: T,
        remote: &RemoteShard,
    ) -> Result<tonic::Request<T>, SutraError> {
        let mut req = tonic::Request::new(payload);
        req.set_timeout(self.request_timeout);
        if let Some(ref token) = remote.bearer_token {
            let val = format!("Bearer {}", token);
            let meta_val = MetadataValue::try_from(val.as_str()).map_err(|e| {
                SutraError::InvalidQuery(format!("Invalid bearer token metadata: {}", e))
            })?;
            req.metadata_mut().insert("authorization", meta_val);
        }
        if let Some(ref key) = remote.api_key {
            let meta_val = MetadataValue::try_from(key.as_str()).map_err(|e| {
                SutraError::InvalidQuery(format!("Invalid x-api-key metadata: {}", e))
            })?;
            req.metadata_mut().insert("x-api-key", meta_val);
        }
        Ok(req)
    }

    fn partition_documents(
        &self,
        documents: Vec<NativeDocument>,
        vectors: Vec<Vec<f32>>,
    ) -> Result<PartitionedBatches, SutraError> {
        if documents.len() != vectors.len() {
            return Err(SutraError::DimensionMismatch {
                expected: documents.len(),
                got: vectors.len(),
            });
        }
        let mut shard_batches: PartitionedBatches = HashMap::new();
        let ring = self.hash_ring.read().unwrap_or_else(|p| p.into_inner());
        for (doc, vec) in documents.into_iter().zip(vectors) {
            let routing_key = doc.namespace.as_deref().unwrap_or(&doc.id);
            let target_shard = ring.get_node(routing_key).unwrap_or(&self.node_id).to_string();
            let batch = shard_batches
                .entry(target_shard)
                .or_insert_with(|| (Vec::new(), Vec::new()));
            batch.0.push(doc);
            batch.1.push(vec);
        }
        Ok(shard_batches)
    }

    /// Partitions an incoming batch of documents/vectors by hash ring key and inserts into local shards.
    pub fn insert_partitioned(
        &self,
        collection_name: &str,
        documents: Vec<NativeDocument>,
        vectors: Vec<Vec<f32>>,
    ) -> Result<usize, SutraError> {
        let shard_batches = self.partition_documents(documents, vectors)?;
        let shards = self.shards.read().unwrap_or_else(|p| p.into_inner());
        let mut matching_ids: Vec<&String> = shards
            .iter()
            .filter(|(_, s)| s.collection_name == collection_name)
            .map(|(k, _)| k)
            .collect();
        matching_ids.sort();
        if matching_ids.is_empty() {
            return Err(SutraError::CollectionNotFound(collection_name.to_string()));
        }

        let mut total_inserted = 0;
        for (shard_id, (docs, vecs)) in shard_batches {
            let batch_len = docs.len();
            let target_key = match shards.get(&shard_id) {
                Some(s) if s.collection_name == collection_name => &shard_id,
                _ => {
                    let idx = (hash_key(&shard_id) as usize) % matching_ids.len();
                    matching_ids[idx]
                }
            };
            if let Some(shard) = shards.get(target_key) {
                let mut col = shard.collection.lock().unwrap_or_else(|p| p.into_inner());
                col.insert(docs, vecs)?;
                total_inserted += batch_len;
            }
        }

        Ok(total_inserted)
    }

    /// Partitions an incoming batch across both local shards and remote Tonic gRPC shards.
    pub async fn insert_partitioned_async(
        &self,
        collection_name: &str,
        documents: Vec<NativeDocument>,
        vectors: Vec<Vec<f32>>,
    ) -> Result<usize, SutraError> {
        let shard_batches = self.partition_documents(documents, vectors)?;

        let local_snap: HashMap<String, Arc<Mutex<NativeCollection>>> = {
            let shards = self.shards.read().unwrap_or_else(|p| p.into_inner());
            shards
                .iter()
                .filter(|(_, s)| s.collection_name == collection_name)
                .map(|(k, s)| (k.clone(), Arc::clone(&s.collection)))
                .collect()
        };
        let remote_snap: HashMap<String, RemoteShard> = {
            let remotes = self
                .remote_shards
                .read()
                .unwrap_or_else(|p| p.into_inner());
            remotes
                .iter()
                .filter(|(_, r)| r.collection_name == collection_name)
                .map(|(k, r)| (k.clone(), r.clone()))
                .collect()
        };

        if local_snap.is_empty() && remote_snap.is_empty() {
            return Err(SutraError::CollectionNotFound(collection_name.to_string()));
        }

        let mut fallback_keys: Vec<String> = local_snap
            .keys()
            .chain(remote_snap.keys())
            .cloned()
            .collect();
        fallback_keys.sort();

        let mut total_inserted = 0usize;
        let mut remote_set = tokio::task::JoinSet::new();

        for (shard_id, (docs, vecs)) in shard_batches {
            let target_id = if local_snap.contains_key(&shard_id) || remote_snap.contains_key(&shard_id) {
                shard_id
            } else {
                let idx = (hash_key(&shard_id) as usize) % fallback_keys.len();
                fallback_keys[idx].clone()
            };

            if let Some(col_arc) = local_snap.get(&target_id) {
                let batch_len = docs.len();
                let mut col = col_arc.lock().unwrap_or_else(|p| p.into_inner());
                col.insert(docs, vecs)?;
                total_inserted += batch_len;
            } else if let Some(remote) = remote_snap.get(&target_id) {
                let mut client = self.get_remote_client(&remote.endpoint).await?;
                let proto_docs: Vec<proto::Document> = docs
                    .into_iter()
                    .zip(vecs)
                    .map(|(d, v)| native_doc_to_proto(d, v))
                    .collect();
                let req = self.build_request(
                    proto::InsertRequest {
                        collection_name: collection_name.to_string(),
                        documents: proto_docs,
                    },
                    remote,
                )?;
                remote_set.spawn(async move { client.insert(req).await });
            }
        }

        while let Some(joined) = remote_set.join_next().await {
            let resp = joined
                .map_err(|e| SutraError::Io(std::io::Error::other(e.to_string())))?
                .map_err(|s| SutraError::Io(std::io::Error::other(format!("Remote insert RPC error: {}", s))))?
                .into_inner();
            total_inserted += resp.inserted_count as usize;
        }

        Ok(total_inserted)
    }

    /// Upserts documents across local and remote shards (delegating to `NativeCollection::insert` / gRPC `Insert`).
    pub async fn upsert_partitioned_async(
        &self,
        collection_name: &str,
        documents: Vec<NativeDocument>,
        vectors: Vec<Vec<f32>>,
    ) -> Result<usize, SutraError> {
        self.insert_partitioned_async(collection_name, documents, vectors).await
    }

    /// Broadcasts `delete(ids)` across all matching local and remote gRPC shards.
    pub async fn delete_partitioned_async(
        &self,
        collection_name: &str,
        ids: &[String],
    ) -> Result<usize, SutraError> {
        if ids.is_empty() {
            return Ok(0);
        }
        let local_cols: Vec<Arc<Mutex<NativeCollection>>> = {
            let shards = self.shards.read().unwrap_or_else(|p| p.into_inner());
            shards
                .values()
                .filter(|s| s.collection_name == collection_name)
                .map(|s| Arc::clone(&s.collection))
                .collect()
        };
        let remote_list: Vec<RemoteShard> = {
            let remotes = self
                .remote_shards
                .read()
                .unwrap_or_else(|p| p.into_inner());
            remotes
                .values()
                .filter(|r| r.collection_name == collection_name)
                .cloned()
                .collect()
        };

        let mut deleted = 0usize;
        let mut remote_set = tokio::task::JoinSet::new();
        for remote in &remote_list {
            let mut client = self.get_remote_client(&remote.endpoint).await?;
            let req = self.build_request(
                proto::DeleteRequest {
                    collection_name: collection_name.to_string(),
                    ids: ids.to_vec(),
                },
                remote,
            )?;
            remote_set.spawn(async move { client.delete(req).await });
        }
        for col_arc in local_cols {
            let mut col = col_arc.lock().unwrap_or_else(|p| p.into_inner());
            deleted += col.delete(ids)?;
        }
        while let Some(joined) = remote_set.join_next().await {
            let resp = joined
                .map_err(|e| SutraError::Io(std::io::Error::other(e.to_string())))?
                .map_err(|s| SutraError::Io(std::io::Error::other(format!("Remote delete RPC error: {}", s))))?
                .into_inner();
            deleted += resp.deleted_count as usize;
        }
        Ok(deleted)
    }

    /// Executes a synchronous scatter-gather query across local shards using 2-phase global BM25
    /// IDF and a single coordinator-level Global RRF pass.
    #[allow(clippy::too_many_arguments)]
    pub fn scatter_gather_query(
        &self,
        collection_name: &str,
        vector: Option<&[f32]>,
        text: Option<&str>,
        sparse_vector: Option<&crate::sparse::SparseVector>,
        colbert_tokens: Option<&[Vec<f32>]>,
        namespace: Option<&str>,
        filter: Option<&Value>,
        top_k: usize,
        hybrid: bool,
    ) -> Result<Vec<NativeSearchResult>, SutraError> {
        if top_k == 0 {
            return Ok(Vec::new());
        }
        validate_query_inputs(vector, sparse_vector, colbert_tokens)?;

        let matching_shards: Vec<Arc<Mutex<NativeCollection>>> = {
            let shards = self.shards.read().unwrap_or_else(|p| p.into_inner());
            shards
                .values()
                .filter(|s| s.collection_name == collection_name)
                .map(|s| Arc::clone(&s.collection))
                .collect()
        };

        if matching_shards.is_empty() {
            return Ok(Vec::new());
        }

        // Phase 1: Global BM25 TermStats aggregation across shards
        let has_text = text.map(|t| !t.trim().is_empty()).unwrap_or(false);
        let global_stats: Option<(HashMap<String, f32>, f32)> = if has_text {
            let q_text = text.unwrap();
            let mut total_docs = 0u64;
            let mut total_len = 0u64;
            let mut total_dfs: HashMap<String, u64> = HashMap::new();
            for shard_arc in &matching_shards {
                let col = shard_arc.lock().unwrap_or_else(|p| p.into_inner());
                let (d, l, dfs) = col.collect_bm25_term_stats(q_text);
                total_docs = total_docs.saturating_add(d);
                total_len = total_len.saturating_add(l);
                for (t, df) in dfs {
                    *total_dfs.entry(t).or_insert(0) += df;
                }
            }
            let idf = BM25Index::compute_global_idf(total_docs, &total_dfs);
            let avg_dl = (total_len as f32) / (total_docs.max(1) as f32);
            Some((idf, avg_dl))
        } else {
            None
        };
        let idf_ref = global_stats.as_ref().map(|(m, _)| m);
        let avg_dl_opt = global_stats.as_ref().map(|(_, a)| *a);

        // Phase 2: Parallel scatter returning raw per-modality candidate lists
        use rayon::prelude::*;
        let outputs: Vec<SegmentQueryOutput> = matching_shards
            .par_iter()
            .map(|shard_arc| {
                let col = shard_arc.lock().unwrap_or_else(|p| p.into_inner());
                col.query_raw_modalities_with_idf(
                    vector,
                    text,
                    sparse_vector,
                    colbert_tokens,
                    namespace,
                    filter,
                    top_k,
                    hybrid,
                    false,
                    None,
                    idf_ref,
                    avg_dl_opt,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;

        Self::finalize_scatter_outputs(
            outputs,
            vector.is_some(),
            has_text,
            sparse_vector.is_some_and(|s| !s.is_empty()),
            colbert_tokens.is_some_and(|c| !c.is_empty()),
            hybrid,
            top_k,
        )
    }

    /// Async distributed scatter-gather across BOTH local in-process shards and remote Tonic gRPC
    /// shards with 2-phase global BM25 IDF (`TermStats` RPC) and coordinator-level Global RRF.
    #[allow(clippy::too_many_arguments)]
    pub async fn scatter_gather_query_async(
        &self,
        collection_name: &str,
        vector: Option<&[f32]>,
        text: Option<&str>,
        sparse_vector: Option<&crate::sparse::SparseVector>,
        colbert_tokens: Option<&[Vec<f32>]>,
        namespace: Option<&str>,
        filter: Option<&Value>,
        top_k: usize,
        hybrid: bool,
        use_ann: bool,
    ) -> Result<Vec<NativeSearchResult>, SutraError> {
        if top_k == 0 {
            return Ok(Vec::new());
        }
        validate_query_inputs(vector, sparse_vector, colbert_tokens)?;
        let local_shards: Vec<Arc<Mutex<NativeCollection>>> = {
            let shards = self.shards.read().unwrap_or_else(|p| p.into_inner());
            shards
                .values()
                .filter(|s| s.collection_name == collection_name)
                .map(|s| Arc::clone(&s.collection))
                .collect()
        };
        let remote_list: Vec<RemoteShard> = {
            let remotes = self
                .remote_shards
                .read()
                .unwrap_or_else(|p| p.into_inner());
            remotes
                .values()
                .filter(|r| r.collection_name == collection_name)
                .cloned()
                .collect()
        };

        if local_shards.is_empty() && remote_list.is_empty() {
            return Ok(Vec::new());
        }

        let has_vector = vector.is_some();
        let has_text = text.map(|t| !t.trim().is_empty()).unwrap_or(false);
        let has_sparse = sparse_vector.is_some_and(|sv| !sv.is_empty());
        let has_colbert = colbert_tokens.is_some_and(|ct| !ct.is_empty());

        // Phase 1: Parallel TermStats across local + remote shards when text query is present
        let global_stats: Option<(HashMap<String, f32>, f32)> = if has_text {
            let q_text = text.unwrap().to_string();
            let mut total_docs = 0u64;
            let mut total_len = 0u64;
            let mut total_dfs: HashMap<String, u64> = HashMap::new();

            for shard_arc in &local_shards {
                let col = shard_arc.lock().unwrap_or_else(|p| p.into_inner());
                let (d, l, dfs) = col.collect_bm25_term_stats(&q_text);
                total_docs = total_docs.saturating_add(d);
                total_len = total_len.saturating_add(l);
                for (t, df) in dfs {
                    *total_dfs.entry(t).or_insert(0) += df;
                }
            }

            let mut ts_set = tokio::task::JoinSet::new();
            for remote in &remote_list {
                let mut client = self.get_remote_client(&remote.endpoint).await?;
                let req = self.build_request(
                    proto::TermStatsRequest {
                        collection_name: collection_name.to_string(),
                        query_text: q_text.clone(),
                    },
                    remote,
                )?;
                ts_set.spawn(async move { client.term_stats(req).await });
            }
            while let Some(joined) = ts_set.join_next().await {
                let resp = joined
                    .map_err(|e| SutraError::Io(std::io::Error::other(e.to_string())))?
                    .map_err(|s| SutraError::Io(std::io::Error::other(format!("Remote TermStats RPC error: {}", s))))?
                    .into_inner();
                total_docs = total_docs.saturating_add(resp.doc_count);
                total_len = total_len.saturating_add(resp.total_length);
                for (t, df) in resp.term_dfs {
                    *total_dfs.entry(t).or_insert(0) += df;
                }
            }

            let idf = BM25Index::compute_global_idf(total_docs, &total_dfs);
            let avg_dl = ((total_len as f32) / (total_docs.max(1) as f32)).max(1.0);
            Some((idf, avg_dl))
        } else {
            None
        };

        let idf_ref = global_stats.as_ref().map(|(m, _)| m);
        let avg_dl_opt = global_stats.as_ref().map(|(_, a)| *a);

        // Phase 2: Scatter queries concurrently across remote Tonic clients & local shards
        let mut remote_set = tokio::task::JoinSet::new();
        let filter_json = filter
            .map(serde_json::to_string)
            .transpose()
            .map_err(|e| SutraError::Serialization(format!("Invalid filter JSON: {}", e)))?;
        let proto_sparse = sparse_vector.map(|sv| proto::SparseVector {
            indices: sv.indices.clone(),
            values: sv.values.clone(),
        });
        let proto_colbert = colbert_tokens.map(|ct| proto::MultiVector {
            vectors: ct
                .iter()
                .map(|v| proto::Vector { values: v.clone() })
                .collect(),
        });
        let proto_top_k = u32::try_from(top_k).unwrap_or(u32::MAX);

        for remote in &remote_list {
            let mut client = self.get_remote_client(&remote.endpoint).await?;
            let q_req = proto::QueryRequest {
                collection_name: collection_name.to_string(),
                vector: vector.map(|v| v.to_vec()).unwrap_or_default(),
                text: text.map(|s| s.to_string()),
                sparse_vector: proto_sparse.clone(),
                namespace: namespace.map(|s| s.to_string()),
                filter_json: filter_json.clone(),
                top_k: proto_top_k,
                hybrid,
                dense_weight: Some(1.0),
                bm25_weight: Some(1.0),
                sparse_weight: Some(1.0),
                use_ann,
                colbert_tokens: proto_colbert.clone(),
                colbert_weight: Some(1.0),
                idf_overrides: global_stats
                    .as_ref()
                    .map(|(m, _)| m.clone())
                    .unwrap_or_default(),
                avg_doc_length: avg_dl_opt,
                return_raw_modalities: true,
            };
            let req = self.build_request(q_req, remote)?;
            remote_set.spawn(async move { client.query(req).await });
        }

        let mut all_outputs: Vec<SegmentQueryOutput> =
            Vec::with_capacity(local_shards.len() + remote_list.len());
        for shard_arc in &local_shards {
            let col = shard_arc.lock().unwrap_or_else(|p| p.into_inner());
            all_outputs.push(col.query_raw_modalities_with_idf(
                vector,
                text,
                sparse_vector,
                colbert_tokens,
                namespace,
                filter,
                top_k,
                hybrid,
                use_ann,
                None,
                idf_ref,
                avg_dl_opt,
            )?);
        }
        while let Some(joined) = remote_set.join_next().await {
            let resp = joined
                .map_err(|e| SutraError::Io(std::io::Error::other(e.to_string())))?
                .map_err(|s| SutraError::Io(std::io::Error::other(format!("Remote Query RPC error: {}", s))))?
                .into_inner();
            all_outputs.push(proto_response_to_segment_output(resp));
        }

        Self::finalize_scatter_outputs(
            all_outputs,
            has_vector,
            has_text,
            has_sparse,
            has_colbert,
            hybrid,
            top_k,
        )
    }

    fn finalize_scatter_outputs(
        outputs: Vec<SegmentQueryOutput>,
        has_vector: bool,
        has_text: bool,
        has_sparse: bool,
        has_colbert: bool,
        hybrid: bool,
        top_k: usize,
    ) -> Result<Vec<NativeSearchResult>, SutraError> {
        let num_modalities =
            (has_vector as usize) + (has_text as usize) + (has_sparse as usize) + (has_colbert as usize);

        if !hybrid || num_modalities < 2 {
            let mut all_hits: Vec<NativeSearchResult> = Vec::new();
            for out in outputs {
                all_hits.extend(out.direct_hits);
            }
            // Sort highest-score-first before deduplication so network arrival order never alters results.
            all_hits.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| a.id.cmp(&b.id))
            });
            let mut merged: Vec<NativeSearchResult> = Vec::with_capacity(top_k);
            let mut seen_ids: HashSet<String> = HashSet::new();
            for item in all_hits {
                if seen_ids.insert(item.id.clone()) {
                    merged.push(item);
                    if merged.len() >= top_k {
                        break;
                    }
                }
            }
            return Ok(merged);
        }

        // Single Global RRF pass over raw per-modality lists collected from every shard
        Ok(merge_segment_query_outputs(
            outputs, top_k, None, 60, 1.0, 1.0, 1.0, 1.0,
        ))
    }

    /// Returns collection total document count aggregated across all local shards.
    pub fn cluster_count(&self, collection_name: &str) -> usize {
        let shards = self.shards.read().unwrap_or_else(|p| p.into_inner());
        shards
            .values()
            .filter(|s| s.collection_name == collection_name)
            .map(|s| s.collection.lock().unwrap_or_else(|p| p.into_inner()).count())
            .sum()
    }

    /// Async collection document count across both local shards and remote Tonic gRPC shards.
    pub async fn cluster_count_async(&self, collection_name: &str) -> Result<usize, SutraError> {
        let mut total = self.cluster_count(collection_name);
        let remote_list: Vec<RemoteShard> = {
            let remotes = self
                .remote_shards
                .read()
                .unwrap_or_else(|p| p.into_inner());
            remotes
                .values()
                .filter(|r| r.collection_name == collection_name)
                .cloned()
                .collect()
        };
        let mut remote_set = tokio::task::JoinSet::new();
        for remote in &remote_list {
            let mut client = self.get_remote_client(&remote.endpoint).await?;
            let req = self.build_request(
                proto::CollectionStatsRequest {
                    collection_name: collection_name.to_string(),
                },
                remote,
            )?;
            remote_set.spawn(async move { client.get_stats(req).await });
        }
        while let Some(joined) = remote_set.join_next().await {
            let resp = joined
                .map_err(|e| SutraError::Io(std::io::Error::other(e.to_string())))?
                .map_err(|s| SutraError::Io(std::io::Error::other(format!("Remote GetStats RPC error: {}", s))))?
                .into_inner();
            total += resp.count as usize;
        }
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::Metric;

    #[test]
    fn test_cluster_coordinator_sharded_write_and_scatter_gather() {
        let coord = ClusterCoordinator::new("coordinator-0", 64);

        // Register 3 shards for the "wiki" collection
        for i in 0..3 {
            let shard_id = format!("shard-{}", i);
            let col = NativeCollection::new("wiki".to_string(), 4, Metric::Cosine, None, false).unwrap();
            coord.register_shard(&shard_id, col);
        }

        // Partition 6 documents across shards
        let docs = vec![
            NativeDocument { id: "d1".to_string(), namespace: Some("tenant_1".to_string()), text: "Kubernetes clustering".to_string(), metadata: serde_json::json!({"tag": "k8s"}), sparse_vector: None, colbert_tokens: None },
            NativeDocument { id: "d2".to_string(), namespace: Some("tenant_2".to_string()), text: "PostgreSQL streaming replication".to_string(), metadata: serde_json::json!({"tag": "db"}), sparse_vector: None, colbert_tokens: None },
            NativeDocument { id: "d3".to_string(), namespace: Some("tenant_1".to_string()), text: "Raft consensus protocol".to_string(), metadata: serde_json::json!({"tag": "k8s"}), sparse_vector: None, colbert_tokens: None },
            NativeDocument { id: "d4".to_string(), namespace: Some("tenant_3".to_string()), text: "Vector database SIMD speed".to_string(), metadata: serde_json::json!({"tag": "ai"}), sparse_vector: None, colbert_tokens: None },
            NativeDocument { id: "d5".to_string(), namespace: Some("tenant_2".to_string()), text: "Distributed transaction logs".to_string(), metadata: serde_json::json!({"tag": "db"}), sparse_vector: None, colbert_tokens: None },
            NativeDocument { id: "d6".to_string(), namespace: Some("tenant_3".to_string()), text: "ColBERT multi-vector retrieval".to_string(), metadata: serde_json::json!({"tag": "ai"}), sparse_vector: None, colbert_tokens: None },
        ];
        let vecs = vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.9, 0.1, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
            vec![0.1, 0.9, 0.0, 0.0],
            vec![0.0, 0.0, 0.9, 0.1],
        ];

        let count = coord.insert_partitioned("wiki", docs, vecs).unwrap();
        assert_eq!(count, 6);
        assert_eq!(coord.cluster_count("wiki"), 6);

        // Scatter-gather query across all shards
        let q_vec = [1.0, 0.0, 0.0, 0.0];
        let results = coord.scatter_gather_query(
            "wiki",
            Some(&q_vec),
            Some("Kubernetes Raft"),
            None,
            None,
            None,
            None,
            3,
            true,
        ).unwrap();

        assert_eq!(results.len(), 3);
        // d1 and d3 match best on vector and text
        let top_ids: Vec<String> = results.iter().map(|r| r.id.clone()).collect();
        assert!(top_ids.contains(&"d1".to_string()));
        assert!(top_ids.contains(&"d3".to_string()));

        // Tenant-isolated scatter-gather query
        let tenant_1_res = coord.scatter_gather_query(
            "wiki",
            Some(&q_vec),
            None,
            None,
            None,
            Some("tenant_1"),
            None,
            5,
            false,
        ).unwrap();

        for r in &tenant_1_res {
            assert_eq!(r.namespace.as_deref(), Some("tenant_1"));
        }
        assert_eq!(tenant_1_res.len(), 2);
    }
}
