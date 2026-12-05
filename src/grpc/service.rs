use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;
use std::time::Instant;
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;
use tokio::task::JoinSet;
use tonic::{Request, Response, Status};

use crate::collection::{NativeCollection, NativeDocument, NativeSearchResult};
use crate::distance::Metric;
use crate::error::SutraError;
use crate::grpc::auth::{AuthConfig, Role};
use crate::grpc::metrics::{classify_query_mode, CollectionMetricSnapshot, MetricsRegistry};
use crate::grpc::proto::sutra_service_server::SutraService;
use crate::grpc::proto::*;
use crate::sparse::SparseVector;
use crate::storage::{MmapVectorStorage, WriteAheadLog};
use crate::validate_collection_name;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CollectionManifest {
    name: String,
    dimension: usize,
    metric: String,
    enable_wal: bool,
}

#[inline]
pub(crate) fn sutra_path_for(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{}.sutra", name))
}

#[inline]
fn wal_path_for(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{}.wal", name))
}

#[inline]
fn tmp_path_for(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{}.tmp", name))
}

#[inline]
fn manifest_path_for(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{}.meta.json", name))
}

#[inline]
fn manifest_tmp_path_for(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{}.meta.tmp", name))
}

fn write_manifest_atomic(dir: &Path, manifest: &CollectionManifest) -> std::io::Result<()> {
    if !dir.exists() {
        std::fs::create_dir_all(dir)?;
    }
    let payload = serde_json::to_vec_pretty(manifest)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let tmp_path = manifest_tmp_path_for(dir, &manifest.name);
    let final_path = manifest_path_for(dir, &manifest.name);
    {
        let mut f = File::create(&tmp_path)?;
        f.write_all(&payload)?;
        f.flush()?;
        f.sync_data()?;
    }
    std::fs::rename(&tmp_path, &final_path)?;
    Ok(())
}

pub(crate) fn write_manifest_for_collection(col: &NativeCollection) -> std::io::Result<()> {
    if let Some(ref sp) = col.storage_path {
        let dir = sp.parent().unwrap_or_else(|| Path::new("."));
        let manifest = CollectionManifest {
            name: col.name.clone(),
            dimension: col.dimension,
            metric: col.metric.as_str().to_string(),
            enable_wal: col.wal.is_some(),
        };
        write_manifest_atomic(dir, &manifest)?;
    }
    Ok(())
}

pub(crate) fn count_wal_records(wal_path: &Path) -> u64 {
    WriteAheadLog::count_records_at(wal_path)
}

pub(crate) fn wal_records_for_collection(col: &NativeCollection) -> u64 {
    if col.wal.is_none() {
        return 0;
    }
    match col.storage_path {
        Some(ref sp) => count_wal_records(&sp.with_extension("wal")),
        None => 0,
    }
}

pub(crate) fn sutra_err_to_status(err: SutraError) -> Status {
    match err {
        SutraError::DimensionMismatch { .. }
        | SutraError::InvalidQuery(_)
        | SutraError::Serialization(_) => Status::invalid_argument(err.to_string()),
        SutraError::CollectionNotFound(_) | SutraError::DocumentNotFound(_) => {
            Status::not_found(err.to_string())
        }
        SutraError::CollectionAlreadyExists(_) => Status::already_exists(err.to_string()),
        SutraError::IndexNotTrained(_) => Status::failed_precondition(err.to_string()),
        SutraError::Io(_)
        | SutraError::InvalidHeader(_)
        | SutraError::ChecksumMismatch { .. }
        | SutraError::CorruptWal(_)
        | SutraError::Lock(_) => Status::internal(err.to_string()),
    }
}

fn canonicalize_allowing_nonexistent(path: &Path) -> Result<PathBuf, Box<Status>> {
    if path.exists() {
        return path
            .canonicalize()
            .map_err(|e| Box::new(Status::invalid_argument(format!("Invalid data_dir path: {}", e))));
    }
    let mut missing_parts: Vec<std::ffi::OsString> = Vec::new();
    let mut current = path;
    while !current.exists() {
        if let Some(name) = current.file_name() {
            missing_parts.push(name.to_os_string());
        } else {
            return Err(Box::new(Status::invalid_argument("Invalid data_dir path")));
        }
        current = match current.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
    }
    let mut resolved = current
        .canonicalize()
        .map_err(|e| Box::new(Status::invalid_argument(format!("Invalid data_dir path: {}", e))))?;
    for part in missing_parts.into_iter().rev() {
        resolved.push(part);
    }
    Ok(resolved)
}

fn infer_dimension_from_wal(wal_path: &Path) -> Result<Option<usize>, SutraError> {
    let mut wal = WriteAheadLog::open(wal_path)?;
    let records = wal.replay()?;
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

fn recover_collection_from_dir(dir: &Path, name: &str) -> Result<Option<NativeCollection>, SutraError> {
    let sutra_path = sutra_path_for(dir, name);
    let wal_path = wal_path_for(dir, name);
    let meta_path = manifest_path_for(dir, name);

    let manifest: Option<CollectionManifest> = if meta_path.is_file() {
        match std::fs::read(&meta_path) {
            Ok(bytes) => match serde_json::from_slice::<CollectionManifest>(&bytes) {
                Ok(m) => Some(m),
                Err(e) => {
                    eprintln!(
                        "[SutraDB] Warning: corrupt manifest '{}': {}. Attempting fallback recovery.",
                        meta_path.display(),
                        e
                    );
                    None
                }
            },
            Err(e) => {
                eprintln!(
                    "[SutraDB] Warning: could not read manifest '{}': {}. Attempting fallback recovery.",
                    meta_path.display(),
                    e
                );
                None
            }
        }
    } else {
        None
    };

    let lsm_dir = crate::storage::lsm_dir_for_storage(&sutra_path);
    let lsm_manifest_path = crate::storage::manifest_path_for(&lsm_dir);
    if lsm_manifest_path.is_file() {
        if let Some(lsm_m) = crate::storage::CollectionManifest::load(&lsm_manifest_path)? {
            let dim = if lsm_m.dimension > 0 {
                lsm_m.dimension
            } else if let Some(ref m) = manifest {
                m.dimension
            } else {
                0
            };
            if dim == 0 {
                return Err(SutraError::InvalidHeader(format!(
                    "LSM manifest for '{}' has dimension 0",
                    name
                )));
            }
            let metric_str = if !lsm_m.metric.is_empty() {
                lsm_m.metric.as_str()
            } else {
                manifest.as_ref().map(|m| m.metric.as_str()).unwrap_or("cosine")
            };
            let metric = Metric::from_str(metric_str).unwrap_or(Metric::Cosine);
            let enable_wal = manifest.as_ref().map(|m| m.enable_wal).unwrap_or(true);
            let mut col = NativeCollection::new(
                name.to_string(),
                dim,
                metric,
                Some(sutra_path.clone()),
                enable_wal,
            )?;
            col.load(Some(&sutra_path))?;
            return Ok(Some(col));
        }
    }

    if sutra_path.is_file() {
        let storage = MmapVectorStorage::open(&sutra_path)?;
        let header = storage.header().clone();
        let dim = header.dimension as usize;
        if dim == 0 {
            return Err(SutraError::InvalidHeader(format!(
                "Snapshot '{}' has dimension 0",
                sutra_path.display()
            )));
        }
        let metric = Metric::from_str(&header.metric).unwrap_or(Metric::Cosine);
        drop(storage);

        let enable_wal = manifest.as_ref().map(|m| m.enable_wal).unwrap_or(true);
        let mut col = NativeCollection::new(
            name.to_string(),
            dim,
            metric,
            Some(sutra_path.clone()),
            enable_wal,
        )?;
        col.load(Some(&sutra_path))?;
        return Ok(Some(col));
    }

    if let Some(m) = manifest {
        if m.dimension == 0 {
            return Err(SutraError::InvalidHeader(format!(
                "Manifest '{}' has dimension 0",
                meta_path.display()
            )));
        }
        let metric = Metric::from_str(&m.metric).unwrap_or(Metric::Cosine);
        let col = NativeCollection::new(
            name.to_string(),
            m.dimension,
            metric,
            Some(sutra_path),
            m.enable_wal,
        )?;
        return Ok(Some(col));
    }

    if wal_path.is_file() {
        if let Some(dim) = infer_dimension_from_wal(&wal_path)? {
            let col = NativeCollection::new(
                name.to_string(),
                dim,
                Metric::Cosine,
                Some(sutra_path),
                true,
            )?;
            return Ok(Some(col));
        } else {
            eprintln!(
                "[SutraDB] Warning: orphan WAL '{}' has no vector inserts or manifest; skipping.",
                wal_path.display()
            );
            return Ok(None);
        }
    }

    Ok(None)
}

pub type CollectionHandle = Arc<RwLock<NativeCollection>>;
pub type CollectionMap = Arc<RwLock<HashMap<String, CollectionHandle>>>;

#[derive(Clone)]
pub struct SutraGrpcService {
    collections: CollectionMap,
    ddl_lock: Arc<tokio::sync::Mutex<()>>,
    start_time: Instant,
    default_data_dir: Option<PathBuf>,
    auth: Arc<AuthConfig>,
    metrics: Arc<MetricsRegistry>,
}

impl SutraGrpcService {
    pub fn new(default_data_dir: Option<PathBuf>) -> Self {
        let auth = AuthConfig::from_env().unwrap_or_else(|e| {
            panic!("[SutraDB] Fatal auth configuration error: {}", e);
        });
        Self::with_auth(default_data_dir, auth)
    }

    pub fn with_auth(default_data_dir: Option<PathBuf>, auth: AuthConfig) -> Self {
        let mut recovered = HashMap::new();

        if let Some(ref dir) = default_data_dir {
            if dir.is_dir() {
                match std::fs::read_dir(dir) {
                    Ok(entries) => {
                        let mut candidates = BTreeSet::new();
                        for entry_res in entries {
                            let entry = match entry_res {
                                Ok(e) => e,
                                Err(e) => {
                                    eprintln!(
                                        "[SutraDB] Warning: error reading entry in '{}': {}",
                                        dir.display(),
                                        e
                                    );
                                    continue;
                                }
                            };
                            let path = entry.path();
                            let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
                                continue;
                            };
                            let candidate = if path.is_dir() {
                                fname.strip_suffix(".lsm")
                            } else if path.is_file() {
                                if let Some(stem) = fname.strip_suffix(".meta.json") {
                                    Some(stem)
                                } else if let Some(stem) = fname.strip_suffix(".sutra") {
                                    Some(stem)
                                } else {
                                    fname.strip_suffix(".wal")
                                }
                            } else {
                                None
                            };
                            if let Some(name) = candidate {
                                if validate_collection_name(name).is_ok() {
                                    candidates.insert(name.to_string());
                                }
                            }
                        }

                        for name in candidates {
                            match recover_collection_from_dir(dir, &name) {
                                Ok(Some(col)) => {
                                    recovered.insert(name, Arc::new(RwLock::new(col)));
                                }
                                Ok(None) => {}
                                Err(e) => {
                                    eprintln!(
                                        "[SutraDB] Warning: failed to recover collection '{}' from '{}': {}",
                                        name,
                                        dir.display(),
                                        e
                                    );
                                }
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!(
                            "[SutraDB] Warning: failed to scan data directory '{}': {}",
                            dir.display(),
                            e
                        );
                    }
                }
            }
        }

        Self {
            collections: Arc::new(RwLock::new(recovered)),
            ddl_lock: Arc::new(tokio::sync::Mutex::new(())),
            start_time: Instant::now(),
            default_data_dir,
            auth: Arc::new(auth),
            metrics: Arc::new(MetricsRegistry::new()),
        }
    }

    pub fn with_collection(name: String, collection: NativeCollection) -> Self {
        let auth = AuthConfig::from_env().unwrap_or_else(|e| {
            panic!("[SutraDB] Fatal auth configuration error: {}", e);
        });
        Self::with_collection_and_auth(name, collection, auth)
    }

    pub fn with_collection_and_auth(
        name: String,
        collection: NativeCollection,
        auth: AuthConfig,
    ) -> Self {
        let mut map = HashMap::new();
        map.insert(name, Arc::new(RwLock::new(collection)));
        Self {
            collections: Arc::new(RwLock::new(map)),
            ddl_lock: Arc::new(tokio::sync::Mutex::new(())),
            start_time: Instant::now(),
            default_data_dir: None,
            auth: Arc::new(auth),
            metrics: Arc::new(MetricsRegistry::new()),
        }
    }

    pub fn auth(&self) -> &AuthConfig {
        &self.auth
    }

    pub fn metrics(&self) -> &MetricsRegistry {
        &self.metrics
    }

    pub async fn render_prometheus_metrics(&self) -> String {
        self.render_prometheus_metrics_for_policy(None).await
    }

    pub async fn render_prometheus_metrics_for_policy(
        &self,
        policy: Option<&crate::grpc::auth::ApiKeyPolicy>,
    ) -> String {
        let pairs: Vec<(String, CollectionHandle)> = {
            let map = self.collections.read().await;
            let mut list: Vec<_> = map
                .iter()
                .filter(|(k, _)| policy.is_none_or(|p| p.allows_collection(k)))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            list.sort_by(|a, b| a.0.cmp(&b.0));
            list
        };

        let mut snapshots = Vec::with_capacity(pairs.len());
        for (name, col_arc) in pairs {
            let col = col_arc.read_owned().await;
            let snap = tokio::task::spawn_blocking(move || {
                let st = col.stats();
                let docs = st.get("count").and_then(|v| v.as_u64()).unwrap_or(0);
                let vec_mem = st
                    .get("vector_memory_bytes")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                let hnsw_mem = st
                    .get("hnsw")
                    .and_then(|h| h.get("memory_bytes"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                let wal_pending = wal_records_for_collection(&col);
                CollectionMetricSnapshot {
                    name,
                    documents: docs,
                    memory_bytes: vec_mem.saturating_add(hnsw_mem),
                    vector_memory_bytes: vec_mem,
                    wal_pending_records: wal_pending,
                }
            })
            .await;

            if let Ok(s) = snap {
                snapshots.push(s);
            }
        }

        self.metrics
            .render_prometheus_filtered(&snapshots, |col| {
                policy.is_none_or(|p| p.allows_collection(col))
            })
    }

    pub async fn add_collection(&self, name: String, collection: NativeCollection) {
        let mut map = self.collections.write().await;
        map.insert(name, Arc::new(RwLock::new(collection)));
    }

    pub fn collections(&self) -> &CollectionMap {
        &self.collections
    }

    pub fn default_data_dir(&self) -> Option<&PathBuf> {
        self.default_data_dir.as_ref()
    }

    pub fn start_time(&self) -> Instant {
        self.start_time
    }

    fn resolve_confined_data_dir(&self, req_data_dir: Option<&str>) -> Result<Option<PathBuf>, Box<Status>> {
        let raw = match req_data_dir {
            Some(s) if !s.trim().is_empty() => s.trim(),
            _ => return Ok(self.default_data_dir.clone()),
        };

        if raw.contains('\0') {
            return Err(Box::new(Status::invalid_argument(
                "Invalid data_dir: contains NUL byte",
            )));
        }

        let base_dir = self.default_data_dir.as_ref().ok_or_else(|| {
            Box::new(Status::invalid_argument(
                "Custom data_dir is disallowed when server has no default_data_dir",
            ))
        })?;

        let req_path = Path::new(raw);
        if req_path
            .components()
            .any(|c| matches!(c, Component::ParentDir))
        {
            return Err(Box::new(Status::invalid_argument(
                "Invalid data_dir: path traversal ('..') is not allowed",
            )));
        }

        if !base_dir.exists() {
            std::fs::create_dir_all(base_dir).map_err(|e| {
                Box::new(Status::internal(format!(
                    "Failed to create default_data_dir: {}",
                    e
                )))
            })?;
        }
        let canonical_base = base_dir.canonicalize().map_err(|e| {
            Box::new(Status::internal(format!(
                "Failed to canonicalize default_data_dir: {}",
                e
            )))
        })?;

        let candidate = if req_path.is_absolute() {
            req_path.to_path_buf()
        } else {
            canonical_base.join(req_path)
        };

        let resolved = canonicalize_allowing_nonexistent(&candidate)?;
        if !resolved.starts_with(&canonical_base) {
            return Err(Box::new(Status::invalid_argument(
                "Invalid data_dir: path escapes server default_data_dir",
            )));
        }

        Ok(Some(resolved))
    }

    pub(crate) async fn create_collection_internal(
        &self,
        name: &str,
        dimension: usize,
        metric_str: &str,
        data_dir: Option<&str>,
        enable_wal: bool,
    ) -> Result<(bool, Option<serde_json::Value>), Box<Status>> {
        validate_collection_name(name).map_err(|e| Box::new(sutra_err_to_status(e)))?;
        if dimension == 0 || u32::try_from(dimension).is_err() {
            return Err(Box::new(Status::invalid_argument(
                "dimension must be between 1 and u32::MAX",
            )));
        }
        let metric = Metric::from_str(metric_str).map_err(|e| Box::new(sutra_err_to_status(e)))?;
        let resolved_dir = self.resolve_confined_data_dir(data_dir)?;
        let storage_path = resolved_dir.as_ref().map(|dir| sutra_path_for(dir, name));

        let _ddl_guard = self.ddl_lock.lock().await;
        let name_owned = name.to_string();
        {
            let map = self.collections.read().await;
            if map.contains_key(&name_owned) {
                return Ok((false, None));
            }
        }

        let sp_clone = storage_path.clone();
        let name_for_blocking = name_owned.clone();
        let (col, stats) = tokio::task::spawn_blocking(move || -> Result<(NativeCollection, serde_json::Value), Box<Status>> {
            let col = NativeCollection::new(
                name_for_blocking.clone(),
                dimension,
                metric,
                sp_clone.clone(),
                enable_wal,
            )
            .map_err(|e| Box::new(sutra_err_to_status(e)))?;

            if let Some(ref sp) = sp_clone {
                let dir = sp.parent().unwrap_or_else(|| Path::new("."));
                let manifest = CollectionManifest {
                    name: name_for_blocking,
                    dimension,
                    metric: metric.as_str().to_string(),
                    enable_wal,
                };
                write_manifest_atomic(dir, &manifest).map_err(|e| {
                    Box::new(Status::internal(format!(
                        "Failed to write collection manifest: {}",
                        e
                    )))
                })?;
            }

            let mut stats = col.stats();
            if let Some(obj) = stats.as_object_mut() {
                obj.insert(
                    "wal_records".to_string(),
                    serde_json::Value::from(wal_records_for_collection(&col)),
                );
                obj.insert(
                    "is_dirty".to_string(),
                    serde_json::Value::from(col.dirty_index),
                );
            }
            Ok((col, stats))
        })
        .await
        .map_err(|e| Box::new(Status::internal(format!("create_collection task panicked: {}", e))))??;

        let mut map = self.collections.write().await;
        if map.contains_key(&name_owned) {
            return Ok((false, None));
        }

        map.insert(name_owned, Arc::new(RwLock::new(col)));
        Ok((true, Some(stats)))
    }

    pub(crate) async fn drop_collection_internal(&self, name: &str) -> Result<bool, Box<Status>> {
        validate_collection_name(name).map_err(|e| Box::new(sutra_err_to_status(e)))?;

        let _ddl_guard = self.ddl_lock.lock().await;
        let removed_arc = {
            let mut map = self.collections.write().await;
            map.remove(name)
        };
        let removed_from_mem = removed_arc.is_some();

        let storage_path = if let Some(col_arc) = removed_arc {
            // Drain any in-flight blocking task holding col_arc before unlinking disk artifacts.
            let sp = {
                let guard = col_arc.write().await;
                guard.storage_path.clone()
            };
            drop(col_arc);
            sp
        } else {
            None
        };

        let mut dirs_to_clean: Vec<PathBuf> = Vec::new();
        if let Some(ref sp) = storage_path {
            if let Some(parent) = sp.parent() {
                dirs_to_clean.push(parent.to_path_buf());
            }
        }
        if let Some(ref default_dir) = self.default_data_dir {
            if !dirs_to_clean.iter().any(|d| d == default_dir) {
                dirs_to_clean.push(default_dir.clone());
            }
        }

        let mut removed_any_file = false;
        let unlink = |p: PathBuf| -> Result<bool, Box<Status>> {
            match std::fs::remove_file(&p) {
                Ok(()) => Ok(true),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
                Err(e) => Err(Box::new(Status::internal(format!(
                    "Failed to delete collection artifact '{}': {}",
                    p.display(),
                    e
                )))),
            }
        };

        for dir in dirs_to_clean {
            removed_any_file |= unlink(sutra_path_for(&dir, name))?;
            removed_any_file |= unlink(wal_path_for(&dir, name))?;
            removed_any_file |= unlink(tmp_path_for(&dir, name))?;
            removed_any_file |= unlink(manifest_path_for(&dir, name))?;
            removed_any_file |= unlink(manifest_tmp_path_for(&dir, name))?;
            let lsm_dir = dir.join(format!("{}.lsm", name));
            if lsm_dir.is_dir() {
                std::fs::remove_dir_all(&lsm_dir).map_err(|e| {
                    Box::new(Status::internal(format!(
                        "Failed to delete LSM dir '{}': {}",
                        lsm_dir.display(),
                        e
                    )))
                })?;
                removed_any_file = true;
            }
        }

        if let Some(sp) = storage_path {
            let lsm_sp = crate::storage::lsm_dir_for_storage(&sp);
            if lsm_sp.is_dir() {
                let _ = std::fs::remove_dir_all(&lsm_sp);
                removed_any_file = true;
            }
            removed_any_file |= unlink(sp.with_extension("wal"))?;
            removed_any_file |= unlink(sp.with_extension("tmp"))?;
            removed_any_file |= unlink(sp)?;
        }

        Ok(removed_from_mem || removed_any_file)
    }

    pub(crate) async fn get_collection_arc(&self, name: &str) -> Result<CollectionHandle, Box<Status>> {
        validate_collection_name(name).map_err(|e| Box::new(sutra_err_to_status(e)))?;
        let map = self.collections.read().await;
        map.get(name).cloned().ok_or_else(|| {
            Box::new(Status::not_found(format!("Collection '{}' not found", name)))
        })
    }

    pub(crate) async fn save_collection_internal(
        &self,
        name: &str,
    ) -> Result<(PathBuf, u64), Box<Status>> {
        let col_arc = self.get_collection_arc(name).await?;
        let default_data_dir = self.default_data_dir.clone();
        let col_name = name.to_string();
        let mut col = col_arc.write_owned().await;
        tokio::task::spawn_blocking(move || -> Result<(PathBuf, u64), Box<Status>> {
            if col.storage_path.is_none() {
                if let Some(ref dir) = default_data_dir {
                    col.storage_path = Some(sutra_path_for(dir, &col_name));
                } else {
                    return Err(Box::new(Status::failed_precondition(format!(
                        "Collection '{}' has no storage_path configured",
                        col_name
                    ))));
                }
            }

            let bytes_written = col
                .save::<PathBuf>(None)
                .map_err(|e| Box::new(sutra_err_to_status(e)))?;
            write_manifest_for_collection(&col).map_err(|e| {
                Box::new(Status::internal(format!("Failed to refresh manifest: {}", e)))
            })?;
            let saved_path = col
                .storage_path
                .clone()
                .unwrap_or_else(|| PathBuf::from(format!("{}.sutra", col_name)));
            Ok((saved_path, bytes_written))
        })
        .await
        .map_err(|e| Box::new(Status::internal(format!("save task panicked: {}", e))))?
    }

    pub(crate) async fn compact_collection_internal(&self, name: &str) -> Result<usize, Box<Status>> {
        let col_arc = self.get_collection_arc(name).await?;
        let mut col = col_arc.write_owned().await;
        tokio::task::spawn_blocking(move || -> Result<usize, Box<Status>> {
            col.compact()
                .map_err(|e| Box::new(sutra_err_to_status(e)))?;
            Ok(col.count())
        })
        .await
        .map_err(|e| Box::new(Status::internal(format!("compact task panicked: {}", e))))?
    }
}

#[tonic::async_trait]
impl SutraService for SutraGrpcService {
    async fn health(&self, _request: Request<HealthRequest>) -> Result<Response<HealthResponse>, Status> {
        let count = self.collections.read().await.len() as u32;
        let uptime = self.start_time.elapsed().as_secs();
        Ok(Response::new(HealthResponse {
            status: "SERVING".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            collection_count: count,
            uptime_seconds: uptime,
        }))
    }

    async fn create_collection(
        &self,
        request: Request<CreateCollectionRequest>,
    ) -> Result<Response<CreateCollectionResponse>, Status> {
        let meta = request.metadata().clone();
        let req = request.into_inner();
        if let Err(st) = self
            .auth
            .authorize_grpc_metadata(&meta, Role::Admin, Some(&req.collection_name))
        {
            self.metrics.record_error();
            return Err(st);
        }
        let (created, _) = self
            .create_collection_internal(
                &req.collection_name,
                req.dimension as usize,
                &req.metric,
                req.data_dir.as_deref(),
                true,
            )
            .await
            .map_err(|e| *e)
            .inspect_err(|_| self.metrics.record_error())?;

        if !created {
            return Ok(Response::new(CreateCollectionResponse {
                success: false,
                message: format!("Collection '{}' already exists", req.collection_name),
            }));
        }

        Ok(Response::new(CreateCollectionResponse {
            success: true,
            message: format!("Collection '{}' created successfully", req.collection_name),
        }))
    }

    async fn drop_collection(
        &self,
        request: Request<DropCollectionRequest>,
    ) -> Result<Response<DropCollectionResponse>, Status> {
        let meta = request.metadata().clone();
        let req = request.into_inner();
        if let Err(st) = self
            .auth
            .authorize_grpc_metadata(&meta, Role::Admin, Some(&req.collection_name))
        {
            self.metrics.record_error();
            return Err(st);
        }
        let removed = self
            .drop_collection_internal(&req.collection_name)
            .await
            .map_err(|e| *e)
            .inspect_err(|_| self.metrics.record_error())?;
        Ok(Response::new(DropCollectionResponse { success: removed }))
    }

    async fn list_collections(
        &self,
        request: Request<ListCollectionsRequest>,
    ) -> Result<Response<ListCollectionsResponse>, Status> {
        let policy = self
            .auth
            .authorize_grpc_metadata(request.metadata(), Role::Read, None)
            .inspect_err(|_| self.metrics.record_error())?;
        let map = self.collections.read().await;
        let mut collection_names: Vec<String> = map
            .keys()
            .filter(|name| policy.as_ref().is_none_or(|p| p.allows_collection(name)))
            .cloned()
            .collect();
        collection_names.sort();
        Ok(Response::new(ListCollectionsResponse { collection_names }))
    }

    async fn get_stats(
        &self,
        request: Request<CollectionStatsRequest>,
    ) -> Result<Response<CollectionStatsResponse>, Status> {
        let meta = request.metadata().clone();
        let req = request.into_inner();
        if let Err(st) = self
            .auth
            .authorize_grpc_metadata(&meta, Role::Read, Some(&req.collection_name))
        {
            self.metrics.record_error();
            return Err(st);
        }
        let col_arc = self
            .get_collection_arc(&req.collection_name)
            .await
            .map_err(|e| *e)
            .inspect_err(|_| self.metrics.record_error())?;

        let col = col_arc.read_owned().await;
        let resp = tokio::task::spawn_blocking(move || {
            let wal_records = wal_records_for_collection(&col);
            CollectionStatsResponse {
                name: col.name.clone(),
                count: col.count() as u64,
                dimension: col.dimension as u32,
                metric: col.metric.as_str().to_string(),
                is_dirty: col.dirty_index,
                wal_records,
            }
        })
        .await
        .map_err(|e| Status::internal(format!("get_stats task panicked: {}", e)))
        .inspect_err(|_| self.metrics.record_error())?;
        Ok(Response::new(resp))
    }

    async fn insert(&self, request: Request<InsertRequest>) -> Result<Response<InsertResponse>, Status> {
        let meta = request.metadata().clone();
        let req = request.into_inner();
        if let Err(st) = self
            .auth
            .authorize_grpc_metadata(&meta, Role::Write, Some(&req.collection_name))
        {
            self.metrics.record_error();
            return Err(st);
        }
        let col_arc = self
            .get_collection_arc(&req.collection_name)
            .await
            .map_err(|e| *e)
            .inspect_err(|_| self.metrics.record_error())?;

        let batch_len = req.documents.len() as u64;
        let mut docs = Vec::with_capacity(req.documents.len());
        let mut vecs = Vec::with_capacity(req.documents.len());

        for d in req.documents {
            if d.id.trim().is_empty() {
                self.metrics.record_error();
                return Err(Status::invalid_argument("Document id cannot be empty"));
            }
            if d.vector.iter().any(|x| !x.is_finite()) {
                self.metrics.record_error();
                return Err(Status::invalid_argument(format!(
                    "Vector for document '{}' contains non-finite value (NaN or Inf)",
                    d.id
                )));
            }

            let metadata = match d.metadata_json {
                Some(ref json_str) if !json_str.trim().is_empty() => {
                    let parsed: serde_json::Value = serde_json::from_str(json_str)
                        .map_err(|e| {
                            Status::invalid_argument(format!(
                                "Invalid metadata_json for document '{}': {}",
                                d.id, e
                            ))
                        })
                        .inspect_err(|_| self.metrics.record_error())?;
                    if !parsed.is_object() {
                        self.metrics.record_error();
                        return Err(Status::invalid_argument(format!(
                            "metadata_json for document '{}' must be a JSON object",
                            d.id
                        )));
                    }
                    parsed
                }
                _ => serde_json::Value::Object(serde_json::Map::new()),
            };

            let sparse_vector = match d.sparse_vector {
                Some(sv) => {
                    if sv.values.iter().any(|x| !x.is_finite()) {
                        self.metrics.record_error();
                        return Err(Status::invalid_argument(format!(
                            "sparse_vector for document '{}' contains non-finite value",
                            d.id
                        )));
                    }
                    Some(
                        SparseVector::try_new(sv.indices, sv.values)
                            .map_err(|e| {
                                Status::invalid_argument(format!(
                                    "Invalid sparse_vector for document '{}': {}",
                                    d.id, e
                                ))
                            })
                            .inspect_err(|_| self.metrics.record_error())?,
                    )
                }
                None => None,
            };

            let colbert_tokens = match d.colbert_tokens {
                Some(mv) => {
                    let mut toks = Vec::with_capacity(mv.vectors.len());
                    for v in mv.vectors {
                        if v.values.iter().any(|x| !x.is_finite()) {
                            self.metrics.record_error();
                            return Err(Status::invalid_argument(format!(
                                "colbert_tokens for document '{}' contains non-finite value",
                                d.id
                            )));
                        }
                        toks.push(v.values);
                    }
                    Some(toks)
                }
                None => None,
            };

            docs.push(NativeDocument {
                id: d.id,
                namespace: d.namespace,
                text: d.text.unwrap_or_default(),
                metadata,
                sparse_vector,
                colbert_tokens,
            });
            vecs.push(d.vector);
        }

        let mut col = col_arc.write_owned().await;
        let _total_count = tokio::task::spawn_blocking(move || col.insert(docs, vecs))
            .await
            .map_err(|e| Status::internal(format!("insert task panicked: {}", e)))
            .inspect_err(|_| self.metrics.record_error())?
            .map_err(sutra_err_to_status)
            .inspect_err(|_| self.metrics.record_error())?;

        self.metrics.record_ingest(batch_len);

        Ok(Response::new(InsertResponse {
            inserted_count: batch_len,
            success: true,
            message: format!("Successfully inserted {} documents", batch_len),
        }))
    }

    async fn delete(&self, request: Request<DeleteRequest>) -> Result<Response<DeleteResponse>, Status> {
        let meta = request.metadata().clone();
        let req = request.into_inner();
        if let Err(st) = self
            .auth
            .authorize_grpc_metadata(&meta, Role::Write, Some(&req.collection_name))
        {
            self.metrics.record_error();
            return Err(st);
        }
        let col_arc = self
            .get_collection_arc(&req.collection_name)
            .await
            .map_err(|e| *e)
            .inspect_err(|_| self.metrics.record_error())?;

        let ids = req.ids;
        let mut col = col_arc.write_owned().await;
        let deleted = tokio::task::spawn_blocking(move || col.delete(&ids))
            .await
            .map_err(|e| Status::internal(format!("delete task panicked: {}", e)))
            .inspect_err(|_| self.metrics.record_error())?
            .map_err(sutra_err_to_status)
            .inspect_err(|_| self.metrics.record_error())?;

        Ok(Response::new(DeleteResponse {
            deleted_count: deleted as u64,
            success: true,
        }))
    }

    async fn query(&self, request: Request<QueryRequest>) -> Result<Response<QueryResponse>, Status> {
        let meta = request.metadata().clone();
        let req = request.into_inner();
        if let Err(st) = self
            .auth
            .authorize_grpc_metadata(&meta, Role::Read, Some(&req.collection_name))
        {
            self.metrics.record_error();
            return Err(st);
        }
        self.execute_query_unchecked(req).await
    }

    async fn term_stats(
        &self,
        request: Request<TermStatsRequest>,
    ) -> Result<Response<TermStatsResponse>, Status> {
        let meta = request.metadata().clone();
        let req = request.into_inner();
        if let Err(st) = self
            .auth
            .authorize_grpc_metadata(&meta, Role::Read, Some(&req.collection_name))
        {
            self.metrics.record_error();
            return Err(st);
        }
        let col_arc = self
            .get_collection_arc(&req.collection_name)
            .await
            .map_err(|e| *e)
            .inspect_err(|_| self.metrics.record_error())?;
        let col = col_arc.read_owned().await;
        let query_text = req.query_text;
        let (doc_count, total_length, term_dfs) =
            tokio::task::spawn_blocking(move || col.collect_bm25_term_stats(&query_text))
                .await
                .map_err(|e| Status::internal(format!("term_stats task panicked: {}", e)))
                .inspect_err(|_| self.metrics.record_error())?;
        Ok(Response::new(TermStatsResponse {
            doc_count,
            total_length,
            term_dfs,
        }))
    }

    async fn batch_query(
        &self,
        request: Request<BatchQueryRequest>,
    ) -> Result<Response<BatchQueryResponse>, Status> {
        let meta = request.metadata().clone();
        let req = request.into_inner();
        let default_col = req.collection_name;
        if !default_col.is_empty() {
            if let Err(st) = self
                .auth
                .authorize_grpc_metadata(&meta, Role::Read, Some(&default_col))
            {
                self.metrics.record_error();
                return Err(st);
            }
            validate_collection_name(&default_col)
                .map_err(sutra_err_to_status)
                .inspect_err(|_| self.metrics.record_error())?;
        } else {
            self.auth
                .authorize_grpc_metadata(&meta, Role::Read, None)
                .inspect_err(|_| self.metrics.record_error())?;
        }

        if req.queries.is_empty() {
            return Ok(Response::new(BatchQueryResponse {
                responses: Vec::new(),
            }));
        }
        const MAX_BATCH_QUERIES: usize = 1000;
        if req.queries.len() > MAX_BATCH_QUERIES {
            self.metrics.record_error();
            return Err(Status::invalid_argument(format!(
                "batch_query supports at most {} queries per request",
                MAX_BATCH_QUERIES
            )));
        }

        let mut prepared = Vec::with_capacity(req.queries.len());
        for mut query_req in req.queries {
            if query_req.collection_name.is_empty() {
                query_req.collection_name = default_col.clone();
            }
            if let Err(st) = self.auth.authorize_grpc_metadata(
                &meta,
                Role::Read,
                Some(&query_req.collection_name),
            ) {
                self.metrics.record_error();
                return Err(st);
            }
            validate_collection_name(&query_req.collection_name)
                .map_err(sutra_err_to_status)
                .inspect_err(|_| self.metrics.record_error())?;
            prepared.push(query_req);
        }

        let total = prepared.len();
        let mut join_set = JoinSet::new();

        for (idx, query_req) in prepared.into_iter().enumerate() {
            let svc = self.clone();
            join_set.spawn(async move {
                let res = svc.execute_query_unchecked(query_req).await?.into_inner();
                Ok::<(usize, QueryResponse), Status>((idx, res))
            });
        }

        let mut ordered: Vec<Option<QueryResponse>> = vec![None; total];
        while let Some(joined) = join_set.join_next().await {
            let (idx, res) = joined
                .map_err(|e| Status::internal(format!("batch_query worker failed: {}", e)))
                .inspect_err(|_| self.metrics.record_error())??;
            ordered[idx] = Some(res);
        }

        let responses = ordered.into_iter().flatten().collect();
        Ok(Response::new(BatchQueryResponse { responses }))
    }

    async fn batch_distances(
        &self,
        request: Request<BatchDistanceRequest>,
    ) -> Result<Response<BatchDistanceResponse>, Status> {
        self.auth
            .authorize_grpc_metadata(request.metadata(), Role::Read, None)
            .inspect_err(|_| self.metrics.record_error())?;
        let req = request.into_inner();
        let dim = req.dimension as usize;
        if dim == 0 {
            self.metrics.record_error();
            return Err(Status::invalid_argument("Dimension must be greater than 0"));
        }
        if req.query_vector.len() != dim {
            self.metrics.record_error();
            return Err(Status::invalid_argument(format!(
                "Query vector length ({}) does not match dimension ({})",
                req.query_vector.len(),
                dim
            )));
        }
        if !req.target_vectors.len().is_multiple_of(dim) {
            self.metrics.record_error();
            return Err(Status::invalid_argument(format!(
                "Target vectors length ({}) is not a multiple of dimension ({})",
                req.target_vectors.len(),
                dim
            )));
        }

        let metric = Metric::from_str(&req.metric)
            .map_err(sutra_err_to_status)
            .inspect_err(|_| self.metrics.record_error())?;
        if req.query_vector.iter().any(|v| !v.is_finite())
            || req.target_vectors.iter().any(|v| !v.is_finite())
        {
            self.metrics.record_error();
            return Err(Status::invalid_argument(
                "query_vector and target_vectors must contain only finite floats",
            ));
        }
        let query_vec = req.query_vector;
        let target_vecs = req.target_vectors;
        let scores = tokio::task::spawn_blocking(move || -> Result<Vec<f32>, SutraError> {
            let num_targets = target_vecs.len() / dim;
            let mut scores = Vec::with_capacity(num_targets);

            let q_vec = if metric == Metric::Cosine {
                crate::distance::simd::normalize_copy(&query_vec)
            } else {
                query_vec
            };

            // Target chunks may be unnormalized, so always pass is_normalized = false.
            for chunk in target_vecs.chunks_exact(dim) {
                let score = crate::distance::simd::compute_vector_score(&q_vec, chunk, metric, false)?;
                scores.push(score);
            }
            Ok(scores)
        })
        .await
        .map_err(|e| Status::internal(format!("batch_distances task panicked: {}", e)))
        .inspect_err(|_| self.metrics.record_error())?
        .map_err(sutra_err_to_status)
        .inspect_err(|_| self.metrics.record_error())?;

        Ok(Response::new(BatchDistanceResponse { scores }))
    }

    async fn save(&self, request: Request<SaveRequest>) -> Result<Response<SaveResponse>, Status> {
        let meta = request.metadata().clone();
        let req = request.into_inner();
        if let Err(st) = self
            .auth
            .authorize_grpc_metadata(&meta, Role::Admin, Some(&req.collection_name))
        {
            self.metrics.record_error();
            return Err(st);
        }
        let (path, bytes_written) = self
            .save_collection_internal(&req.collection_name)
            .await
            .map_err(|e| *e)
            .inspect_err(|_| self.metrics.record_error())?;
        Ok(Response::new(SaveResponse {
            success: true,
            message: format!(
                "Collection '{}' saved ({} bytes)",
                req.collection_name, bytes_written
            ),
            path: path.to_string_lossy().into_owned(),
            bytes_written,
        }))
    }

    async fn compact(
        &self,
        request: Request<CompactRequest>,
    ) -> Result<Response<CompactResponse>, Status> {
        let meta = request.metadata().clone();
        let req = request.into_inner();
        if let Err(st) = self
            .auth
            .authorize_grpc_metadata(&meta, Role::Admin, Some(&req.collection_name))
        {
            self.metrics.record_error();
            return Err(st);
        }
        let count = self
            .compact_collection_internal(&req.collection_name)
            .await
            .map_err(|e| *e)
            .inspect_err(|_| self.metrics.record_error())?;
        Ok(Response::new(CompactResponse {
            success: true,
            count: count as u64,
            message: format!(
                "Collection '{}' compacted ({} active documents)",
                req.collection_name, count
            ),
        }))
    }
}

impl SutraGrpcService {
    #[allow(clippy::result_large_err)]
    async fn execute_query_unchecked(&self, req: QueryRequest) -> Result<Response<QueryResponse>, Status> {
        let start = Instant::now();
        let col_name = req.collection_name.clone();
        let col_arc = self
            .get_collection_arc(&req.collection_name)
            .await
            .map_err(|e| *e)
            .inspect_err(|_| self.metrics.record_error())?;

        let filter_val = match req.filter_json {
            Some(ref s) if !s.trim().is_empty() => {
                let parsed: serde_json::Value = serde_json::from_str(s)
                    .map_err(|e| Status::invalid_argument(format!("Invalid filter JSON: {}", e)))
                    .inspect_err(|_| self.metrics.record_error())?;
                Some(parsed)
            }
            _ => None,
        };

        let sparse_vec = match req.sparse_vector {
            Some(sv) => {
                if sv.values.iter().any(|x| !x.is_finite()) {
                    self.metrics.record_error();
                    return Err(Status::invalid_argument(
                        "sparse_vector values must be finite floats",
                    ));
                }
                Some(
                    SparseVector::try_new(sv.indices, sv.values)
                        .map_err(|e| Status::invalid_argument(format!("Invalid sparse_vector: {}", e)))
                        .inspect_err(|_| self.metrics.record_error())?,
                )
            }
            None => None,
        };

        let colbert_tokens: Option<Vec<Vec<f32>>> = match req.colbert_tokens {
            Some(mv) => {
                let mut toks = Vec::with_capacity(mv.vectors.len());
                for v in mv.vectors {
                    if v.values.is_empty() || v.values.iter().any(|x| !x.is_finite()) {
                        self.metrics.record_error();
                        return Err(Status::invalid_argument(
                            "colbert_tokens must contain non-empty finite float vectors",
                        ));
                    }
                    toks.push(v.values);
                }
                Some(toks)
            }
            None => None,
        };
        let vector_owned: Option<Vec<f32>> = if !req.vector.is_empty() {
            if req.vector.iter().any(|x| !x.is_finite()) {
                self.metrics.record_error();
                return Err(Status::invalid_argument(
                    "Query vector must contain only finite floats",
                ));
            }
            Some(req.vector)
        } else {
            None
        };
        let text_owned: Option<String> = req
            .text
            .filter(|s| !s.trim().is_empty());
        let namespace_owned: Option<String> = req.namespace.filter(|s| !s.is_empty());

        let has_vec = vector_owned.is_some();
        let has_txt = text_owned.is_some();
        let has_sp = sparse_vec.as_ref().is_some_and(|sv| !sv.is_empty());
        let has_cb = colbert_tokens.as_ref().is_some_and(|ct| !ct.is_empty());
        if !(has_vec || has_txt || has_sp || has_cb) {
            self.metrics.record_error();
            return Err(Status::invalid_argument(
                "Query must specify at least one of vector, text, sparse_vector, or colbert_tokens",
            ));
        }

        if req.top_k > 10_000 {
            self.metrics.record_error();
            return Err(Status::invalid_argument(
                "top_k must be between 1 and 10000",
            ));
        }
        let top_k = if req.top_k > 0 { req.top_k as usize } else { 10 };
        if !req.dense_weight.is_finite()
            || !req.bm25_weight.is_finite()
            || !req.sparse_weight.is_finite()
            || !req.colbert_weight.is_finite()
            || req.dense_weight < 0.0
            || req.bm25_weight < 0.0
            || req.sparse_weight < 0.0
            || req.colbert_weight < 0.0
        {
            self.metrics.record_error();
            return Err(Status::invalid_argument(
                "Fusion weights must be finite numbers >= 0.0",
            ));
        }
        let d_w = if req.dense_weight > 0.0 { req.dense_weight } else { 1.0 };
        let b_w = if req.bm25_weight > 0.0 { req.bm25_weight } else { 1.0 };
        let s_w = if req.sparse_weight > 0.0 { req.sparse_weight } else { 1.0 };
        let c_w = if req.colbert_weight > 0.0 { req.colbert_weight } else { 1.0 };
        let hybrid = req.hybrid;
        let use_ann = req.use_ann;
        let return_raw = req.return_raw_modalities;
        if req.idf_overrides.values().any(|v| !v.is_finite() || *v < 0.0) {
            self.metrics.record_error();
            return Err(Status::invalid_argument(
                "idf_overrides values must be finite numbers >= 0.0",
            ));
        }
        let idf_overrides = if req.idf_overrides.is_empty() {
            None
        } else {
            Some(req.idf_overrides)
        };
        if let Some(avg_dl) = req.avg_doc_length {
            if !avg_dl.is_finite() || avg_dl < 0.0 {
                self.metrics.record_error();
                return Err(Status::invalid_argument(
                    "avg_doc_length must be a finite number >= 0.0",
                ));
            }
        }
        let avg_dl_override = req.avg_doc_length;

        let to_proto = |r: NativeSearchResult| SearchResult {
            id: r.id,
            score: r.score,
            text: if r.text.is_empty() { None } else { Some(r.text) },
            metadata_json: serde_json::to_string(&r.metadata).ok(),
            dense_score: r.dense_score,
            bm25_score: r.bm25_score,
            sparse_score: r.sparse_score,
            colbert_score: r.colbert_score,
            namespace: r.namespace,
        };

        let col = col_arc.read_owned().await;
        if let Some(ref ct) = colbert_tokens {
            for tok in ct {
                if tok.len() != col.dimension {
                    self.metrics.record_error();
                    return Err(Status::invalid_argument(format!(
                        "ColBERT token dimension ({}) does not match collection dimension ({})",
                        tok.len(),
                        col.dimension
                    )));
                }
            }
        }
        let mode = classify_query_mode(&col, has_vec, has_txt, has_sp, has_cb, hybrid, use_ann);
        if return_raw {
            let raw = tokio::task::spawn_blocking(move || {
                col.query_raw_modalities_with_idf(
                    vector_owned.as_deref(),
                    text_owned.as_deref(),
                    sparse_vec.as_ref(),
                    colbert_tokens.as_deref(),
                    namespace_owned.as_deref(),
                    filter_val.as_ref(),
                    top_k,
                    hybrid,
                    use_ann,
                    None,
                    idf_overrides.as_ref(),
                    avg_dl_override,
                )
            })
            .await
            .map_err(|e| Status::internal(format!("query task panicked: {}", e)))
            .inspect_err(|_| self.metrics.record_error())?
            .map_err(sutra_err_to_status)
            .inspect_err(|_| self.metrics.record_error())?;

            let elapsed = start.elapsed();
            self.metrics
                .record_query(&col_name, mode, elapsed.as_secs_f64());

            return Ok(Response::new(QueryResponse {
                results: raw.direct_hits.into_iter().map(to_proto).collect(),
                latency_micros: elapsed.as_micros() as u64,
                dense_candidates: raw
                    .dense_candidates
                    .into_iter()
                    .map(|(r, _)| to_proto(r))
                    .collect(),
                bm25_candidates: raw
                    .bm25_candidates
                    .into_iter()
                    .map(|(r, _)| to_proto(r))
                    .collect(),
                sparse_candidates: raw
                    .sparse_candidates
                    .into_iter()
                    .map(|(r, _)| to_proto(r))
                    .collect(),
                colbert_candidates: raw
                    .colbert_candidates
                    .into_iter()
                    .map(|(r, _)| to_proto(r))
                    .collect(),
            }));
        }

        let search_results = tokio::task::spawn_blocking(move || {
            col.query_with_rerank_and_idf(
                vector_owned.as_deref(),
                text_owned.as_deref(),
                sparse_vec.as_ref(),
                colbert_tokens.as_deref(),
                namespace_owned.as_deref(),
                filter_val.as_ref(),
                top_k,
                hybrid,
                None,
                60,
                d_w,
                b_w,
                s_w,
                c_w,
                use_ann,
                None,
                idf_overrides.as_ref(),
                avg_dl_override,
            )
        })
        .await
        .map_err(|e| Status::internal(format!("query task panicked: {}", e)))
        .inspect_err(|_| self.metrics.record_error())?
        .map_err(sutra_err_to_status)
        .inspect_err(|_| self.metrics.record_error())?;

        let results = search_results.into_iter().map(to_proto).collect();

        let elapsed = start.elapsed();
        self.metrics
            .record_query(&col_name, mode, elapsed.as_secs_f64());

        Ok(Response::new(QueryResponse {
            results,
            latency_micros: elapsed.as_micros() as u64,
            dense_candidates: Vec::new(),
            bm25_candidates: Vec::new(),
            sparse_candidates: Vec::new(),
            colbert_candidates: Vec::new(),
        }))
    }
}
