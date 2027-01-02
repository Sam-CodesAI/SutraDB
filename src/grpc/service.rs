use std::path::{Component, Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::RwLock;
use tokio::task::JoinSet;
use tonic::{Request, Response, Status};

use crate::collection::{CompactionFlightGuard, NativeCollection, NativeDocument, NativeSearchResult};
use crate::distance::Metric;
use crate::error::SutraError;
use crate::filter::FilterEngine;
use crate::grpc::auth::{ApiKeyPolicy, AuthConfig, AuthRegistry, Role};
use crate::grpc::metrics::{classify_query_mode, MetricsRegistry};
use crate::grpc::pool::{
    collection_artifact_files_to_unlink, sutra_path_for, write_manifest_for_collection_with_meta,
    CatalogEntry, CollectionLease, CollectionPool,
};
use crate::grpc::proto::sutra_service_server::{SutraService, SutraServiceServer};
use crate::grpc::proto::*;
use crate::sparse::SparseVector;
use crate::validate_collection_name;

pub const GRPC_MAX_MESSAGE_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_BATCH_QUERIES: usize = 1000;

pub(crate) fn wal_records_for_collection(col: &NativeCollection) -> u64 {
    col.wal.as_ref().map_or(0, |w| w.pending_records())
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

pub(crate) fn max_batch_concurrency() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 8))
        .unwrap_or(8)
}

#[derive(Clone)]
pub struct SutraGrpcService {
    pool: Arc<CollectionPool>,
    ddl_lock: Arc<tokio::sync::Mutex<()>>,
    start_time: Instant,
    default_data_dir: Option<PathBuf>,
    auth: Arc<AuthRegistry>,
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
        let metrics = Arc::new(MetricsRegistry::new());
        let pool = CollectionPool::from_env(default_data_dir.clone(), Arc::clone(&metrics));
        Self::from_parts(default_data_dir, auth, metrics, pool)
    }

    #[cfg(all(test, feature = "cloud-r2"))]
    pub(crate) fn with_auth_and_r2(
        default_data_dir: Option<PathBuf>,
        auth: AuthConfig,
        r2: Option<Arc<crate::storage::r2_sync::R2Client>>,
    ) -> Self {
        let metrics = Arc::new(MetricsRegistry::new());
        let pool = CollectionPool::with_limits_and_r2(
            default_data_dir.clone(),
            Arc::clone(&metrics),
            crate::grpc::pool::DEFAULT_MAX_RESIDENT_COLLECTIONS,
            crate::grpc::pool::DEFAULT_IDLE_TTL_SECS,
            r2,
        );
        Self::from_parts(default_data_dir, auth, metrics, pool)
    }

    fn from_parts(
        default_data_dir: Option<PathBuf>,
        auth: AuthConfig,
        metrics: Arc<MetricsRegistry>,
        pool: Arc<CollectionPool>,
    ) -> Self {
        let auth_registry = Arc::new(AuthRegistry::new(auth, default_data_dir.as_deref()));
        Self {
            pool,
            ddl_lock: Arc::new(tokio::sync::Mutex::new(())),
            start_time: Instant::now(),
            default_data_dir,
            auth: auth_registry,
            metrics,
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
        let svc = Self::with_auth(None, auth);
        svc.pool.register_in_memory_sync(name, collection);
        svc
    }

    pub fn build_grpc_server(self) -> SutraServiceServer<Self> {
        SutraServiceServer::new(self)
            .max_decoding_message_size(GRPC_MAX_MESSAGE_BYTES)
            .max_encoding_message_size(GRPC_MAX_MESSAGE_BYTES)
    }

    pub fn set_fail_closed(&self, enabled: bool) {
        self.auth.set_fail_closed(enabled);
    }

    pub fn auth(&self) -> &AuthRegistry {
        &self.auth
    }

    pub fn auth_registry(&self) -> &Arc<AuthRegistry> {
        &self.auth
    }

    pub fn metrics(&self) -> &MetricsRegistry {
        &self.metrics
    }

    pub fn pool(&self) -> &Arc<CollectionPool> {
        &self.pool
    }

    pub fn default_data_dir(&self) -> Option<&PathBuf> {
        self.default_data_dir.as_ref()
    }

    pub fn start_time(&self) -> Instant {
        self.start_time
    }

    pub async fn add_collection(&self, name: String, collection: NativeCollection) {
        self.pool.register_in_memory(name, collection).await;
    }

    pub async fn flush_all_persistent_collections(&self) {
        self.pool.flush_all_persistent().await;
    }

    pub async fn hydrate_r2_catalog_if_empty(&self) -> usize {
        let restored_keys = self.pool.restore_r2_keys_if_missing(&self.auth).await;
        if restored_keys > 0 {
            println!(
                "[SutraDB] Restored {} API key(s) from R2 __meta/keys.json",
                restored_keys
            );
        }
        self.pool.hydrate_r2_catalog_if_empty().await
    }

    pub async fn sync_keys_to_r2(&self) -> Result<bool, String> {
        self.pool.sync_keys_to_r2(&self.auth).await
    }

    pub fn spawn_r2_sync_worker(&self, shutdown: tokio::sync::watch::Receiver<bool>) {
        #[cfg(feature = "cloud-r2")]
        self.pool
            .spawn_r2_sync_worker_with_auth(shutdown, Some(Arc::clone(&self.auth)));
        #[cfg(not(feature = "cloud-r2"))]
        let _ = shutdown;
    }

    pub fn spawn_pool_reaper(&self, mut shutdown: tokio::sync::watch::Receiver<bool>) {
        let pool = Arc::clone(&self.pool);
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(std::time::Duration::from_secs(15));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tokio::select! {
                    res = shutdown.changed() => {
                        if res.is_err() || *shutdown.borrow() {
                            break;
                        }
                    }
                    _ = interval.tick() => {
                        if *shutdown.borrow() {
                            break;
                        }
                        let _ = pool.evict_excess_or_idle(false).await;
                    }
                }
            }
        });
    }

    pub(crate) fn policy_allows_catalog_entry(
        policy: Option<&ApiKeyPolicy>,
        ce: &CatalogEntry,
    ) -> bool {
        let Some(p) = policy else {
            return true;
        };
        if !p.allows_collection(&ce.name) {
            return false;
        }
        if let Some(ref req_ns) = p.tenant_namespace {
            if ce.owner_tenant.as_deref() != Some(req_ns.as_str()) {
                return false;
            }
        }
        true
    }

    pub(crate) async fn ensure_tenant_collection_access(
        &self,
        policy: Option<&ApiKeyPolicy>,
        name: &str,
    ) -> Result<(), Box<Status>> {
        let Some(p) = policy else {
            return Ok(());
        };
        if let Some(ref req_ns) = p.tenant_namespace {
            if let Some(ce) = self.pool.get_catalog_entry(name).await {
                match ce.owner_tenant.as_deref() {
                    Some(owner) if owner == req_ns.as_str() => {}
                    Some(_) => {
                        return Err(Box::new(Status::permission_denied(format!(
                            "Collection '{}' belongs to a different tenant",
                            name
                        ))));
                    }
                    None => {
                        return Err(Box::new(Status::permission_denied(format!(
                            "Collection '{}' has no tenant owner and is restricted to cluster-admin",
                            name
                        ))));
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) async fn check_doc_quota(
        &self,
        policy: Option<&ApiKeyPolicy>,
        col_name: &str,
        new_docs: u64,
    ) -> Result<(), Box<Status>> {
        let Some(p) = policy else {
            return Ok(());
        };
        let Some(max_docs) = p.max_docs else {
            return Ok(());
        };
        let current = if let Some(ref ns) = p.tenant_namespace {
            self.pool.total_docs_for_tenant(ns, None).await
        } else if let Some(ce) = self.pool.get_catalog_entry(col_name).await {
            ce.doc_count_hint
        } else {
            0
        };
        if current.saturating_add(new_docs) > max_docs {
            return Err(Box::new(Status::permission_denied(format!(
                "Quota exceeded: max_docs limit ({}) reached (current={}, attempted_add={})",
                max_docs, current, new_docs
            ))));
        }
        Ok(())
    }

    pub async fn render_prometheus_metrics(&self) -> String {
        self.render_prometheus_metrics_for_policy(None).await
    }

    pub async fn render_prometheus_metrics_for_policy(
        &self,
        policy: Option<&ApiKeyPolicy>,
    ) -> String {
        let snapshots = self
            .pool
            .collect_metrics_snapshots(|_name, ce| {
                if !Self::policy_allows_catalog_entry(policy, ce) {
                    return false;
                }
                if let Some(p) = policy {
                    if !p.is_cluster_admin() {
                        if let Some(ref ns) = p.tenant_namespace {
                            let owns = ce.owner_tenant.as_deref() == Some(ns.as_str())
                                || ce.namespace_doc_counts.contains_key(ns);
                            if !owns {
                                return false;
                            }
                        }
                    }
                }
                true
            })
            .await;

        let include_global = policy.is_none_or(|p| p.is_cluster_admin());
        self.metrics.render_prometheus_scoped(
            &snapshots,
            |col_name| {
                policy.is_none_or(|p| {
                    p.allows_collection(col_name)
                        && (!p.tenant_namespace.is_some()
                            || p.is_cluster_admin()
                            || snapshots.iter().any(|s| s.name == col_name))
                })
            },
            include_global,
        )
    }

    pub(crate) fn spawn_async_compaction(
        pool: Arc<CollectionPool>,
        col_arc: Arc<RwLock<NativeCollection>>,
        col_name: String,
    ) {
        tokio::spawn(async move {
            let flag = {
                let col = col_arc.read().await;
                Arc::clone(&col.compaction_in_flight)
            };
            let Some(_flight_guard) = CompactionFlightGuard::try_acquire(&flag) else {
                return;
            };
            let plan = {
                let mut col = col_arc.write().await;
                col.prepare_segment_compaction(Some(0.25))
            };
            let Some(plan) = plan else {
                return;
            };
            let Ok(Ok(output)) = tokio::task::spawn_blocking(move || {
                NativeCollection::execute_segment_compaction(plan)
            })
            .await
            else {
                return;
            };
            {
                let mut col = Arc::clone(&col_arc).write_owned().await;
                let _ = tokio::task::spawn_blocking(move || {
                    col.commit_segment_compaction_for_dir(
                        output.built,
                        &output.replaced_ids,
                        Some(&output.lsm_dir),
                    )
                })
                .await;
            }
            let guard = col_arc.read().await;
            pool.update_catalog_after_write(&col_name, &guard).await;
        });
    }

    fn resolve_confined_data_dir(
        &self,
        req_data_dir: Option<&str>,
    ) -> Result<Option<PathBuf>, Box<Status>> {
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
        policy: Option<&ApiKeyPolicy>,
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
        if self.pool.contains_collection(name).await {
            return Ok((false, None));
        }

        if let Some(p) = policy {
            if let Some(max_cols) = p.max_collections {
                let current_count = self.pool.count_collections_for_policy(p).await;
                if current_count >= max_cols as u64 {
                    return Err(Box::new(Status::permission_denied(format!(
                        "Quota exceeded: max_collections limit ({}) reached (current={})",
                        max_cols, current_count
                    ))));
                }
            }
        }

        let owner_tenant = policy.and_then(|p| p.tenant_namespace.clone());
        let owner_key_id = policy.map(|p| p.key_id.clone());
        let sp_clone = storage_path.clone();
        let name_for_blocking = name.to_string();
        let owner_tenant_b = owner_tenant.clone();
        let owner_key_b = owner_key_id.clone();

        let (col, stats) = tokio::task::spawn_blocking(
            move || -> Result<(NativeCollection, serde_json::Value), Box<Status>> {
                let mut col = NativeCollection::new(
                    name_for_blocking.clone(),
                    dimension,
                    metric,
                    sp_clone.clone(),
                    enable_wal,
                )
                .map_err(|e| Box::new(sutra_err_to_status(e)))?;
                col.set_managed_async_compaction(true);

                write_manifest_for_collection_with_meta(
                    &col,
                    owner_tenant_b.as_deref(),
                    owner_key_b.as_deref(),
                    false,
                )
                .map_err(|e| {
                    Box::new(Status::internal(format!(
                        "Failed to write collection manifest: {}",
                        e
                    )))
                })?;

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
            },
        )
        .await
        .map_err(|e| Box::new(Status::internal(format!("create_collection task panicked: {}", e))))??;

        let catalog_entry = CatalogEntry {
            name: name.to_string(),
            dimension,
            metric,
            enable_wal,
            storage_dir: resolved_dir,
            owner_tenant,
            owner_key_id,
            doc_count_hint: 0,
            disk_bytes_hint: col
                .storage_path
                .as_ref()
                .and_then(|sp| sp.parent())
                .map(|d| crate::grpc::pool::compute_collection_disk_bytes(d, name))
                .unwrap_or(0),
            namespace_doc_counts: std::collections::HashMap::new(),
            remote_r2_pending: false,
            r2_synced_lsn: 0,
            r2_last_sync_ts: 0,
            r2_generation: 0,
        };

        let _lease = self.pool.insert_new_collection(catalog_entry, col).await;
        Ok((true, Some(stats)))
    }

    pub(crate) async fn drop_collection_internal(&self, name: &str) -> Result<bool, Box<Status>> {
        validate_collection_name(name).map_err(|e| Box::new(sutra_err_to_status(e)))?;

        let _ddl_guard = self.ddl_lock.lock().await;
        let (storage_path, removed_from_pool) = self.pool.remove_collection(name).await;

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
            for artifact in collection_artifact_files_to_unlink(&dir, name) {
                removed_any_file |= unlink(artifact)?;
            }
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
            let idx_sp = crate::storage::index_sidecar_path(&sp);
            removed_any_file |= unlink(crate::storage::lock_path_for_storage(&sp))?;
            removed_any_file |= unlink(idx_sp)?;
            removed_any_file |= unlink(sp.with_extension("wal"))?;
            removed_any_file |= unlink(sp.with_extension("tmp"))?;
            removed_any_file |= unlink(sp)?;
        }

        #[cfg(feature = "cloud-r2")]
        let removed_remote = self.pool.delete_collection_remote(name).await?;
        #[cfg(not(feature = "cloud-r2"))]
        let removed_remote = 0usize;

        Ok(removed_from_pool || removed_any_file || removed_remote > 0)
    }

    pub(crate) async fn acquire_lease(&self, name: &str) -> Result<CollectionLease, Box<Status>> {
        self.pool.acquire_lease(name).await
    }

    pub(crate) async fn save_collection_internal(
        &self,
        name: &str,
    ) -> Result<(PathBuf, u64), Box<Status>> {
        let lease = self.acquire_lease(name).await?;
        let col_arc = Arc::clone(lease.handle());
        let default_data_dir = self.default_data_dir.clone();
        let col_name = name.to_string();
        let cat_meta = self.pool.get_catalog_entry(name).await;
        let owner_tenant = cat_meta.as_ref().and_then(|c| c.owner_tenant.clone());
        let owner_key_id = cat_meta.as_ref().and_then(|c| c.owner_key_id.clone());

        let mut col = Arc::clone(&col_arc).write_owned().await;
        let res = tokio::task::spawn_blocking(move || -> Result<(PathBuf, u64), Box<Status>> {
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
            write_manifest_for_collection_with_meta(
                &col,
                owner_tenant.as_deref(),
                owner_key_id.as_deref(),
                true,
            )
            .map_err(|e| {
                Box::new(Status::internal(format!("Failed to refresh manifest: {}", e)))
            })?;
            let saved_path = col
                .storage_path
                .clone()
                .unwrap_or_else(|| PathBuf::from(format!("{}.sutra", col_name)));
            Ok((saved_path, bytes_written))
        })
        .await
        .map_err(|e| Box::new(Status::internal(format!("save task panicked: {}", e))))??;

        let guard = col_arc.read().await;
        self.pool.update_catalog_after_write(name, &guard).await;
        drop(lease);
        Ok(res)
    }

    pub(crate) async fn compact_collection_internal(&self, name: &str) -> Result<usize, Box<Status>> {
        let lease = self.acquire_lease(name).await?;
        let col_arc = Arc::clone(lease.handle());
        let cat_meta = self.pool.get_catalog_entry(name).await;
        let owner_tenant = cat_meta.as_ref().and_then(|c| c.owner_tenant.clone());
        let owner_key_id = cat_meta.as_ref().and_then(|c| c.owner_key_id.clone());

        let mut col = Arc::clone(&col_arc).write_owned().await;
        let count = tokio::task::spawn_blocking(move || -> Result<usize, Box<Status>> {
            col.compact()
                .map_err(|e| Box::new(sutra_err_to_status(e)))?;
            let _ = write_manifest_for_collection_with_meta(
                &col,
                owner_tenant.as_deref(),
                owner_key_id.as_deref(),
                true,
            );
            Ok(col.count())
        })
        .await
        .map_err(|e| Box::new(Status::internal(format!("compact task panicked: {}", e))))??;

        let guard = col_arc.read().await;
        self.pool.update_catalog_after_write(name, &guard).await;
        drop(lease);
        Ok(count)
    }
}

#[tonic::async_trait]
impl SutraService for SutraGrpcService {
    async fn health(&self, request: Request<HealthRequest>) -> Result<Response<HealthResponse>, Status> {
        let count = if self.auth.requires_auth() {
            match self
                .auth
                .authorize_grpc_metadata(request.metadata(), Role::Read, None)
            {
                Ok(Some(_)) => self.pool.catalog_snapshot().await.len() as u32,
                _ => 0,
            }
        } else {
            self.pool.catalog_snapshot().await.len() as u32
        };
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
        let policy = self
            .auth
            .authorize_grpc_metadata(&meta, Role::Admin, Some(&req.collection_name))
            .inspect_err(|_| self.metrics.record_error())?;

        let (created, _) = self
            .create_collection_internal(
                &req.collection_name,
                req.dimension as usize,
                &req.metric,
                req.data_dir.as_deref(),
                true,
                policy.as_ref(),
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
        let policy = self
            .auth
            .authorize_grpc_metadata(&meta, Role::Admin, Some(&req.collection_name))
            .inspect_err(|_| self.metrics.record_error())?;
        self.ensure_tenant_collection_access(policy.as_ref(), &req.collection_name)
            .await
            .map_err(|e| *e)
            .inspect_err(|_| self.metrics.record_error())?;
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
        let catalog = self.pool.catalog_snapshot().await;
        let mut collection_names: Vec<String> = catalog
            .into_iter()
            .filter(|ce| Self::policy_allows_catalog_entry(policy.as_ref(), ce))
            .map(|ce| ce.name)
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
        let policy = self
            .auth
            .authorize_grpc_metadata(&meta, Role::Read, Some(&req.collection_name))
            .inspect_err(|_| self.metrics.record_error())?;
        self.ensure_tenant_collection_access(policy.as_ref(), &req.collection_name)
            .await
            .map_err(|e| *e)
            .inspect_err(|_| self.metrics.record_error())?;

        let lease = self
            .acquire_lease(&req.collection_name)
            .await
            .map_err(|e| *e)
            .inspect_err(|_| self.metrics.record_error())?;
        let tenant_ns = policy.as_ref().and_then(|p| p.tenant_namespace.clone());
        let col = Arc::clone(lease.handle()).read_owned().await;
        let resp = tokio::task::spawn_blocking(move || {
            let wal_records = wal_records_for_collection(&col);
            let count = match tenant_ns.as_deref() {
                Some(ns) => col.list_active_documents_in_namespace(Some(ns), 0, 0).0 as u64,
                None => col.count() as u64,
            };
            CollectionStatsResponse {
                name: col.name.clone(),
                count,
                dimension: col.dimension as u32,
                metric: col.metric.as_str().to_string(),
                is_dirty: col.dirty_index,
                wal_records,
            }
        })
        .await
        .map_err(|e| Status::internal(format!("get_stats task panicked: {}", e)))
        .inspect_err(|_| self.metrics.record_error())?;
        drop(lease);
        Ok(Response::new(resp))
    }

    async fn insert(&self, request: Request<InsertRequest>) -> Result<Response<InsertResponse>, Status> {
        let meta = request.metadata().clone();
        let req = request.into_inner();
        let policy = self
            .auth
            .authorize_grpc_metadata(&meta, Role::Write, Some(&req.collection_name))
            .inspect_err(|_| self.metrics.record_error())?;
        self.ensure_tenant_collection_access(policy.as_ref(), &req.collection_name)
            .await
            .map_err(|e| *e)
            .inspect_err(|_| self.metrics.record_error())?;

        let lease = self
            .acquire_lease(&req.collection_name)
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

            let forced_ns = if let Some(ref p) = policy {
                p.enforce_namespace_grpc(d.namespace.as_deref())
                    .inspect_err(|_| self.metrics.record_error())?
            } else {
                d.namespace.filter(|s| !s.is_empty())
            };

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
                namespace: forced_ns,
                text: d.text.unwrap_or_default(),
                metadata,
                sparse_vector,
                colbert_tokens,
            });
            vecs.push(d.vector);
        }

        // Cross-tenant overwrite protection + doc quota enforcement before mutation
        let col_arc = Arc::clone(lease.handle());
        let scoped_ns = policy.as_ref().and_then(|p| p.tenant_namespace.clone());
        let new_docs_delta = {
            let guard = col_arc.read().await;
            let mut delta = 0u64;
            for d in &docs {
                if let Some(existing) = guard.get_document_by_id(&d.id) {
                    if let Some(ref req_ns) = scoped_ns {
                        if existing.namespace.as_deref() != Some(req_ns.as_str()) {
                            self.metrics.record_error();
                            return Err(Status::permission_denied(format!(
                                "Cannot overwrite document '{}' belonging to a different tenant_namespace",
                                d.id
                            )));
                        }
                    }
                } else {
                    delta += 1;
                }
            }
            delta
        };

        self.check_doc_quota(policy.as_ref(), &req.collection_name, new_docs_delta)
            .await
            .map_err(|e| *e)
            .inspect_err(|_| self.metrics.record_error())?;

        let mut col = Arc::clone(&col_arc).write_owned().await;
        let (_total_count, needs_compact) = tokio::task::spawn_blocking(move || {
            let total = col.insert(docs, vecs)?;
            let compact = col.should_auto_compact();
            Ok::<_, SutraError>((total, compact))
        })
        .await
        .map_err(|e| Status::internal(format!("insert task panicked: {}", e)))
        .inspect_err(|_| self.metrics.record_error())?
        .map_err(sutra_err_to_status)
        .inspect_err(|_| self.metrics.record_error())?;

        {
            let guard = col_arc.read().await;
            self.pool
                .update_catalog_after_write(&req.collection_name, &guard)
                .await;
        }

        if needs_compact {
            Self::spawn_async_compaction(
                Arc::clone(&self.pool),
                col_arc,
                req.collection_name.clone(),
            );
        }

        drop(lease);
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
        let policy = self
            .auth
            .authorize_grpc_metadata(&meta, Role::Write, Some(&req.collection_name))
            .inspect_err(|_| self.metrics.record_error())?;
        self.ensure_tenant_collection_access(policy.as_ref(), &req.collection_name)
            .await
            .map_err(|e| *e)
            .inspect_err(|_| self.metrics.record_error())?;

        let lease = self
            .acquire_lease(&req.collection_name)
            .await
            .map_err(|e| *e)
            .inspect_err(|_| self.metrics.record_error())?;

        let ids = req.ids;
        let col_arc = Arc::clone(lease.handle());
        if let Some(ref req_ns) = policy.as_ref().and_then(|p| p.tenant_namespace.clone()) {
            let guard = col_arc.read().await;
            for id in &ids {
                if let Some(existing) = guard.get_document_by_id(id) {
                    if existing.namespace.as_deref() != Some(req_ns.as_str()) {
                        self.metrics.record_error();
                        return Err(Status::permission_denied(format!(
                            "Cannot delete document '{}' belonging to a different tenant_namespace",
                            id
                        )));
                    }
                }
            }
        }

        let mut col = Arc::clone(&col_arc).write_owned().await;
        let deleted = tokio::task::spawn_blocking(move || col.delete(&ids))
            .await
            .map_err(|e| Status::internal(format!("delete task panicked: {}", e)))
            .inspect_err(|_| self.metrics.record_error())?
            .map_err(sutra_err_to_status)
            .inspect_err(|_| self.metrics.record_error())?;

        {
            let guard = col_arc.read().await;
            self.pool
                .update_catalog_after_write(&req.collection_name, &guard)
                .await;
        }
        drop(lease);

        Ok(Response::new(DeleteResponse {
            deleted_count: deleted as u64,
            success: true,
        }))
    }

    async fn query(&self, request: Request<QueryRequest>) -> Result<Response<QueryResponse>, Status> {
        let meta = request.metadata().clone();
        let mut req = request.into_inner();
        let policy = self
            .auth
            .authorize_grpc_metadata(&meta, Role::Read, Some(&req.collection_name))
            .inspect_err(|_| self.metrics.record_error())?;
        self.ensure_tenant_collection_access(policy.as_ref(), &req.collection_name)
            .await
            .map_err(|e| *e)
            .inspect_err(|_| self.metrics.record_error())?;

        let tenant_ns = if let Some(ref p) = policy {
            req.namespace = p
                .enforce_namespace_grpc(req.namespace.as_deref())
                .inspect_err(|_| self.metrics.record_error())?;
            p.tenant_namespace.clone()
        } else {
            None
        };

        self.execute_query_unchecked(req, tenant_ns).await
    }

    async fn term_stats(
        &self,
        request: Request<TermStatsRequest>,
    ) -> Result<Response<TermStatsResponse>, Status> {
        let meta = request.metadata().clone();
        let req = request.into_inner();
        let policy = self
            .auth
            .authorize_grpc_metadata(&meta, Role::Admin, Some(&req.collection_name))
            .inspect_err(|_| self.metrics.record_error())?;
        if let Some(ref p) = policy {
            if p.role != Role::Admin || p.tenant_namespace.is_some() {
                self.metrics.record_error();
                return Err(Status::permission_denied(
                    "TermStats requires cluster-admin privileges (role='admin' with no tenant_namespace)",
                ));
            }
        }
        self.ensure_tenant_collection_access(policy.as_ref(), &req.collection_name)
            .await
            .map_err(|e| *e)
            .inspect_err(|_| self.metrics.record_error())?;

        let lease = self
            .acquire_lease(&req.collection_name)
            .await
            .map_err(|e| *e)
            .inspect_err(|_| self.metrics.record_error())?;
        let col = Arc::clone(lease.handle()).read_owned().await;
        let query_text = req.query_text;
        let (doc_count, total_length, term_dfs) =
            tokio::task::spawn_blocking(move || col.collect_bm25_term_stats(&query_text))
                .await
                .map_err(|e| Status::internal(format!("term_stats task panicked: {}", e)))
                .inspect_err(|_| self.metrics.record_error())?;
        drop(lease);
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
        let top_policy = if !default_col.is_empty() {
            let p = self
                .auth
                .authorize_grpc_metadata(&meta, Role::Read, Some(&default_col))
                .inspect_err(|_| self.metrics.record_error())?;
            validate_collection_name(&default_col)
                .map_err(sutra_err_to_status)
                .inspect_err(|_| self.metrics.record_error())?;
            p
        } else {
            self.auth
                .authorize_grpc_metadata(&meta, Role::Read, None)
                .inspect_err(|_| self.metrics.record_error())?
        };

        if req.queries.is_empty() {
            return Ok(Response::new(BatchQueryResponse {
                responses: Vec::new(),
            }));
        }
        if req.queries.len() > MAX_BATCH_QUERIES {
            self.metrics.record_error();
            return Err(Status::invalid_argument(format!(
                "batch_query supports at most {} queries per request",
                MAX_BATCH_QUERIES
            )));
        }

        let tenant_ns = top_policy
            .as_ref()
            .and_then(|p| p.tenant_namespace.clone());
        let mut prepared = Vec::with_capacity(req.queries.len());
        for mut query_req in req.queries {
            if query_req.collection_name.is_empty() {
                query_req.collection_name = default_col.clone();
            }
            let p = self
                .auth
                .authorize_grpc_metadata(&meta, Role::Read, Some(&query_req.collection_name))
                .inspect_err(|_| self.metrics.record_error())?;
            self.ensure_tenant_collection_access(p.as_ref(), &query_req.collection_name)
                .await
                .map_err(|e| *e)
                .inspect_err(|_| self.metrics.record_error())?;
            if let Some(ref pol) = p {
                query_req.namespace = pol
                    .enforce_namespace_grpc(query_req.namespace.as_deref())
                    .inspect_err(|_| self.metrics.record_error())?;
            }
            validate_collection_name(&query_req.collection_name)
                .map_err(sutra_err_to_status)
                .inspect_err(|_| self.metrics.record_error())?;
            prepared.push(query_req);
        }

        let total = prepared.len();
        let max_conc = max_batch_concurrency();
        let mut join_set = JoinSet::new();
        let mut ordered: Vec<Option<QueryResponse>> = vec![None; total];

        for (idx, query_req) in prepared.into_iter().enumerate() {
            while join_set.len() >= max_conc {
                let joined = join_set
                    .join_next()
                    .await
                    .ok_or_else(|| Status::internal("batch_query join_set empty"))?;
                let (done_idx, res) = joined
                    .map_err(|e| Status::internal(format!("batch_query worker failed: {}", e)))
                    .inspect_err(|_| self.metrics.record_error())??;
                ordered[done_idx] = Some(res);
            }
            let svc = self.clone();
            let t_ns = tenant_ns.clone();
            join_set.spawn(async move {
                let res = svc.execute_query_unchecked(query_req, t_ns).await?.into_inner();
                Ok::<(usize, QueryResponse), Status>((idx, res))
            });
        }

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
        let meta = request.metadata();
        let target_collection = meta
            .get("x-collection")
            .or_else(|| meta.get("x-collection-name"))
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let policy = self
            .auth
            .authorize_grpc_metadata(meta, Role::Read, target_collection)
            .inspect_err(|_| self.metrics.record_error())?;

        if let Some(ref p) = policy {
            if !p.allows_any_collection() {
                self.metrics.record_error();
                return Err(Status::permission_denied(
                    "API key has no collection permissions for BatchDistances",
                ));
            }
            if let Some(col_name) = target_collection {
                self.ensure_tenant_collection_access(Some(p), col_name)
                    .await
                    .map_err(|e| *e)
                    .inspect_err(|_| self.metrics.record_error())?;
            }
            if let Some(req_ns) = meta
                .get("x-tenant-namespace")
                .and_then(|v| v.to_str().ok())
            {
                let _ = p
                    .enforce_namespace_grpc(Some(req_ns))
                    .inspect_err(|_| self.metrics.record_error())?;
            }
        }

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
        let policy = self
            .auth
            .authorize_grpc_metadata(&meta, Role::Admin, Some(&req.collection_name))
            .inspect_err(|_| self.metrics.record_error())?;
        self.ensure_tenant_collection_access(policy.as_ref(), &req.collection_name)
            .await
            .map_err(|e| *e)
            .inspect_err(|_| self.metrics.record_error())?;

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
        let policy = self
            .auth
            .authorize_grpc_metadata(&meta, Role::Admin, Some(&req.collection_name))
            .inspect_err(|_| self.metrics.record_error())?;
        self.ensure_tenant_collection_access(policy.as_ref(), &req.collection_name)
            .await
            .map_err(|e| *e)
            .inspect_err(|_| self.metrics.record_error())?;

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
    async fn execute_query_unchecked(
        &self,
        req: QueryRequest,
        tenant_ns: Option<String>,
    ) -> Result<Response<QueryResponse>, Status> {
        let start = Instant::now();
        let col_name = req.collection_name.clone();
        let lease = self
            .acquire_lease(&req.collection_name)
            .await
            .map_err(|e| *e)
            .inspect_err(|_| self.metrics.record_error())?;

        let filter_val = match req.filter_json {
            Some(ref s) if !s.trim().is_empty() => {
                let parsed: serde_json::Value = serde_json::from_str(s)
                    .map_err(|e| Status::invalid_argument(format!("Invalid filter JSON: {}", e)))
                    .inspect_err(|_| self.metrics.record_error())?;
                FilterEngine::validate(Some(&parsed))
                    .map_err(sutra_err_to_status)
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
        let text_owned: Option<String> = req.text.filter(|s| !s.trim().is_empty());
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
        let parse_weight = |opt: Option<f32>| -> Result<f32, Status> {
            match opt {
                Some(w) if !w.is_finite() || w < 0.0 => Err(Status::invalid_argument(
                    "Fusion weights must be finite numbers >= 0.0",
                )),
                Some(w) => Ok(w),
                None => Ok(1.0),
            }
        };
        let d_w = match parse_weight(req.dense_weight) {
            Ok(w) => w,
            Err(status) => {
                self.metrics.record_error();
                return Err(status);
            }
        };
        let b_w = match parse_weight(req.bm25_weight) {
            Ok(w) => w,
            Err(status) => {
                self.metrics.record_error();
                return Err(status);
            }
        };
        let s_w = match parse_weight(req.sparse_weight) {
            Ok(w) => w,
            Err(status) => {
                self.metrics.record_error();
                return Err(status);
            }
        };
        let c_w = match parse_weight(req.colbert_weight) {
            Ok(w) => w,
            Err(status) => {
                self.metrics.record_error();
                return Err(status);
            }
        };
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

        let col = Arc::clone(lease.handle()).read_owned().await;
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
            let metric_ns_fallback = namespace_owned.clone();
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
            let metric_tenant = tenant_ns
                .as_deref()
                .or(metric_ns_fallback.as_deref());
            self.metrics
                .record_query_for_tenant(&col_name, mode, elapsed.as_secs_f64(), metric_tenant);
            drop(lease);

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

        let metric_ns_fallback = namespace_owned.clone();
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
        let metric_tenant = tenant_ns
            .as_deref()
            .or(metric_ns_fallback.as_deref());
        self.metrics
            .record_query_for_tenant(&col_name, mode, elapsed.as_secs_f64(), metric_tenant);
        drop(lease);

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

#[cfg(test)]
mod batch2_isolation_tests {
    use super::*;
    use crate::grpc::auth::{AuthConfig, CreateKeySpec};
    use crate::grpc::proto::sutra_service_server::SutraService;
    use std::collections::HashMap;
    use tonic::metadata::MetadataValue;

    fn make_entry(name: &str, owner: Option<&str>) -> CatalogEntry {
        CatalogEntry {
            name: name.to_string(),
            dimension: 4,
            metric: Metric::Cosine,
            enable_wal: false,
            storage_dir: None,
            owner_tenant: owner.map(str::to_string),
            owner_key_id: None,
            doc_count_hint: 0,
            disk_bytes_hint: 0,
            namespace_doc_counts: HashMap::new(),
            remote_r2_pending: false,
            r2_synced_lsn: 0,
            r2_last_sync_ts: 0,
            r2_generation: 0,
        }
    }

    #[tokio::test]
    async fn unowned_collection_fails_closed_for_tenant_keys() {
        let service = SutraGrpcService::with_auth(None, AuthConfig::default());
        let auth = service.auth_registry();
        let (_t_secret, _) = auth
            .create_key(CreateKeySpec {
                role: Role::Admin,
                collections: Some(vec!["*".into()]),
                prefixes: Some(vec![]),
                tenant_namespace: Some("ns_a".into()),
                max_qps: None,
                max_docs: None,
                max_collections: None,
                expires_at: None,
                agent_id: None,
            })
            .unwrap();
        let mut t_meta = tonic::metadata::MetadataMap::new();
        t_meta.insert(
            "authorization",
            MetadataValue::try_from(format!("Bearer {}", _t_secret)).unwrap(),
        );
        let tenant_policy = auth
            .authorize_grpc_metadata(&t_meta, Role::Admin, None)
            .unwrap()
            .unwrap();

        let (_a_secret, _) = auth
            .create_key(CreateKeySpec {
                role: Role::Admin,
                collections: None,
                prefixes: None,
                tenant_namespace: None,
                max_qps: None,
                max_docs: None,
                max_collections: None,
                expires_at: None,
                agent_id: None,
            })
            .unwrap();
        let mut a_meta = tonic::metadata::MetadataMap::new();
        a_meta.insert(
            "authorization",
            MetadataValue::try_from(format!("Bearer {}", _a_secret)).unwrap(),
        );
        let admin_policy = auth
            .authorize_grpc_metadata(&a_meta, Role::Admin, None)
            .unwrap()
            .unwrap();

        let unowned = make_entry("legacy_shared", None);
        let owned_a = make_entry("ns_a_notes", Some("ns_a"));
        let owned_b = make_entry("ns_b_notes", Some("ns_b"));

        assert!(!SutraGrpcService::policy_allows_catalog_entry(
            Some(&tenant_policy),
            &unowned
        ));
        assert!(SutraGrpcService::policy_allows_catalog_entry(
            Some(&tenant_policy),
            &owned_a
        ));
        assert!(!SutraGrpcService::policy_allows_catalog_entry(
            Some(&tenant_policy),
            &owned_b
        ));
        assert!(SutraGrpcService::policy_allows_catalog_entry(
            Some(&admin_policy),
            &unowned
        ));

        let col = NativeCollection::new("legacy_shared".into(), 4, Metric::Cosine, None, false)
            .unwrap();
        service
            .pool
            .insert_new_collection(unowned, col)
            .await;

        let denied = service
            .ensure_tenant_collection_access(Some(&tenant_policy), "legacy_shared")
            .await;
        assert!(denied.is_err());
        assert_eq!(denied.unwrap_err().code(), tonic::Code::PermissionDenied);

        let allowed = service
            .ensure_tenant_collection_access(Some(&admin_policy), "legacy_shared")
            .await;
        assert!(allowed.is_ok());
    }

    #[tokio::test]
    async fn term_stats_restricted_to_cluster_admin() {
        let service = SutraGrpcService::with_auth(None, AuthConfig::default());
        let auth = service.auth_registry();
        let (tenant_admin_key, _) = auth
            .create_key(CreateKeySpec {
                role: Role::Admin,
                collections: Some(vec!["*".into()]),
                prefixes: Some(vec![]),
                tenant_namespace: Some("ns_a".into()),
                max_qps: None,
                max_docs: None,
                max_collections: None,
                expires_at: None,
                agent_id: None,
            })
            .unwrap();
        let (read_key, _) = auth
            .create_key(CreateKeySpec {
                role: Role::Read,
                collections: Some(vec!["*".into()]),
                prefixes: Some(vec![]),
                tenant_namespace: None,
                max_qps: None,
                max_docs: None,
                max_collections: None,
                expires_at: None,
                agent_id: None,
            })
            .unwrap();
        let (cluster_admin_key, _) = auth
            .create_key(CreateKeySpec {
                role: Role::Admin,
                collections: None,
                prefixes: None,
                tenant_namespace: None,
                max_qps: None,
                max_docs: None,
                max_collections: None,
                expires_at: None,
                agent_id: None,
            })
            .unwrap();

        let col = NativeCollection::new("shared".into(), 4, Metric::Cosine, None, false).unwrap();
        service
            .pool
            .insert_new_collection(make_entry("shared", Some("ns_a")), col)
            .await;

        for bad_key in [&tenant_admin_key, &read_key] {
            let mut req = Request::new(TermStatsRequest {
                collection_name: "shared".into(),
                query_text: "secret".into(),
            });
            req.metadata_mut().insert(
                "authorization",
                MetadataValue::try_from(format!("Bearer {}", bad_key)).unwrap(),
            );
            let err = service
                .term_stats(req)
                .await
                .expect_err("non-cluster-admin must be denied TermStats");
            assert_eq!(err.code(), tonic::Code::PermissionDenied);
        }

        let mut ok_req = Request::new(TermStatsRequest {
            collection_name: "shared".into(),
            query_text: "secret".into(),
        });
        ok_req.metadata_mut().insert(
            "authorization",
            MetadataValue::try_from(format!("Bearer {}", cluster_admin_key)).unwrap(),
        );
        let ok = service
            .term_stats(ok_req)
            .await
            .expect("cluster-admin should be allowed TermStats");
        assert_eq!(ok.into_inner().doc_count, 0);
    }

    #[cfg(feature = "cloud-r2")]
    #[tokio::test]
    async fn drop_collection_internal_deletes_remote_r2_objects() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::{Arc, Mutex};

        let methods_paths: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&methods_paths);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let list_xml = b"<ListBucketResult><IsTruncated>false</IsTruncated><Contents><Key>prod/drop_me/MANIFEST.json</Key></Contents><Contents><Key>prod/drop_me/segments/seg_000000/segment.sutra</Key></Contents></ListBucketResult>";
            for idx in 0..3 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = vec![0u8; 8192];
                let n = stream.read(&mut buf).unwrap();
                let first_line = String::from_utf8_lossy(&buf[..n])
                    .lines()
                    .next()
                    .unwrap_or("")
                    .to_string();
                let mut parts = first_line.split_whitespace();
                let method = parts.next().unwrap_or("").to_string();
                let path = parts.next().unwrap_or("").to_string();
                recorded.lock().unwrap().push((method, path));
                if idx == 0 {
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        list_xml.len()
                    );
                    stream.write_all(resp.as_bytes()).unwrap();
                    stream.write_all(list_xml).unwrap();
                } else {
                    stream
                        .write_all(b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                        .unwrap();
                }
            }
        });

        let origin = format!("http://{}", addr);
        let cfg = crate::storage::r2_sync::R2Config::from_env_with(|k| match k {
            "SUTRA_R2_ENDPOINT" => Some(origin.clone()),
            "SUTRA_R2_BUCKET" => Some("test-bucket".into()),
            "SUTRA_R2_ACCESS_KEY_ID" => Some("test-ak".into()),
            "SUTRA_R2_SECRET_ACCESS_KEY" => Some("test-sk".into()),
            "SUTRA_R2_PREFIX" => Some("prod".into()),
            _ => None,
        })
        .unwrap()
        .unwrap();
        let r2 = crate::storage::r2_sync::R2Client::new(cfg).unwrap();

        let tmp = tempfile::tempdir().unwrap();
        let service = SutraGrpcService::with_auth_and_r2(
            Some(tmp.path().to_path_buf()),
            AuthConfig::default(),
            Some(r2),
        );
        let col = NativeCollection::new("drop_me".into(), 4, Metric::Cosine, None, false).unwrap();
        service
            .pool
            .insert_new_collection(make_entry("drop_me", None), col)
            .await;

        let dropped = service.drop_collection_internal("drop_me").await.unwrap();
        assert!(dropped);
        server.join().unwrap();
        let reqs = methods_paths.lock().unwrap();
        assert_eq!(reqs.len(), 3);
        assert_eq!(reqs[0].0, "GET");
        assert_eq!(reqs[1].0, "DELETE");
        assert!(reqs[1].1.ends_with("/prod/drop_me/MANIFEST.json"));
        assert_eq!(reqs[2].0, "DELETE");
        assert!(reqs[2].1.ends_with("/prod/drop_me/segments/seg_000000/segment.sutra"));
    }
}

