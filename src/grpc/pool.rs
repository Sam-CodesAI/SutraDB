use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
#[cfg(feature = "cloud-r2")]
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex as AsyncMutex, RwLock};
#[cfg(feature = "cloud-r2")]
use tokio::sync::Notify;
use tonic::Status;

use crate::collection::NativeCollection;
use crate::distance::Metric;
use crate::error::SutraError;
use crate::grpc::auth::{ApiKeyPolicy, AuthRegistry};
use crate::grpc::metrics::MetricsRegistry;
#[cfg(feature = "cloud-r2")]
use crate::storage::r2_sync::{R2BackupResult, R2Client, R2Error};
use crate::storage::{
    atomic_write_with, index_sidecar_path, lock_path_for_storage, lsm_dir_for_storage,
    manifest_path_for as lsm_manifest_path_for, SutraHeader, WriteAheadLog, HEADER_SIZE,
};
use crate::validate_collection_name;

pub const DEFAULT_MAX_RESIDENT_COLLECTIONS: usize = 64;
pub const DEFAULT_IDLE_TTL_SECS: u64 = 300;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollectionManifest {
    pub name: String,
    pub dimension: usize,
    pub metric: String,
    pub enable_wal: bool,
    #[serde(default)]
    pub owner_tenant: Option<String>,
    #[serde(default)]
    pub owner_key_id: Option<String>,
    #[serde(default)]
    pub doc_count_hint: Option<u64>,
    #[serde(default)]
    pub namespace_doc_counts: HashMap<String, u64>,
}

#[derive(Debug, Clone)]
pub struct CatalogEntry {
    pub name: String,
    pub dimension: usize,
    pub metric: Metric,
    pub enable_wal: bool,
    pub storage_dir: Option<PathBuf>,
    pub owner_tenant: Option<String>,
    pub owner_key_id: Option<String>,
    pub doc_count_hint: u64,
    pub disk_bytes_hint: u64,
    pub namespace_doc_counts: HashMap<String, u64>,
    pub remote_r2_pending: bool,
    pub r2_synced_lsn: u64,
    pub r2_last_sync_ts: u64,
    pub r2_generation: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct TenantUsageEntry {
    pub tenant_namespace: String,
    pub collections: u64,
    pub docs: u64,
    pub disk_bytes: u64,
    pub queries_total: u64,
    pub resident_collections: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct CollectionR2UsageEntry {
    pub collection: String,
    pub generation: u64,
    pub r2_synced_lsn: u64,
    pub r2_last_sync_ts: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct UsageSummary {
    pub tenants: Vec<TenantUsageEntry>,
    pub total_collections: u64,
    pub resident_collections: u64,
    pub total_docs: u64,
    pub total_disk_bytes: u64,
    pub total_queries: u64,
    pub r2_enabled: bool,
    pub r2_synced_lsn: u64,
    pub r2_last_sync_ts: u64,
    pub r2_collections: Vec<CollectionR2UsageEntry>,
}

#[inline]
pub(crate) fn sutra_path_for(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{}.sutra", name))
}

#[inline]
pub(crate) fn wal_path_for(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{}.wal", name))
}

#[inline]
pub(crate) fn tmp_path_for(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{}.tmp", name))
}

#[inline]
pub(crate) fn meta_manifest_path_for(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{}.meta.json", name))
}

#[inline]
pub(crate) fn meta_manifest_tmp_path_for(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{}.meta.tmp", name))
}

pub(crate) fn write_collection_manifest_atomic(
    dir: &Path,
    manifest: &CollectionManifest,
) -> std::io::Result<()> {
    let payload = serde_json::to_vec_pretty(manifest)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let final_path = meta_manifest_path_for(dir, &manifest.name);
    atomic_write_with(&final_path, 4096, |writer| {
        writer.write_all(&payload)?;
        Ok(())
    })
    .map_err(std::io::Error::other)
}

pub(crate) fn write_manifest_for_collection_with_meta(
    col: &NativeCollection,
    owner_tenant: Option<&str>,
    owner_key_id: Option<&str>,
    include_ns_counts: bool,
) -> std::io::Result<()> {
    if let Some(ref sp) = col.storage_path {
        let dir = sp.parent().unwrap_or_else(|| Path::new("."));
        let ns_counts = if include_ns_counts {
            col.namespace_doc_counts()
        } else {
            HashMap::new()
        };
        let manifest = CollectionManifest {
            name: col.name.clone(),
            dimension: col.dimension,
            metric: col.metric.as_str().to_string(),
            enable_wal: col.wal.is_some(),
            owner_tenant: owner_tenant.map(|s| s.to_string()),
            owner_key_id: owner_key_id.map(|s| s.to_string()),
            doc_count_hint: Some(col.count() as u64),
            namespace_doc_counts: ns_counts,
        };
        write_collection_manifest_atomic(dir, &manifest)?;
    }
    Ok(())
}

pub(crate) fn compute_collection_disk_bytes(dir: &Path, name: &str) -> u64 {
    let mut total: u64 = 0;
    let sutra = sutra_path_for(dir, name);
    for p in [
        sutra.clone(),
        index_sidecar_path(&sutra),
        wal_path_for(dir, name),
        meta_manifest_path_for(dir, name),
    ] {
        if let Ok(md) = std::fs::symlink_metadata(&p) {
            if md.is_file() {
                total = total.saturating_add(md.len());
            }
        }
    }
    let lsm_dir = dir.join(format!("{}.lsm", name));
    if lsm_dir.is_dir() {
        total = total.saturating_add(dir_size_bounded(&lsm_dir, 4));
    }
    total
}

fn dir_size_bounded(dir: &Path, depth_left: u8) -> u64 {
    if depth_left == 0 {
        return 0;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let p = entry.path();
        if let Ok(md) = std::fs::symlink_metadata(&p) {
            if md.is_file() {
                total = total.saturating_add(md.len());
            } else if md.is_dir() {
                total = total.saturating_add(dir_size_bounded(&p, depth_left - 1));
            }
        }
    }
    total
}

/// Scans `dir` for persisted collection descriptors without opening WAL files, mmaps, or HNSW graphs.
fn scan_cold_entry(dir: &Path, name: &str) -> Option<CatalogEntry> {
    let meta_path = meta_manifest_path_for(dir, name);
    let sutra_path = sutra_path_for(dir, name);
    let lsm_dir = lsm_dir_for_storage(&sutra_path);
    let lsm_mpath = lsm_manifest_path_for(&lsm_dir);

    let meta_opt: Option<CollectionManifest> = if meta_path.is_file() {
        std::fs::read(&meta_path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<CollectionManifest>(&bytes).ok())
    } else {
        None
    };

    let lsm_opt = if lsm_mpath.is_file() {
        crate::storage::CollectionManifest::load(&lsm_mpath).ok().flatten()
    } else {
        None
    };

    let mut dimension = meta_opt.as_ref().map(|m| m.dimension).unwrap_or(0);
    let mut metric = meta_opt
        .as_ref()
        .and_then(|m| Metric::from_str(&m.metric).ok())
        .unwrap_or(Metric::Cosine);
    let mut enable_wal = meta_opt.as_ref().map(|m| m.enable_wal).unwrap_or(true);
    let mut owner_tenant = meta_opt.as_ref().and_then(|m| m.owner_tenant.clone());
    let owner_key_id = meta_opt.as_ref().and_then(|m| m.owner_key_id.clone());
    let mut doc_count_hint = meta_opt.as_ref().and_then(|m| m.doc_count_hint).unwrap_or(0);
    let namespace_doc_counts = meta_opt
        .as_ref()
        .map(|m| m.namespace_doc_counts.clone())
        .unwrap_or_default();

    let mut r2_synced_lsn = 0u64;
    let mut r2_generation = 0u64;
    if let Some(ref lm) = lsm_opt {
        if dimension == 0 && lm.dimension > 0 {
            dimension = lm.dimension;
        }
        if !lm.metric.is_empty() {
            if let Ok(m) = Metric::from_str(&lm.metric) {
                metric = m;
            }
        }
        if meta_opt.is_none() {
            if let Some(ew) = lm.enable_wal {
                enable_wal = ew;
            }
        }
        if owner_tenant.is_none() {
            owner_tenant = lm.owner_tenant.clone();
        }
        r2_synced_lsn = lm.remote_synced_lsn;
        r2_generation = lm.generation;
        let lsm_docs: u64 = lm.segments.iter().map(|s| s.active_count() as u64).sum();
        if doc_count_hint < lsm_docs {
            doc_count_hint = lsm_docs;
        }
    } else if sutra_path.is_file() {
        // Inspect only the fixed 64-byte header without opening mmap or index sidecars.
        let mut valid_sutra = false;
        if let Ok(mut f) = File::open(&sutra_path) {
            let mut hdr_buf = [0u8; HEADER_SIZE];
            if f.read_exact(&mut hdr_buf).is_ok() {
                if let Ok(hdr) = SutraHeader::from_bytes(&hdr_buf) {
                    if hdr.dimension > 0 {
                        valid_sutra = true;
                        if dimension == 0 {
                            dimension = hdr.dimension as usize;
                        }
                        if let Ok(m) = Metric::from_str(&hdr.metric) {
                            metric = m;
                        }
                        if doc_count_hint == 0 {
                            doc_count_hint = hdr.doc_count as u64;
                        }
                    }
                }
            }
        }
        if !valid_sutra && meta_opt.is_none() && !wal_path_for(dir, name).is_file() {
            eprintln!(
                "[SutraDB] Skipping corrupt collection file '{}' during cold catalog scan",
                sutra_path.display()
            );
            return None;
        }
    } else if meta_opt.is_none() && !wal_path_for(dir, name).is_file() {
        return None;
    }

    let disk_bytes_hint = compute_collection_disk_bytes(dir, name);
    Some(CatalogEntry {
        name: name.to_string(),
        dimension,
        metric,
        enable_wal,
        storage_dir: Some(dir.to_path_buf()),
        owner_tenant,
        owner_key_id,
        doc_count_hint,
        disk_bytes_hint,
        namespace_doc_counts,
        remote_r2_pending: false,
        r2_synced_lsn,
        r2_last_sync_ts: 0,
        r2_generation,
    })
}

pub(crate) fn recover_collection_from_dir(
    dir: &Path,
    name: &str,
) -> Result<Option<NativeCollection>, SutraError> {
    let sutra_path = sutra_path_for(dir, name);
    let wal_path = wal_path_for(dir, name);
    let meta_path = meta_manifest_path_for(dir, name);

    let manifest: Option<CollectionManifest> = if meta_path.is_file() {
        match std::fs::read(&meta_path) {
            Ok(bytes) => serde_json::from_slice::<CollectionManifest>(&bytes).ok(),
            Err(_) => None,
        }
    } else {
        None
    };

    let lsm_dir = lsm_dir_for_storage(&sutra_path);
    let lsm_manifest_path = lsm_manifest_path_for(&lsm_dir);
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
                manifest
                    .as_ref()
                    .map(|m| m.metric.as_str())
                    .unwrap_or("cosine")
            };
            let metric = Metric::from_str(metric_str).unwrap_or(Metric::Cosine);
            let enable_wal = manifest
                .as_ref()
                .map(|m| m.enable_wal)
                .or(lsm_m.enable_wal)
                .unwrap_or(true);
            let mut col = NativeCollection::new_without_replay(
                name.to_string(),
                dim,
                metric,
                Some(sutra_path.clone()),
                enable_wal,
                crate::bm25::Analyzer::default(),
            )?;
            col.set_managed_async_compaction(true);
            col.load(Some(&sutra_path))?;
            return Ok(Some(col));
        }
    }

    if sutra_path.is_file() {
        let header = {
            let mut f = File::open(&sutra_path)?;
            let mut buf = [0u8; HEADER_SIZE];
            f.read_exact(&mut buf)?;
            SutraHeader::from_bytes(&buf)?
        };
        let dim = header.dimension as usize;
        if dim == 0 {
            return Err(SutraError::InvalidHeader(format!(
                "Snapshot '{}' has dimension 0",
                sutra_path.display()
            )));
        }
        let metric = Metric::from_str(&header.metric).unwrap_or(Metric::Cosine);
        let enable_wal = manifest.as_ref().map(|m| m.enable_wal).unwrap_or(true);
        let mut col = NativeCollection::new_without_replay(
            name.to_string(),
            dim,
            metric,
            Some(sutra_path.clone()),
            enable_wal,
            crate::bm25::Analyzer::default(),
        )?;
        col.set_managed_async_compaction(true);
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
        let mut col = NativeCollection::new(
            name.to_string(),
            m.dimension,
            metric,
            Some(sutra_path),
            m.enable_wal,
        )?;
        col.set_managed_async_compaction(true);
        return Ok(Some(col));
    }

    if wal_path.is_file() {
        if let Some(dim) = WriteAheadLog::first_vector_dimension(&wal_path)? {
            let mut col = NativeCollection::new(
                name.to_string(),
                dim,
                Metric::Cosine,
                Some(sutra_path),
                true,
            )?;
            col.set_managed_async_compaction(true);
            return Ok(Some(col));
        }
    }

    Ok(None)
}

struct ResidentEntry {
    handle: Arc<RwLock<NativeCollection>>,
    active_pins: Arc<AtomicUsize>,
    compaction_in_flight: Arc<AtomicBool>,
    last_accessed: Instant,
    access_seq: u64,
    pinned_in_memory: bool,
}

struct ResidentState {
    entries: HashMap<String, ResidentEntry>,
    seq_counter: u64,
}

impl ResidentState {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            seq_counter: 0,
        }
    }

    fn next_seq(&mut self) -> u64 {
        self.seq_counter = self.seq_counter.saturating_add(1);
        self.seq_counter
    }
}

/// RAII lease keeping a resident collection pinned until the caller finishes using it.
pub struct CollectionLease {
    name: String,
    handle: Arc<RwLock<NativeCollection>>,
    pins: Arc<AtomicUsize>,
}

impl CollectionLease {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn handle(&self) -> &Arc<RwLock<NativeCollection>> {
        &self.handle
    }
}

impl Drop for CollectionLease {
    fn drop(&mut self) {
        self.pins.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Pin-counted LRU pool bridging a cold on-disk catalog with bounded resident collection handles.
pub struct CollectionPool {
    catalog: RwLock<HashMap<String, CatalogEntry>>,
    resident: StdMutex<ResidentState>,
    load_locks: AsyncMutex<HashMap<String, Arc<AsyncMutex<()>>>>,
    max_resident_collections: usize,
    idle_ttl: Option<Duration>,
    default_data_dir: Option<PathBuf>,
    metrics: Arc<MetricsRegistry>,
    #[cfg(feature = "cloud-r2")]
    r2: Option<Arc<R2Client>>,
    #[cfg(feature = "cloud-r2")]
    r2_sync_notify: Arc<Notify>,
    #[cfg(feature = "cloud-r2")]
    r2_keys_sync_lock: AsyncMutex<()>,
    #[cfg(feature = "cloud-r2")]
    r2_keys_dirty_gen: AtomicU64,
    #[cfg(feature = "cloud-r2")]
    r2_keys_synced_gen: AtomicU64,
}

impl CollectionPool {
    pub fn from_env(
        default_data_dir: Option<PathBuf>,
        metrics: Arc<MetricsRegistry>,
    ) -> Arc<Self> {
        let max_resident = std::env::var("SUTRA_MAX_RESIDENT_COLLECTIONS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(DEFAULT_MAX_RESIDENT_COLLECTIONS);
        let idle_secs = std::env::var("SUTRA_IDLE_TTL_SECS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_IDLE_TTL_SECS);
        Self::with_limits(default_data_dir, metrics, max_resident, idle_secs)
    }

    pub fn with_limits(
        default_data_dir: Option<PathBuf>,
        metrics: Arc<MetricsRegistry>,
        max_resident_collections: usize,
        idle_ttl_secs: u64,
    ) -> Arc<Self> {
        #[cfg(feature = "cloud-r2")]
        let r2 = match R2Client::from_env() {
            Ok(client) => client,
            Err(e) => {
                eprintln!("[SutraDB] Warning: R2 configuration error: {}", e);
                None
            }
        };
        Self::with_limits_inner(
            default_data_dir,
            metrics,
            max_resident_collections,
            idle_ttl_secs,
            #[cfg(feature = "cloud-r2")]
            r2,
        )
    }

    #[cfg(all(test, feature = "cloud-r2"))]
    pub(crate) fn with_limits_and_r2(
        default_data_dir: Option<PathBuf>,
        metrics: Arc<MetricsRegistry>,
        max_resident_collections: usize,
        idle_ttl_secs: u64,
        r2: Option<Arc<R2Client>>,
    ) -> Arc<Self> {
        Self::with_limits_inner(
            default_data_dir,
            metrics,
            max_resident_collections,
            idle_ttl_secs,
            r2,
        )
    }

    fn with_limits_inner(
        default_data_dir: Option<PathBuf>,
        metrics: Arc<MetricsRegistry>,
        max_resident_collections: usize,
        idle_ttl_secs: u64,
        #[cfg(feature = "cloud-r2")] r2: Option<Arc<R2Client>>,
    ) -> Arc<Self> {
        let mut catalog = HashMap::new();
        if let Some(ref dir) = default_data_dir {
            if dir.is_dir() {
                if let Ok(entries) = std::fs::read_dir(dir) {
                    let mut candidates = BTreeSet::new();
                    for entry in entries.flatten() {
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
                        if let Some(ce) = scan_cold_entry(dir, &name) {
                            catalog.insert(name, ce);
                        }
                    }
                }
            }
        }

        Arc::new(Self {
            catalog: RwLock::new(catalog),
            resident: StdMutex::new(ResidentState::new()),
            load_locks: AsyncMutex::new(HashMap::new()),
            max_resident_collections: max_resident_collections.max(1),
            idle_ttl: if idle_ttl_secs == 0 {
                None
            } else {
                Some(Duration::from_secs(idle_ttl_secs))
            },
            default_data_dir,
            metrics,
            #[cfg(feature = "cloud-r2")]
            r2,
            #[cfg(feature = "cloud-r2")]
            r2_sync_notify: Arc::new(Notify::new()),
            #[cfg(feature = "cloud-r2")]
            r2_keys_sync_lock: AsyncMutex::new(()),
            #[cfg(feature = "cloud-r2")]
            r2_keys_dirty_gen: AtomicU64::new(0),
            #[cfg(feature = "cloud-r2")]
            r2_keys_synced_gen: AtomicU64::new(0),
        })
    }

    #[cfg(feature = "cloud-r2")]
    pub(crate) fn mark_r2_keys_dirty(&self) -> u64 {
        self.r2_keys_dirty_gen.fetch_add(1, Ordering::AcqRel) + 1
    }

    #[cfg(feature = "cloud-r2")]
    pub(crate) fn mark_r2_keys_synced(&self, synced_up_to: u64) {
        self.r2_keys_synced_gen
            .fetch_max(synced_up_to, Ordering::Release);
    }

    #[cfg(feature = "cloud-r2")]
    pub(crate) fn r2_keys_are_dirty(&self) -> bool {
        self.r2_keys_synced_gen.load(Ordering::Acquire)
            < self.r2_keys_dirty_gen.load(Ordering::Acquire)
    }

    pub fn r2_is_enabled(&self) -> bool {
        #[cfg(feature = "cloud-r2")]
        {
            self.r2.is_some()
        }
        #[cfg(not(feature = "cloud-r2"))]
        {
            false
        }
    }

    pub fn notify_r2_sync(&self) {
        #[cfg(feature = "cloud-r2")]
        if self.r2.is_some() {
            self.r2_sync_notify.notify_one();
        }
    }

    pub async fn sync_keys_to_r2(&self, auth: &AuthRegistry) -> Result<bool, String> {
        #[cfg(feature = "cloud-r2")]
        {
            let Some(ref r2) = self.r2 else {
                return Ok(false);
            };
            if auth.keys_file_path().is_none() {
                return Ok(false);
            }
            let my_gen = self.mark_r2_keys_dirty();
            let _guard = self.r2_keys_sync_lock.lock().await;
            let target_gen = self.r2_keys_dirty_gen.load(Ordering::Acquire).max(my_gen);
            let payload = auth
                .export_persisted_keys_bytes()
                .map_err(|e| e.to_string())?;
            match r2.sync_keys_bytes(payload).await {
                Ok(()) => {
                    self.mark_r2_keys_synced(target_gen);
                    Ok(true)
                }
                Err(e) => {
                    self.notify_r2_sync();
                    Err(e.to_string())
                }
            }
        }
        #[cfg(not(feature = "cloud-r2"))]
        {
            let _ = auth;
            Ok(false)
        }
    }

    pub async fn restore_r2_keys_if_missing(&self, auth: &AuthRegistry) -> usize {
        #[cfg(feature = "cloud-r2")]
        {
            let Some(ref r2) = self.r2 else {
                return 0;
            };
            if !r2.config().auto_restore {
                return 0;
            }
            let Some(keys_path) = auth.keys_file_path() else {
                return 0;
            };
            if keys_path.exists() {
                return 0;
            }
            match r2.fetch_keys_bytes().await {
                Ok(Some(bytes)) => match auth.restore_keys_from_bytes_if_missing(&bytes) {
                    Ok(restored) => restored,
                    Err(e) => {
                        eprintln!(
                            "[SutraDB] Warning: R2 keys.json restore validation failed: {}",
                            e
                        );
                        0
                    }
                },
                Ok(None) => 0,
                Err(e) => {
                    eprintln!("[SutraDB] Warning: R2 __meta/keys.json fetch failed: {}", e);
                    0
                }
            }
        }
        #[cfg(not(feature = "cloud-r2"))]
        {
            let _ = auth;
            0
        }
    }

    /// Populates the cold catalog from R2 `<prefix>/*/MANIFEST.json` on cold boot
    /// when `SUTRA_R2_AUTO_RESTORE=true` and `default_data_dir` has no collections yet.
    pub async fn hydrate_r2_catalog_if_empty(&self) -> usize {
        #[cfg(feature = "cloud-r2")]
        {
            let Some(ref r2) = self.r2 else {
                return 0;
            };
            if !r2.config().auto_restore {
                return 0;
            }
            let Some(ref data_dir) = self.default_data_dir else {
                return 0;
            };
            if !self.catalog.read().await.is_empty() {
                return 0;
            }
            match r2.list_remote_collections().await {
                Ok(remotes) => {
                    let count = remotes.len();
                    let mut cat = self.catalog.write().await;
                    if !cat.is_empty() {
                        return 0;
                    }
                    for rc in remotes {
                        let dim = rc.manifest.dimension.max(1);
                        let metric = Metric::from_str(&rc.manifest.metric).unwrap_or(Metric::Cosine);
                        let doc_hint: u64 = rc
                            .manifest
                            .segments
                            .iter()
                            .map(|s| s.active_count() as u64)
                            .sum();
                        let synced_lsn = rc
                            .manifest
                            .remote_synced_lsn
                            .max(rc.manifest.flushed_lsn);
                        cat.insert(
                            rc.name.clone(),
                            CatalogEntry {
                                name: rc.name,
                                dimension: dim,
                                metric,
                                enable_wal: rc.manifest.enable_wal.unwrap_or(true),
                                storage_dir: Some(data_dir.clone()),
                                owner_tenant: rc.manifest.owner_tenant,
                                owner_key_id: None,
                                doc_count_hint: doc_hint,
                                disk_bytes_hint: 0,
                                namespace_doc_counts: HashMap::new(),
                                remote_r2_pending: true,
                                r2_synced_lsn: synced_lsn,
                                r2_last_sync_ts: 0,
                                r2_generation: rc.manifest.generation,
                            },
                        );
                    }
                    count
                }
                Err(e) => {
                    eprintln!("[SutraDB] Warning: R2 cold catalog discovery failed: {}", e);
                    0
                }
            }
        }
        #[cfg(not(feature = "cloud-r2"))]
        {
            0
        }
    }

    pub fn max_resident_collections(&self) -> usize {
        self.max_resident_collections
    }

    pub fn default_data_dir(&self) -> Option<&PathBuf> {
        self.default_data_dir.as_ref()
    }

    async fn per_collection_lock(&self, name: &str) -> Arc<AsyncMutex<()>> {
        let mut locks = self.load_locks.lock().await;
        Arc::clone(
            locks
                .entry(name.to_string())
                .or_insert_with(|| Arc::new(AsyncMutex::new(()))),
        )
    }

    fn try_pin_resident(&self, name: &str) -> Option<CollectionLease> {
        let mut state = self.resident.lock().ok()?;
        let seq = state.next_seq();
        let entry = state.entries.get_mut(name)?;
        entry.active_pins.fetch_add(1, Ordering::AcqRel);
        entry.last_accessed = Instant::now();
        entry.access_seq = seq;
        Some(CollectionLease {
            name: name.to_string(),
            handle: Arc::clone(&entry.handle),
            pins: Arc::clone(&entry.active_pins),
        })
    }

    pub fn resident_names(&self) -> Vec<String> {
        let Ok(state) = self.resident.lock() else {
            return Vec::new();
        };
        let mut names: Vec<String> = state.entries.keys().cloned().collect();
        names.sort();
        names
    }

    pub fn resident_count(&self) -> usize {
        self.resident
            .lock()
            .map(|s| s.entries.len())
            .unwrap_or(0)
    }

    pub async fn catalog_snapshot(&self) -> Vec<CatalogEntry> {
        let map = self.catalog.read().await;
        let mut entries: Vec<CatalogEntry> = map.values().cloned().collect();
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        entries
    }

    pub async fn get_catalog_entry(&self, name: &str) -> Option<CatalogEntry> {
        self.catalog.read().await.get(name).cloned()
    }

    pub async fn contains_collection(&self, name: &str) -> bool {
        self.catalog.read().await.contains_key(name)
    }

    pub fn register_in_memory_sync(&self, name: String, col: NativeCollection) {
        let comp_flag = Arc::clone(&col.compaction_in_flight);
        let dim = col.dimension;
        let metric = col.metric;
        let enable_wal = col.wal.is_some();
        let dir = col
            .storage_path
            .as_ref()
            .and_then(|sp| sp.parent())
            .map(|p| p.to_path_buf());
        let doc_count_hint = col.count() as u64;
        let ns_counts = col.namespace_doc_counts();
        let (r2_synced_lsn, r2_generation) = col
            .lsm_manifest
            .as_ref()
            .map(|m| (m.remote_synced_lsn, m.generation))
            .unwrap_or((0, 0));
        let pinned_in_memory = dir.is_none();

        let handle = Arc::new(RwLock::new(col));

        let entry_meta = CatalogEntry {
            name: name.clone(),
            dimension: dim,
            metric,
            enable_wal,
            storage_dir: dir,
            owner_tenant: None,
            owner_key_id: None,
            doc_count_hint,
            disk_bytes_hint: 0,
            namespace_doc_counts: ns_counts,
            remote_r2_pending: false,
            r2_synced_lsn,
            r2_last_sync_ts: 0,
            r2_generation,
        };
        if let Ok(mut cat) = self.catalog.try_write() {
            cat.insert(name.clone(), entry_meta);
        }
        if let Ok(mut state) = self.resident.lock() {
            let seq = state.next_seq();
            state.entries.insert(
                name,
                ResidentEntry {
                    handle,
                    active_pins: Arc::new(AtomicUsize::new(0)),
                    compaction_in_flight: comp_flag,
                    last_accessed: Instant::now(),
                    access_seq: seq,
                    pinned_in_memory,
                },
            );
        }
    }

    pub async fn register_in_memory(&self, name: String, col: NativeCollection) {
        let handle = Arc::new(RwLock::new(col));
        let entry_meta = {
            let g = handle.read().await;
            let dir = g
                .storage_path
                .as_ref()
                .and_then(|sp| sp.parent())
                .map(|p| p.to_path_buf());
            let (r2_lsn, r2_gen) = g
                .lsm_manifest
                .as_ref()
                .map(|m| (m.remote_synced_lsn, m.generation))
                .unwrap_or((0, 0));
            CatalogEntry {
                name: name.clone(),
                dimension: g.dimension,
                metric: g.metric,
                enable_wal: g.wal.is_some(),
                storage_dir: dir,
                owner_tenant: None,
                owner_key_id: None,
                doc_count_hint: g.count() as u64,
                disk_bytes_hint: 0,
                namespace_doc_counts: g.namespace_doc_counts(),
                remote_r2_pending: false,
                r2_synced_lsn: r2_lsn,
                r2_last_sync_ts: 0,
                r2_generation: r2_gen,
            }
        };
        let comp_flag = {
            let g = handle.read().await;
            Arc::clone(&g.compaction_in_flight)
        };
        let pinned_in_memory = entry_meta.storage_dir.is_none();
        self.catalog.write().await.insert(name.clone(), entry_meta);
        if let Ok(mut state) = self.resident.lock() {
            let seq = state.next_seq();
            state.entries.insert(
                name,
                ResidentEntry {
                    handle,
                    active_pins: Arc::new(AtomicUsize::new(0)),
                    compaction_in_flight: comp_flag,
                    last_accessed: Instant::now(),
                    access_seq: seq,
                    pinned_in_memory,
                },
            );
        }
    }

    pub async fn insert_new_collection(
        &self,
        meta: CatalogEntry,
        col: NativeCollection,
    ) -> CollectionLease {
        let name = meta.name.clone();
        let pinned_in_memory = col.storage_path.is_none();
        let comp_flag = Arc::clone(&col.compaction_in_flight);
        let handle = Arc::new(RwLock::new(col));

        // First evict idle collections if at or over resident cap
        let _ = self.evict_excess_or_idle(true).await;

        self.catalog.write().await.insert(name.clone(), meta);
        let pins = Arc::new(AtomicUsize::new(1));
        if let Ok(mut state) = self.resident.lock() {
            let seq = state.next_seq();
            state.entries.insert(
                name.clone(),
                ResidentEntry {
                    handle: Arc::clone(&handle),
                    active_pins: Arc::clone(&pins),
                    compaction_in_flight: comp_flag,
                    last_accessed: Instant::now(),
                    access_seq: seq,
                    pinned_in_memory,
                },
            );
        }
        CollectionLease { name, handle, pins }
    }

    pub async fn acquire_lease(&self, name: &str) -> Result<CollectionLease, Box<Status>> {
        validate_collection_name(name).map_err(|e| Box::new(crate::grpc::service::sutra_err_to_status(e)))?;
        if let Some(lease) = self.try_pin_resident(name) {
            return Ok(lease);
        }

        let load_lock = self.per_collection_lock(name).await;
        let _guard = load_lock.lock().await;

        if let Some(lease) = self.try_pin_resident(name) {
            return Ok(lease);
        }

        let catalog_entry = self
            .catalog
            .read()
            .await
            .get(name)
            .cloned()
            .ok_or_else(|| Box::new(Status::not_found(format!("Collection '{}' not found", name))))?;

        let Some(ref storage_dir) = catalog_entry.storage_dir else {
            return Err(Box::new(Status::not_found(format!(
                "In-memory collection '{}' is no longer loaded",
                name
            ))));
        };

        let _ = self.evict_excess_or_idle(true).await;

        #[cfg(feature = "cloud-r2")]
        if catalog_entry.remote_r2_pending {
            if let Some(ref r2) = self.r2 {
                let restored = r2
                    .restore_collection_into_dir(name, storage_dir)
                    .await
                    .map_err(|e| Box::new(Status::internal(format!(
                        "Lazy R2 hydration failed for '{}': {}",
                        name, e
                    ))))?;
                let meta_m = CollectionManifest {
                    name: name.to_string(),
                    dimension: restored.manifest.dimension,
                    metric: restored.manifest.metric.clone(),
                    enable_wal: restored.manifest.enable_wal.unwrap_or(true),
                    owner_tenant: restored.manifest.owner_tenant.clone(),
                    owner_key_id: None,
                    doc_count_hint: Some(
                        restored
                            .manifest
                            .segments
                            .iter()
                            .map(|s| s.active_count() as u64)
                            .sum(),
                    ),
                    namespace_doc_counts: HashMap::new(),
                };
                let _ = write_collection_manifest_atomic(storage_dir, &meta_m);
                let mut cat = self.catalog.write().await;
                if let Some(ce) = cat.get_mut(name) {
                    ce.remote_r2_pending = false;
                    ce.r2_synced_lsn = restored.manifest.remote_synced_lsn.max(restored.manifest.flushed_lsn);
                    ce.r2_generation = restored.manifest.generation;
                }
            }
        }

        let dir_owned = storage_dir.clone();
        let name_owned = name.to_string();
        let loaded_opt = tokio::task::spawn_blocking(move || recover_collection_from_dir(&dir_owned, &name_owned))
            .await
            .map_err(|e| Box::new(Status::internal(format!("Collection load task panicked: {}", e))))?
            .map_err(|e| Box::new(crate::grpc::service::sutra_err_to_status(e)))?;

        let col = loaded_opt.ok_or_else(|| {
            Box::new(Status::not_found(format!(
                "Collection '{}' files could not be recovered from disk",
                name
            )))
        })?;

        let doc_count_now = col.count() as u64;
        let ns_counts_now = col.namespace_doc_counts();
        let disk_now = compute_collection_disk_bytes(storage_dir, name);
        let dim_now = col.dimension;
        let metric_now = col.metric;
        let enable_wal_now = col.wal.is_some();
        let col_gen_now = col.lsm_manifest.as_ref().map(|m| m.generation).unwrap_or(0);
        let col_r2_lsn = col.lsm_manifest.as_ref().map(|m| m.remote_synced_lsn).unwrap_or(0);

        let comp_flag = Arc::clone(&col.compaction_in_flight);
        let handle = Arc::new(RwLock::new(col));

        {
            let mut cat = self.catalog.write().await;
            if let Some(ce) = cat.get_mut(name) {
                ce.dimension = dim_now;
                ce.metric = metric_now;
                ce.enable_wal = enable_wal_now;
                ce.doc_count_hint = doc_count_now;
                ce.disk_bytes_hint = disk_now;
                ce.namespace_doc_counts = ns_counts_now;
                ce.remote_r2_pending = false;
                ce.r2_generation = ce.r2_generation.max(col_gen_now);
                ce.r2_synced_lsn = ce.r2_synced_lsn.max(col_r2_lsn);
            }
        }

        let pins = Arc::new(AtomicUsize::new(1));
        if let Ok(mut state) = self.resident.lock() {
            let seq = state.next_seq();
            state.entries.insert(
                name.to_string(),
                ResidentEntry {
                    handle: Arc::clone(&handle),
                    active_pins: Arc::clone(&pins),
                    compaction_in_flight: comp_flag,
                    last_accessed: Instant::now(),
                    access_seq: seq,
                    pinned_in_memory: false,
                },
            );
        }

        Ok(CollectionLease {
            name: name.to_string(),
            handle,
            pins,
        })
    }

    pub async fn update_catalog_after_write(&self, name: &str, col: &NativeCollection) {
        let count_now = col.count() as u64;
        let ns_counts = col.namespace_doc_counts();
        let disk_bytes = col
            .storage_path
            .as_ref()
            .and_then(|sp| sp.parent())
            .map(|dir| compute_collection_disk_bytes(dir, name))
            .unwrap_or(0);
        let (r2_lsn, col_gen) = col
            .lsm_manifest
            .as_ref()
            .map(|m| (m.remote_synced_lsn, m.generation))
            .unwrap_or((0, 0));
        {
            let mut cat = self.catalog.write().await;
            if let Some(ce) = cat.get_mut(name) {
                ce.doc_count_hint = count_now;
                ce.disk_bytes_hint = disk_bytes;
                ce.namespace_doc_counts = ns_counts;
                ce.r2_synced_lsn = ce.r2_synced_lsn.max(r2_lsn);
                ce.r2_generation = ce.r2_generation.max(col_gen);
            }
        }
        self.notify_r2_sync();
    }

    /// Evicts any idle collections past `idle_ttl` and optionally trims down below `max_resident_collections`.
    pub async fn evict_excess_or_idle(&self, make_room_for_new: bool) -> usize {
        let mut evicted = 0usize;
        let now = Instant::now();

        loop {
            let candidates: Vec<(String, bool)> = {
                let Ok(state) = self.resident.lock() else {
                    break;
                };

                let mut expired: Vec<(u64, String)> = if let Some(ttl) = self.idle_ttl {
                    state
                        .entries
                        .iter()
                        .filter(|(_, e)| {
                            !e.pinned_in_memory
                                && e.active_pins.load(Ordering::Acquire) == 0
                                && !e.compaction_in_flight.load(Ordering::Acquire)
                                && now.duration_since(e.last_accessed) >= ttl
                        })
                        .map(|(n, e)| (e.access_seq, n.clone()))
                        .collect()
                } else {
                    Vec::new()
                };
                expired.sort_by_key(|(seq, _)| *seq);

                let target_cap = if make_room_for_new {
                    self.max_resident_collections.saturating_sub(1)
                } else {
                    self.max_resident_collections
                };
                let disk_resident = state
                    .entries
                    .values()
                    .filter(|e| !e.pinned_in_memory)
                    .count();
                let over_cap = disk_resident > target_cap
                    || (make_room_for_new && state.entries.len() >= self.max_resident_collections);

                let mut list: Vec<(String, bool)> =
                    expired.into_iter().map(|(_, n)| (n, true)).collect();
                if over_cap {
                    let mut lru: Vec<(u64, String)> = state
                        .entries
                        .iter()
                        .filter(|(n, e)| {
                            !e.pinned_in_memory
                                && e.active_pins.load(Ordering::Acquire) == 0
                                && !e.compaction_in_flight.load(Ordering::Acquire)
                                && !list.iter().any(|(existing, _)| existing == *n)
                        })
                        .map(|(n, e)| (e.access_seq, n.clone()))
                        .collect();
                    lru.sort_by_key(|(seq, _)| *seq);
                    list.extend(lru.into_iter().map(|(_, n)| (n, false)));
                }
                list
            };

            if candidates.is_empty() {
                break;
            }

            let mut evicted_this_round = false;
            for (cand_name, was_expired) in candidates {
                let load_lock = self.per_collection_lock(&cand_name).await;
                // Use try_lock so callers holding a per-collection load lock (e.g. acquire_lease)
                // can never deadlock with eviction.
                let Ok(_load_guard) = load_lock.try_lock() else {
                    continue;
                };

                let victim: Option<(String, Arc<RwLock<NativeCollection>>)> = {
                    let Ok(mut state) = self.resident.lock() else {
                        break;
                    };

                    let target_cap = if make_room_for_new {
                        self.max_resident_collections.saturating_sub(1)
                    } else {
                        self.max_resident_collections
                    };
                    let disk_resident = state
                        .entries
                        .values()
                        .filter(|e| !e.pinned_in_memory)
                        .count();
                    let still_over_cap = disk_resident > target_cap
                        || (make_room_for_new
                            && state.entries.len() >= self.max_resident_collections);

                    let eligible = state.entries.get(&cand_name).is_some_and(|e| {
                        !e.pinned_in_memory
                            && e.active_pins.load(Ordering::Acquire) == 0
                            && !e.compaction_in_flight.load(Ordering::Acquire)
                            && ((was_expired
                                && self
                                    .idle_ttl
                                    .is_some_and(|ttl| now.duration_since(e.last_accessed) >= ttl))
                                || still_over_cap)
                    });

                    if eligible {
                        state
                            .entries
                            .remove(&cand_name)
                            .map(|e| (cand_name.clone(), e.handle))
                    } else {
                        None
                    }
                };

                let Some((vname, vhandle)) = victim else {
                    continue;
                };

                let cat_meta = self.catalog.read().await.get(&vname).cloned();
                let owner_tenant = cat_meta.as_ref().and_then(|c| c.owner_tenant.clone());
                let owner_key_id = cat_meta.as_ref().and_then(|c| c.owner_key_id.clone());

                let mut col = vhandle.write_owned().await;
                let update_res = tokio::task::spawn_blocking(move || {
                    if col.storage_path.is_some() {
                        if col.lsm_manifest.is_none()
                            && col.storage_path.as_ref().is_some_and(|p| p.is_file())
                        {
                            let _ = col.migrate_legacy_snapshot_to_segment();
                        }
                        if !col.documents.is_empty() || col.wal.is_some() || col.lsm_manifest.is_some()
                        {
                            let _ = col.flush_memtable_for_shutdown();
                        }
                        let _ = col.flush_wal();
                    }
                    let doc_cnt = col.count() as u64;
                    let ns_cnts = col.namespace_doc_counts();
                    let _ = write_manifest_for_collection_with_meta(
                        &col,
                        owner_tenant.as_deref(),
                        owner_key_id.as_deref(),
                        true,
                    );
                    let disk_bytes = col
                        .storage_path
                        .as_ref()
                        .and_then(|sp| sp.parent())
                        .map(|dir| compute_collection_disk_bytes(dir, &vname))
                        .unwrap_or(0);
                    let _ = col.close();
                    (vname, doc_cnt, disk_bytes, ns_cnts)
                })
                .await;

                if let Ok((vname, doc_cnt, disk_bytes, ns_cnts)) = update_res {
                    let mut cat = self.catalog.write().await;
                    if let Some(ce) = cat.get_mut(&vname) {
                        ce.doc_count_hint = doc_cnt;
                        ce.disk_bytes_hint = disk_bytes;
                        ce.namespace_doc_counts = ns_cnts;
                    }
                    self.metrics.prune_collection(&vname);
                    evicted += 1;
                }
                evicted_this_round = true;
                break;
            }

            if !evicted_this_round {
                break;
            }
        }

        evicted
    }

    pub async fn remove_collection(&self, name: &str) -> (Option<PathBuf>, bool) {
        let col_lock = self.per_collection_lock(name).await;
        let _col_guard = col_lock.lock().await;
        let mut removed_from_catalog = false;
        let mut storage_dir = None;
        if let Some(ce) = self.catalog.write().await.remove(name) {
            removed_from_catalog = true;
            storage_dir = ce.storage_dir;
        }
        let resident_arc = self
            .resident
            .lock()
            .ok()
            .and_then(|mut s| s.entries.remove(name).map(|e| e.handle));

        let mut storage_path = None;
        if let Some(col_arc) = resident_arc {
            let mut guard = col_arc.write_owned().await;
            storage_path = guard.storage_path.clone();
            let _ = tokio::task::spawn_blocking(move || {
                let _ = guard.close();
            })
            .await;
        }
        if storage_path.is_none() {
            if let Some(ref d) = storage_dir {
                storage_path = Some(sutra_path_for(d, name));
            }
        }
        self.metrics.prune_collection(name);
        #[cfg(feature = "cloud-r2")]
        if let Some(ref r2) = self.r2 {
            r2.remove_status(name);
        }
        (storage_path, removed_from_catalog)
    }

    #[cfg(feature = "cloud-r2")]
    fn map_r2_err_to_status(err: R2Error) -> Status {
        match err {
            R2Error::PreconditionFailed(msg) => Status::aborted(msg),
            R2Error::NotFound(msg) => Status::not_found(msg),
            R2Error::Config(msg) => Status::failed_precondition(msg),
            other => Status::internal(other.to_string()),
        }
    }

    /// Deletes remote R2/B2 objects for a dropped collection while holding `per_collection_lock`
    /// so background sync cannot re-upload objects concurrently.
    #[cfg(feature = "cloud-r2")]
    pub async fn delete_collection_remote(&self, name: &str) -> Result<usize, Box<Status>> {
        let Some(ref r2) = self.r2 else {
            return Ok(0);
        };
        let sync_lock = self.per_collection_lock(name).await;
        let _guard = sync_lock.lock().await;
        let deleted = r2
            .delete_collection_objects(name)
            .await
            .map_err(|e| Box::new(Self::map_r2_err_to_status(e)))?;
        r2.remove_status(name);
        Ok(deleted)
    }

    #[cfg(feature = "cloud-r2")]
    pub async fn backup_collection_to_r2(&self, name: &str) -> Result<R2BackupResult, Box<Status>> {
        validate_collection_name(name).map_err(|e| Box::new(crate::grpc::service::sutra_err_to_status(e)))?;
        let Some(ref r2) = self.r2 else {
            return Err(Box::new(Status::failed_precondition(
                "Cloudflare R2 backup is not configured (set SUTRA_R2_ENDPOINT, SUTRA_R2_BUCKET, SUTRA_R2_ACCESS_KEY_ID, SUTRA_R2_SECRET_ACCESS_KEY)",
            )));
        };

        let lease = self.acquire_lease(name).await?;
        let col_arc = Arc::clone(lease.handle());
        let cat_entry = self.catalog.read().await.get(name).cloned();
        let owner_tenant = cat_entry.as_ref().and_then(|c| c.owner_tenant.clone());
        let owner_key_id = cat_entry.as_ref().and_then(|c| c.owner_key_id.clone());
        let default_dir = self.default_data_dir.clone();
        let col_name_owned = name.to_string();

        // Phase 1: Flush memtable & rotate WAL cleanly under blocking write lock, then release lock before network I/O
        let storage_dir: PathBuf = {
            let mut col = Arc::clone(&col_arc).write_owned().await;
            let ot = owner_tenant.clone();
            let oki = owner_key_id.clone();
            tokio::task::spawn_blocking(move || -> Result<PathBuf, SutraError> {
                if col.storage_path.is_none() {
                    if let Some(ref d) = default_dir {
                        col.storage_path = Some(sutra_path_for(d, &col_name_owned));
                    } else {
                        return Err(SutraError::InvalidHeader(
                            "In-memory collection without storage directory cannot be backed up to R2".into(),
                        ));
                    }
                }
                if col.lsm_manifest.is_none()
                    && col.storage_path.as_ref().is_some_and(|p| p.is_file())
                {
                    let _ = col.migrate_legacy_snapshot_to_segment()?;
                }
                let _ = col.flush_memtable_for_shutdown()?;
                let _ = col.rotate_wal()?;
                let sp = col.storage_path.clone().ok_or_else(|| {
                    SutraError::Io(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        "Missing storage_path",
                    ))
                })?;
                if col.lsm_manifest.is_none() {
                    let mut m = crate::storage::CollectionManifest::new(
                        col.dimension,
                        col.metric.as_str(),
                    );
                    m.enable_wal = Some(col.wal.is_some());
                    m.owner_tenant = ot.clone();
                    m.bump_generation();
                    m.ensure_writer_identity();
                    let lsm_dir = lsm_dir_for_storage(&sp);
                    m.save_atomic(lsm_manifest_path_for(&lsm_dir))?;
                    col.lsm_manifest = Some(m);
                } else if let Some(ref mut m) = col.lsm_manifest {
                    if ot.is_some() && m.owner_tenant != ot {
                        m.owner_tenant = ot.clone();
                        m.bump_generation();
                        let lsm_dir = lsm_dir_for_storage(&sp);
                        m.save_atomic(lsm_manifest_path_for(&lsm_dir))?;
                    }
                }
                let _ = write_manifest_for_collection_with_meta(
                    &col,
                    ot.as_deref(),
                    oki.as_deref(),
                    true,
                );
                Ok(sp.parent().unwrap_or_else(|| Path::new(".")).to_path_buf())
            })
            .await
            .map_err(|e| Box::new(Status::internal(format!("backup flush panicked: {}", e))))?
            .map_err(|e| Box::new(crate::grpc::service::sutra_err_to_status(e)))?
        };

        // Phase 2: Hold per-collection async lock across HTTP uploads (NativeCollection write lock is acquired
        // inside sync_collection_from_dir_for_handle strictly around post-ACK local manifest persistence).
        let sync_lock = self.per_collection_lock(name).await;
        let _guard = sync_lock.lock().await;

        let mut last_err = None;
        let mut synced_opt = None;
        for attempt in 0..3 {
            match r2
                .sync_collection_from_dir_for_handle(name, &storage_dir, true, Some(&col_arc))
                .await
            {
                Ok(Some(res)) => {
                    synced_opt = Some(res);
                    break;
                }
                Ok(None) => {
                    last_err = Some(R2Error::Storage("Collection has no MANIFEST.json to upload".into()));
                    break;
                }
                Err(e @ R2Error::PreconditionFailed(_)) => {
                    r2.record_error(name, &e.to_string());
                    return Err(Box::new(Self::map_r2_err_to_status(e)));
                }
                Err(e) => {
                    let retryable = attempt < 2 && e.to_string().contains("generation advanced locally");
                    r2.record_error(name, &e.to_string());
                    last_err = Some(e);
                    if !retryable {
                        break;
                    }
                }
            }
        }

        let res = match synced_opt {
            Some(r) => r,
            None => {
                let err = last_err.unwrap_or_else(|| R2Error::Storage("Unknown R2 sync error".into()));
                return Err(Box::new(Self::map_r2_err_to_status(err)));
            }
        };

        // Phase 3: Refresh catalog hints (in-memory manifest ACK already updated under write lock in Phase 2)
        {
            let col = col_arc.read().await;
            let st = r2.get_status(name);
            let mut cat = self.catalog.write().await;
            if let Some(ce) = cat.get_mut(name) {
                ce.doc_count_hint = col.count() as u64;
                ce.disk_bytes_hint = compute_collection_disk_bytes(&storage_dir, name);
                ce.r2_synced_lsn = res.synced_lsn;
                ce.r2_last_sync_ts = st.r2_last_sync_ts;
                ce.r2_generation = res.generation;
            }
        }
        Ok(res)
    }

    #[cfg(feature = "cloud-r2")]
    pub async fn restore_collection_from_r2(
        &self,
        name: &str,
    ) -> Result<(u64, u64, usize), Box<Status>> {
        validate_collection_name(name).map_err(|e| Box::new(crate::grpc::service::sutra_err_to_status(e)))?;
        let Some(ref r2) = self.r2 else {
            return Err(Box::new(Status::failed_precondition(
                "Cloudflare R2 restore is not configured",
            )));
        };
        let Some(ref data_dir) = self.default_data_dir else {
            return Err(Box::new(Status::failed_precondition(
                "Server has no default_data_dir for collection restore",
            )));
        };

        let load_lock = self.per_collection_lock(name).await;
        let _guard = load_lock.lock().await;

        // Evict existing resident handle first so OS flock and mmaps are closed before swapping directory
        let existing_resident = self
            .resident
            .lock()
            .ok()
            .and_then(|mut s| s.entries.remove(name).map(|e| e.handle));
        if let Some(col_arc) = existing_resident {
            let mut col = col_arc.write_owned().await;
            let _ = tokio::task::spawn_blocking(move || {
                let _ = col.close();
            })
            .await;
        }

        let restored = r2
            .restore_collection_into_dir(name, data_dir)
            .await
            .map_err(|e| Box::new(Self::map_r2_err_to_status(e)))?;

        let dir_owned = data_dir.clone();
        let name_owned = name.to_string();
        let col = tokio::task::spawn_blocking(move || recover_collection_from_dir(&dir_owned, &name_owned))
            .await
            .map_err(|e| Box::new(Status::internal(format!("Restore load panicked: {}", e))))?
            .map_err(|e| Box::new(crate::grpc::service::sutra_err_to_status(e)))?
            .ok_or_else(|| {
                Box::new(Status::internal(format!(
                    "Restored files for '{}' could not be opened",
                    name
                )))
            })?;

        let docs_restored = col.count() as u64;
        let ns_counts = col.namespace_doc_counts();
        let dim = col.dimension;
        let metric = col.metric;
        let enable_wal = col.wal.is_some();
        let owner_tenant = restored.manifest.owner_tenant.clone();
        let generation = restored.manifest.generation;
        let synced_lsn = restored.manifest.remote_synced_lsn.max(restored.manifest.flushed_lsn);
        let sync_ts = r2.get_status(name).r2_last_sync_ts;
        let disk_bytes = compute_collection_disk_bytes(data_dir, name);
        let _ = write_manifest_for_collection_with_meta(&col, owner_tenant.as_deref(), None, true);

        let _ = self.evict_excess_or_idle(true).await;
        let comp_flag = Arc::clone(&col.compaction_in_flight);
        let handle = Arc::new(RwLock::new(col));

        {
            let mut cat = self.catalog.write().await;
            cat.insert(
                name.to_string(),
                CatalogEntry {
                    name: name.to_string(),
                    dimension: dim,
                    metric,
                    enable_wal,
                    storage_dir: Some(data_dir.clone()),
                    owner_tenant,
                    owner_key_id: None,
                    doc_count_hint: docs_restored,
                    disk_bytes_hint: disk_bytes,
                    namespace_doc_counts: ns_counts,
                    remote_r2_pending: false,
                    r2_synced_lsn: synced_lsn,
                    r2_last_sync_ts: sync_ts,
                    r2_generation: generation,
                },
            );
        }
        if let Ok(mut state) = self.resident.lock() {
            let seq = state.next_seq();
            state.entries.insert(
                name.to_string(),
                ResidentEntry {
                    handle,
                    active_pins: Arc::new(AtomicUsize::new(0)),
                    compaction_in_flight: comp_flag,
                    last_accessed: Instant::now(),
                    access_seq: seq,
                    pinned_in_memory: false,
                },
            );
        }

        Ok((generation, docs_restored, restored.segments_restored))
    }

    #[cfg(feature = "cloud-r2")]
    pub fn spawn_r2_sync_worker(
        self: &Arc<Self>,
        shutdown: tokio::sync::watch::Receiver<bool>,
    ) {
        self.spawn_r2_sync_worker_with_auth(shutdown, None);
    }

    #[cfg(feature = "cloud-r2")]
    pub fn spawn_r2_sync_worker_with_auth(
        self: &Arc<Self>,
        mut shutdown: tokio::sync::watch::Receiver<bool>,
        auth: Option<Arc<AuthRegistry>>,
    ) {
        let Some(ref r2) = self.r2 else {
            return;
        };
        let pool = Arc::clone(self);
        let r2 = Arc::clone(r2);
        let notify = Arc::clone(&self.r2_sync_notify);
        let base_interval = Duration::from_secs(r2.config().sync_interval_secs.max(1));

        tokio::spawn(async move {
            let mut backoff_secs: u64 = 0;
            loop {
                let wait_dur = if backoff_secs > 0 {
                    Duration::from_secs(backoff_secs)
                } else {
                    base_interval
                };
                tokio::select! {
                    res = shutdown.changed() => {
                        if res.is_err() || *shutdown.borrow() {
                            break;
                        }
                    }
                    _ = notify.notified() => {
                        // Brief debounce so fast write bursts batch cleanly into WAL rotation
                        tokio::time::sleep(Duration::from_millis(250)).await;
                    }
                    _ = tokio::time::sleep(wait_dur) => {}
                }
                if *shutdown.borrow() {
                    break;
                }

                let mut any_error = false;
                if pool.r2_keys_are_dirty() {
                    if let Some(ref auth_reg) = auth {
                        if let Err(e) = pool.sync_keys_to_r2(auth_reg).await {
                            eprintln!("[SutraDB] Warning: R2 __meta/keys.json retry failed: {}", e);
                            any_error = true;
                        }
                    }
                }

                let names_dirs: Vec<(String, PathBuf)> = {
                    let cat = pool.catalog.read().await;
                    cat.iter()
                        .filter(|(_, ce)| !ce.remote_r2_pending)
                        .filter_map(|(n, ce)| ce.storage_dir.as_ref().map(|d| (n.clone(), d.clone())))
                        .collect()
                };

                for (col_name, storage_dir) in names_dirs {
                    if *shutdown.borrow() {
                        break;
                    }
                    let lock = pool.per_collection_lock(&col_name).await;
                    let Ok(_guard) = lock.try_lock() else {
                        continue;
                    };

                    let resident_handle = pool
                        .resident
                        .lock()
                        .ok()
                        .and_then(|s| s.entries.get(&col_name).map(|e| Arc::clone(&e.handle)));
                    if let Some(ref h) = resident_handle {
                        let has_pending_wal = {
                            let g = h.read().await;
                            g.wal
                                .as_ref()
                                .is_some_and(|w| w.pending_records() > 0 || w.byte_len() > 0)
                        };
                        if has_pending_wal {
                            let mut wguard = Arc::clone(h).write_owned().await;
                            let _ = tokio::task::spawn_blocking(move || {
                                let _ = wguard.rotate_wal();
                            })
                            .await;
                        }
                    }

                    match r2
                        .sync_collection_from_dir_for_handle(
                            &col_name,
                            &storage_dir,
                            false,
                            resident_handle.as_ref(),
                        )
                        .await
                    {
                        Ok(Some(res)) => {
                            let ts = r2.get_status(&col_name).r2_last_sync_ts;
                            let mut cat = pool.catalog.write().await;
                            if let Some(ce) = cat.get_mut(&col_name) {
                                ce.r2_synced_lsn = res.synced_lsn;
                                ce.r2_last_sync_ts = ts;
                                ce.r2_generation = res.generation;
                            }
                        }
                        Ok(None) => {}
                        Err(R2Error::PreconditionFailed(msg)) => {
                            eprintln!("[SutraDB] R2 CAS conflict for '{}' (aborted safely): {}", col_name, msg);
                            r2.record_error(&col_name, &msg);
                            any_error = true;
                        }
                        Err(e) => {
                            r2.record_error(&col_name, &e.to_string());
                            any_error = true;
                        }
                    }
                }

                backoff_secs = if any_error {
                    if backoff_secs == 0 {
                        1
                    } else {
                        (backoff_secs * 2).min(60)
                    }
                } else {
                    0
                };
            }
        });
    }

    pub async fn flush_all_persistent(&self) {
        let entries: Vec<(String, Arc<RwLock<NativeCollection>>)> = {
            let Ok(state) = self.resident.lock() else {
                return;
            };
            state
                .entries
                .iter()
                .map(|(k, v)| (k.clone(), Arc::clone(&v.handle)))
                .collect()
        };
        for (name, col_arc) in entries {
            let cat_meta = self.catalog.read().await.get(&name).cloned();
            let owner_tenant = cat_meta.as_ref().and_then(|c| c.owner_tenant.clone());
            let owner_key_id = cat_meta.as_ref().and_then(|c| c.owner_key_id.clone());
            let mut col = Arc::clone(&col_arc).write_owned().await;
            let _ = tokio::task::spawn_blocking(move || {
                if col.storage_path.is_some() {
                    if col.lsm_manifest.is_none()
                        && col.storage_path.as_ref().is_some_and(|p| p.is_file())
                    {
                        if let Err(e) = col.migrate_legacy_snapshot_to_segment() {
                            eprintln!(
                                "[SutraDB] Warning: legacy migration failed for '{}' on shutdown: {}",
                                name, e
                            );
                        }
                    }
                    if !col.documents.is_empty() || col.wal.is_some() || col.lsm_manifest.is_some()
                    {
                        if let Err(e) = col.flush_memtable_for_shutdown() {
                            eprintln!(
                                "[SutraDB] Warning: flush failed for '{}' on shutdown: {}",
                                name, e
                            );
                        }
                    }
                    let _ = write_manifest_for_collection_with_meta(
                        &col,
                        owner_tenant.as_deref(),
                        owner_key_id.as_deref(),
                        true,
                    );
                    let _ = col.flush_wal();
                    let _ = col.close();
                }
            })
            .await;
        }
    }

    pub async fn count_collections_for_policy(&self, policy: &ApiKeyPolicy) -> u64 {
        let cat = self.catalog.read().await;
        if let Some(ref ns) = policy.tenant_namespace {
            cat.values()
                .filter(|ce| {
                    ce.owner_tenant.as_deref() == Some(ns.as_str())
                        || ce.owner_key_id.as_deref() == Some(policy.key_id.as_str())
                })
                .count() as u64
        } else if policy.collections.is_some() || policy.prefixes.is_some() {
            cat.keys().filter(|name| policy.allows_collection(name)).count() as u64
        } else {
            cat.len() as u64
        }
    }

    pub async fn total_docs_for_tenant(&self, tenant: &str, col_name: Option<&str>) -> u64 {
        let cat = self.catalog.read().await;
        let mut total = 0u64;
        for (name, ce) in cat.iter() {
            if let Some(filter_col) = col_name {
                if name != filter_col {
                    continue;
                }
            }
            if let Some(&cnt) = ce.namespace_doc_counts.get(tenant) {
                total = total.saturating_add(cnt);
            }
        }
        total
    }

    /// Snapshots resident metrics without forcing cold collections to wake up.
    pub async fn collect_metrics_snapshots<F>(
        &self,
        allow_collection: F,
    ) -> Vec<crate::grpc::metrics::CollectionMetricSnapshot>
    where
        F: Fn(&str, &CatalogEntry) -> bool,
    {
        let cat = self.catalog.read().await;
        let mut resident_handles: HashMap<String, Arc<RwLock<NativeCollection>>> = HashMap::new();
        if let Ok(state) = self.resident.lock() {
            for (k, e) in &state.entries {
                resident_handles.insert(k.clone(), Arc::clone(&e.handle));
            }
        }

        let mut names: Vec<String> = cat
            .iter()
            .filter(|(name, ce)| allow_collection(name, ce))
            .map(|(n, _)| n.clone())
            .collect();
        names.sort();

        #[cfg(feature = "cloud-r2")]
        let r2_statuses = self.r2.as_ref().map(|r| r.status_snapshot()).unwrap_or_default();

        let mut out = Vec::with_capacity(names.len());
        for name in names {
            let cat_entry = cat.get(&name);
            #[cfg(feature = "cloud-r2")]
            let st_r2 = r2_statuses.get(&name);
            #[cfg(feature = "cloud-r2")]
            let (r2_lsn, r2_ts) = (
                st_r2
                    .map(|s| s.r2_synced_lsn)
                    .unwrap_or(0)
                    .max(cat_entry.map_or(0, |ce| ce.r2_synced_lsn)),
                st_r2
                    .map(|s| s.r2_last_sync_ts)
                    .unwrap_or(0)
                    .max(cat_entry.map_or(0, |ce| ce.r2_last_sync_ts)),
            );
            #[cfg(not(feature = "cloud-r2"))]
            let (r2_lsn, r2_ts) = (
                cat_entry.map_or(0, |ce| ce.r2_synced_lsn),
                cat_entry.map_or(0, |ce| ce.r2_last_sync_ts),
            );

            if let Some(col_arc) = resident_handles.get(&name) {
                let col = col_arc.read().await;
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
                let wal_pending = col.wal.as_ref().map_or(0, |w| w.pending_records());
                let col_r2_lsn = col
                    .lsm_manifest
                    .as_ref()
                    .map(|m| m.remote_synced_lsn)
                    .unwrap_or(0)
                    .max(r2_lsn);
                out.push(crate::grpc::metrics::CollectionMetricSnapshot {
                    name,
                    documents: docs,
                    memory_bytes: vec_mem.saturating_add(hnsw_mem),
                    vector_memory_bytes: vec_mem,
                    wal_pending_records: wal_pending,
                    r2_synced_lsn: col_r2_lsn,
                    r2_last_sync_ts: r2_ts,
                });
            } else if let Some(ce) = cat_entry {
                out.push(crate::grpc::metrics::CollectionMetricSnapshot {
                    name,
                    documents: ce.doc_count_hint,
                    memory_bytes: 0,
                    vector_memory_bytes: 0,
                    wal_pending_records: 0,
                    r2_synced_lsn: r2_lsn,
                    r2_last_sync_ts: r2_ts,
                });
            }
        }
        out
    }

    pub async fn usage_summary(
        &self,
        known_tenants: &[String],
        tenant_queries: &HashMap<String, u64>,
    ) -> UsageSummary {
        let cat = self.catalog.read().await;
        let resident_set: BTreeSet<String> = self
            .resident
            .lock()
            .map(|s| s.entries.keys().cloned().collect())
            .unwrap_or_default();

        #[derive(Default)]
        struct Acc {
            collections: BTreeSet<String>,
            resident_collections: BTreeSet<String>,
            docs: u64,
            disk_bytes: u64,
        }

        let mut by_tenant: BTreeMap<String, Acc> = BTreeMap::new();
        for t in known_tenants {
            by_tenant.entry(t.clone()).or_default();
        }
        for k in tenant_queries.keys() {
            by_tenant.entry(k.clone()).or_default();
        }

        let mut total_docs = 0u64;
        let mut total_disk = 0u64;

        for (col_name, ce) in cat.iter() {
            let is_res = resident_set.contains(col_name);
            total_docs = total_docs.saturating_add(ce.doc_count_hint);
            total_disk = total_disk.saturating_add(ce.disk_bytes_hint);

            let mut touched_tenants: BTreeSet<String> = BTreeSet::new();
            if let Some(ref owner) = ce.owner_tenant {
                touched_tenants.insert(owner.clone());
            } else if ce.namespace_doc_counts.is_empty() {
                touched_tenants.insert("_default".to_string());
            }

            if ce.namespace_doc_counts.is_empty() {
                for t in &touched_tenants {
                    let acc = by_tenant.entry(t.clone()).or_default();
                    acc.collections.insert(col_name.clone());
                    if is_res {
                        acc.resident_collections.insert(col_name.clone());
                    }
                    acc.docs = acc.docs.saturating_add(ce.doc_count_hint);
                    acc.disk_bytes = acc.disk_bytes.saturating_add(ce.disk_bytes_hint);
                }
            } else {
                let n_ns = ce.namespace_doc_counts.len().max(1) as u64;
                for (ns, &cnt) in &ce.namespace_doc_counts {
                    touched_tenants.insert(ns.clone());
                    let acc = by_tenant.entry(ns.clone()).or_default();
                    acc.collections.insert(col_name.clone());
                    if is_res {
                        acc.resident_collections.insert(col_name.clone());
                    }
                    acc.docs = acc.docs.saturating_add(cnt);
                    acc.disk_bytes = acc.disk_bytes.saturating_add(ce.disk_bytes_hint / n_ns);
                }
                if let Some(ref owner) = ce.owner_tenant {
                    if !ce.namespace_doc_counts.contains_key(owner) {
                        let acc = by_tenant.entry(owner.clone()).or_default();
                        acc.collections.insert(col_name.clone());
                        if is_res {
                            acc.resident_collections.insert(col_name.clone());
                        }
                        acc.disk_bytes = acc.disk_bytes.saturating_add(ce.disk_bytes_hint);
                    }
                }
            }
        }

        let mut total_queries = 0u64;
        let tenants: Vec<TenantUsageEntry> = by_tenant
            .into_iter()
            .map(|(tenant_namespace, acc)| {
                let q = tenant_queries.get(&tenant_namespace).copied().unwrap_or(0);
                total_queries = total_queries.saturating_add(q);
                TenantUsageEntry {
                    tenant_namespace,
                    collections: acc.collections.len() as u64,
                    docs: acc.docs,
                    disk_bytes: acc.disk_bytes,
                    queries_total: q,
                    resident_collections: acc.resident_collections.len() as u64,
                }
            })
            .collect();

        #[cfg(feature = "cloud-r2")]
        let r2_statuses = self.r2.as_ref().map(|r| r.status_snapshot()).unwrap_or_default();
        let mut max_r2_lsn = 0u64;
        let mut max_r2_ts = 0u64;
        let mut r2_collections = Vec::with_capacity(cat.len());
        let mut sorted_names: Vec<&String> = cat.keys().collect();
        sorted_names.sort();
        for cname in sorted_names {
            let ce = &cat[cname];
            #[cfg(feature = "cloud-r2")]
            let st_r2 = r2_statuses.get(cname);
            #[cfg(feature = "cloud-r2")]
            let (lsn, ts, col_gen) = (
                st_r2.map_or(0, |s| s.r2_synced_lsn).max(ce.r2_synced_lsn),
                st_r2.map_or(0, |s| s.r2_last_sync_ts).max(ce.r2_last_sync_ts),
                st_r2.map_or(0, |s| s.generation).max(ce.r2_generation),
            );
            #[cfg(not(feature = "cloud-r2"))]
            let (lsn, ts, col_gen) = (ce.r2_synced_lsn, ce.r2_last_sync_ts, ce.r2_generation);

            max_r2_lsn = max_r2_lsn.max(lsn);
            max_r2_ts = max_r2_ts.max(ts);
            r2_collections.push(CollectionR2UsageEntry {
                collection: cname.clone(),
                generation: col_gen,
                r2_synced_lsn: lsn,
                r2_last_sync_ts: ts,
            });
        }

        UsageSummary {
            tenants,
            total_collections: cat.len() as u64,
            resident_collections: resident_set.len() as u64,
            total_docs,
            total_disk_bytes: total_disk,
            total_queries,
            r2_enabled: self.r2_is_enabled(),
            r2_synced_lsn: max_r2_lsn,
            r2_last_sync_ts: max_r2_ts,
            r2_collections,
        }
    }
}

/// Computes all artifact paths that should be unlinked when dropping `name` from `dir`.
pub(crate) fn collection_artifact_files_to_unlink(dir: &Path, name: &str) -> Vec<PathBuf> {
    let sp = sutra_path_for(dir, name);
    let idx = index_sidecar_path(&sp);
    let idx_tmp = crate::storage::temp_path_for(&idx);
    vec![
        sp.clone(),
        idx,
        idx_tmp,
        wal_path_for(dir, name),
        tmp_path_for(dir, name),
        meta_manifest_path_for(dir, name),
        meta_manifest_tmp_path_for(dir, name),
        lock_path_for_storage(&sp),
    ]
}

#[cfg(test)]
mod batch2_pool_tests {
    use super::*;

    #[tokio::test]
    async fn evict_skips_collection_with_held_load_lock() {
        let tmp = tempfile::tempdir().unwrap();
        let metrics = Arc::new(MetricsRegistry::new());
        let pool = CollectionPool::with_limits(Some(tmp.path().to_path_buf()), metrics, 1, 0);

        let sp = sutra_path_for(tmp.path(), "col_a");
        let col = NativeCollection::with_options(
            "col_a".into(),
            4,
            Metric::Cosine,
            Some(sp),
            Some(true),
            crate::bm25::Analyzer::default(),
        )
        .unwrap();
        let meta = CatalogEntry {
            name: "col_a".into(),
            dimension: 4,
            metric: Metric::Cosine,
            enable_wal: true,
            storage_dir: Some(tmp.path().to_path_buf()),
            owner_tenant: Some("ns_a".into()),
            owner_key_id: None,
            doc_count_hint: 0,
            disk_bytes_hint: 0,
            namespace_doc_counts: HashMap::new(),
            remote_r2_pending: false,
            r2_synced_lsn: 0,
            r2_last_sync_ts: 0,
            r2_generation: 0,
        };
        let lease = pool.insert_new_collection(meta, col).await;
        drop(lease);

        let lock = pool.per_collection_lock("col_a").await;
        let guard = lock.lock().await;
        // While load_lock is held, eviction must skip col_a without deadlocking.
        assert_eq!(pool.evict_excess_or_idle(true).await, 0);
        assert!(pool.resident_names().iter().any(|n| n == "col_a"));

        drop(guard);
        assert_eq!(pool.evict_excess_or_idle(true).await, 1);
        assert!(!pool.resident_names().iter().any(|n| n == "col_a"));
    }

    #[cfg(feature = "cloud-r2")]
    #[test]
    fn r2_keys_dirty_generation_counter_preserves_concurrent_mutation() {
        let metrics = Arc::new(MetricsRegistry::new());
        let pool = CollectionPool::with_limits(None, metrics, 2, 0);
        assert!(!pool.r2_keys_are_dirty());

        let gen1 = pool.mark_r2_keys_dirty();
        assert!(pool.r2_keys_are_dirty());

        // Concurrent mutation bumps dirty generation while gen1 upload is in flight.
        let gen2 = pool.mark_r2_keys_dirty();
        assert!(gen2 > gen1);

        // Finishing gen1 upload MUST leave keys dirty so gen2 still gets synced.
        pool.mark_r2_keys_synced(gen1);
        assert!(pool.r2_keys_are_dirty());

        // Out-of-order completion for older gen must not regress synced_gen.
        pool.mark_r2_keys_synced(gen2);
        assert!(!pool.r2_keys_are_dirty());
        pool.mark_r2_keys_synced(gen1);
        assert!(!pool.r2_keys_are_dirty());
    }
}

