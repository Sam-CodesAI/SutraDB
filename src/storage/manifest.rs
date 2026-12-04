use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use serde::{Deserialize, Serialize};
use crate::error::SutraError;
use crate::storage::validate_collection_name;

pub const LSM_FORMAT_VERSION: u32 = 6;

fn default_metric() -> String {
    "cosine".to_string()
}

/// Persistent metadata for a single immutable sealed segment (`segments/seg_NNNNNN/`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SegmentMeta {
    pub segment_id: u64,
    pub dir_name: String,
    pub doc_count: usize,
    pub tombstone_count: usize,
    pub min_lsn: u64,
    pub max_lsn: u64,
    #[serde(default)]
    pub created_at_ms: u64,
}

impl SegmentMeta {
    pub fn active_count(&self) -> usize {
        self.doc_count.saturating_sub(self.tombstone_count)
    }

    pub fn tombstone_ratio(&self) -> f64 {
        if self.doc_count == 0 {
            0.0
        } else {
            (self.tombstone_count as f64) / (self.doc_count as f64)
        }
    }
}

/// Atomic collection-level LSM manifest persisted to `<collection>.lsm/MANIFEST.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CollectionManifest {
    pub format_version: u32,
    #[serde(default)]
    pub dimension: usize,
    #[serde(default = "default_metric")]
    pub metric: String,
    pub next_segment_id: u64,
    pub flushed_lsn: u64,
    #[serde(default)]
    pub segments: Vec<SegmentMeta>,
}

impl CollectionManifest {
    pub fn new(dimension: usize, metric: &str) -> Self {
        Self {
            format_version: LSM_FORMAT_VERSION,
            dimension,
            metric: metric.to_string(),
            next_segment_id: 1,
            flushed_lsn: 0,
            segments: Vec::new(),
        }
    }

    pub fn segment_dir_name(segment_id: u64) -> String {
        format!("seg_{:06}", segment_id)
    }

    /// Loads and validates `MANIFEST.json`, returning `Ok(None)` when absent.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Option<Self>, SutraError> {
        let path = path.as_ref();
        if !path.exists() {
            return Ok(None);
        }
        let bytes = std::fs::read(path)?;
        let manifest: Self = serde_json::from_slice(&bytes).map_err(|e| {
            SutraError::InvalidHeader(format!(
                "Corrupt LSM MANIFEST.json at '{}': {}",
                path.display(),
                e
            ))
        })?;
        if manifest.format_version != LSM_FORMAT_VERSION {
            return Err(SutraError::InvalidHeader(format!(
                "Unsupported LSM manifest version {} (expected {})",
                manifest.format_version, LSM_FORMAT_VERSION
            )));
        }
        let mut seen_ids = HashSet::with_capacity(manifest.segments.len());
        for seg in &manifest.segments {
            validate_collection_name(&seg.dir_name).map_err(|_| {
                SutraError::InvalidHeader(format!(
                    "Invalid segment directory name '{}' in MANIFEST.json",
                    seg.dir_name
                ))
            })?;
            if !seen_ids.insert(seg.segment_id) {
                return Err(SutraError::InvalidHeader(format!(
                    "Duplicate segment_id {} in MANIFEST.json",
                    seg.segment_id
                )));
            }
            if seg.tombstone_count > seg.doc_count {
                return Err(SutraError::InvalidHeader(format!(
                    "Segment {} tombstone_count ({}) exceeds doc_count ({})",
                    seg.segment_id, seg.tombstone_count, seg.doc_count
                )));
            }
        }
        Ok(Some(manifest))
    }

    /// Atomically persists `MANIFEST.json` using temp file + `sync_data` + atomic rename.
    pub fn save_atomic<P: AsRef<Path>>(&self, path: P) -> Result<(), SutraError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let payload = serde_json::to_vec_pretty(self)
            .map_err(|e| SutraError::Serialization(e.to_string()))?;
        let tmp_path = path.with_extension("json.tmp");
        {
            let mut f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&tmp_path)?;
            f.write_all(&payload)?;
            f.flush()?;
            f.sync_data()?;
        }
        std::fs::rename(&tmp_path, path)?;
        if let Some(parent) = path.parent() {
            if let Ok(dir) = File::open(parent) {
                let _ = dir.sync_all();
            }
        }
        Ok(())
    }
}

/// Resolves the per-collection LSM root directory from a collection `storage_path`.
/// If `storage_path` is `/data/col.sutra`, returns `/data/col.lsm`; otherwise returns `storage_path`.
pub fn lsm_dir_for_storage(storage_path: &Path) -> PathBuf {
    if storage_path.extension().and_then(|e| e.to_str()) == Some("sutra") {
        storage_path.with_extension("lsm")
    } else {
        storage_path.to_path_buf()
    }
}

pub fn manifest_path_for(lsm_dir: &Path) -> PathBuf {
    lsm_dir.join("MANIFEST.json")
}

pub fn segments_dir_for(lsm_dir: &Path) -> PathBuf {
    lsm_dir.join("segments")
}
