use std::collections::HashSet;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use serde::{Deserialize, Serialize};
use crate::distance::Metric;
use crate::error::SutraError;
use crate::storage::{atomic_write_with, validate_collection_name};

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
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(SutraError::Io(e)),
        };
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
        if !manifest.metric.is_empty() {
            Metric::from_str(&manifest.metric).map_err(|_| {
                SutraError::InvalidHeader(format!(
                    "Unsupported metric '{}' in MANIFEST.json",
                    manifest.metric
                ))
            })?;
        }
        let mut seen_ids = HashSet::with_capacity(manifest.segments.len());
        let mut seen_dirs = HashSet::with_capacity(manifest.segments.len());
        let mut max_segment_id: Option<u64> = None;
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
            if !seen_dirs.insert(seg.dir_name.as_str()) {
                return Err(SutraError::InvalidHeader(format!(
                    "Duplicate segment dir_name '{}' in MANIFEST.json",
                    seg.dir_name
                )));
            }
            if seg.tombstone_count > seg.doc_count {
                return Err(SutraError::InvalidHeader(format!(
                    "Segment {} tombstone_count ({}) exceeds doc_count ({})",
                    seg.segment_id, seg.tombstone_count, seg.doc_count
                )));
            }
            max_segment_id = Some(max_segment_id.map_or(seg.segment_id, |m| m.max(seg.segment_id)));
        }
        if let Some(max_id) = max_segment_id {
            if max_id < u64::MAX && manifest.next_segment_id <= max_id {
                return Err(SutraError::InvalidHeader(format!(
                    "Stale next_segment_id {} <= max existing segment_id {} in MANIFEST.json",
                    manifest.next_segment_id, max_id
                )));
            }
        }
        Ok(Some(manifest))
    }

    /// Atomically persists `MANIFEST.json` using temp file + `sync_data` + atomic rename + dir `sync_all`.
    pub fn save_atomic<P: AsRef<Path>>(&self, path: P) -> Result<(), SutraError> {
        let path = path.as_ref();
        let payload = serde_json::to_vec_pretty(self)
            .map_err(|e| SutraError::Serialization(e.to_string()))?;
        atomic_write_with(path, 64 * 1024, |writer| {
            writer.write_all(&payload)?;
            Ok(())
        })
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::temp_path_for;
    use tempfile::tempdir;

    #[test]
    fn manifest_save_load_roundtrip_and_no_tmp() {
        let dir = tempdir().unwrap();
        let mpath = manifest_path_for(dir.path());
        assert!(CollectionManifest::load(&mpath).unwrap().is_none());

        let mut m = CollectionManifest::new(16, "cosine");
        m.next_segment_id = 2;
        m.flushed_lsn = 42;
        m.segments.push(SegmentMeta {
            segment_id: 1,
            dir_name: CollectionManifest::segment_dir_name(1),
            doc_count: 10,
            tombstone_count: 2,
            min_lsn: 1,
            max_lsn: 42,
            created_at_ms: 1234,
        });
        m.save_atomic(&mpath).unwrap();
        assert!(!temp_path_for(&mpath).exists());

        let loaded = CollectionManifest::load(&mpath).unwrap().unwrap();
        assert_eq!(loaded, m);
    }

    #[test]
    fn manifest_load_rejects_corrupt_and_inconsistent_fields() {
        let dir = tempdir().unwrap();
        let mpath = manifest_path_for(dir.path());

        let base_seg = SegmentMeta {
            segment_id: 1,
            dir_name: "seg_000001".into(),
            doc_count: 5,
            tombstone_count: 1,
            min_lsn: 1,
            max_lsn: 5,
            created_at_ms: 0,
        };

        // 1. Duplicate dir_name across distinct segment_ids
        let mut dup_dir = CollectionManifest::new(4, "cosine");
        dup_dir.next_segment_id = 3;
        dup_dir.segments = vec![
            base_seg.clone(),
            SegmentMeta {
                segment_id: 2,
                dir_name: "seg_000001".into(),
                ..base_seg.clone()
            },
        ];
        std::fs::write(&mpath, serde_json::to_vec(&dup_dir).unwrap()).unwrap();
        assert!(CollectionManifest::load(&mpath).is_err());

        // 2. Stale next_segment_id <= max existing segment_id
        let mut stale_next = CollectionManifest::new(4, "cosine");
        stale_next.next_segment_id = 1;
        stale_next.segments = vec![base_seg.clone()];
        std::fs::write(&mpath, serde_json::to_vec(&stale_next).unwrap()).unwrap();
        assert!(CollectionManifest::load(&mpath).is_err());

        // 3. Invalid metric string
        let mut bad_metric = CollectionManifest::new(4, "bogus_metric");
        bad_metric.next_segment_id = 2;
        std::fs::write(&mpath, serde_json::to_vec(&bad_metric).unwrap()).unwrap();
        assert!(CollectionManifest::load(&mpath).is_err());

        // 4. Path traversal dir_name
        let mut bad_dir = CollectionManifest::new(4, "cosine");
        bad_dir.next_segment_id = 2;
        bad_dir.segments = vec![SegmentMeta {
            dir_name: "../escape".into(),
            ..base_seg
        }];
        std::fs::write(&mpath, serde_json::to_vec(&bad_dir).unwrap()).unwrap();
        assert!(CollectionManifest::load(&mpath).is_err());
    }
}
