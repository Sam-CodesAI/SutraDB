pub mod header;
pub mod index_file;
pub mod manifest;
pub mod wal;
pub mod mmap;
pub mod segment;
#[cfg(feature = "cloud-r2")]
pub mod r2_sync;

pub use header::{SutraHeader, HEADER_MAGIC_V2, HEADER_MAGIC_V3, HEADER_MAGIC_V4, HEADER_SIZE};
pub use index_file::{
    index_sidecar_path, DocDirectory, IndexStorage, PersistedDocDirectory, PersistedIndexes,
    RestoredIndexes,
};
pub use manifest::{
    lsm_dir_for_storage, manifest_path_for, segments_dir_for, wal_dir_for, CollectionManifest,
    PendingGcSegment, RotatedWalMeta, SegmentMeta, LSM_FORMAT_VERSION,
};
pub use segment::{
    tombstone_file_name, verify_segment_files_crc, SealedSegment, SegmentBuildConfig,
    SegmentQueryOutput, SegmentQueryParams, TOMBSTONE_MAGIC,
};
pub use wal::{
    wal_file_name, BinaryWalDoc, DecodedLsnWalRecord, DecodedWalDoc, DecodedWalRecord,
    LsnWalRecord, WalRecord, WalScanSummary, WriteAheadLog, WAL_ROTATE_BYTES,
};
pub use mmap::MmapVectorStorage;

use std::fs::{File, OpenOptions, TryLockError};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use crc32fast::Hasher;
use crate::distance::VectorStore;
use crate::error::SutraError;

pub const DEFAULT_R2_GC_GRACE_SECS: u64 = 300;

/// Computes raw CRC32 over an in-memory byte slice.
#[inline]
pub fn bytes_crc32(data: &[u8]) -> u32 {
    let mut hasher = Hasher::new();
    hasher.update(data);
    hasher.finalize()
}

/// Streams a file in buffered chunks and returns its CRC32 checksum.
pub fn file_crc32(path: &Path) -> Result<u32, SutraError> {
    let mut file = File::open(path)?;
    let mut hasher = Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize())
}

/// Returns `true` when `cloud-r2` is compiled in and required `SUTRA_R2_*` env vars are set.
pub fn r2_sync_configured_from_env() -> bool {
    #[cfg(feature = "cloud-r2")]
    {
        r2_sync::R2Config::is_configured_env()
    }
    #[cfg(not(feature = "cloud-r2"))]
    {
        false
    }
}

/// Returns configured grace window before compacted segments are removed from R2 (default `300s`).
pub fn r2_gc_grace_secs() -> u64 {
    std::env::var("SUTRA_R2_GC_GRACE_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_R2_GC_GRACE_SECS)
}

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Returns a unique sibling temporary path (`<path>.tmp.<pid>.<seq>`) so concurrent
/// atomic writes never collide on a shared `<path>.tmp`.
pub(crate) fn temp_path_for(path: &Path) -> PathBuf {
    let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut os = path.as_os_str().to_os_string();
    os.push(format!(".tmp.{}.{}", std::process::id(), seq));
    PathBuf::from(os)
}

#[cfg(test)]
pub(crate) fn has_temp_siblings(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let prefix = format!("{}.tmp", name);
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| n == prefix || n.starts_with(&format!("{}.", prefix)))
        })
}

/// Ensures the parent directory of `path` exists when non-empty.
pub(crate) fn ensure_parent_dir(path: &Path) -> Result<(), SutraError> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    Ok(())
}

/// Fsyncs a directory entry table to make renames/unlinks crash-durable.
pub(crate) fn sync_dir(dir: &Path) -> Result<(), SutraError> {
    if dir.as_os_str().is_empty() {
        return Ok(());
    }
    #[cfg(not(windows))]
    {
        let f = File::open(dir)?;
        if let Err(e) = f.sync_all() {
            if e.kind() != std::io::ErrorKind::InvalidInput
                && e.kind() != std::io::ErrorKind::Unsupported
            {
                return Err(SutraError::Io(e));
            }
        }
    }
    Ok(())
}

/// Fsyncs the parent directory of `path` (falling back to `.` for bare filenames).
pub(crate) fn sync_parent_dir(path: &Path) -> Result<(), SutraError> {
    let dir = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    sync_dir(dir)
}

/// Atomically writes `path` via `<path>.tmp`, `sync_data`, `rename`, parent `sync_all`,
/// and best-effort `.tmp` cleanup on failure.
pub(crate) fn atomic_write_with<F>(
    path: &Path,
    buf_capacity: usize,
    write_fn: F,
) -> Result<(), SutraError>
where
    F: FnOnce(&mut BufWriter<File>) -> Result<(), SutraError>,
{
    ensure_parent_dir(path)?;
    let temp_path = temp_path_for(path);
    let write_res = (|| -> Result<(), SutraError> {
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&temp_path)?;
        let mut writer = BufWriter::with_capacity(buf_capacity, file);
        write_fn(&mut writer)?;
        writer.flush()?;
        writer.get_ref().sync_data()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&temp_path);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&temp_path, path) {
        let _ = std::fs::remove_file(&temp_path);
        return Err(SutraError::Io(e));
    }
    sync_parent_dir(path)?;
    Ok(())
}

/// Returns the sibling advisory lock path `<stem>.lock` for a collection storage path.
pub fn lock_path_for_storage<P: AsRef<Path>>(storage_path: P) -> PathBuf {
    let sp = storage_path.as_ref();
    if sp.extension().and_then(|e| e.to_str()) == Some("sutra") {
        sp.with_extension("lock")
    } else {
        let mut os = sp.as_os_str().to_os_string();
        os.push(".lock");
        PathBuf::from(os)
    }
}

/// Advisory non-blocking OS `flock` guard preventing two processes or instances from
/// concurrently mutating the same collection's WAL or LSM manifest.
pub struct CollectionDirLock {
    _file: File,
    path: PathBuf,
}

impl CollectionDirLock {
    pub fn acquire<P: AsRef<Path>>(storage_path: P) -> Result<Self, SutraError> {
        let lock_path = lock_path_for_storage(storage_path.as_ref());
        ensure_parent_dir(&lock_path)?;
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)?;
        match file.try_lock() {
            Ok(()) => Ok(Self {
                _file: file,
                path: lock_path,
            }),
            Err(TryLockError::WouldBlock) => Err(SutraError::Lock(format!(
                "Collection lock '{}' is already held by another process",
                lock_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("collection.lock")
            ))),
            Err(TryLockError::Error(e)) => Err(SutraError::Io(e)),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Validates collection names against `^[a-zA-Z0-9_-]{1,128}$`.
/// Rejects path traversal (`..`, `/`, `\`), whitespace, empty strings, and NUL bytes.
pub fn validate_collection_name(name: &str) -> Result<(), SutraError> {
    if name.is_empty()
        || name.len() > 128
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(SutraError::InvalidQuery(format!(
            "Invalid collection name '{}': must match ^[a-zA-Z0-9_-]{{1,128}}$",
            name
        )));
    }
    Ok(())
}

/// High-level binary storage helper matching SutraDB .sutra layout.
pub struct BinaryStorage;

impl BinaryStorage {
    pub fn write_f32<P: AsRef<Path>>(
        path: P,
        vectors: &[f32],
        doc_count: u32,
        dimension: u32,
        metric: &str,
        documents_json: &[u8],
    ) -> Result<u64, SutraError> {
        let path = path.as_ref();

        let expected = (doc_count as usize)
            .checked_mul(dimension as usize)
            .ok_or_else(|| SutraError::InvalidHeader("Vector count * dimension overflows usize".into()))?;
        if vectors.len() != expected {
            return Err(SutraError::DimensionMismatch {
                expected,
                got: vectors.len(),
            });
        }

        let vec_byte_len = vectors
            .len()
            .checked_mul(4)
            .ok_or_else(|| SutraError::InvalidHeader("Vector byte length overflows usize".into()))?;
        let docs_len = u64::try_from(documents_json.len())
            .map_err(|_| SutraError::InvalidHeader("documents_json length overflows u64".into()))?;

        #[cfg(target_endian = "little")]
        let vec_bytes = unsafe {
            // SAFETY: On little-endian targets, `&[f32]` has identical byte layout to LE f32 bytes;
            // `vec_byte_len == vectors.len() * 4` is checked above and `vectors.as_ptr()` is non-null.
            std::slice::from_raw_parts(vectors.as_ptr() as *const u8, vec_byte_len)
        };
        #[cfg(not(target_endian = "little"))]
        let vec_bytes_owned: Vec<u8> = {
            let mut b = Vec::with_capacity(vec_byte_len);
            for &v in vectors {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b
        };
        #[cfg(not(target_endian = "little"))]
        let vec_bytes: &[u8] = &vec_bytes_owned;

        let mut hasher = Hasher::new();
        hasher.update(vec_bytes);
        hasher.update(documents_json);
        let crc = hasher.finalize();

        let header = SutraHeader::new(
            doc_count,
            dimension,
            metric,
            docs_len,
            crc,
            0, // Float32
        );

        atomic_write_with(path, 256 * 1024, |writer| {
            writer.write_all(&header.to_bytes())?;
            writer.write_all(vec_bytes)?;
            writer.write_all(documents_json)?;
            Ok(())
        })?;

        Ok(std::fs::metadata(path)?.len())
    }

    /// Streams FP32 vectors row-by-row from any `VectorStore` without allocating a contiguous copy.
    pub fn write_f32_from_store<V: VectorStore + ?Sized, P: AsRef<Path>>(
        path: P,
        vectors: &V,
        doc_count: u32,
        dimension: u32,
        metric: &str,
        documents_json: &[u8],
    ) -> Result<u64, SutraError> {
        let path = path.as_ref();

        let count_usize = doc_count as usize;
        let dim_usize = dimension as usize;
        let _total_elems = count_usize
            .checked_mul(dim_usize)
            .ok_or_else(|| SutraError::InvalidHeader("Vector count * dimension overflows usize".into()))?;
        let row_byte_len = dim_usize
            .checked_mul(4)
            .ok_or_else(|| SutraError::InvalidHeader("Vector row byte length overflows usize".into()))?;
        let docs_len = u64::try_from(documents_json.len())
            .map_err(|_| SutraError::InvalidHeader("documents_json length overflows u64".into()))?;
        if vectors.vec_len() != count_usize {
            return Err(SutraError::DimensionMismatch {
                expected: count_usize,
                got: vectors.vec_len(),
            });
        }

        let mut hasher = Hasher::new();
        for i in 0..count_usize {
            let row = vectors.vec_slice(i);
            if row.len() != dim_usize {
                return Err(SutraError::DimensionMismatch {
                    expected: dim_usize,
                    got: row.len(),
                });
            }
            #[cfg(target_endian = "little")]
            {
                // SAFETY: `row.len() == dim_usize`, so `row` covers `row_byte_len` contiguous bytes.
                let row_bytes = unsafe {
                    std::slice::from_raw_parts(row.as_ptr() as *const u8, row_byte_len)
                };
                hasher.update(row_bytes);
            }
            #[cfg(not(target_endian = "little"))]
            for &v in row {
                hasher.update(&v.to_le_bytes());
            }
        }
        hasher.update(documents_json);
        let crc = hasher.finalize();

        let header = SutraHeader::new(
            doc_count,
            dimension,
            metric,
            docs_len,
            crc,
            0, // Float32
        );

        atomic_write_with(path, 256 * 1024, |writer| {
            writer.write_all(&header.to_bytes())?;
            for i in 0..count_usize {
                let row = vectors.vec_slice(i);
                if row.len() != dim_usize {
                    return Err(SutraError::DimensionMismatch {
                        expected: dim_usize,
                        got: row.len(),
                    });
                }
                #[cfg(target_endian = "little")]
                {
                    // SAFETY: `row.len() == dim_usize`, so `row` covers `row_byte_len` contiguous bytes.
                    let row_bytes = unsafe {
                        std::slice::from_raw_parts(row.as_ptr() as *const u8, row_byte_len)
                    };
                    writer.write_all(row_bytes)?;
                }
                #[cfg(not(target_endian = "little"))]
                for &v in row {
                    writer.write_all(&v.to_le_bytes())?;
                }
            }
            writer.write_all(documents_json)?;
            Ok(())
        })?;

        Ok(std::fs::metadata(path)?.len())
    }

    pub fn write_sq8<P: AsRef<Path>>(
        path: P,
        vectors: &[u8],
        doc_count: u32,
        dimension: u32,
        metric: &str,
        documents_json: &[u8],
    ) -> Result<u64, SutraError> {
        let path = path.as_ref();

        let expected = (doc_count as usize)
            .checked_mul(dimension as usize)
            .ok_or_else(|| SutraError::InvalidHeader("Vector count * dimension overflows usize".into()))?;
        if vectors.len() != expected {
            return Err(SutraError::DimensionMismatch {
                expected,
                got: vectors.len(),
            });
        }
        let docs_len = u64::try_from(documents_json.len())
            .map_err(|_| SutraError::InvalidHeader("documents_json length overflows u64".into()))?;

        let mut hasher = Hasher::new();
        hasher.update(vectors);
        hasher.update(documents_json);
        let crc = hasher.finalize();

        let header = SutraHeader::new(
            doc_count,
            dimension,
            metric,
            docs_len,
            crc,
            1, // SQ8
        );

        atomic_write_with(path, 256 * 1024, |writer| {
            writer.write_all(&header.to_bytes())?;
            writer.write_all(vectors)?;
            writer.write_all(documents_json)?;
            Ok(())
        })?;

        Ok(std::fs::metadata(path)?.len())
    }

    pub fn write_sq8_v4<P: AsRef<Path>>(
        path: P,
        sq8_params: &[(f32, f32)],
        vectors: &[u8],
        doc_count: u32,
        dimension: u32,
        metric: &str,
        documents_json: &[u8],
    ) -> Result<u64, SutraError> {
        let path = path.as_ref();

        let count_usize = doc_count as usize;
        if sq8_params.len() != count_usize {
            return Err(SutraError::DimensionMismatch {
                expected: count_usize,
                got: sq8_params.len(),
            });
        }

        let expected_vec_bytes = count_usize
            .checked_mul(dimension as usize)
            .ok_or_else(|| SutraError::InvalidHeader("Vector count * dimension overflows usize".into()))?;
        if vectors.len() != expected_vec_bytes {
            return Err(SutraError::DimensionMismatch {
                expected: expected_vec_bytes,
                got: vectors.len(),
            });
        }

        let _params_byte_len = count_usize
            .checked_mul(8)
            .ok_or_else(|| SutraError::InvalidHeader("SQ8 params length overflows usize".into()))?;
        let docs_len = u64::try_from(documents_json.len())
            .map_err(|_| SutraError::InvalidHeader("documents_json length overflows u64".into()))?;

        let mut hasher = Hasher::new();
        for &(min_val, scale) in sq8_params {
            hasher.update(&min_val.to_le_bytes());
            hasher.update(&scale.to_le_bytes());
        }
        hasher.update(vectors);
        hasher.update(documents_json);
        let crc = hasher.finalize();

        let header = SutraHeader::new_v4(
            doc_count,
            dimension,
            metric,
            docs_len,
            crc,
            1, // SQ8
        );

        atomic_write_with(path, 256 * 1024, |writer| {
            writer.write_all(&header.to_bytes())?;
            for &(min_val, scale) in sq8_params {
                writer.write_all(&min_val.to_le_bytes())?;
                writer.write_all(&scale.to_le_bytes())?;
            }
            writer.write_all(vectors)?;
            writer.write_all(documents_json)?;
            Ok(())
        })?;

        Ok(std::fs::metadata(path)?.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::VectorStore;
    use tempfile::tempdir;

    struct BadSecondPassStore;
    impl VectorStore for BadSecondPassStore {
        fn vec_len(&self) -> usize {
            1
        }
        fn vec_slice(&self, _idx: usize) -> &[f32] {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static CALLS: AtomicUsize = AtomicUsize::new(0);
            if CALLS.fetch_add(1, Ordering::SeqCst) == 0 {
                &[1.0, 2.0]
            } else {
                &[1.0] // mutated/shortened in second pass
            }
        }
    }

    #[test]
    fn binary_storage_dot_stem_no_tmp_collision_and_roundtrip() {
        let dir = tempdir().unwrap();
        let sutra_path = dir.path().join("v1.0.sutra");
        let wal_sibling = dir.path().join("v1.0.wal");
        std::fs::write(&wal_sibling, b"wal-bytes").unwrap();

        let vecs = vec![1.0f32, 0.0, 0.0, 1.0];
        let docs = br#"[{"id":"a"},{"id":"b"}]"#;
        let written = BinaryStorage::write_f32(&sutra_path, &vecs, 2, 2, "cosine", docs).unwrap();
        assert!(written > HEADER_SIZE as u64);
        assert!(!has_temp_siblings(&sutra_path));
        assert_eq!(std::fs::read(&wal_sibling).unwrap(), b"wal-bytes");

        let mmap = MmapVectorStorage::open(&sutra_path).unwrap();
        assert_eq!(mmap.doc_count(), 2);
        assert_eq!(mmap.try_get_vector_f32(0).unwrap(), &[1.0, 0.0]);
        assert_eq!(mmap.try_get_vector_f32(1).unwrap(), &[0.0, 1.0]);
    }

    #[test]
    fn binary_storage_cleans_tmp_on_error_and_guards_store() {
        let dir = tempdir().unwrap();
        let bad_path = dir.path().join("bad_store.sutra");
        let store = BadSecondPassStore;
        let res = BinaryStorage::write_f32_from_store(&bad_path, &store, 1, 2, "cosine", b"[]");
        assert!(res.is_err());
        assert!(!bad_path.exists());
        assert!(!has_temp_siblings(&bad_path));

        let sq8_path = dir.path().join("bad_sq8.sutra");
        let sq8_err = BinaryStorage::write_sq8_v4(&sq8_path, &[(0.0, 1.0)], &[1u8, 2], 2, 1, "cosine", b"[]");
        assert!(sq8_err.is_err());
        assert!(!has_temp_siblings(&sq8_path));
    }

    #[test]
    fn temp_path_for_returns_unique_sibling_paths() {
        let p = Path::new("/tmp/MANIFEST.json");
        let t1 = temp_path_for(p);
        let t2 = temp_path_for(p);
        assert_ne!(t1, t2);
        assert!(t1
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n.starts_with("MANIFEST.json.tmp.")));
        assert!(t2
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n.starts_with("MANIFEST.json.tmp.")));
    }
}
