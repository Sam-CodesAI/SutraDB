use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use crate::collection::NativeCollection;
use crate::distance::Metric;

pub const QUERY_DURATION_BUCKETS: [f64; 10] = [
    0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.5,
];
pub const MAX_TENANT_QUERY_KEYS: usize = 1024;
pub const OVERFLOW_TENANT_KEY: &str = "_other";

#[derive(Debug, Clone)]
struct QueryHistogram {
    buckets: [u64; 10],
    count: u64,
    sum: f64,
}

impl Default for QueryHistogram {
    fn default() -> Self {
        Self {
            buckets: [0; 10],
            count: 0,
            sum: 0.0,
        }
    }
}

impl QueryHistogram {
    fn observe(&mut self, secs: f64) {
        self.count += 1;
        self.sum += secs;
        for (idx, &bound) in QUERY_DURATION_BUCKETS.iter().enumerate() {
            if secs <= bound {
                self.buckets[idx] += 1;
            }
        }
    }
}

pub struct CollectionMetricSnapshot {
    pub name: String,
    pub documents: u64,
    pub memory_bytes: u64,
    pub vector_memory_bytes: u64,
    pub wal_pending_records: u64,
    pub r2_synced_lsn: u64,
    pub r2_last_sync_ts: u64,
}

#[derive(Default)]
pub struct MetricsRegistry {
    ingest_documents_total: AtomicU64,
    errors_total: AtomicU64,
    query_histograms: Mutex<HashMap<(String, &'static str), QueryHistogram>>,
    tenant_queries: Mutex<HashMap<String, u64>>,
}

impl MetricsRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_query(&self, collection: &str, mode: &'static str, duration_secs: f64) {
        self.record_query_for_tenant(collection, mode, duration_secs, None);
    }

    pub fn record_query_for_tenant(
        &self,
        collection: &str,
        mode: &'static str,
        duration_secs: f64,
        tenant: Option<&str>,
    ) {
        if !duration_secs.is_finite() {
            return;
        }
        if let Ok(mut guard) = self.query_histograms.lock() {
            let entry = guard
                .entry((collection.to_string(), mode))
                .or_default();
            entry.observe(duration_secs.max(0.0));
        }
        if let Ok(mut tguard) = self.tenant_queries.lock() {
            let raw_key = tenant.filter(|s| !s.is_empty()).unwrap_or("_default");
            if let Some(cnt) = tguard.get_mut(raw_key) {
                *cnt += 1;
            } else if tguard.len() < MAX_TENANT_QUERY_KEYS {
                tguard.insert(raw_key.to_string(), 1);
            } else {
                *tguard
                    .entry(OVERFLOW_TENANT_KEY.to_string())
                    .or_insert(0) += 1;
            }
        }
    }

    /// Prunes stale histogram entries when a collection is evicted or dropped.
    pub fn prune_collection(&self, collection: &str) {
        if let Ok(mut guard) = self.query_histograms.lock() {
            guard.retain(|(col, _), _| col != collection);
        }
    }

    /// Returns snapshot query counts keyed by `tenant_namespace` (`"_default"` for unscoped queries).
    pub fn tenant_query_totals(&self) -> HashMap<String, u64> {
        self.tenant_queries
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub fn record_ingest(&self, docs_count: u64) {
        self.ingest_documents_total
            .fetch_add(docs_count, Ordering::Relaxed);
    }

    pub fn record_error(&self) {
        self.errors_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn render_prometheus(&self, snapshots: &[CollectionMetricSnapshot]) -> String {
        self.render_prometheus_filtered(snapshots, |_| true)
    }

    pub fn render_prometheus_filtered<F>(
        &self,
        snapshots: &[CollectionMetricSnapshot],
        allow_collection: F,
    ) -> String
    where
        F: Fn(&str) -> bool,
    {
        self.render_prometheus_scoped(snapshots, allow_collection, true)
    }

    pub fn render_prometheus_scoped<F>(
        &self,
        snapshots: &[CollectionMetricSnapshot],
        allow_collection: F,
        include_global_counters: bool,
    ) -> String
    where
        F: Fn(&str) -> bool,
    {
        let mut out = String::with_capacity(2048);

        let _ = writeln!(out, "# HELP sutradb_collections_total Total number of collections");
        let _ = writeln!(out, "# TYPE sutradb_collections_total gauge");
        let _ = writeln!(out, "sutradb_collections_total {}", snapshots.len());

        let _ = writeln!(
            out,
            "# HELP sutradb_collection_documents Active documents stored per collection"
        );
        let _ = writeln!(out, "# TYPE sutradb_collection_documents gauge");
        for snap in snapshots {
            let safe = escape_label(&snap.name);
            let _ = writeln!(
                out,
                "sutradb_collection_documents{{collection=\"{}\"}} {}",
                safe, snap.documents
            );
        }

        let _ = writeln!(
            out,
            "# HELP sutradb_documents_count Active documents stored per collection"
        );
        let _ = writeln!(out, "# TYPE sutradb_documents_count gauge");
        for snap in snapshots {
            let safe = escape_label(&snap.name);
            let _ = writeln!(
                out,
                "sutradb_documents_count{{collection=\"{}\"}} {}",
                safe, snap.documents
            );
        }

        let _ = writeln!(
            out,
            "# HELP sutradb_collection_memory_bytes Estimated vector and index memory usage in bytes per collection"
        );
        let _ = writeln!(out, "# TYPE sutradb_collection_memory_bytes gauge");
        for snap in snapshots {
            let safe = escape_label(&snap.name);
            let _ = writeln!(
                out,
                "sutradb_collection_memory_bytes{{collection=\"{}\"}} {}",
                safe, snap.memory_bytes
            );
        }

        let _ = writeln!(
            out,
            "# HELP sutradb_vector_memory_bytes Estimated vector memory usage in bytes per collection"
        );
        let _ = writeln!(out, "# TYPE sutradb_vector_memory_bytes gauge");
        for snap in snapshots {
            let safe = escape_label(&snap.name);
            let _ = writeln!(
                out,
                "sutradb_vector_memory_bytes{{collection=\"{}\"}} {}",
                safe, snap.vector_memory_bytes
            );
        }

        let _ = writeln!(
            out,
            "# HELP sutradb_wal_pending_records Uncompacted Write-Ahead Log records per collection"
        );
        let _ = writeln!(out, "# TYPE sutradb_wal_pending_records gauge");
        for snap in snapshots {
            let safe = escape_label(&snap.name);
            let _ = writeln!(
                out,
                "sutradb_wal_pending_records{{collection=\"{}\"}} {}",
                safe, snap.wal_pending_records
            );
        }

        let _ = writeln!(
            out,
            "# HELP sutradb_r2_synced_lsn Highest LSN acknowledged by R2 object storage per collection"
        );
        let _ = writeln!(out, "# TYPE sutradb_r2_synced_lsn gauge");
        for snap in snapshots {
            let safe = escape_label(&snap.name);
            let _ = writeln!(
                out,
                "sutradb_r2_synced_lsn{{collection=\"{}\"}} {}",
                safe, snap.r2_synced_lsn
            );
        }

        let _ = writeln!(
            out,
            "# HELP sutradb_r2_last_sync_ts Unix epoch timestamp seconds of the latest R2 sync per collection"
        );
        let _ = writeln!(out, "# TYPE sutradb_r2_last_sync_ts gauge");
        for snap in snapshots {
            let safe = escape_label(&snap.name);
            let _ = writeln!(
                out,
                "sutradb_r2_last_sync_ts{{collection=\"{}\"}} {}",
                safe, snap.r2_last_sync_ts
            );
        }

        if include_global_counters {
            let _ = writeln!(
                out,
                "# HELP sutradb_ingest_documents_total Total documents ingested into SutraDB"
            );
            let _ = writeln!(out, "# TYPE sutradb_ingest_documents_total counter");
            let _ = writeln!(
                out,
                "sutradb_ingest_documents_total {}",
                self.ingest_documents_total.load(Ordering::Relaxed)
            );

            let _ = writeln!(
                out,
                "# HELP sutradb_errors_total Total failed gRPC and HTTP operations"
            );
            let _ = writeln!(out, "# TYPE sutradb_errors_total counter");
            let _ = writeln!(
                out,
                "sutradb_errors_total {}",
                self.errors_total.load(Ordering::Relaxed)
            );
        }

        let _ = writeln!(
            out,
            "# HELP sutradb_query_duration_seconds Query execution latency in seconds"
        );
        let _ = writeln!(out, "# TYPE sutradb_query_duration_seconds histogram");
        if let Ok(guard) = self.query_histograms.lock() {
            let mut entries: Vec<(&(String, &'static str), &QueryHistogram)> =
                guard.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            for ((col, mode), hist) in entries {
                if !allow_collection(col) {
                    continue;
                }
                let safe_col = escape_label(col);
                for (idx, &bound) in QUERY_DURATION_BUCKETS.iter().enumerate() {
                    let _ = writeln!(
                        out,
                        "sutradb_query_duration_seconds_bucket{{collection=\"{}\",mode=\"{}\",le=\"{}\"}} {}",
                        safe_col, mode, bound, hist.buckets[idx]
                    );
                }
                let _ = writeln!(
                    out,
                    "sutradb_query_duration_seconds_bucket{{collection=\"{}\",mode=\"{}\",le=\"+Inf\"}} {}",
                    safe_col, mode, hist.count
                );
                let _ = writeln!(
                    out,
                    "sutradb_query_duration_seconds_sum{{collection=\"{}\",mode=\"{}\"}} {:.9}",
                    safe_col, mode, hist.sum
                );
                let _ = writeln!(
                    out,
                    "sutradb_query_duration_seconds_count{{collection=\"{}\",mode=\"{}\"}} {}",
                    safe_col, mode, hist.count
                );
            }
        }

        out
    }
}

#[inline]
fn escape_label(val: &str) -> String {
    val.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
}

/// Classifies the effective execution mode for Prometheus query latency histograms.
pub(crate) fn classify_query_mode(
    col: &NativeCollection,
    has_vector: bool,
    has_text: bool,
    has_sparse: bool,
    has_colbert: bool,
    hybrid: bool,
    use_ann: bool,
) -> &'static str {
    let signal_count =
        (has_vector as u8) + (has_text as u8) + (has_sparse as u8) + (has_colbert as u8);
    if !has_vector && has_text && !has_sparse && !has_colbert {
        return "bm25";
    }
    if signal_count >= 2 && hybrid {
        return "hybrid";
    }
    if has_vector {
        if use_ann
            && !col.dirty_index
            && col.hnsw.as_ref().is_some_and(|h| {
                !col.vectors_evicted
                    || h.quantization != crate::index::hnsw::HnswQuantization::Fp32
            })
        {
            return "hnsw";
        }
        if col.use_pq {
            return "pq";
        }
        if col.use_bq && col.metric != Metric::Euclidean {
            return "bq";
        }
        if col.use_sq8 {
            return "sq8";
        }
        return "flat";
    }
    "hybrid"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tenant_queries_cardinality_is_bounded_with_overflow_bucket() {
        let metrics = MetricsRegistry::new();
        for i in 0..MAX_TENANT_QUERY_KEYS {
            metrics.record_query_for_tenant("col", "bm25", 0.001, Some(&format!("t_{}", i)));
        }
        // Repeat an existing key — must increment in place, not spill into _other.
        metrics.record_query_for_tenant("col", "bm25", 0.001, Some("t_0"));
        // New keys past cap must spill into OVERFLOW_TENANT_KEY.
        metrics.record_query_for_tenant("col", "bm25", 0.001, Some("overflow_1"));
        metrics.record_query_for_tenant("col", "bm25", 0.001, Some("overflow_2"));

        let totals = metrics.tenant_query_totals();
        assert_eq!(totals.len(), MAX_TENANT_QUERY_KEYS + 1);
        assert_eq!(totals.get("t_0").copied(), Some(2));
        assert_eq!(totals.get(OVERFLOW_TENANT_KEY).copied(), Some(2));
        assert!(!totals.contains_key("overflow_1"));
        assert!(!totals.contains_key("overflow_2"));
    }
}
