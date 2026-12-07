use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::time::{SystemTime, UNIX_EPOCH};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::SutraError;
use crate::filter::{parse_iso8601_epoch_ms, FilterEngine};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TimeDecayCurve {
    #[default]
    Exponential,
    Linear,
    Gaussian,
}

impl TimeDecayCurve {
    pub fn from_str_opt(s: &str) -> Result<Self, SutraError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "exponential" | "exp" => Ok(Self::Exponential),
            "linear" | "lin" => Ok(Self::Linear),
            "gaussian" | "gauss" => Ok(Self::Gaussian),
            other => Err(SutraError::InvalidQuery(format!(
                "Unsupported time_decay.curve '{}'; expected 'exponential', 'linear', or 'gaussian'",
                other
            ))),
        }
    }
}

fn default_time_decay_weight() -> f64 {
    1.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimeDecayConfig {
    pub field: String,
    pub scale_seconds: f64,
    #[serde(default)]
    pub origin_epoch_s: Option<f64>,
    #[serde(default)]
    pub curve: TimeDecayCurve,
    #[serde(default = "default_time_decay_weight")]
    pub weight: f64,
}

impl TimeDecayConfig {
    pub fn validate(&self) -> Result<(), SutraError> {
        if self.field.trim().is_empty() {
            return Err(SutraError::InvalidQuery(
                "time_decay.field must be a non-empty string".into(),
            ));
        }
        if !self.scale_seconds.is_finite() || self.scale_seconds <= 0.0 {
            return Err(SutraError::InvalidQuery(
                "time_decay.scale_seconds must be a finite number > 0.0".into(),
            ));
        }
        if let Some(orig) = self.origin_epoch_s {
            if !orig.is_finite() {
                return Err(SutraError::InvalidQuery(
                    "time_decay.origin_epoch_s must be finite".into(),
                ));
            }
        }
        if !self.weight.is_finite() || !(0.0..=1.0).contains(&self.weight) {
            return Err(SutraError::InvalidQuery(
                "time_decay.weight must be a finite number between 0.0 and 1.0".into(),
            ));
        }
        Ok(())
    }

    pub fn resolve_origin_epoch_s(&self) -> f64 {
        self.origin_epoch_s.unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs_f64())
                .unwrap_or(0.0)
        })
    }

    pub fn from_json_value(val: &Value) -> Result<Self, SutraError> {
        let obj = val.as_object().ok_or_else(|| {
            SutraError::InvalidQuery("'time_decay' must be a JSON object".into())
        })?;
        let field = obj
            .get("field")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                SutraError::InvalidQuery("'time_decay.field' must be a non-empty string".into())
            })?
            .to_string();
        let scale_seconds = obj
            .get("scale_seconds")
            .or_else(|| obj.get("scaleSeconds"))
            .and_then(|v| if v.is_boolean() { None } else { v.as_f64() })
            .ok_or_else(|| {
                SutraError::InvalidQuery("'time_decay.scale_seconds' must be a positive number".into())
            })?;
        let origin_epoch_s = match obj
            .get("origin_epoch_s")
            .or_else(|| obj.get("originEpochS"))
        {
            Some(v) if !v.is_null() => {
                let o = if v.is_boolean() { None } else { v.as_f64() }.ok_or_else(|| {
                    SutraError::InvalidQuery("'time_decay.origin_epoch_s' must be a number".into())
                })?;
                Some(o)
            }
            _ => None,
        };
        let curve = match obj.get("curve") {
            Some(v) if !v.is_null() => {
                let s = v.as_str().ok_or_else(|| {
                    SutraError::InvalidQuery("'time_decay.curve' must be a string".into())
                })?;
                TimeDecayCurve::from_str_opt(s)?
            }
            _ => TimeDecayCurve::Exponential,
        };
        let weight = match obj.get("weight") {
            Some(v) if !v.is_null() => {
                if v.is_boolean() {
                    None
                } else {
                    v.as_f64()
                }
                .ok_or_else(|| {
                    SutraError::InvalidQuery("'time_decay.weight' must be a number".into())
                })?
            }
            _ => default_time_decay_weight(),
        };
        let cfg = Self {
            field,
            scale_seconds,
            origin_epoch_s,
            curve,
            weight,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn compute_decay(&self, metadata: &Value, origin_epoch_s: f64) -> f64 {
        let Some(doc_epoch_s) = extract_epoch_seconds(metadata, &self.field) else {
            return 0.5;
        };
        let age_s = (origin_epoch_s - doc_epoch_s).max(0.0);
        let u = age_s / self.scale_seconds;
        match self.curve {
            TimeDecayCurve::Exponential => (-u * std::f64::consts::LN_2).exp().clamp(0.0, 1.0),
            TimeDecayCurve::Linear => (1.0 - u).clamp(0.0, 1.0),
            TimeDecayCurve::Gaussian => (-0.5 * u * u).exp().clamp(0.0, 1.0),
        }
    }

    #[inline]
    pub fn blend_score(&self, base_score: f32, metadata: &Value, origin_epoch_s: f64) -> f32 {
        if !base_score.is_finite() {
            return base_score;
        }
        let decay = self.compute_decay(metadata, origin_epoch_s);
        let factor = 1.0 - self.weight + self.weight * decay;
        let blended = (base_score as f64) * factor;
        if blended.is_finite() {
            blended as f32
        } else {
            base_score
        }
    }
}

pub fn extract_epoch_seconds(metadata: &Value, field: &str) -> Option<f64> {
    match FilterEngine::resolve_path(Some(metadata), field)? {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Some(i as f64)
            } else if let Some(u) = n.as_u64() {
                Some(u as f64)
            } else {
                n.as_f64().filter(|f| f.is_finite())
            }
        }
        Value::String(s) => parse_iso8601_epoch_ms(s).map(|ms| (ms as f64) / 1000.0),
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub struct FusedCandidate {
    pub doc_idx: usize,
    pub score: f32,
    pub dense_score: f32,
    pub bm25_score: f32,
    pub sparse_score: f32,
    pub colbert_score: f32,
}

#[inline]
fn sanitize_finite(val: f32) -> f32 {
    if val.is_finite() {
        val
    } else {
        0.0
    }
}

/// Candidate-pruned Reciprocal Rank Fusion (RRF).
/// RRF_Score(d) = w_dense / (k + rank_dense(d)) + w_bm25 / (k + rank_bm25(d))
pub fn reciprocal_rank_fusion(
    dense_scores: &[f32],
    bm25_scores: &[f32],
    top_k: usize,
    k_constant: usize,
    dense_weight: f32,
    bm25_weight: f32,
    mask: Option<&[bool]>,
) -> Vec<FusedCandidate> {
    let n = dense_scores.len();
    if top_k == 0 || n == 0 {
        return Vec::new();
    }

    // Collect valid indices
    let valid_indices: Vec<usize> = match mask {
        Some(m) => (0..n).filter(|&i| i < m.len() && m[i]).collect(),
        None => (0..n).collect(),
    };

    if valid_indices.is_empty() {
        return Vec::new();
    }

    // Candidate bound M = min(top_k * 4, 200).max(top_k)
    let m_bound = (top_k * 4).min(200).max(top_k);

    // 1. Top dense candidates (finite scores only so un-reranked -inf docs are excluded)
    let mut dense_pairs: Vec<(usize, f32)> = valid_indices
        .iter()
        .filter(|&&i| dense_scores[i].is_finite())
        .map(|&i| (i, dense_scores[i]))
        .collect();

    dense_pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    let k_dense = m_bound.min(dense_pairs.len());
    let top_dense = &dense_pairs[..k_dense];

    let mut dense_ranks: HashMap<usize, usize> = HashMap::new();
    for (rank, &(idx, score)) in top_dense.iter().enumerate() {
        if score > 0.0 {
            dense_ranks.insert(idx, rank + 1);
        }
    }
    // If all candidate dense scores are non-positive (e.g. opposing cosine), award rank to all finite candidates
    if dense_ranks.is_empty() && !top_dense.is_empty() {
        for (rank, &(idx, _)) in top_dense.iter().enumerate() {
            dense_ranks.insert(idx, rank + 1);
        }
    }

    // 2. Top BM25 candidates (strictly positive scores)
    let mut bm25_pairs: Vec<(usize, f32)> = valid_indices
        .iter()
        .filter(|&&i| bm25_scores[i].is_finite() && bm25_scores[i] > 0.0)
        .map(|&i| (i, bm25_scores[i]))
        .collect();

    bm25_pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    let k_bm25 = m_bound.min(bm25_pairs.len());
    let top_bm25 = &bm25_pairs[..k_bm25];

    let mut bm25_ranks: HashMap<usize, usize> = HashMap::new();
    for (rank, &(idx, _)) in top_bm25.iter().enumerate() {
        bm25_ranks.insert(idx, rank + 1);
    }

    // 3. Candidate union (O(n) HashSet deduplication)
    let mut union_set = Vec::with_capacity(top_dense.len() + top_bm25.len());
    let mut seen = HashSet::with_capacity(top_dense.len() + top_bm25.len());
    for &(idx, _) in top_dense {
        if seen.insert(idx) {
            union_set.push(idx);
        }
    }
    for &(idx, _) in top_bm25 {
        if seen.insert(idx) {
            union_set.push(idx);
        }
    }

    // 4. Compute RRF scores over union
    let mut candidates = Vec::with_capacity(union_set.len());
    let k_const = k_constant as f32;

    for &doc_idx in &union_set {
        let mut score = 0.0f32;
        if let Some(&r) = dense_ranks.get(&doc_idx) {
            score += dense_weight / (k_const + r as f32);
        }
        if let Some(&r) = bm25_ranks.get(&doc_idx) {
            score += bm25_weight / (k_const + r as f32);
        }

        candidates.push(FusedCandidate {
            doc_idx,
            score,
            dense_score: sanitize_finite(dense_scores[doc_idx]),
            bm25_score: sanitize_finite(bm25_scores[doc_idx]),
            sparse_score: 0.0,
            colbert_score: 0.0,
        });
    }

    // 5. Deterministic tie-breaking sort (score desc, dense_score desc, bm25_score desc)
    candidates.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| b.dense_score.partial_cmp(&a.dense_score).unwrap_or(Ordering::Equal))
            .then_with(|| b.bm25_score.partial_cmp(&a.bm25_score).unwrap_or(Ordering::Equal))
    });

    candidates.truncate(top_k);
    candidates
}

/// Convex linear combination: score = alpha * norm(dense) + (1 - alpha) * norm(bm25)
pub fn linear_score_fusion(
    dense_scores: &[f32],
    bm25_scores: &[f32],
    alpha: f32,
    top_k: usize,
    mask: Option<&[bool]>,
) -> Vec<FusedCandidate> {
    let n = dense_scores.len();
    if top_k == 0 || n == 0 {
        return Vec::new();
    }

    let valid_indices: Vec<usize> = match mask {
        Some(m) => (0..n).filter(|&i| i < m.len() && m[i]).collect(),
        None => (0..n).collect(),
    };

    if valid_indices.is_empty() {
        return Vec::new();
    }

    let mut d_min = f32::INFINITY;
    let mut d_max = f32::NEG_INFINITY;
    let mut b_min = f32::INFINITY;
    let mut b_max = f32::NEG_INFINITY;

    for &i in &valid_indices {
        let d = dense_scores[i];
        if d.is_finite() {
            if d < d_min {
                d_min = d;
            }
            if d > d_max {
                d_max = d;
            }
        }
        let b = bm25_scores[i];
        if b.is_finite() {
            if b < b_min {
                b_min = b;
            }
            if b > b_max {
                b_max = b;
            }
        }
    }

    let d_range = if d_max > d_min { (d_max - d_min).max(1e-12) } else { 1.0 };
    let b_range = if b_max > b_min { (b_max - b_min).max(1e-12) } else { 1.0 };

    let mut scored: Vec<FusedCandidate> = valid_indices
        .iter()
        .map(|&i| {
            let d = dense_scores[i];
            let d_norm = if !d.is_finite() {
                0.0
            } else if d_max > d_min {
                (d - d_min) / d_range
            } else if d_min.is_finite() {
                1.0
            } else {
                0.0
            };

            let b = bm25_scores[i];
            let b_norm = if !b.is_finite() {
                0.0
            } else if b_max > b_min {
                (b - b_min) / b_range
            } else {
                0.0
            };

            let score = alpha * d_norm + (1.0 - alpha) * b_norm;
            FusedCandidate {
                doc_idx: i,
                score,
                dense_score: sanitize_finite(d),
                bm25_score: sanitize_finite(b),
                sparse_score: 0.0,
                colbert_score: 0.0,
            }
        })
        .collect();

    scored.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(Ordering::Equal));
    scored.truncate(top_k);
    scored
}

/// Tri-modal Reciprocal Rank Fusion (RRF) across Dense + BM25 + Neural Sparse vectors.
#[allow(clippy::too_many_arguments)]
pub fn tri_modal_reciprocal_rank_fusion(
    dense_scores: &[f32],
    bm25_scores: &[f32],
    sparse_scores: &[f32],
    top_k: usize,
    k_constant: usize,
    dense_weight: f32,
    bm25_weight: f32,
    sparse_weight: f32,
    mask: Option<&[bool]>,
) -> Vec<FusedCandidate> {
    let n = dense_scores.len();
    if top_k == 0 || n == 0 {
        return Vec::new();
    }

    let valid_indices: Vec<usize> = match mask {
        Some(m) => (0..n).filter(|&i| i < m.len() && m[i]).collect(),
        None => (0..n).collect(),
    };

    if valid_indices.is_empty() {
        return Vec::new();
    }

    let m_bound = (top_k * 4).min(200).max(top_k);

    // 1. Dense ranks (finite scores only)
    let mut dense_pairs: Vec<(usize, f32)> = valid_indices
        .iter()
        .filter(|&&i| dense_scores[i].is_finite())
        .map(|&i| (i, dense_scores[i]))
        .collect();
    dense_pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    let k_dense = m_bound.min(dense_pairs.len());
    let top_dense = &dense_pairs[..k_dense];

    let mut dense_ranks: HashMap<usize, usize> = HashMap::new();
    for (rank, &(idx, score)) in top_dense.iter().enumerate() {
        if score > 0.0 {
            dense_ranks.insert(idx, rank + 1);
        }
    }
    if dense_ranks.is_empty() && !top_dense.is_empty() {
        for (rank, &(idx, _)) in top_dense.iter().enumerate() {
            dense_ranks.insert(idx, rank + 1);
        }
    }

    // 2. BM25 ranks
    let mut bm25_pairs: Vec<(usize, f32)> = valid_indices
        .iter()
        .filter(|&&i| bm25_scores[i].is_finite() && bm25_scores[i] > 0.0)
        .map(|&i| (i, bm25_scores[i]))
        .collect();
    bm25_pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    let k_bm25 = m_bound.min(bm25_pairs.len());
    let top_bm25 = &bm25_pairs[..k_bm25];

    let mut bm25_ranks: HashMap<usize, usize> = HashMap::new();
    for (rank, &(idx, _)) in top_bm25.iter().enumerate() {
        bm25_ranks.insert(idx, rank + 1);
    }

    // 3. Sparse ranks
    let mut sparse_pairs: Vec<(usize, f32)> = valid_indices
        .iter()
        .filter(|&&i| sparse_scores[i].is_finite() && sparse_scores[i] > 0.0)
        .map(|&i| (i, sparse_scores[i]))
        .collect();
    sparse_pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    let k_sparse = m_bound.min(sparse_pairs.len());
    let top_sparse = &sparse_pairs[..k_sparse];

    let mut sparse_ranks: HashMap<usize, usize> = HashMap::new();
    for (rank, &(idx, _)) in top_sparse.iter().enumerate() {
        sparse_ranks.insert(idx, rank + 1);
    }

    // 4. Candidate union (O(n) HashSet deduplication)
    let cap = top_dense.len() + top_bm25.len() + top_sparse.len();
    let mut union_set = Vec::with_capacity(cap);
    let mut seen = HashSet::with_capacity(cap);
    for &(idx, _) in top_dense {
        if seen.insert(idx) {
            union_set.push(idx);
        }
    }
    for &(idx, _) in top_bm25 {
        if seen.insert(idx) {
            union_set.push(idx);
        }
    }
    for &(idx, _) in top_sparse {
        if seen.insert(idx) {
            union_set.push(idx);
        }
    }

    // 5. Compute Tri-Modal RRF
    let mut candidates = Vec::with_capacity(union_set.len());
    let k_const = k_constant as f32;

    for &doc_idx in &union_set {
        let mut score = 0.0f32;
        if let Some(&r) = dense_ranks.get(&doc_idx) {
            score += dense_weight / (k_const + r as f32);
        }
        if let Some(&r) = bm25_ranks.get(&doc_idx) {
            score += bm25_weight / (k_const + r as f32);
        }
        if let Some(&r) = sparse_ranks.get(&doc_idx) {
            score += sparse_weight / (k_const + r as f32);
        }

        candidates.push(FusedCandidate {
            doc_idx,
            score,
            dense_score: sanitize_finite(dense_scores[doc_idx]),
            bm25_score: sanitize_finite(bm25_scores[doc_idx]),
            sparse_score: sanitize_finite(sparse_scores[doc_idx]),
            colbert_score: 0.0,
        });
    }

    candidates.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| b.dense_score.partial_cmp(&a.dense_score).unwrap_or(Ordering::Equal))
    });

    candidates.truncate(top_k);
    candidates
}

/// Quad-modal Reciprocal Rank Fusion (RRF) across Dense + BM25 + Neural Sparse + ColBERT MaxSim.
#[allow(clippy::too_many_arguments)]
pub fn quad_modal_reciprocal_rank_fusion(
    dense_scores: &[f32],
    bm25_scores: &[f32],
    sparse_scores: &[f32],
    colbert_scores: &[f32],
    top_k: usize,
    k_constant: usize,
    dense_weight: f32,
    bm25_weight: f32,
    sparse_weight: f32,
    colbert_weight: f32,
    mask: Option<&[bool]>,
) -> Vec<FusedCandidate> {
    let n = dense_scores.len();
    if top_k == 0 || n == 0 {
        return Vec::new();
    }

    let valid_indices: Vec<usize> = match mask {
        Some(m) => (0..n).filter(|&i| i < m.len() && m[i]).collect(),
        None => (0..n).collect(),
    };

    if valid_indices.is_empty() {
        return Vec::new();
    }

    let m_bound = (top_k * 4).min(200).max(top_k);

    // 1. Dense ranks (finite scores only)
    let mut dense_pairs: Vec<(usize, f32)> = valid_indices
        .iter()
        .filter(|&&i| dense_scores[i].is_finite())
        .map(|&i| (i, dense_scores[i]))
        .collect();
    dense_pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    let k_dense = m_bound.min(dense_pairs.len());
    let top_dense = &dense_pairs[..k_dense];

    let mut dense_ranks: HashMap<usize, usize> = HashMap::new();
    for (rank, &(idx, score)) in top_dense.iter().enumerate() {
        if score > 0.0 {
            dense_ranks.insert(idx, rank + 1);
        }
    }
    if dense_ranks.is_empty() && !top_dense.is_empty() {
        for (rank, &(idx, _)) in top_dense.iter().enumerate() {
            dense_ranks.insert(idx, rank + 1);
        }
    }

    // 2. BM25 ranks
    let mut bm25_pairs: Vec<(usize, f32)> = valid_indices
        .iter()
        .filter(|&&i| bm25_scores[i].is_finite() && bm25_scores[i] > 0.0)
        .map(|&i| (i, bm25_scores[i]))
        .collect();
    bm25_pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    let k_bm25 = m_bound.min(bm25_pairs.len());
    let top_bm25 = &bm25_pairs[..k_bm25];

    let mut bm25_ranks: HashMap<usize, usize> = HashMap::new();
    for (rank, &(idx, _)) in top_bm25.iter().enumerate() {
        bm25_ranks.insert(idx, rank + 1);
    }

    // 3. Sparse ranks
    let mut sparse_pairs: Vec<(usize, f32)> = valid_indices
        .iter()
        .filter(|&&i| sparse_scores[i].is_finite() && sparse_scores[i] > 0.0)
        .map(|&i| (i, sparse_scores[i]))
        .collect();
    sparse_pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    let k_sparse = m_bound.min(sparse_pairs.len());
    let top_sparse = &sparse_pairs[..k_sparse];

    let mut sparse_ranks: HashMap<usize, usize> = HashMap::new();
    for (rank, &(idx, _)) in top_sparse.iter().enumerate() {
        sparse_ranks.insert(idx, rank + 1);
    }

    // 4. ColBERT MaxSim ranks
    let mut colbert_pairs: Vec<(usize, f32)> = valid_indices
        .iter()
        .filter(|&&i| colbert_scores[i].is_finite() && colbert_scores[i] > 0.0)
        .map(|&i| (i, colbert_scores[i]))
        .collect();
    colbert_pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    let k_colbert = m_bound.min(colbert_pairs.len());
    let top_colbert = &colbert_pairs[..k_colbert];

    let mut colbert_ranks: HashMap<usize, usize> = HashMap::new();
    for (rank, &(idx, _)) in top_colbert.iter().enumerate() {
        colbert_ranks.insert(idx, rank + 1);
    }

    // 5. Candidate union (O(n) HashSet deduplication)
    let cap = top_dense.len() + top_bm25.len() + top_sparse.len() + top_colbert.len();
    let mut union_set = Vec::with_capacity(cap);
    let mut seen = HashSet::with_capacity(cap);
    for &(idx, _) in top_dense {
        if seen.insert(idx) {
            union_set.push(idx);
        }
    }
    for &(idx, _) in top_bm25 {
        if seen.insert(idx) {
            union_set.push(idx);
        }
    }
    for &(idx, _) in top_sparse {
        if seen.insert(idx) {
            union_set.push(idx);
        }
    }
    for &(idx, _) in top_colbert {
        if seen.insert(idx) {
            union_set.push(idx);
        }
    }

    // 6. Compute Quad-Modal RRF
    let mut candidates = Vec::with_capacity(union_set.len());
    let k_const = k_constant as f32;

    for &doc_idx in &union_set {
        let mut score = 0.0f32;
        if let Some(&r) = dense_ranks.get(&doc_idx) {
            score += dense_weight / (k_const + r as f32);
        }
        if let Some(&r) = bm25_ranks.get(&doc_idx) {
            score += bm25_weight / (k_const + r as f32);
        }
        if let Some(&r) = sparse_ranks.get(&doc_idx) {
            score += sparse_weight / (k_const + r as f32);
        }
        if let Some(&r) = colbert_ranks.get(&doc_idx) {
            score += colbert_weight / (k_const + r as f32);
        }

        candidates.push(FusedCandidate {
            doc_idx,
            score,
            dense_score: sanitize_finite(dense_scores[doc_idx]),
            bm25_score: sanitize_finite(bm25_scores[doc_idx]),
            sparse_score: sanitize_finite(sparse_scores[doc_idx]),
            colbert_score: sanitize_finite(colbert_scores[doc_idx]),
        });
    }

    candidates.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| b.colbert_score.partial_cmp(&a.colbert_score).unwrap_or(Ordering::Equal))
            .then_with(|| b.dense_score.partial_cmp(&a.dense_score).unwrap_or(Ordering::Equal))
    });

    candidates.truncate(top_k);
    candidates
}
