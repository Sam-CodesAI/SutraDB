use std::path::PathBuf;
use tempfile::tempdir;
use serde_json::json;

use _sutradb::collection::{NativeCollection, NativeDocument};
use _sutradb::distance::simd::{dot_product, compute_vector_score, normalize_copy};
use _sutradb::distance::sq8::SQ8Vector;
use _sutradb::distance::Metric;
use _sutradb::bm25::BM25Index;
use _sutradb::filter::FilterEngine;
use _sutradb::fusion::reciprocal_rank_fusion;
use _sutradb::index::hnsw::{HNSWConfig, HNSWIndex};
use _sutradb::storage::{WalRecord, WriteAheadLog};

#[test]
fn test_simd_distance_correctness() {
    let a = vec![1.0, 2.0, 3.0, 4.0];
    let b = vec![2.0, 3.0, 4.0, 5.0];
    let dot = dot_product(&a, &b);
    assert_eq!(dot, 40.0);

    let cos = compute_vector_score(&a, &b, Metric::Cosine, false).unwrap();
    let norm_a = (1.0f32 + 4.0 + 9.0 + 16.0).sqrt();
    let norm_b = (4.0f32 + 9.0 + 16.0 + 25.0).sqrt();
    let expected_cos = 40.0 / (norm_a * norm_b);
    assert!((cos - expected_cos).abs() < 1e-5);

    let euc_sim = compute_vector_score(&a, &b, Metric::Euclidean, false).unwrap();
    // distance is sqrt(1+1+1+1) = 2.0. sim = 1 / (1 + 2.0) = 1/3
    assert!((euc_sim - (1.0 / 3.0)).abs() < 1e-5);
}

#[test]
fn test_sq8_quantization_and_asymmetric_scoring() {
    let v = vec![0.1, 0.5, 0.9, -0.4, 0.2];
    let sq = SQ8Vector::quantize(&v);
    assert_eq!(sq.data.len(), v.len());
    let deq = sq.dequantize();
    for i in 0..v.len() {
        assert!((v[i] - deq[i]).abs() < 0.02);
    }

    let q = vec![0.2, 0.4, 0.8, -0.3, 0.1];
    let q_sum: f32 = q.iter().sum();
    let asym_dot = sq.asymmetric_dot_product(&q, q_sum);
    let true_dot = dot_product(&q, &v);
    assert!((asym_dot - true_dot).abs() < 0.05);
}

#[test]
fn test_hnsw_indexing_and_recall() {
    let mut index = HNSWIndex::new(HNSWConfig {
        m: 16,
        m0: 32,
        ef_construction: 64,
        ef_search: 32,
        ml: 1.0 / (16.0f64).ln(),
        seed: 42,
    });

    let mut vectors = Vec::new();
    let n = 200;
    let dim = 16;
    for i in 0..n {
        let mut v = Vec::with_capacity(dim);
        for d in 0..dim {
            v.push(((i * 7 + d * 13) % 100) as f32 / 100.0);
        }
        let norm_v = normalize_copy(&v);
        vectors.push(norm_v);
    }

    for (i, v) in vectors.iter().enumerate() {
        index.insert(i as u32, v, &vectors, Metric::Cosine, true).unwrap();
    }

    // Query with first vector
    let q = &vectors[0];
    let results = index.search(q, &vectors, 5, 32, Metric::Cosine, true, None).unwrap();
    assert!(!results.is_empty());
    // The query vector itself should be the #1 result with score ~ 1.0
    assert_eq!(results[0].0, 0);
    assert!((results[0].1 - 1.0).abs() < 1e-4);
}

#[test]
fn test_bm25_lexical_scoring() {
    let mut bm25 = BM25Index::default();
    let corpus = vec![
        "Deploying microservices to Kubernetes clusters".to_string(),
        "PostgreSQL connection pooling and pgbouncer tuning".to_string(),
        "Machine learning vector search and ANN algorithms".to_string(),
    ];
    bm25.add_documents(&corpus);
    let scores = bm25.score_query("Kubernetes microservices", None);
    assert!(scores[0] > scores[1]);
    assert!(scores[0] > scores[2]);
}

#[test]
fn test_filter_engine_ast() {
    let meta = json!({
        "tier": "enterprise",
        "priority": 1,
        "tags": ["cloud", "devops", "ai"],
        "user": {
            "profile": {
                "city": "Seattle",
                "score": 98.5
            }
        }
    });

    let filter_pass = json!({
        "tier": "enterprise",
        "priority": {"$lte": 2},
        "tags": {"$contains": "cloud"},
        "user.profile.city": "Seattle",
        "user.profile.score": {"$gt": 90.0},
        "tags": {"$all": ["cloud", "ai"]},
        "tags": {"$size": 3}
    });
    assert!(FilterEngine::evaluate(Some(&meta), Some(&filter_pass)));

    let filter_fail = json!({
        "user.profile.city": "New York"
    });
    assert!(!FilterEngine::evaluate(Some(&meta), Some(&filter_fail)));
}

#[test]
fn test_reciprocal_rank_fusion() {
    let dense_scores = vec![0.9, 0.4, 0.8, 0.1];
    let bm25_scores = vec![0.0, 5.0, 2.0, 0.0];

    let fused = reciprocal_rank_fusion(&dense_scores, &bm25_scores, 2, 60, 1.0, 1.0, None);
    assert_eq!(fused.len(), 2);
    // Doc 2 has strong dense (0.8) and non-zero BM25 (2.0)
    assert!(fused[0].doc_idx == 0 || fused[0].doc_idx == 2 || fused[0].doc_idx == 1);
}

#[test]
fn test_storage_and_wal_crash_recovery() {
    let dir = tempdir().unwrap();
    let wal_path = dir.path().join("test.wal");

    let mut wal = WriteAheadLog::open(&wal_path).unwrap();
    let rec1 = WalRecord {
        op: "insert".to_string(),
        docs: vec![json!({"id": "d1", "text": "First doc"})],
        ids: Vec::new(),
    };
    let rec2 = WalRecord {
        op: "insert".to_string(),
        docs: vec![json!({"id": "d2", "text": "Second doc"})],
        ids: Vec::new(),
    };

    wal.append(&rec1).unwrap();
    wal.append(&rec2).unwrap();

    let replayed = wal.replay().unwrap();
    assert_eq!(replayed.len(), 2);
    assert_eq!(replayed[0].docs[0]["id"], "d1");
    assert_eq!(replayed[1].docs[0]["id"], "d2");

    // Simulate trailing partial/corrupt write
    {
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new().append(true).open(&wal_path).unwrap();
        file.write_all(&[0xDE, 0xAD, 0xBE, 0xEF]).unwrap();
    }

    // Replay should safely truncate corrupt tail and recover the 2 valid records
    let healed = wal.replay().unwrap();
    assert_eq!(healed.len(), 2);
}

#[test]
fn test_native_collection_full_lifecycle() {
    let dir = tempdir().unwrap();
    let store_file = dir.path().join("lifecycle.sutra");

    let mut col = NativeCollection::new(
        "test_col".to_string(),
        4,
        Metric::Cosine,
        Some(store_file.clone()),
        true,
    ).unwrap();

    let docs = vec![
        NativeDocument {
            id: "d1".to_string(),
            namespace: Some("tenant_a".to_string()),
            text: "Kubernetes orchestration and container deployment".to_string(),
            metadata: json!({"category": "cloud", "env": "prod"}),
            sparse_vector: None, colbert_tokens: None,
        },
        NativeDocument {
            id: "d2".to_string(),
            namespace: Some("tenant_b".to_string()),
            text: "PostgreSQL relational database indexing".to_string(),
            metadata: json!({"category": "database", "env": "prod"}),
            sparse_vector: None, colbert_tokens: None,
        },
    ];

    let vecs = vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
    ];

    let count = col.insert(docs, vecs).unwrap();
    assert_eq!(count, 2);

    // Multi-tenant namespace query: searching tenant_a should NEVER return tenant_b docs
    let q_vec = vec![0.0, 1.0, 0.0, 0.0];
    let res_a = col.query(
        Some(&q_vec),
        None,
        None,
        None,
        Some("tenant_a"),
        None,
        5,
        false,
        None,
        60,
        1.0,
        1.0,
        1.0,
        1.0,
        false,
    ).unwrap();
    assert_eq!(res_a.len(), 1);
    assert_eq!(res_a[0].id, "d1"); // only d1 is in tenant_a

    // In-place metadata patch
    let updated = col.update_metadata("d1", json!({"category": "cloud", "env": "staging"})).unwrap();
    assert!(updated);

    // Snapshot save & reload via zero-copy mmap
    col.save(None::<PathBuf>).unwrap();
    drop(col);

    let mut loaded = NativeCollection::new(
        "test_col".to_string(),
        4,
        Metric::Cosine,
        Some(store_file),
        false,
    ).unwrap();
    loaded.load(None::<PathBuf>).unwrap();
    assert_eq!(loaded.count(), 2);
    let loaded_d1 = loaded.documents.iter().find(|d| d.id == "d1").unwrap();
    assert_eq!(loaded_d1.metadata["env"], "staging");
}

#[test]
fn test_bq_quantization_and_two_stage_search() {
    let mut col = NativeCollection::new(
        "bq_test".to_string(),
        128,
        Metric::Cosine,
        None,
        false,
    ).unwrap();

    let n = 50;
    let mut docs = Vec::new();
    let mut vecs = Vec::new();

    for i in 0..n {
        let mut v = vec![0.0f32; 128];
        v[i % 128] = 1.0;
        v[(i + 1) % 128] = 0.5;
        let v_norm = normalize_copy(&v);
        docs.push(NativeDocument {
            id: format!("doc_{}", i),
            namespace: None,
            text: format!("Text for doc {}", i),
            metadata: json!({"idx": i}),
            sparse_vector: None, colbert_tokens: None,
        });
        vecs.push(v_norm);
    }

    col.insert(docs, vecs).unwrap();
    col.enable_bq();
    assert!(col.use_bq);
    assert_eq!(col.bq_vectors.len(), n);

    // Two-stage BQ search
    let mut q = vec![0.0f32; 128];
    q[0] = 1.0;
    q[1] = 0.5;
    let q_norm = normalize_copy(&q);

    let res = col.query(
        Some(&q_norm),
        None,
        None,
        None,
        None,
        None,
        5,
        false,
        None,
        60,
        1.0,
        1.0,
        1.0,
        1.0,
        false,
    ).unwrap();

    assert!(!res.is_empty());
    assert_eq!(res[0].id, "doc_0");
    assert!((res[0].score - 1.0).abs() < 1e-4);
}

#[test]
fn test_hnsw_online_deletion_and_reconnection() {
    let mut col = NativeCollection::new(
        "hnsw_del_test".to_string(),
        4,
        Metric::Cosine,
        None,
        false,
    ).unwrap();

    let docs = vec![
        NativeDocument { id: "a".into(), namespace: None, text: "alpha".into(), metadata: json!({}), sparse_vector: None, colbert_tokens: None },
        NativeDocument { id: "b".into(), namespace: None, text: "beta".into(), metadata: json!({}), sparse_vector: None, colbert_tokens: None },
        NativeDocument { id: "c".into(), namespace: None, text: "gamma".into(), metadata: json!({}), sparse_vector: None, colbert_tokens: None },
    ];
    let vecs = vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.9, 0.1, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
    ];

    col.insert(docs, vecs).unwrap();
    col.build_hnsw(None).unwrap();
    assert!(col.hnsw.is_some());

    // Query ANN
    let q = vec![1.0, 0.0, 0.0, 0.0];
    let res1 = col.query(Some(&q), None, None, None, None, None, 2, false, None, 60, 1.0, 1.0, 1.0, 1.0, true).unwrap();
    assert_eq!(res1[0].id, "a");

    // Dynamic deletion of "a"
    let deleted = col.delete(&["a".to_string()]).unwrap();
    assert_eq!(deleted, 1);
    assert_eq!(col.count(), 2);

    // Query ANN again: "a" must not appear, nearest should be "b"
    let res2 = col.query(Some(&q), None, None, None, None, None, 2, false, None, 60, 1.0, 1.0, 1.0, 1.0, true).unwrap();
    assert_eq!(res2[0].id, "b");
}

#[test]
fn test_geospatial_filters() {
    let mut col = NativeCollection::new(
        "geo_test".to_string(),
        4,
        Metric::Cosine,
        None,
        false,
    ).unwrap();

    let docs = vec![
        NativeDocument {
            id: "sf".into(),
            namespace: None,
            text: "San Francisco City Hall".into(),
            metadata: json!({"city": "SF", "loc": [37.7792, -122.4191]}),
            sparse_vector: None, colbert_tokens: None,
        },
        NativeDocument {
            id: "oak".into(),
            namespace: None,
            text: "Oakland City Center".into(),
            metadata: json!({"city": "Oakland", "loc": [37.8044, -122.2712]}),
            sparse_vector: None, colbert_tokens: None,
        },
        NativeDocument {
            id: "sjc".into(),
            namespace: None,
            text: "San Jose Plaza".into(),
            metadata: json!({"city": "San Jose", "loc": [37.3382, -121.8863]}),
            sparse_vector: None, colbert_tokens: None,
        },
    ];
    let vecs = vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0],
    ];
    col.insert(docs, vecs).unwrap();

    // 1. $geo_within: Within 10km of SF Downtown
    let sf_filter = json!({
        "loc": {
            "$geo_within": {
                "center": [37.7749, -122.4194],
                "radius_meters": 10000.0
            }
        }
    });
    let res_sf = col.query(None, Some("City"), None, None, None, Some(&sf_filter), 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap();
    assert_eq!(res_sf.len(), 1);
    assert_eq!(res_sf[0].id, "sf");

    // 2. $geo_box: Bounding box covering SF and Oakland, excluding San Jose
    let bay_box = json!({
        "loc": {
            "$geo_box": {
                "bottom_left": [37.70, -122.50],
                "top_right": [37.85, -122.20]
            }
        }
    });
    let res_box = col.query(None, Some("City"), None, None, None, Some(&bay_box), 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap();
    assert_eq!(res_box.len(), 2);
    let ids: Vec<String> = res_box.into_iter().map(|r| r.id).collect();
    assert!(ids.contains(&"sf".to_string()));
    assert!(ids.contains(&"oak".to_string()));
    assert!(!ids.contains(&"sjc".to_string()));
}

#[test]
fn test_pq_quantization_and_two_stage_search() {
    let mut col = NativeCollection::new(
        "pq_engine_test".to_string(),
        16,
        Metric::Cosine,
        None,
        false,
    ).unwrap();

    let n = 40;
    let mut docs = Vec::new();
    let mut vecs = Vec::new();

    for i in 0..n {
        let mut v = vec![0.0f32; 16];
        v[i % 16] = 1.0;
        v[(i + 1) % 16] = 0.5;
        let v_norm = normalize_copy(&v);
        docs.push(NativeDocument {
            id: format!("doc_{}", i),
            namespace: None,
            text: format!("Document number {}", i),
            metadata: json!({"index": i}),
            sparse_vector: None, colbert_tokens: None,
        });
        vecs.push(v_norm);
    }

    col.insert(docs, vecs).unwrap();

    // Train PQ with M=4 (4 sub-spaces of 4 dimensions)
    col.train_pq(Some(4), None).unwrap();
    assert!(col.use_pq);
    assert!(col.pq_codebook.is_some());
    assert_eq!(col.pq_vectors.len(), n);

    let stats = col.stats();
    assert_eq!(stats["quantized_pq"], true);
    assert_eq!(stats["pq_m"], 4);

    // Two-stage ADC search
    let mut q = vec![0.0f32; 16];
    q[0] = 1.0;
    q[1] = 0.5;
    let q_norm = normalize_copy(&q);

    let res = col.query(
        Some(&q_norm),
        None,
        None,
        None,
        None,
        None,
        5,
        false,
        None,
        60,
        1.0,
        1.0,
        1.0,
        1.0,
        false,
    ).unwrap();

    assert!(!res.is_empty());
    assert_eq!(res[0].id, "doc_0");
    assert!((res[0].score - 1.0).abs() < 1e-4);
}

#[test]
fn test_nlp_analyzer_stemming_and_stopwords() {
    use _sutradb::bm25::analyzer::Analyzer;

    let analyzer = Analyzer::default();
    let text = "Deploying containerized microservices and connection pools in Kubernetes";
    let tokens = analyzer.analyze(text);

    // Stopwords "and" & "in" should be filtered out
    assert!(!tokens.contains(&"and".to_string()));
    assert!(!tokens.contains(&"in".to_string()));

    // Words should be stemmed
    assert!(tokens.contains(&"deploi".to_string()));
    assert!(tokens.contains(&"microservic".to_string()));
    assert!(tokens.contains(&"connect".to_string()));
    assert!(tokens.contains(&"pool".to_string()));
    assert!(tokens.contains(&"kubernet".to_string()));

    // Test code identifier splitting
    let code_tokens = analyzer.analyze("getUserProfile and fetch_jwt_token");
    assert!(code_tokens.contains(&"get".to_string()));
    assert!(code_tokens.contains(&"user".to_string()));
    assert!(code_tokens.contains(&"profil".to_string()));
    assert!(code_tokens.contains(&"fetch".to_string()));
    assert!(code_tokens.contains(&"jwt".to_string()));
    assert!(code_tokens.contains(&"token".to_string()));
}

#[test]
fn test_nlp_multilingual_and_cjk_support() {
    use _sutradb::bm25::analyzer::{Analyzer, AnalyzerConfig};

    // Spanish
    let es_config = AnalyzerConfig {
        language: "spanish".to_string(),
        ..Default::default()
    };
    let es_analyzer = Analyzer::new(es_config);
    let es_tokens = es_analyzer.analyze("Optimización y despliegue de servidores");
    // "y" and "de" are stopwords
    assert!(!es_tokens.contains(&"y".to_string()));
    assert!(!es_tokens.contains(&"de".to_string()));
    assert!(es_tokens.contains(&"optim".to_string()));

    // CJK bigrams
    let cjk_analyzer = Analyzer::default();
    let cjk_tokens = cjk_analyzer.analyze("自然语言处理");
    assert!(cjk_tokens.contains(&"自然".to_string()));
    assert!(cjk_tokens.contains(&"语言".to_string()));
    assert!(cjk_tokens.contains(&"处理".to_string()));
}

#[test]
fn test_simd_auto_dispatch_and_batch_distances() {
    use _sutradb::distance::simd::{detect_simd_capabilities, batch_distances};

    let simd_level = detect_simd_capabilities();
    println!("Detected CPU SIMD Level: {}", simd_level);

    let query = vec![1.0f32, 0.0, 0.0, 0.0];
    let mut vectors = Vec::new();
    for i in 0..100 {
        let mut v = vec![0.0f32; 4];
        v[i % 4] = 1.0;
        vectors.push(v);
    }

    let distances = batch_distances(&query, &vectors, Metric::Cosine, true);
    assert_eq!(distances.len(), 100);
    assert_eq!(distances[0], 1.0);
    assert_eq!(distances[1], 0.0);
    assert_eq!(distances[4], 1.0);
}

#[test]
fn test_secondary_metadata_roaring_and_range_filtering() {
    let mut col = NativeCollection::new(
        "sec_meta_test".to_string(),
        4,
        Metric::Cosine,
        None,
        false,
    ).unwrap();

    let docs = vec![
        NativeDocument {
            id: "doc_1".into(),
            namespace: None,
            text: "Fast database search".into(),
            metadata: json!({"tenant": "acme", "tier": "gold", "price": 99.5, "tags": ["db", "fast"]}),
            sparse_vector: None, colbert_tokens: None,
        },
        NativeDocument {
            id: "doc_2".into(),
            namespace: None,
            text: "Cloud container deployment".into(),
            metadata: json!({"tenant": "acme", "tier": "silver", "price": 49.0, "tags": ["cloud"]}),
            sparse_vector: None, colbert_tokens: None,
        },
        NativeDocument {
            id: "doc_3".into(),
            namespace: None,
            text: "Machine learning model serving".into(),
            metadata: json!({"tenant": "globex", "tier": "gold", "price": 150.0, "tags": ["ai", "fast"]}),
            sparse_vector: None, colbert_tokens: None,
        },
    ];

    let vecs = vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0],
    ];

    col.insert(docs, vecs).unwrap();

    // 1. Compound categorical filter: tenant == acme AND tier == gold
    let filter_compound = json!({"tenant": "acme", "tier": "gold"});
    let res = col.query(None, Some("search"), None, None, None, Some(&filter_compound), 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap();
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].id, "doc_1");

    // 2. Numerical range filter: price >= 50.0
    let filter_price = json!({"price": {"$gte": 50.0}});
    let q_dummy = vec![1.0, 0.0, 0.0, 0.0];
    let res_price = col.query(Some(&q_dummy), None, None, None, None, Some(&filter_price), 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap();
    assert_eq!(res_price.len(), 2);
    let ids: Vec<String> = res_price.into_iter().map(|r| r.id).collect();
    assert!(ids.contains(&"doc_1".to_string()));
    assert!(ids.contains(&"doc_3".to_string()));

    // 3. Array tag filter
    let filter_tags = json!({"tags": "cloud"});
    let res_tag = col.query(Some(&q_dummy), None, None, None, None, Some(&filter_tags), 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap();
    assert_eq!(res_tag.len(), 1);
    assert_eq!(res_tag[0].id, "doc_2");
}

#[test]
fn test_cost_based_acorn_query_planning_low_selectivity() {
    let mut col = NativeCollection::new(
        "acorn_plan_test".to_string(),
        4,
        Metric::Cosine,
        None,
        false,
    ).unwrap();

    let n = 1000;
    let mut docs = Vec::new();
    let mut vecs = Vec::new();

    for i in 0..n {
        let is_needle = i == 42 || i == 777;
        docs.push(NativeDocument {
            id: format!("doc_{}", i),
            namespace: None,
            text: format!("Document number {}", i),
            metadata: json!({
                "is_needle": is_needle,
                "domain": if is_needle { "secret_vault" } else { "general_public" }
            }),
            sparse_vector: None, colbert_tokens: None,
        });
        vecs.push(vec![1.0, 0.0, 0.0, 0.0]);
    }

    col.insert(docs, vecs).unwrap();
    col.build_hnsw(None).unwrap();
    assert!(col.hnsw.is_some());

    // Filter selectivity is 2 out of 1000 (0.2%).
    // In naive HNSW, 0.2% selectivity leads to HNSW Filter Collapse.
    // In SutraDB v4, Cost-Based Planning automatically bypasses HNSW and dispatches direct SIMD scan over the matching 2 docs.
    let rare_filter = json!({"domain": "secret_vault"});
    let q = vec![1.0, 0.0, 0.0, 0.0];
    let res = col.query(
        Some(&q),
        None,
        None,
        None,
        None,
        Some(&rare_filter),
        10,
        false,
        None,
        60,
        1.0,
        1.0,
        1.0,
        1.0,
        true, // use_ann = true, but planner bypasses to guarantee 100% recall
    ).unwrap();

    assert_eq!(res.len(), 2);
    let result_ids: Vec<String> = res.into_iter().map(|r| r.id).collect();
    assert!(result_ids.contains(&"doc_42".to_string()));
    assert!(result_ids.contains(&"doc_777".to_string()));
}

#[test]
fn test_neural_sparse_splade_and_trimodal_rrf() {
    use _sutradb::sparse::SparseVector;

    let mut col = NativeCollection::new(
        "sparse_rrf_test".to_string(),
        4,
        Metric::Cosine,
        None,
        false,
    ).unwrap();

    let docs = vec![
        NativeDocument {
            id: "doc_sparse_1".into(),
            namespace: None,
            text: "Rust memory safety and concurrency".into(),
            metadata: json!({"tag": "systems"}),
            sparse_vector: Some(SparseVector::new(vec![100, 200, 300], vec![2.0, 1.5, 3.0])),
            colbert_tokens: None,
        },
        NativeDocument {
            id: "doc_sparse_2".into(),
            namespace: None,
            text: "Python asynchronous web development".into(),
            metadata: json!({"tag": "web"}),
            sparse_vector: Some(SparseVector::new(vec![200, 400], vec![3.0, 2.5])),
            colbert_tokens: None,
        },
    ];

    let vecs = vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
    ];

    col.insert(docs, vecs).unwrap();

    // 1. Pure sparse vector query
    let query_sparse = SparseVector::new(vec![200, 400], vec![1.0, 2.0]);
    let sparse_res = col.query(
        None,
        None,
        Some(&query_sparse),
        None,
        None,
        None,
        5,
        false,
        None,
        60,
        1.0,
        1.0,
        1.0,
        1.0,
        false,
    ).unwrap();

    assert!(!sparse_res.is_empty());
    assert_eq!(sparse_res[0].id, "doc_sparse_2");
    assert!(sparse_res[0].sparse_score.is_some());

    // 2. Tri-Modal Hybrid Query (Dense + BM25 + Neural Sparse fused via RRF)
    let q_dense = vec![1.0, 0.0, 0.0, 0.0];
    let tri_res = col.query(
        Some(&q_dense),
        Some("memory safety"),
        Some(&query_sparse),
        None,
        None,
        None,
        5,
        true, // hybrid = true
        None,
        60,
        1.0,
        1.0,
        1.0,
        1.0,
        false,
    ).unwrap();

    assert_eq!(tri_res.len(), 2);
    assert_eq!(tri_res[0].id, "doc_sparse_1");
    assert!(tri_res[0].dense_score.is_some());
    assert!(tri_res[0].bm25_score.is_some());
    assert!(tri_res[0].sparse_score.is_some());
}

#[test]
fn test_colbert_multivector_maxsim_and_quadmodal_rrf() {
    let mut col = NativeCollection::new(
        "colbert_engine_test".to_string(),
        4,
        Metric::Cosine,
        None,
        false,
    ).unwrap();

    // Doc 1: Has token embeddings strongly aligned with query tokens
    let doc1_tokens = vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
    ];
    // Doc 2: Has token embeddings orthogonal to query
    let doc2_tokens = vec![
        vec![0.0, 0.0, 1.0, 0.0],
        vec![0.0, 0.0, 0.0, 1.0],
    ];

    let docs = vec![
        NativeDocument {
            id: "doc_colbert_1".into(),
            namespace: None,
            text: "Contextual late interaction multi-vector search".into(),
            metadata: json!({"type": "deep_learning"}),
            sparse_vector: None,
            colbert_tokens: Some(doc1_tokens),
        },
        NativeDocument {
            id: "doc_colbert_2".into(),
            namespace: None,
            text: "Standard database disk storage".into(),
            metadata: json!({"type": "storage"}),
            sparse_vector: None,
            colbert_tokens: Some(doc2_tokens),
        },
    ];

    let vecs = vec![
        vec![std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2, 0.0, 0.0],
        vec![0.0, 0.0, std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2],
    ];

    col.insert(docs, vecs).unwrap();

    // 1. Direct ColBERT MaxSim Query
    let query_tokens = vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
    ];

    let colbert_results = col.query_colbert(&query_tokens, None, None, 2).unwrap();
    assert_eq!(colbert_results.len(), 2);
    assert_eq!(colbert_results[0].id, "doc_colbert_1");
    // MaxSim score: max(1.0*1.0, 1.0*0.0) + max(0.0*1.0, 1.0*1.0) = 1.0 + 1.0 = 2.0
    assert!((colbert_results[0].score - 2.0).abs() < 1e-4);
    assert_eq!(colbert_results[0].colbert_score, Some(2.0));

    // 2. Quad-Modal Hybrid Query (Dense + BM25 + Sparse + ColBERT)
    let q_dense = vec![std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2, 0.0, 0.0];
    let quad_res = col.query(
        Some(&q_dense),
        Some("interaction multi-vector"),
        None,
        Some(&query_tokens),
        None,
        None,
        2,
        true, // hybrid = true
        None,
        60,
        1.0,
        1.0,
        1.0,
        1.0,
        false,
    ).unwrap();

    assert_eq!(quad_res.len(), 2);
    assert_eq!(quad_res[0].id, "doc_colbert_1");
    assert!(quad_res[0].colbert_score.is_some());
    assert!(quad_res[0].dense_score.is_some());
    assert!(quad_res[0].bm25_score.is_some());
}

#[test]
fn test_metric_preservation_on_reload() {
    let tmp = tempdir().unwrap();
    let euc_path = tmp.path().join("euc_test.sutra");

    // 1. Euclidean collection Float32
    let mut col_euc = NativeCollection::new(
        "euc_test".to_string(),
        4,
        Metric::Euclidean,
        Some(euc_path.clone()),
        false,
    ).unwrap();

    let docs = vec![
        NativeDocument {
            id: "d1".to_string(),
            namespace: None,
            text: "doc 1".to_string(),
            metadata: json!({"tag": "a"}),
            sparse_vector: None,
            colbert_tokens: None,
        },
    ];
    let vecs = vec![vec![1.0, 2.0, 3.0, 4.0]];
    col_euc.insert(docs, vecs).unwrap();
    col_euc.save::<PathBuf>(None).unwrap();
    drop(col_euc);

    // Reload Euclidean collection
    let mut col_reloaded = NativeCollection::new(
        "euc_test".to_string(),
        4,
        Metric::Cosine, // initially set to Cosine before load
        Some(euc_path),
        false,
    ).unwrap();
    col_reloaded.load::<PathBuf>(None).unwrap();
    assert_eq!(col_reloaded.metric, Metric::Euclidean, "Euclidean metric must be preserved on reload");

    // 2. SQ8 Cosine collection
    let sq8_path = tmp.path().join("sq8_test.sutra");
    let mut col_sq8 = NativeCollection::new(
        "sq8_test".to_string(),
        4,
        Metric::Cosine,
        Some(sq8_path.clone()),
        false,
    ).unwrap();

    let docs_sq8 = vec![
        NativeDocument {
            id: "s1".to_string(),
            namespace: None,
            text: "sq8 doc".to_string(),
            metadata: json!({"tag": "b"}),
            sparse_vector: None,
            colbert_tokens: None,
        },
    ];
    col_sq8.insert(docs_sq8, vec![vec![0.1, 0.2, 0.3, 0.4]]).unwrap();
    col_sq8.enable_sq8();
    col_sq8.save::<PathBuf>(None).unwrap();
    drop(col_sq8);

    let mut col_sq8_reloaded = NativeCollection::new(
        "sq8_test".to_string(),
        4,
        Metric::Euclidean, // initially set to Euclidean before load
        Some(sq8_path),
        false,
    ).unwrap();
    col_sq8_reloaded.load::<PathBuf>(None).unwrap();
    assert_eq!(col_sq8_reloaded.metric, Metric::Cosine, "Cosine SQ8 metric must not be corrupted to Euclidean");
    assert!(col_sq8_reloaded.use_sq8, "SQ8 mode must be enabled on reload of SQ8 snapshot");
}

#[test]
fn test_wal_replay_preserves_vectors_on_update_metadata() {
    let tmp = tempdir().unwrap();
    let col_path = tmp.path().join("wal_update_test.sutra");

    let original_vec = vec![0.5, 0.5, 0.5, 0.5];
    let original_text = "persisted neural text";

    // Create collection and insert
    {
        let mut col = NativeCollection::new(
            "wal_update".to_string(),
            4,
            Metric::Cosine,
            Some(col_path.clone()),
            true, // enable WAL
        ).unwrap();

        col.insert(
            vec![NativeDocument {
                id: "target_doc".to_string(),
                namespace: None,
                text: original_text.to_string(),
                metadata: json!({"version": 1, "status": "draft"}),
                sparse_vector: None,
                colbert_tokens: None,
            }],
            vec![original_vec.clone()],
        ).unwrap();

        // Update metadata via WAL
        let updated = col.update_metadata("target_doc", json!({"version": 2, "status": "published", "author": "sam"})).unwrap();
        assert!(updated);
        // Do NOT call save(), so reload must replay WAL
    }

    // Reopen from WAL
    {
        let col_recovered = NativeCollection::new(
            "wal_update".to_string(),
            4,
            Metric::Cosine,
            Some(col_path),
            true,
        ).unwrap();

        assert_eq!(col_recovered.count(), 1);
        let doc = &col_recovered.documents[0];
        assert_eq!(doc.id, "target_doc");
        assert_eq!(doc.text, original_text, "Document text must not be wiped by WAL update");
        assert_eq!(doc.metadata["version"], 2);
        assert_eq!(doc.metadata["status"], "published");
        assert_eq!(doc.metadata["author"], "sam");

        let vec = &col_recovered.vectors[0];
        assert_eq!(vec, original_vec.as_slice(), "Document vector must not be wiped with zeros on WAL replay");

        // Verify secondary index reflects updated metadata and removed stale keys
        let old_hits = col_recovered.metadata_index.evaluate_filter(Some(&json!({"status": "draft"}))).unwrap();
        assert_eq!(old_hits.len(), 0, "Stale metadata must not match in secondary index after WAL update");

        let new_hits = col_recovered.metadata_index.evaluate_filter(Some(&json!({"status": "published"}))).unwrap();
        assert_eq!(new_hits.len(), 1, "Updated metadata must match in secondary index after WAL update");
    }
}

#[test]
fn test_hnsw_level_disconnect_healing() {
    let config = HNSWConfig {
        m: 4,
        m0: 8,
        ef_construction: 16,
        ef_search: 16,
        ml: 1.0 / (4.0f64).ln(),
        seed: 12345,
    };
    let mut hnsw = HNSWIndex::new(config);

    // Insert 50 vectors with known levels
    let mut all_vectors = Vec::new();
    for i in 0..50 {
        let v = vec![(i as f32) * 0.02, 1.0 - (i as f32) * 0.02, 0.5, 0.2];
        all_vectors.push(v);
    }

    for (i, vec) in all_vectors.iter().enumerate() {
        hnsw.insert(i as u32, vec, &all_vectors, Metric::Cosine, false).unwrap();
    }

    // Check entry point and layers
    let ep = hnsw.entry_point.expect("Entry point must exist");
    let max_lvl = hnsw.max_level;
    let ep_level = hnsw.node_level(ep).expect("Entry point must have active level");
    assert_eq!(ep_level, max_lvl);

    // Verify all layers up to max_lvl contain the entry point
    for l in 0..=max_lvl {
        assert!(
            hnsw.contains_node(l, ep),
            "Layer {} must contain entry point {}",
            l,
            ep
        );
    }

    // Search must succeed and return non-empty hits
    let query = vec![0.1, 0.9, 0.5, 0.2];
    let hits = hnsw.search(&query, &all_vectors, 5, 16, Metric::Cosine, false, None).unwrap();
    assert!(!hits.is_empty(), "HNSW search must find nearest neighbors without level disconnect");
}

#[test]
fn test_bm25_score_query_concurrent_immutable_readers() {
    use std::sync::Arc;
    use std::thread;

    let mut bm25 = BM25Index::default();
    let corpus = vec![
        "high performance vector search engine".to_string(),
        "zero dependency rust memory mapping persistence".to_string(),
        "hybrid reciprocal rank fusion with bm25".to_string(),
    ];
    bm25.add_documents(&corpus);

    let bm25_arc = Arc::new(bm25);
    let mut handles = Vec::new();

    for _ in 0..8 {
        let b = Arc::clone(&bm25_arc);
        handles.push(thread::spawn(move || {
            for _ in 0..100 {
                let scores = b.score_query("vector search", None);
                assert_eq!(scores.len(), 3);
                assert!(scores[0] > 0.0);
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn test_bm25_idf_cache_poison_recovery() {
    let mut bm25 = BM25Index::default();
    bm25.add_documents(&["high performance vector search".to_string(), "database engine".to_string()]);

    // Poison the lock intentionally via catch_unwind
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _g = bm25.idf_cache.write().unwrap();
        panic!("simulated panic holding idf_cache write lock");
    }));

    assert!(bm25.idf_cache.is_poisoned(), "Lock must be poisoned");

    // BM25 query must recover gracefully without crashing or panicking
    let scores = bm25.score_query("vector search", None);
    assert_eq!(scores.len(), 2);
    assert!(scores[0] > 0.0);
}

#[test]
fn test_colbert_and_sparse_index_compaction_remap() {
    let mut col = NativeCollection::new("colbert_compact".to_string(), 4, Metric::Cosine, None, false).unwrap();

    let docs = vec![
        NativeDocument {
            id: "doc-0".to_string(),
            namespace: None,
            text: "first document to delete".to_string(),
            metadata: json!({"idx": 0}),
            sparse_vector: Some(_sutradb::sparse::SparseVector::new(vec![1, 2], vec![1.0, 2.0])),
            colbert_tokens: Some(vec![vec![1.0, 0.0, 0.0, 0.0]]),
        },
        NativeDocument {
            id: "doc-1".to_string(),
            namespace: None,
            text: "second document to keep".to_string(),
            metadata: json!({"idx": 1}),
            sparse_vector: Some(_sutradb::sparse::SparseVector::new(vec![3, 4], vec![3.0, 4.0])),
            colbert_tokens: Some(vec![vec![0.0, 1.0, 0.0, 0.0]]),
        },
        NativeDocument {
            id: "doc-2".to_string(),
            namespace: None,
            text: "third document to delete".to_string(),
            metadata: json!({"idx": 2}),
            sparse_vector: Some(_sutradb::sparse::SparseVector::new(vec![5], vec![5.0])),
            colbert_tokens: Some(vec![vec![0.0, 0.0, 1.0, 0.0]]),
        },
        NativeDocument {
            id: "doc-3".to_string(),
            namespace: None,
            text: "fourth document to keep".to_string(),
            metadata: json!({"idx": 3}),
            sparse_vector: Some(_sutradb::sparse::SparseVector::new(vec![6, 7], vec![6.0, 7.0])),
            colbert_tokens: Some(vec![vec![0.0, 0.0, 0.0, 1.0]]),
        },
    ];

    let vecs = vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0],
        vec![0.0, 0.0, 0.0, 1.0],
    ];

    col.insert(docs, vecs).unwrap();
    assert_eq!(col.count(), 4);

    // Delete doc-0 and doc-2
    col.delete(&["doc-0".to_string()]).unwrap();
    col.delete(&["doc-2".to_string()]).unwrap();
    assert_eq!(col.count(), 2);

    // Compact collection
    col.compact().unwrap();
    assert_eq!(col.count(), 2);
    assert_eq!(col.documents.len(), 2);
    assert_eq!(col.documents[0].id, "doc-1");
    assert_eq!(col.documents[1].id, "doc-3");

    // Verify ColBERT index reflects compacted IDs (doc-1 is now index 0)
    let q_tokens = vec![vec![0.0, 1.0, 0.0, 0.0]];
    let colbert_res = col.query_colbert(&q_tokens, None, None, 2).unwrap();
    assert!(!colbert_res.is_empty());
    assert_eq!(colbert_res[0].id, "doc-1", "Compact doc ID 0 must match doc-1's tokens");

    // Verify Sparse index reflects compacted IDs (doc-3 is now index 1)
    let q_sparse = _sutradb::sparse::SparseVector::new(vec![6], vec![1.0]);
    let sparse_res = col.query(None, None, Some(&q_sparse), None, None, None, 2, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap();
    assert!(!sparse_res.is_empty());
    assert_eq!(sparse_res[0].id, "doc-3", "Compact doc ID 1 must match doc-3's sparse vector");
}

#[test]
fn test_dynamic_hnsw_incremental_ingestion() {
    let mut col = NativeCollection::new("hnsw_incremental".to_string(), 4, Metric::Cosine, None, false).unwrap();

    let mut docs = Vec::new();
    let mut vecs = Vec::new();
    for i in 0..50 {
        docs.push(NativeDocument {
            id: format!("doc-{}", i),
            namespace: None,
            text: format!("document {}", i),
            metadata: json!({"num": i}),
            sparse_vector: None,
            colbert_tokens: None,
        });
        vecs.push(vec![(i as f32) * 0.02, 1.0 - (i as f32) * 0.02, 0.5, 0.2]);
    }
    col.insert(docs, vecs).unwrap();

    // Build HNSW
    col.build_hnsw(None).unwrap();
    assert!(!col.dirty_index, "Index must not be dirty after build_hnsw");

    // Insert 10 more documents incrementally
    let mut new_docs = Vec::new();
    let mut new_vecs = Vec::new();
    for i in 50..60 {
        new_docs.push(NativeDocument {
            id: format!("doc-{}", i),
            namespace: None,
            text: format!("document {}", i),
            metadata: json!({"num": i}),
            sparse_vector: None,
            colbert_tokens: None,
        });
        new_vecs.push(vec![0.99, 0.01, 0.01, 0.01]);
    }
    col.insert(new_docs, new_vecs).unwrap();

    // HNSW index must NOT be dirty because incremental ingestion updated HNSW
    assert!(!col.dirty_index, "Dynamic HNSW ingestion must keep dirty_index false");

    // Query with vector matching new docs
    let q = vec![1.0, 0.0, 0.0, 0.0];
    let res = col.query(Some(&q), None, None, None, None, None, 5, false, None, 60, 1.0, 1.0, 1.0, 1.0, true).unwrap();
    assert!(!res.is_empty());
    let top_id = &res[0].id;
    assert!(top_id.starts_with("doc-5"), "Top hit should be one of the dynamically inserted docs (50..60)");
}

#[test]
fn test_bm25_update_document_stale_term_purge() {
    let mut col = NativeCollection::new("bm25_update".to_string(), 2, Metric::Cosine, None, false).unwrap();

    col.insert(
        vec![NativeDocument {
            id: "doc-1".to_string(),
            namespace: None,
            text: "database indexing engine".to_string(),
            metadata: json!({}),
            sparse_vector: None,
            colbert_tokens: None,
        }],
        vec![vec![1.0, 0.0]],
    ).unwrap();

    // Initial search matches "indexing"
    let res1 = col.query(None, Some("indexing"), None, None, None, None, 5, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap();
    assert_eq!(res1.len(), 1);
    assert_eq!(res1[0].id, "doc-1");

    // In-place update with new text
    col.insert(
        vec![NativeDocument {
            id: "doc-1".to_string(),
            namespace: None,
            text: "machine learning vision model".to_string(),
            metadata: json!({}),
            sparse_vector: None,
            colbert_tokens: None,
        }],
        vec![vec![0.0, 1.0]],
    ).unwrap();

    // Stale keyword "indexing" must no longer match
    let res_stale = col.query(None, Some("indexing"), None, None, None, None, 5, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap();
    assert_eq!(res_stale.len(), 0, "Stale lexical terms must be purged upon re-insertion");

    // New keyword "learning" must match
    let res_new = col.query(None, Some("learning"), None, None, None, None, 5, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap();
    assert_eq!(res_new.len(), 1);
    assert_eq!(res_new[0].id, "doc-1");
}

#[test]
fn test_sq8_euclidean_metric_scoring() {
    let mut col = NativeCollection::new("sq8_euclidean".to_string(), 4, Metric::Euclidean, None, false).unwrap();

    col.insert(
        vec![
            NativeDocument {
                id: "d1".to_string(),
                namespace: None,
                text: "doc 1".to_string(),
                metadata: json!({}),
                sparse_vector: None,
                colbert_tokens: None,
            },
            NativeDocument {
                id: "d2".to_string(),
                namespace: None,
                text: "doc 2".to_string(),
                metadata: json!({}),
                sparse_vector: None,
                colbert_tokens: None,
            },
        ],
        vec![
            vec![0.1, 0.2, 0.3, 0.4],
            vec![0.9, 0.8, 0.7, 0.6],
        ],
    ).unwrap();

    col.enable_sq8();

    let q = vec![0.1, 0.2, 0.3, 0.4];
    let res = col.query(Some(&q), None, None, None, None, None, 2, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap();

    assert_eq!(res.len(), 2);
    // Euclidean similarity score is 1.0 / (1.0 + dist) which must be in (0, 1]
    assert!(res[0].score > 0.0 && res[0].score <= 1.0, "SQ8 Euclidean score must be a valid similarity score: got {}", res[0].score);
    assert_eq!(res[0].id, "d1");
    assert!(res[0].score > res[1].score);
}

#[test]
fn test_secondary_index_null_filter_eq_and_ne() {
    let mut idx = _sutradb::filter::SecondaryMetadataIndex::new();
    idx.index_document(0, &json!({"status": null, "tenant": "acme"}));
    idx.index_document(1, &json!({"tenant": "globex"})); // missing "status"
    idx.index_document(2, &json!({"status": "active", "tenant": "acme"}));
    idx.index_document(3, &json!({"status": "null", "tenant": "acme"})); // string "null", NOT null value

    // $eq: null matches doc 0 (null) and doc 1 (missing), but NOT doc 3 (string "null")
    let res_eq_null = idx.evaluate_filter(Some(&json!({"status": {"$eq": null}}))).unwrap();
    let hits_eq: Vec<u32> = res_eq_null.iter().collect();
    assert_eq!(hits_eq, vec![0, 1], "{{$eq: null}} must match null and missing fields, not string 'null'");

    // direct null matches doc 0 and doc 1
    let res_null = idx.evaluate_filter(Some(&json!({"status": null}))).unwrap();
    let hits_null: Vec<u32> = res_null.iter().collect();
    assert_eq!(hits_null, vec![0, 1], "{{field: null}} must match null and missing fields, not string 'null'");

    // $ne: null matches doc 2 (where status is "active") and doc 3 (where status is "null" string)
    let res_ne_null = idx.evaluate_filter(Some(&json!({"status": {"$ne": null}}))).unwrap();
    let hits_ne: Vec<u32> = res_ne_null.iter().collect();
    assert_eq!(hits_ne, vec![2, 3], "{{$ne: null}} must match non-null fields including string 'null'");

    // Query for literal string "null" matches ONLY doc 3, not doc 0 or 1
    let res_str_null = idx.evaluate_filter(Some(&json!({"status": "null"}))).unwrap();
    let hits_str: Vec<u32> = res_str_null.iter().collect();
    assert_eq!(hits_str, vec![3], "{{field: 'null'}} must match string 'null' only");
}

#[test]
fn test_float_to_sortable_u64_negative_zero() {
    use _sutradb::filter::index::float_to_sortable_u64;
    let neg_zero = -0.0f64;
    let pos_zero = 0.0f64;
    assert_eq!(float_to_sortable_u64(neg_zero), float_to_sortable_u64(pos_zero));
}

#[test]
#[should_panic(expected = "Dimension mismatch in BQVector hamming_distance")]
fn test_bq_dimension_mismatch_panics() {
    let bq1 = _sutradb::distance::bq::BQVector::quantize(&[1.0, -1.0, 0.5]);
    let bq2 = _sutradb::distance::bq::BQVector::quantize(&[1.0, -1.0, 0.5, -0.5]);
    let _ = bq1.hamming_distance(&bq2);
}

#[test]
fn test_mmap_crc32_corruption_detection() {
    use std::fs::OpenOptions;
    use std::io::{Seek, SeekFrom, Write};
    let tmp = tempdir().unwrap();
    let file_path = tmp.path().join("corrupted.sutra");

    let vecs = vec![0.1f32, 0.2, 0.3, 0.4];
    let docs = b"[{\"id\":\"1\",\"text\":\"hello\"}]";

    _sutradb::storage::BinaryStorage::write_f32(
        &file_path,
        &vecs,
        1,
        4,
        "cosine",
        docs,
    ).unwrap();

    // Verify valid open works
    assert!(_sutradb::storage::MmapVectorStorage::open(&file_path).is_ok());

    // Corrupt a byte in the vector payload (after the 64-byte header)
    {
        let mut file = OpenOptions::new().write(true).open(&file_path).unwrap();
        file.seek(SeekFrom::Start(68)).unwrap();
        file.write_all(&[0xFF]).unwrap();
    }

    // Opening corrupted file must fail with InvalidHeader containing CRC32 mismatch
    let err = match _sutradb::storage::MmapVectorStorage::open(&file_path) {
        Err(e) => e,
        Ok(_) => panic!("Expected corrupted file to fail MmapVectorStorage::open"),
    };
    let err_msg = format!("{:?}", err);
    assert!(err_msg.contains("CRC32 checksum mismatch"), "Expected CRC32 error, got: {}", err_msg);
}

#[test]
fn test_wal_replay_preserves_sparse_and_colbert_modalities() {
    let tmp = tempdir().unwrap();
    let col_path = tmp.path().join("wal_multimodal.sutra");

    let sparse_v = _sutradb::sparse::SparseVector::new(vec![10, 20], vec![1.5, 3.0]);
    let colbert_toks = vec![vec![0.1, 0.2, 0.3, 0.4], vec![0.5, 0.6, 0.7, 0.8]];

    // 1. Create collection with WAL enabled and insert multimodal document
    {
        let mut col = NativeCollection::new(
            "wal_mm".to_string(),
            4,
            Metric::Cosine,
            Some(col_path.clone()),
            true, // enable WAL
        ).unwrap();

        col.insert(
            vec![NativeDocument {
                id: "mm_doc".to_string(),
                namespace: None,
                text: "multimodal retrieval document".to_string(),
                metadata: json!({"tag": "ai"}),
                sparse_vector: Some(sparse_v.clone()),
                colbert_tokens: Some(colbert_toks.clone()),
            }],
            vec![vec![0.5, 0.5, 0.5, 0.5]],
        ).unwrap();
        // Do NOT call save() - simulate sudden power loss / crash
    }

    // 2. Reopen from WAL replay
    {
        let col_recovered = NativeCollection::new(
            "wal_mm".to_string(),
            4,
            Metric::Cosine,
            Some(col_path),
            true,
        ).unwrap();

        assert_eq!(col_recovered.count(), 1);
        let doc = &col_recovered.documents[0];
        assert_eq!(doc.id, "mm_doc");
        assert_eq!(doc.sparse_vector.as_ref().unwrap(), &sparse_v);
        assert_eq!(doc.colbert_tokens.as_ref().unwrap(), &colbert_toks);

        // Verify that sparse index can retrieve the recovered document
        let query_sp = _sutradb::sparse::SparseVector::new(vec![10], vec![1.0]);
        let hits = col_recovered.sparse_index.search(&query_sp, 5, None);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, 0);

        // Verify that ColBERT index can query the recovered document
        let hits_colbert = col_recovered.colbert_index.query_maxsim(&colbert_toks, None, 5);
        assert_eq!(hits_colbert.len(), 1);
        assert_eq!(hits_colbert[0].0, 0);
    }
}

#[test]
fn test_bm25_analyzer_preservation_on_compaction_and_load() {
    let tmp = tempdir().unwrap();
    let col_path = tmp.path().join("analyzer_preserve.sutra");

    let custom_cfg = _sutradb::bm25::AnalyzerConfig {
        lowercase: true,
        language: "german".to_string(),
        stemmer: true,
        stopwords: false,
        split_identifiers: true,
        cjk_bigrams: true,
    };

    let mut col = NativeCollection::new(
        "analyzer_test".to_string(),
        4,
        Metric::Cosine,
        Some(col_path.clone()),
        false,
    ).unwrap();

    // Configure custom analyzer
    col.bm25.analyzer = _sutradb::bm25::Analyzer::new(custom_cfg.clone());

    col.insert(
        vec![
            NativeDocument {
                id: "d1".to_string(),
                namespace: None,
                text: "text one".to_string(),
                metadata: json!({}),
                sparse_vector: None,
                colbert_tokens: None,
            },
            NativeDocument {
                id: "d2".to_string(),
                namespace: None,
                text: "text two".to_string(),
                metadata: json!({}),
                sparse_vector: None,
                colbert_tokens: None,
            },
        ],
        vec![vec![0.1, 0.2, 0.3, 0.4], vec![0.5, 0.6, 0.7, 0.8]],
    ).unwrap();

    // Delete d1 to create a tombstone and compact
    col.delete(&["d1".to_string()]).unwrap();
    col.compact().unwrap();

    // Verify analyzer config was preserved across compact()
    assert_eq!(col.bm25.analyzer.config.language, "german");
    assert!(col.bm25.analyzer.config.split_identifiers);
    assert!(col.bm25.analyzer.config.cjk_bigrams);

    // Save and load
    col.save::<PathBuf>(None).unwrap();
    col.load::<PathBuf>(None).unwrap();

    // Verify analyzer config was preserved across load()
    assert_eq!(col.bm25.analyzer.config.language, "german");
    assert!(col.bm25.analyzer.config.split_identifiers);
    assert!(col.bm25.analyzer.config.cjk_bigrams);
}

// ============================================================================
// M1 Audit Remediation Regression Tests
// ============================================================================

#[test]
fn test_sq8_v4_negative_and_scaled_roundtrip_and_v3_backward_read() {
    use _sutradb::storage::{BinaryStorage, MmapVectorStorage, HEADER_MAGIC_V3, HEADER_MAGIC_V4};

    let tmp = tempdir().unwrap();
    let v4_path = tmp.path().join("sq8_v4_cos.sutra");

    // Negative and scaled vectors under Cosine
    let mut col = NativeCollection::new(
        "sq8_v4_test".to_string(),
        4,
        Metric::Cosine,
        Some(v4_path.clone()),
        false,
    )
    .unwrap();

    let v0 = vec![-std::f32::consts::FRAC_1_SQRT_2, 0.0, std::f32::consts::FRAC_1_SQRT_2, 0.0];
    let v1 = vec![0.0, -std::f32::consts::FRAC_1_SQRT_2, 0.0, std::f32::consts::FRAC_1_SQRT_2];
    col.insert(
        vec![
            NativeDocument {
                id: "neg0".into(),
                namespace: None,
                text: "negative vec".into(),
                metadata: json!({}),
                sparse_vector: None,
                colbert_tokens: None,
            },
            NativeDocument {
                id: "neg1".into(),
                namespace: None,
                text: "other vec".into(),
                metadata: json!({}),
                sparse_vector: None,
                colbert_tokens: None,
            },
        ],
        vec![v0.clone(), v1.clone()],
    )
    .unwrap();
    col.enable_sq8();
    let (orig_min_val, orig_scale) = col.sq8_vectors.params[0];
    col.save::<PathBuf>(None).unwrap();
    drop(col);

    // Verify file header is V4
    let mmap = MmapVectorStorage::open(&v4_path).unwrap();
    assert_eq!(mmap.header().magic, *HEADER_MAGIC_V4);
    assert_eq!(mmap.header().quant_mode, 1);
    let (min_val, scale) = mmap.get_sq8_params(0).unwrap();
    assert!((min_val - orig_min_val).abs() < 1e-6);
    assert!((scale - orig_scale).abs() < 1e-6);

    // Reload into fresh collection and check exact SQ8 params & cosine score ~ 1.0
    let mut reloaded = NativeCollection::new(
        "sq8_v4_test".to_string(),
        4,
        Metric::Cosine,
        Some(v4_path),
        false,
    )
    .unwrap();
    reloaded.load::<PathBuf>(None).unwrap();
    assert!(reloaded.use_sq8);
    assert_eq!(reloaded.sq8_vectors.params[0].0, orig_min_val);
    assert_eq!(reloaded.sq8_vectors.params[0].1, orig_scale);
    for (a, b) in reloaded.vectors[0].iter().zip(v0.iter()) {
        assert!((a - b).abs() < 0.02, "Dequantized mismatch: {} vs {}", a, b);
    }
    let hits = reloaded
        .query(Some(&v0), None, None, None, None, None, 2, false, None, 60, 1.0, 1.0, 1.0, 1.0, false)
        .unwrap();
    assert_eq!(hits[0].id, "neg0");
    assert!((hits[0].score - 1.0).abs() < 0.03, "Expected cosine ~ 1.0, got {}", hits[0].score);

    // Scaled Euclidean SQ8 V4 roundtrip
    let euc_path = tmp.path().join("sq8_v4_euc.sutra");
    let mut col_euc = NativeCollection::new(
        "sq8_v4_euc".to_string(),
        4,
        Metric::Euclidean,
        Some(euc_path.clone()),
        false,
    )
    .unwrap();
    let scaled = vec![10.0, -20.0, 30.0, -40.0];
    col_euc
        .insert(
            vec![NativeDocument {
                id: "s0".into(),
                namespace: None,
                text: "scaled".into(),
                metadata: json!({}),
                sparse_vector: None,
                colbert_tokens: None,
            }],
            vec![scaled.clone()],
        )
        .unwrap();
    col_euc.enable_sq8();
    col_euc.save::<PathBuf>(None).unwrap();
    drop(col_euc);

    let mut reloaded_euc = NativeCollection::new(
        "sq8_v4_euc".to_string(),
        4,
        Metric::Euclidean,
        Some(euc_path),
        false,
    )
    .unwrap();
    reloaded_euc.load::<PathBuf>(None).unwrap();
    for (a, b) in reloaded_euc.vectors[0].iter().zip(scaled.iter()) {
        assert!((a - b).abs() < 0.5, "Scaled dequantized mismatch: {} vs {}", a, b);
    }

    // Legacy V3 SQ8 backward compatibility read
    let v3_path = tmp.path().join("legacy_v3_sq8.sutra");
    let raw_sq8 = vec![0u8, 128, 255, 64];
    let meta = br#"[{"id":"v3doc","text":"legacy","metadata":{}}]"#;
    BinaryStorage::write_sq8(&v3_path, &raw_sq8, 1, 4, "cosine", meta).unwrap();
    let mmap_v3 = MmapVectorStorage::open(&v3_path).unwrap();
    assert_eq!(mmap_v3.header().magic, *HEADER_MAGIC_V3);
    assert!(mmap_v3.get_sq8_params(0).is_err());

    let mut col_v3 = NativeCollection::new(
        "legacy_v3".to_string(),
        4,
        Metric::Cosine,
        Some(v3_path),
        false,
    )
    .unwrap();
    col_v3.load::<PathBuf>(None).unwrap();
    assert_eq!(col_v3.count(), 1);
    assert!(col_v3.use_sq8);
    assert!((col_v3.vectors[0][2] - 1.0).abs() < 1e-5);
}

#[test]
fn test_wal_clear_append_replay_and_name_validation() {
    use _sutradb::validate_collection_name;

    let tmp = tempdir().unwrap();
    let wal_path = tmp.path().join("clear_test.wal");
    let mut wal = WriteAheadLog::open(&wal_path).unwrap();

    wal.append(&WalRecord {
        op: "insert".into(),
        docs: vec![json!({"id": "old", "text": "before clear"})],
        ids: Vec::new(),
    })
    .unwrap();
    wal.clear().unwrap();
    assert_eq!(std::fs::metadata(&wal_path).unwrap().len(), 0);

    // Subsequent append after clear must append cleanly at offset 0 (no NUL hole)
    wal.append(&WalRecord {
        op: "insert".into(),
        docs: vec![json!({"id": "new", "text": "after clear"})],
        ids: Vec::new(),
    })
    .unwrap();
    let replayed = wal.replay().unwrap();
    assert_eq!(replayed.len(), 1);
    assert_eq!(replayed[0].docs[0]["id"], "new");

    // Collection name validation
    assert!(validate_collection_name("valid-col_123").is_ok());
    for bad in ["", "../evil", "a/b", "a\\b", "bad name", "a\0b"] {
        assert!(validate_collection_name(bad).is_err(), "Should reject {:?}", bad);
        assert!(
            NativeCollection::new(bad.to_string(), 4, Metric::Cosine, None, false).is_err(),
            "NativeCollection::new should reject {:?}",
            bad
        );
    }
    let too_long = "a".repeat(129);
    assert!(validate_collection_name(&too_long).is_err());
}

#[test]
fn test_save_and_compact_preserve_hnsw_and_ivf() {
    let tmp = tempdir().unwrap();
    let hnsw_path = tmp.path().join("hnsw_compact.sutra");
    let mut col = NativeCollection::new(
        "hnsw_compact".to_string(),
        4,
        Metric::Cosine,
        Some(hnsw_path),
        false,
    )
    .unwrap();

    let mut docs = Vec::new();
    let mut vecs = Vec::new();
    for i in 0..20 {
        docs.push(NativeDocument {
            id: format!("d{}", i),
            namespace: None,
            text: format!("doc {}", i),
            metadata: json!({}),
            sparse_vector: None,
            colbert_tokens: None,
        });
        vecs.push(vec![(i as f32) + 1.0, 0.5, 0.2, 0.1]);
    }
    col.insert(docs, vecs).unwrap();
    col.build_hnsw(Some(HNSWConfig {
        m: 8,
        m0: 16,
        ef_construction: 32,
        ef_search: 24,
        ml: 1.0 / (8.0f64).ln(),
        seed: 42,
    }))
    .unwrap();

    col.delete(&["d0".to_string()]).unwrap();
    col.save::<PathBuf>(None).unwrap();

    assert!(col.hnsw.is_some());
    assert!(!col.dirty_index);
    assert_eq!(col.stats()["has_hnsw"], true);
    let hits = col
        .query(Some(&[20.0, 0.5, 0.2, 0.1]), None, None, None, None, None, 5, false, None, 60, 1.0, 1.0, 1.0, 1.0, true)
        .unwrap();
    assert!(!hits.is_empty());
    assert!(!hits.iter().any(|h| h.id == "d0"));

    // Repeat for IVF
    let mut col_ivf = NativeCollection::new("ivf_compact".to_string(), 4, Metric::Cosine, None, false).unwrap();
    let mut docs2 = Vec::new();
    let mut vecs2 = Vec::new();
    for i in 0..20 {
        docs2.push(NativeDocument {
            id: format!("d{}", i),
            namespace: None,
            text: format!("doc {}", i),
            metadata: json!({}),
            sparse_vector: None,
            colbert_tokens: None,
        });
        vecs2.push(vec![(i as f32) + 1.0, 0.5, 0.2, 0.1]);
    }
    col_ivf.insert(docs2, vecs2).unwrap();
    col_ivf
        .build_ivf(Some(_sutradb::index::ivf::IVFConfig {
            n_lists: 4,
            nprobe: 2,
            kmeans_iters: 10,
            seed: 42,
        }))
        .unwrap();
    col_ivf.delete(&["d0".to_string()]).unwrap();
    col_ivf.compact().unwrap();

    assert!(col_ivf.ivf.is_some());
    assert!(!col_ivf.dirty_index);
    assert_eq!(col_ivf.stats()["has_ivf"], true);
}

#[test]
fn test_bq_pq_negative_dense_scores_and_linear_fusion_finite() {
    // 40 docs all pointing into negative hemisphere relative to query [1, 0, 0, 0, ...]
    let dim = 8;
    let mut docs = Vec::new();
    let mut vecs = Vec::new();
    for i in 0..40 {
        let x = if i == 0 { -0.1 } else { -0.9 };
        let y = (1.0f32 - x * x).sqrt();
        let mut v = vec![0.0f32; dim];
        v[0] = x;
        v[1] = y;
        docs.push(NativeDocument {
            id: format!("d{}", i),
            namespace: None,
            text: if i == 0 { "match keyword".into() } else { "other text".into() },
            metadata: json!({}),
            sparse_vector: None,
            colbert_tokens: None,
        });
        vecs.push(v);
    }

    let mut q = vec![0.0f32; dim];
    q[0] = 1.0;

    // 1. BQ negative dense scores & linear fusion
    let mut col_bq = NativeCollection::new("bq_neg".to_string(), dim, Metric::Cosine, None, false).unwrap();
    col_bq.insert(docs.clone(), vecs.clone()).unwrap();
    col_bq.enable_bq();
    let res_bq = col_bq
        .query(Some(&q), None, None, None, None, None, 5, false, None, 60, 1.0, 1.0, 1.0, 1.0, false)
        .unwrap();
    assert_eq!(res_bq.len(), 5);
    assert_eq!(res_bq[0].id, "d0", "Un-reranked docs must not beat -0.1 score");
    assert!(res_bq.iter().all(|r| r.score.is_finite() && r.score < 0.0));

    let res_bq_lin = col_bq
        .query(Some(&q), Some("match keyword"), None, None, None, None, 5, true, Some(0.5), 60, 1.0, 1.0, 1.0, 1.0, false)
        .unwrap();
    assert!(res_bq_lin.iter().all(|r| r.score.is_finite()), "Linear fusion must not emit NaN");

    // 2. PQ negative dense scores & linear fusion
    let mut col_pq = NativeCollection::new("pq_neg".to_string(), dim, Metric::Cosine, None, false).unwrap();
    col_pq.insert(docs, vecs).unwrap();
    col_pq.train_pq(Some(4), None).unwrap();
    let res_pq = col_pq
        .query(Some(&q), None, None, None, None, None, 5, false, None, 60, 1.0, 1.0, 1.0, 1.0, false)
        .unwrap();
    assert_eq!(res_pq.len(), 5);
    assert_eq!(res_pq[0].id, "d0", "Un-reranked PQ docs must not beat -0.1 score");
    assert!(res_pq.iter().all(|r| r.score.is_finite() && r.score < 0.0));

    let res_pq_lin = col_pq
        .query(Some(&q), Some("match keyword"), None, None, None, None, 5, true, Some(0.5), 60, 1.0, 1.0, 1.0, 1.0, false)
        .unwrap();
    assert!(res_pq_lin.iter().all(|r| r.score.is_finite()), "PQ linear fusion must not emit NaN");
}

#[test]
fn test_rayon_64_plus_query_and_batch_dimension_mismatch() {
    use _sutradb::distance::simd::try_batch_distances;
    use _sutradb::error::SutraError;

    let mut col = NativeCollection::new("rayon_dim".to_string(), 4, Metric::Cosine, None, false).unwrap();
    let mut docs = Vec::new();
    let mut vecs = Vec::new();
    for i in 0..70 {
        docs.push(NativeDocument {
            id: format!("d{}", i),
            namespace: None,
            text: "doc".into(),
            metadata: json!({}),
            sparse_vector: None,
            colbert_tokens: None,
        });
        vecs.push(vec![1.0, 0.0, 0.0, 0.0]);
    }
    col.insert(docs, vecs.clone()).unwrap();

    let bad_q = vec![1.0, 0.0, 0.0];
    let err = col.query(Some(&bad_q), None, None, None, None, None, 5, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap_err();
    assert!(matches!(err, SutraError::DimensionMismatch { expected: 4, got: 3 }));

    col.enable_sq8();
    assert!(matches!(
        col.query(Some(&bad_q), None, None, None, None, None, 5, false, None, 60, 1.0, 1.0, 1.0, 1.0, false),
        Err(SutraError::DimensionMismatch { expected: 4, got: 3 })
    ));

    col.enable_bq();
    assert!(matches!(
        col.query(Some(&bad_q), None, None, None, None, None, 5, false, None, 60, 1.0, 1.0, 1.0, 1.0, false),
        Err(SutraError::DimensionMismatch { expected: 4, got: 3 })
    ));

    assert!(matches!(
        try_batch_distances(&bad_q, &vecs, Metric::Cosine, false),
        Err(SutraError::DimensionMismatch { expected: 3, got: 4 })
    ));
}

#[test]
fn test_h2_no_panics_on_malformed_inputs_and_atomic_batch() {
    use _sutradb::distance::pq::{PQCodebook, PQConfig};
    use _sutradb::error::SutraError;
    use _sutradb::sparse::SparseVector;
    use _sutradb::storage::{MmapVectorStorage, SutraHeader, HEADER_MAGIC_V4};

    // 1. PQCodebook::train validation
    let vecs = vec![vec![1.0, 2.0, 3.0, 4.0]];
    assert!(PQCodebook::train(&vecs, 4, PQConfig { m: 0, ..Default::default() }).is_err());
    assert!(PQCodebook::train(&vecs, 4, PQConfig { m: 8, ..Default::default() }).is_err());
    assert!(PQCodebook::train(&vecs, 4, PQConfig { m: 3, ..Default::default() }).is_err());
    assert!(PQCodebook::train(&[vec![1.0, 2.0]], 4, PQConfig { m: 2, ..Default::default() }).is_err());

    // 2. SparseVector::try_new
    assert!(matches!(
        SparseVector::try_new(vec![1, 2], vec![1.0]),
        Err(SutraError::DimensionMismatch { expected: 2, got: 1 })
    ));

    // 3. Atomic batch insert_internal on bad vector or bad colbert token dim
    let mut col = NativeCollection::new("atomic_batch".to_string(), 4, Metric::Cosine, None, false).unwrap();
    let err_vec = col.insert(
        vec![
            NativeDocument { id: "ok".into(), namespace: None, text: "ok".into(), metadata: json!({}), sparse_vector: None, colbert_tokens: None },
            NativeDocument { id: "bad".into(), namespace: None, text: "bad".into(), metadata: json!({}), sparse_vector: None, colbert_tokens: None },
        ],
        vec![vec![1.0, 0.0, 0.0, 0.0], vec![1.0, 0.0]],
    );
    assert!(matches!(err_vec, Err(SutraError::DimensionMismatch { expected: 4, got: 2 })));
    assert_eq!(col.count(), 0);
    assert!(col.documents.is_empty());

    let err_cb = col.insert(
        vec![
            NativeDocument { id: "ok".into(), namespace: None, text: "ok".into(), metadata: json!({}), sparse_vector: None, colbert_tokens: None },
            NativeDocument { id: "bad_cb".into(), namespace: None, text: "bad".into(), metadata: json!({}), sparse_vector: None, colbert_tokens: Some(vec![vec![1.0, 2.0]]) },
        ],
        vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]],
    );
    assert!(matches!(err_cb, Err(SutraError::DimensionMismatch { expected: 4, got: 2 })));
    assert_eq!(col.count(), 0);

    // 4. ColBERT query dimension checks
    assert!(matches!(
        col.query_colbert(&[vec![1.0, 2.0]], None, None, 5),
        Err(SutraError::DimensionMismatch { expected: 4, got: 2 })
    ));
    assert!(matches!(
        col.query(None, None, None, Some(&[vec![1.0, 2.0]]), None, None, 5, false, None, 60, 1.0, 1.0, 1.0, 1.0, false),
        Err(SutraError::DimensionMismatch { expected: 4, got: 2 })
    ));

    // 5. MmapVectorStorage overflow / invalid quant_mode / metadata mismatch
    let tmp = tempdir().unwrap();
    let bad_qm_path = tmp.path().join("bad_qm.sutra");
    let mut hdr_bytes = SutraHeader {
        magic: *HEADER_MAGIC_V4,
        doc_count: 1,
        dimension: 4,
        metric: "cosine".into(),
        metadata_length: 2,
        crc32: 0,
        quant_mode: 9,
    }
    .to_bytes();
    let mut file_bytes = hdr_bytes.to_vec();
    file_bytes.extend_from_slice(&[0u8; 32]);
    std::fs::write(&bad_qm_path, &file_bytes).unwrap();
    assert!(matches!(MmapVectorStorage::open(&bad_qm_path), Err(SutraError::InvalidHeader(_))));

    // Overflow u32::MAX * u32::MAX
    let overflow_path = tmp.path().join("overflow.sutra");
    hdr_bytes = SutraHeader::new(u32::MAX, u32::MAX, "cosine", 0, 0, 0).to_bytes();
    std::fs::write(&overflow_path, hdr_bytes).unwrap();
    assert!(matches!(MmapVectorStorage::open(&overflow_path), Err(SutraError::InvalidHeader(_))));

    // Metadata count mismatch with valid CRC32
    let meta_mismatch_path = tmp.path().join("meta_mismatch.sutra");
    let vecs_raw = vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
    let bad_meta = br#"[{"id":"only_one","text":"a","metadata":{}}]"#;
    _sutradb::storage::BinaryStorage::write_f32(&meta_mismatch_path, &vecs_raw, 2, 4, "cosine", bad_meta).unwrap();
    let mut col_load = NativeCollection::new("meta_mismatch".to_string(), 4, Metric::Cosine, Some(meta_mismatch_path), false).unwrap();
    assert!(matches!(col_load.load::<PathBuf>(None), Err(SutraError::InvalidHeader(_))));
}

#[test]
fn test_hnsw_filtered_recall_above_acorn_threshold() {
    let mut col = NativeCollection::new("hnsw_filtered".to_string(), 4, Metric::Cosine, None, false).unwrap();
    let mut docs = Vec::new();
    let mut vecs = Vec::new();
    for i in 0..1000 {
        let is_rare = i >= 400; // 60% selectivity (> 2% ACORN threshold)
        docs.push(NativeDocument {
            id: format!("doc_{}", i),
            namespace: None,
            text: format!("doc {}", i),
            metadata: json!({"tag": if is_rare { "rare_cluster" } else { "blocked" }}),
            sparse_vector: None,
            colbert_tokens: None,
        });
        if is_rare {
            vecs.push(vec![0.01 * ((i % 10) as f32), 1.0, 0.0, 0.0]);
        } else {
            vecs.push(vec![1.0, 0.01 * ((i % 10) as f32), 0.0, 0.0]);
        }
    }
    col.insert(docs, vecs).unwrap();
    col.build_hnsw(Some(HNSWConfig {
        m: 16,
        m0: 32,
        ef_construction: 64,
        ef_search: 32,
        ml: 1.0 / (16.0f64).ln(),
        seed: 42,
    }))
    .unwrap();

    // Query near blocked cluster [1, 0, 0, 0] with filter tag=rare_cluster
    let filter = json!({"tag": "rare_cluster"});
    let hits = col
        .query(Some(&[1.0, 0.0, 0.0, 0.0]), None, None, None, None, Some(&filter), 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, true)
        .unwrap();
    assert_eq!(hits.len(), 10, "Filtered HNSW must traverse through masked-out nodes to return top_k=10 results");
    assert!(hits.iter().all(|h| h.metadata["tag"] == "rare_cluster"));
}

#[test]
fn test_hnsw_delete_cleans_asymmetric_incoming_edges() {
    let mut hnsw = HNSWIndex::new(HNSWConfig {
        m: 2,
        m0: 2,
        ef_construction: 16,
        ef_search: 16,
        ml: 1.0 / (2.0f64).ln(),
        seed: 7,
    });
    let mut vectors = Vec::new();
    for i in 0..35 {
        vectors.push(normalize_copy(&[((i % 7) + 1) as f32, ((i / 7) + 1) as f32, 0.3, 0.1]));
    }
    for (i, v) in vectors.iter().enumerate() {
        hnsw.insert(i as u32, v, &vectors, Metric::Cosine, true).unwrap();
    }

    let deleted_ids = [0u32, 5, 10, 15, 20];
    for &del_id in &deleted_ids {
        assert!(hnsw.delete_node(del_id, &vectors, Metric::Cosine, true));
        assert!(hnsw.tombstones.contains(del_id));
        assert!(hnsw.node_level(del_id).is_none());
    }

    let hits = hnsw.search(&vectors[1], &vectors, 10, 16, Metric::Cosine, true, None).unwrap();
    assert!(!hits.is_empty());
    for (id, _) in hits {
        assert!(!deleted_ids.contains(&id), "Deleted node {} returned by search", id);
    }

    // Compacting HNSW tombstones scrubs all dangling edges across flat layers
    hnsw.compact_tombstones();
    for layer in &hnsw.layers {
        for &del_id in &deleted_ids {
            assert!(layer.get(del_id as usize).is_none_or(|v| v.is_empty()));
            for nbrs in layer {
                assert!(!nbrs.contains(&del_id), "Dangling edge to {} remained after compaction", del_id);
            }
        }
    }
}

#[test]
fn test_filter_regex_not_complex_exists_and_type_parity() {
    let mut col = NativeCollection::new("filter_parity".to_string(), 4, Metric::Cosine, None, false).unwrap();
    let docs = vec![
        NativeDocument {
            id: "d0".into(),
            namespace: None,
            text: "alpha".into(),
            metadata: json!({
                "name": "foo-123",
                "tags": ["rust", "db"],
                "scores": [10, 100],
                "count": 1.0,
                "user": {"name": "alice"},
                "empty_arr": []
            }),
            sparse_vector: None,
            colbert_tokens: None,
        },
        NativeDocument {
            id: "d1".into(),
            namespace: None,
            text: "beta".into(),
            metadata: json!({
                "name": "bar-456",
                "tags": ["python"],
                "scores": [10, 20],
                "count": 2,
                "user": null,
                "empty_arr": [1]
            }),
            sparse_vector: None,
            colbert_tokens: None,
        },
    ];
    col.insert(docs, vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]]).unwrap();

    // $regex match and invalid regex
    let q = vec![1.0, 0.0, 0.0, 0.0];
    let rx = col.query(Some(&q), None, None, None, None, Some(&json!({"name": {"$regex": "^foo-\\d+$"}})), 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap();
    assert_eq!(rx.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), vec!["d0"]);

    let rx_bad = col.query(Some(&q), None, None, None, None, Some(&json!({"name": {"$regex": "[unclosed"}})), 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap();
    assert!(rx_bad.is_empty());

    // $not over complex operators ($contains and $regex)
    let not_contains = col.query(Some(&q), None, None, None, None, Some(&json!({"$not": {"tags": {"$contains": "rust"}}})), 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap();
    assert_eq!(not_contains.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), vec!["d1"]);

    let not_regex = col.query(Some(&q), None, None, None, None, Some(&json!({"$not": {"name": {"$regex": "^foo"}}})), 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap();
    assert_eq!(not_regex.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), vec!["d1"]);

    // $exists on nested object & empty array
    let exists_user = col.query(Some(&q), None, None, None, None, Some(&json!({"user": {"$exists": true}})), 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap();
    assert_eq!(exists_user.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), vec!["d0"]);

    let exists_empty = col.query(Some(&q), None, None, None, None, Some(&json!({"empty_arr": {"$exists": true}})), 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap();
    assert_eq!(exists_empty.len(), 2);

    // Numeric 1 == 1.0 and array-element comparison parity with/without complex ops
    let eq_int = col.query(Some(&q), None, None, None, None, Some(&json!({"count": 1})), 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap();
    assert_eq!(eq_int.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), vec!["d0"]);

    let eq_int_complex = col.query(Some(&q), None, None, None, None, Some(&json!({"count": 1, "name": {"$regex": "foo"}})), 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap();
    assert_eq!(eq_int_complex.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), vec!["d0"]);

    let arr_gt = col.query(Some(&q), None, None, None, None, Some(&json!({"scores": {"$gt": 50}, "name": {"$regex": ".*"}})), 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap();
    assert_eq!(arr_gt.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), vec!["d0"]);

    // Dotted array index path ("scores.1" == 100)
    let dotted_arr = col.query(Some(&q), None, None, None, None, Some(&json!({"scores.1": 100})), 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap();
    assert_eq!(dotted_arr.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), vec!["d0"]);
}

#[test]
fn test_bm25_delete_updates_idf_and_avdl_without_oob() {
    let mut col = NativeCollection::new("bm25_del".to_string(), 2, Metric::Cosine, None, false).unwrap();
    col.insert(
        vec![
            NativeDocument { id: "d0".into(), namespace: None, text: "rareterm alpha".into(), metadata: json!({}), sparse_vector: None, colbert_tokens: None },
            NativeDocument { id: "d1".into(), namespace: None, text: "common beta".into(), metadata: json!({}), sparse_vector: None, colbert_tokens: None },
            NativeDocument { id: "d2".into(), namespace: None, text: "common gamma".into(), metadata: json!({}), sparse_vector: None, colbert_tokens: None },
        ],
        vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.5, 0.5]],
    )
    .unwrap();
    assert_eq!(col.bm25.doc_count, 3);

    col.delete(&["d0".to_string()]).unwrap();
    assert_eq!(col.bm25.doc_count, 2);
    // Deleted term must not match
    let res_deleted = col.query(None, Some("rareterm"), None, None, None, None, 5, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap();
    assert!(res_deleted.is_empty());

    // Surviving doc 2 must still score without OOB panic
    let res_surv = col.query(None, Some("gamma"), None, None, None, None, 5, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap();
    assert_eq!(res_surv.len(), 1);
    assert_eq!(res_surv[0].id, "d2");

    // Inserting a new doc after deletion must assign unique slot index without collision
    col.insert(
        vec![NativeDocument { id: "d3".into(), namespace: None, text: "delta unique".into(), metadata: json!({}), sparse_vector: None, colbert_tokens: None }],
        vec![vec![1.0, 0.0]],
    )
    .unwrap();
    assert_eq!(col.bm25.doc_count, 3);
    let res_new = col.query(None, Some("delta"), None, None, None, None, 5, false, None, 60, 1.0, 1.0, 1.0, 1.0, false).unwrap();
    assert_eq!(res_new.len(), 1);
    assert_eq!(res_new[0].id, "d3");
}

#[test]
fn test_ivf_cosine_normalized_centroids_and_bq_euclidean_guard() {
    let mut col = NativeCollection::new("ivf_cos".to_string(), 4, Metric::Cosine, None, false).unwrap();
    let mut docs = Vec::new();
    let mut vecs = Vec::new();
    for i in 0..32 {
        docs.push(NativeDocument {
            id: format!("d{}", i),
            namespace: None,
            text: format!("doc {}", i),
            metadata: json!({}),
            sparse_vector: None,
            colbert_tokens: None,
        });
        let angle = (i as f32) * 0.1;
        vecs.push(vec![angle.cos(), angle.sin(), 0.1, 0.0]);
    }
    col.insert(docs, vecs).unwrap();
    col.build_ivf(Some(_sutradb::index::ivf::IVFConfig {
        n_lists: 4,
        nprobe: 2,
        kmeans_iters: 15,
        seed: 42,
    }))
    .unwrap();

    let ivf = col.ivf.as_ref().unwrap();
    assert_eq!(ivf.metric, Metric::Cosine);
    for c in &ivf.centroids {
        let norm: f32 = c.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "Cosine IVF centroid must be unit-normalized, got {}", norm);
    }

    let q = vec![1.0, 0.0, 0.1, 0.0];
    let hits = col.query(Some(&q), None, None, None, None, None, 5, false, None, 60, 1.0, 1.0, 1.0, 1.0, true).unwrap();
    assert_eq!(hits[0].id, "d0");
    assert!(ivf.search(&[1.0, 0.0], &col.vectors, 5, Metric::Cosine, true, None).is_err());

    // BQ + Euclidean guard: distinct magnitudes in same positive orthant must rank by exact Euclidean distance
    let mut col_euc = NativeCollection::new("bq_euc_guard".to_string(), 4, Metric::Euclidean, None, false).unwrap();
    col_euc
        .insert(
            vec![
                NativeDocument { id: "far".into(), namespace: None, text: "far".into(), metadata: json!({}), sparse_vector: None, colbert_tokens: None },
                NativeDocument { id: "near".into(), namespace: None, text: "near".into(), metadata: json!({}), sparse_vector: None, colbert_tokens: None },
            ],
            vec![vec![100.0, 100.0, 100.0, 100.0], vec![1.0, 1.0, 1.0, 1.0]],
        )
        .unwrap();
    col_euc.enable_bq();
    let euc_hits = col_euc
        .query(Some(&[1.0, 1.0, 1.0, 1.0]), None, None, None, None, None, 2, false, None, 60, 1.0, 1.0, 1.0, 1.0, false)
        .unwrap();
    assert_eq!(euc_hits[0].id, "near");
}

#[test]
fn test_secondary_index_type_separation_and_query_parity() {
    let mut idx = _sutradb::filter::SecondaryMetadataIndex::new();
    let metas = [
        json!({"text": "a", "flag": "true", "code": "1", "arr": ["true", "1"]}),
        json!({"text": "b", "flag": true, "code": 1, "arr": [true, 1.0]}),
        json!({"text": "c", "flag": false, "code": 1.0, "arr": [false, -0.0]}),
        json!({"text": "d", "flag": "false", "code": 0, "arr": ["false", 0]}),
        json!({"text": "e", "status": "null"}),
    ];
    for (i, m) in metas.iter().enumerate() {
        idx.index_document(i as u32, m);
    }

    // 1. Direct SecondaryMetadataIndex exactness and type separation
    let cases = [
        (json!({"flag": true}), vec![1]),
        (json!({"flag": "true"}), vec![0]),
        (json!({"flag": false}), vec![2]),
        (json!({"flag": "false"}), vec![3]),
        (json!({"code": "1"}), vec![0]),
        (json!({"code": 1}), vec![1, 2]),
        (json!({"code": 1.0}), vec![1, 2]),
        (json!({"code": -0.0}), vec![3]),
        (json!({"flag": {"$eq": true}}), vec![1]),
        (json!({"flag": {"$ne": "true"}}), vec![1, 2, 3, 4]),
        (json!({"flag": {"$in": [true]}}), vec![1]),
        (json!({"flag": {"$nin": ["true"]}}), vec![1, 2, 3, 4]),
        (json!({"code": {"$in": [1.0]}}), vec![1, 2]),
        (json!({"code": {"$nin": ["1"]}}), vec![1, 2, 3, 4]),
        (json!({"arr": true}), vec![1]),
        (json!({"arr": "true"}), vec![0]),
        (json!({"arr": 1}), vec![1]),
        (json!({"arr": "1"}), vec![0]),
        (json!({"arr": 0.0}), vec![2, 3]),
    ];

    for (filter, expected) in &cases {
        let (bm, is_exact) = idx.evaluate_filter_checked(Some(filter)).unwrap();
        assert!(is_exact, "Expected exact index eval for {}", filter);
        let got: Vec<u32> = bm.iter().collect();
        assert_eq!(&got, expected, "SecondaryMetadataIndex mismatch for {}", filter);
    }

    // Non-object elements in $and / $or must mark exact = false (Superset)
    let (_, and_non_obj_exact) = idx.evaluate_filter_checked(Some(&json!({"$and": [123]}))).unwrap();
    assert!(!and_non_obj_exact, "$and with non-object element must return Superset");
    let (_, or_non_obj_exact) = idx
        .evaluate_filter_checked(Some(&json!({"$or": [{"flag": true}, 123]})))
        .unwrap();
    assert!(!or_non_obj_exact, "$or with non-object element must return Superset");
    let (_, not_and_non_obj_exact) = idx
        .evaluate_filter_checked(Some(&json!({"$not": {"$and": [123]}})))
        .unwrap();
    assert!(!not_and_non_obj_exact, "$not over $and with non-object must return Superset");

    // Removal must only remove the deleted document's typed key without touching other types
    idx.remove_document(0);
    let (bm_after_del, _) = idx.evaluate_filter_checked(Some(&json!({"flag": true}))).unwrap();
    assert_eq!(bm_after_del.iter().collect::<Vec<_>>(), vec![1]);
    let (bm_str_after_del, _) = idx.evaluate_filter_checked(Some(&json!({"flag": "true"}))).unwrap();
    assert!(bm_str_after_del.is_empty());

    // 2. NativeCollection::query vs FilterEngine bypass parity across all cases
    let mut col = NativeCollection::new("type_parity".to_string(), 2, Metric::Cosine, None, false).unwrap();
    let docs: Vec<NativeDocument> = metas
        .iter()
        .enumerate()
        .map(|(i, m)| NativeDocument {
            id: format!("d{}", i),
            namespace: None,
            text: format!("doc {}", i),
            metadata: m.clone(),
            sparse_vector: None,
            colbert_tokens: None,
        })
        .collect();
    let vecs = vec![vec![1.0, 0.0]; docs.len()];
    col.insert(docs, vecs).unwrap();

    let q = vec![1.0, 0.0];
    for (filter, expected_indices) in &cases {
        let mut direct_ids: Vec<String> = col
            .query(Some(&q), None, None, None, None, Some(filter), 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, false)
            .unwrap()
            .into_iter()
            .map(|r| r.id)
            .collect();
        direct_ids.sort();

        let bypass_filter = json!({"$and": [filter, {"text": {"$regex": ".*"}}]});
        let mut bypass_ids: Vec<String> = col
            .query(Some(&q), None, None, None, None, Some(&bypass_filter), 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, false)
            .unwrap()
            .into_iter()
            .map(|r| r.id)
            .collect();
        bypass_ids.sort();

        let expected_ids: Vec<String> = expected_indices.iter().map(|i| format!("d{}", i)).collect();
        assert_eq!(direct_ids, expected_ids, "Collection direct query mismatch for {}", filter);
        assert_eq!(direct_ids, bypass_ids, "Collection direct vs bypass mismatch for {}", filter);
    }
}

#[test]
fn test_native_stats_includes_enable_wal_flag() {
    let tmp = tempdir().unwrap();
    let wal_col = NativeCollection::new(
        "wal_on".to_string(),
        4,
        Metric::Cosine,
        Some(tmp.path().join("wal_on.sutra")),
        true,
    )
    .unwrap();
    assert_eq!(wal_col.stats()["enable_wal"], true);

    let mem_col = NativeCollection::new(
        "wal_off".to_string(),
        4,
        Metric::Cosine,
        None,
        false,
    )
    .unwrap();
    assert_eq!(mem_col.stats()["enable_wal"], false);
}

#[test]
fn test_native_load_rejects_invalid_metric_header() {
    use _sutradb::storage::BinaryStorage;

    let tmp = tempdir().unwrap();
    let bad_path = tmp.path().join("bad_metric.sutra");
    let meta = serde_json::to_vec(&vec![json!({"id": "d1", "text": "x", "metadata": {}})]).unwrap();
    BinaryStorage::write_f32(&bad_path, &[1.0, 0.0], 1, 2, "bogus_metric", &meta).unwrap();

    let mut col = NativeCollection::new("bad_metric".to_string(), 2, Metric::Cosine, None, false).unwrap();
    let err = col.load(Some(&bad_path)).unwrap_err();
    assert!(
        err.to_string().contains("Unsupported metric"),
        "Expected Unsupported metric error, got: {}",
        err
    );
}

#[test]
fn test_wal_replay_ignores_corrupt_oversized_length_without_oom() {
    use std::io::Write;
    use _sutradb::storage::wal::{WalRecord, WriteAheadLog};

    let tmp = tempdir().unwrap();
    let wal_path = tmp.path().join("corrupt_len.wal");
    let mut wal = WriteAheadLog::open(&wal_path).unwrap();
    wal.append(&WalRecord {
        op: "delete".to_string(),
        docs: Vec::new(),
        ids: vec!["d1".to_string()],
    })
    .unwrap();
    drop(wal);

    // Append a corrupt header claiming 500MB payload, with only 10 bytes present
    let mut f = std::fs::OpenOptions::new().append(true).open(&wal_path).unwrap();
    f.write_all(&500_000_000u32.to_le_bytes()).unwrap();
    f.write_all(&0u32.to_le_bytes()).unwrap();
    f.write_all(b"0123456789").unwrap();
    drop(f);

    let mut wal2 = WriteAheadLog::open(&wal_path).unwrap();
    let recs = wal2.replay().unwrap();
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].ids, vec!["d1"]);
}

#[test]
fn test_simd_unaligned_and_sq8_parity() {
    use _sutradb::distance::simd::{dot_product, euclidean_distance_squared};
    use _sutradb::distance::sq8::{sq8_asymmetric_dot_slice, SQ8Vector};

    for &dim in &[0usize, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 128, 131] {
        let a: Vec<f32> = (0..dim).map(|i| ((i * 17 + 3) % 41) as f32 * 0.1 - 2.0).collect();
        let b: Vec<f32> = (0..dim).map(|i| ((i * 29 + 5) % 37) as f32 * 0.1 - 1.5).collect();

        let ref_dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let ref_l2: f32 = a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum();

        assert!(
            (dot_product(&a, &b) - ref_dot).abs() < 1e-3,
            "dot parity mismatch at dim={}",
            dim
        );
        assert!(
            (euclidean_distance_squared(&a, &b) - ref_l2).abs() < 1e-3,
            "l2 parity mismatch at dim={}",
            dim
        );

        let sq = SQ8Vector::quantize(&b);
        let q_sum: f32 = a.iter().sum();
        let ref_sq8: f32 = sq.min_val * q_sum
            + sq.scale
                * a.iter()
                    .zip(sq.data.iter())
                    .map(|(q, &byte)| q * (byte as f32))
                    .sum::<f32>();
        let simd_sq8 = sq8_asymmetric_dot_slice(&sq.data, sq.min_val, sq.scale, &a, q_sum).unwrap();
        assert!(
            (simd_sq8 - ref_sq8).abs() < 1e-3,
            "sq8 parity mismatch at dim={}",
            dim
        );
    }
}

#[test]
fn test_mmap_fp32_ram_eviction_on_quantization() {
    let tmp = tempdir().unwrap();
    let sutra_path = tmp.path().join("evict_test.sutra");
    let dim = 16;
    let n = 64;

    let mut docs = Vec::with_capacity(n);
    let mut vecs = Vec::with_capacity(n);
    for i in 0..n {
        let mut v = vec![0.0f32; dim];
        v[i % dim] = 1.0;
        v[(i + 3) % dim] = 0.25 * ((i / dim + 1) as f32);
        docs.push(NativeDocument {
            id: format!("ev_{}", i),
            namespace: None,
            text: format!("doc {}", i),
            metadata: json!({"i": i}),
            sparse_vector: None,
            colbert_tokens: None,
        });
        vecs.push(normalize_copy(&v));
    }

    let mut col = NativeCollection::new(
        "evict_col".to_string(),
        dim,
        Metric::Cosine,
        Some(sutra_path.clone()),
        false,
    )
    .unwrap();
    col.insert(docs, vecs.clone()).unwrap();
    col.save::<PathBuf>(None).unwrap();
    drop(col);

    let mut reloaded = NativeCollection::new(
        "evict_col".to_string(),
        dim,
        Metric::Cosine,
        Some(sutra_path),
        false,
    )
    .unwrap();
    reloaded.load::<PathBuf>(None).unwrap();
    assert!(reloaded.mmap_storage.is_some());
    assert!(!reloaded.vectors_evicted);
    assert_eq!(reloaded.vectors.len(), n);

    reloaded.enable_bq();
    assert!(reloaded.vectors_evicted, "FP32 arena must be evicted when BQ enabled over mmap");
    assert!(reloaded.vectors.is_empty(), "Evicted FP32 arena must hold 0 bytes");
    assert_eq!(reloaded.stats()["vector_memory_bytes"].as_u64().unwrap(), (n * 8) as u64);

    let hits = reloaded
        .query(
            Some(&vecs[0]),
            None,
            None,
            None,
            None,
            None,
            3,
            false,
            None,
            60,
            1.0,
            1.0,
            1.0,
            1.0,
            false,
        )
        .unwrap();
    assert_eq!(hits[0].id, "ev_0");
}

#[test]
fn test_hnsw_filtered_recall_1pct_selectivity() {
    let n = 5_000usize;
    let dim = 32usize;
    let mut col = NativeCollection::new("hnsw_1pct".to_string(), dim, Metric::Cosine, None, false).unwrap();

    let mut docs = Vec::with_capacity(n);
    let mut vecs = Vec::with_capacity(n);
    for i in 0..n {
        let mut v = vec![0.0f32; dim];
        for (d, slot) in v.iter_mut().enumerate().take(dim) {
            let phase = ((i * 13 + d * 29) % 200) as f32 / 100.0 - 1.0;
            *slot = phase;
        }
        // Make every 100th doc (50 docs total = 1% selectivity) match `rare = true`
        let is_rare = i % 100 == 0;
        if is_rare {
            v[0] += 0.35;
        }
        docs.push(NativeDocument {
            id: format!("d_{}", i),
            namespace: None,
            text: format!("record {}", i),
            metadata: json!({"rare": is_rare, "idx": i}),
            sparse_vector: None,
            colbert_tokens: None,
        });
        vecs.push(normalize_copy(&v));
    }

    col.insert(docs, vecs.clone()).unwrap();
    col.build_hnsw(Some(HNSWConfig {
        m: 16,
        m0: 32,
        ef_construction: 200,
        ef_search: 64,
        ml: 1.0 / (16.0f64).ln(),
        seed: 42,
    }))
    .unwrap();

    let filter = json!({"rare": true});
    let hnsw = col.hnsw.as_ref().unwrap();
    let filter_bm = col.metadata_index.evaluate_filter(Some(&filter)).unwrap();
    assert_eq!(filter_bm.len(), 50, "Expected exact 1% selectivity (50 docs)");

    let mut matched_top10 = 0usize;
    let num_queries = 20usize;
    for q_idx in 0..num_queries {
        let mut q = vec![0.0f32; dim];
        for (d, slot) in q.iter_mut().enumerate().take(dim) {
            *slot = ((q_idx * 37 + d * 19) % 200) as f32 / 100.0 - 1.0;
        }
        q[0] += 0.4;
        let q_norm = normalize_copy(&q);

        // Exact ground truth among rare docs
        let exact_hits = col
            .query(Some(&q_norm), None, None, None, None, Some(&filter), 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, false)
            .unwrap();
        let exact_set: std::collections::HashSet<&str> = exact_hits.iter().map(|h| h.id.as_str()).collect();

        // Direct HNSW filtered bitmap search
        let hnsw_hits = hnsw
            .search_with_bitmap(&q_norm, &col.vectors, 10, 64, Metric::Cosine, true, Some(&filter_bm))
            .unwrap();
        assert_eq!(hnsw_hits.len(), 10);
        for (id, _) in &hnsw_hits {
            assert!(filter_bm.contains(*id));
            if exact_set.contains(col.documents[*id as usize].id.as_str()) {
                matched_top10 += 1;
            }
        }

        // Collection-level query with use_ann=true also matches >= 95%
        let col_hits = col
            .query(Some(&q_norm), None, None, None, None, Some(&filter), 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, true)
            .unwrap();
        assert_eq!(col_hits.len(), 10);
        assert!(col_hits.iter().all(|h| h.metadata["rare"] == true));
    }

    let recall = matched_top10 as f64 / (num_queries * 10) as f64;
    assert!(recall >= 0.95, "Expected >= 95% HNSW Recall@10 at 1% selectivity, got {:.2}%", recall * 100.0);
}

#[test]
fn test_wal_batch_group_commit_and_partial_tail_recovery() {
    use std::io::Write;
    use _sutradb::storage::wal::{WalRecord, WriteAheadLog};

    let tmp = tempdir().unwrap();
    let wal_path = tmp.path().join("group_commit.wal");
    let mut wal = WriteAheadLog::open_with_sync(&wal_path, false).unwrap();

    let batch = vec![
        WalRecord {
            op: "insert".to_string(),
            docs: vec![json!({
                "id": "b1",
                "text": "batched one",
                "metadata": {"k": 1},
                "vector": [1.0, 0.0, 0.5, 0.25]
            })],
            ids: Vec::new(),
        },
        WalRecord {
            op: "insert".to_string(),
            docs: vec![json!({
                "id": "b2",
                "text": "batched two",
                "metadata": {"k": 2},
                "vector": [0.0, 1.0, 0.25, 0.5]
            })],
            ids: Vec::new(),
        },
        WalRecord {
            op: "delete".to_string(),
            docs: Vec::new(),
            ids: vec!["b1".to_string()],
        },
    ];

    wal.append_batch(&batch).unwrap();
    // Mix legacy JSON record into the same WAL stream to confirm dual decoding
    wal.append_value(&json!({"op": "update", "doc": {"id": "b2", "text": "json updated"}}))
        .unwrap();
    wal.flush().unwrap();
    drop(wal);

    let valid_len = std::fs::metadata(&wal_path).unwrap().len();

    // Simulate crash leaving partial trailing frame after valid batch
    let mut raw = std::fs::OpenOptions::new().append(true).open(&wal_path).unwrap();
    raw.write_all(&64u32.to_le_bytes()).unwrap();
    raw.write_all(&0xDEAD_BEEFu32.to_le_bytes()).unwrap();
    raw.write_all(&[0xABu8; 19]).unwrap();
    drop(raw);

    assert!(std::fs::metadata(&wal_path).unwrap().len() > valid_len);

    let mut wal_recover = WriteAheadLog::open(&wal_path).unwrap();
    let replayed = wal_recover.replay().unwrap();
    assert_eq!(replayed.len(), 4);
    assert_eq!(replayed[0].op, "insert");
    assert_eq!(replayed[0].docs[0]["id"], "b1");
    assert_eq!(replayed[1].docs[0]["id"], "b2");
    assert_eq!(replayed[2].op, "delete");
    assert_eq!(replayed[2].ids, vec!["b1"]);
    assert_eq!(replayed[3].op, "update");
    assert_eq!(replayed[3].docs[0]["text"], "json updated");
    assert_eq!(
        std::fs::metadata(&wal_path).unwrap().len(),
        valid_len,
        "Partial trailing bytes after batch write must be truncated back to valid frame boundary"
    );
}

#[test]
fn test_instant_restart_preserves_hnsw_bq_pq() {
    use _sutradb::distance::simd::normalize_copy;
    use _sutradb::storage::index_sidecar_path;

    let tmp = tempdir().unwrap();
    let col_path = tmp.path().join("instant_restart.sutra");
    let dim = 32;
    let n = 128;

    let mut col = NativeCollection::new(
        "instant_restart".to_string(),
        dim,
        Metric::Cosine,
        Some(col_path.clone()),
        false,
    )
    .unwrap();

    let mut docs = Vec::with_capacity(n);
    let mut vecs = Vec::with_capacity(n);
    for i in 0..n {
        let mut v = vec![0.0f32; dim];
        for (d, slot) in v.iter_mut().enumerate().take(dim) {
            *slot = (((i * 31 + d * 17) % 100) as f32 / 50.0) - 1.0;
        }
        docs.push(NativeDocument {
            id: format!("doc_{:03}", i),
            namespace: None,
            text: format!("instant restart document {}", i),
            metadata: json!({"idx": i, "bucket": i % 4}),
            sparse_vector: None,
            colbert_tokens: None,
        });
        vecs.push(normalize_copy(&v));
    }

    col.insert(docs, vecs.clone()).unwrap();
    col.build_hnsw(Some(HNSWConfig {
        m: 16,
        m0: 32,
        ef_construction: 64,
        ef_search: 48,
        ..HNSWConfig::default()
    }))
    .unwrap();
    col.enable_bq();
    col.train_pq(Some(4), Some(128)).unwrap();
    col.enable_pq().unwrap();

    let mut q_raw = vec![0.0f32; dim];
    for (d, slot) in q_raw.iter_mut().enumerate().take(dim) {
        *slot = (((7 * 43 + d * 29) % 100) as f32 / 50.0) - 1.0;
    }
    let query_vec = normalize_copy(&q_raw);

    let hnsw_before = col
        .query(Some(&query_vec), None, None, None, None, None, 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, true)
        .unwrap();
    let pq_before = col
        .query(Some(&query_vec), None, None, None, None, None, 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, false)
        .unwrap();

    col.save::<PathBuf>(None).unwrap();
    drop(col);
    assert!(index_sidecar_path(&col_path).exists());

    // Cold reload into a brand-new NativeCollection without rebuilding HNSW, BQ, or PQ
    let mut reloaded = NativeCollection::new(
        "instant_restart".to_string(),
        dim,
        Metric::Cosine,
        Some(col_path.clone()),
        false,
    )
    .unwrap();
    reloaded.load::<PathBuf>(None).unwrap();

    assert!(reloaded.hnsw.is_some());
    assert!(reloaded.use_bq);
    assert!(reloaded.bq_centroid.is_some());
    assert_eq!(reloaded.bq_vectors.len(), n);
    assert!(reloaded.use_pq);
    assert!(reloaded.pq_codebook.is_some());
    assert_eq!(reloaded.pq_vectors.len(), n);

    let hnsw_after = reloaded
        .query(Some(&query_vec), None, None, None, None, None, 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, true)
        .unwrap();
    let pq_after = reloaded
        .query(Some(&query_vec), None, None, None, None, None, 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, false)
        .unwrap();

    let hnsw_ids_before: Vec<&str> = hnsw_before.iter().map(|r| r.id.as_str()).collect();
    let hnsw_ids_after: Vec<&str> = hnsw_after.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(hnsw_ids_before, hnsw_ids_after);

    let pq_ids_before: Vec<&str> = pq_before.iter().map(|r| r.id.as_str()).collect();
    let pq_ids_after: Vec<&str> = pq_after.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(pq_ids_before, pq_ids_after);

    // Also verify BQ-only save -> load top-10 exact parity without enable_bq()
    let bq_path = tmp.path().join("bq_only.sutra");
    let mut bq_col = NativeCollection::new(
        "bq_only".to_string(),
        dim,
        Metric::Cosine,
        Some(bq_path.clone()),
        false,
    )
    .unwrap();
    let bq_docs: Vec<NativeDocument> = (0..n)
        .map(|i| NativeDocument {
            id: format!("bq_{:03}", i),
            namespace: None,
            text: format!("bq {}", i),
            metadata: json!({}),
            sparse_vector: None,
            colbert_tokens: None,
        })
        .collect();
    bq_col.insert(bq_docs, vecs).unwrap();
    bq_col.enable_bq();
    let bq_before = bq_col
        .query(Some(&query_vec), None, None, None, None, None, 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, false)
        .unwrap();
    bq_col.save::<PathBuf>(None).unwrap();
    drop(bq_col);

    let mut bq_reloaded = NativeCollection::new(
        "bq_only".to_string(),
        dim,
        Metric::Cosine,
        Some(bq_path),
        false,
    )
    .unwrap();
    bq_reloaded.load::<PathBuf>(None).unwrap();
    assert!(bq_reloaded.use_bq);
    let bq_after = bq_reloaded
        .query(Some(&query_vec), None, None, None, None, None, 10, false, None, 60, 1.0, 1.0, 1.0, 1.0, false)
        .unwrap();
    let bq_ids_before: Vec<&str> = bq_before.iter().map(|r| r.id.as_str()).collect();
    let bq_ids_after: Vec<&str> = bq_after.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(bq_ids_before, bq_ids_after);
}

#[test]
fn test_sidecar_ivf_colbert_corruption_and_legacy_fallback() {
    use _sutradb::index::ivf::IVFConfig;
    use _sutradb::storage::index_sidecar_path;

    let tmp = tempdir().unwrap();
    let col_path = tmp.path().join("ivf_colbert.sutra");
    let dim = 8;

    let mut col = NativeCollection::new(
        "ivf_colbert".to_string(),
        dim,
        Metric::Cosine,
        Some(col_path.clone()),
        false,
    )
    .unwrap();

    let mut docs = Vec::new();
    let mut vecs = Vec::new();
    for i in 0..32 {
        let mut v = vec![0.1f32; dim];
        v[i % dim] = 1.0;
        let tok = v.clone();
        docs.push(NativeDocument {
            id: format!("ic_{}", i),
            namespace: None,
            text: format!("text {}", i),
            metadata: json!({}),
            sparse_vector: None,
            colbert_tokens: Some(vec![tok]),
        });
        vecs.push(v);
    }
    col.insert(docs, vecs).unwrap();
    col.build_ivf(Some(IVFConfig {
        n_lists: 4,
        nprobe: 2,
        kmeans_iters: 10,
        seed: 7,
    }))
    .unwrap();
    col.colbert_index.train_centroids(4, 10).unwrap();

    let q = vec![1.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1];
    let ivf_before = col
        .query(Some(&q), None, None, None, None, None, 5, false, None, 60, 1.0, 1.0, 1.0, 1.0, true)
        .unwrap();
    col.save::<PathBuf>(None).unwrap();
    drop(col);

    let idx_file = index_sidecar_path(&col_path);
    assert!(idx_file.exists());

    // Reload cleanly -> IVF and ColBERT centroids preserved
    let mut reloaded = NativeCollection::new(
        "ivf_colbert".to_string(),
        dim,
        Metric::Cosine,
        Some(col_path.clone()),
        false,
    )
    .unwrap();
    reloaded.load::<PathBuf>(None).unwrap();
    assert!(reloaded.ivf.is_some());
    assert!(reloaded.colbert_index.is_trained);
    assert!(reloaded.colbert_index.centroids.is_some());
    let ivf_after = reloaded
        .query(Some(&q), None, None, None, None, None, 5, false, None, 60, 1.0, 1.0, 1.0, 1.0, true)
        .unwrap();
    assert_eq!(
        ivf_before.iter().map(|r| &r.id).collect::<Vec<_>>(),
        ivf_after.iter().map(|r| &r.id).collect::<Vec<_>>()
    );

    // Corrupt a payload byte inside .sutra.idx -> must error on section CRC32 mismatch
    drop(reloaded);
    let mut raw_idx = std::fs::read(&idx_file).unwrap();
    let last = raw_idx.len() - 1;
    raw_idx[last] ^= 0xFF;
    std::fs::write(&idx_file, &raw_idx).unwrap();
    let mut corrupt_loader = NativeCollection::new(
        "ivf_colbert".to_string(),
        dim,
        Metric::Cosine,
        Some(col_path.clone()),
        false,
    )
    .unwrap();
    assert!(corrupt_loader.load::<PathBuf>(None).is_err());
    drop(corrupt_loader);

    // Remove .sutra.idx -> graceful legacy V2/V3/V4 load fallback still loads all docs
    std::fs::remove_file(&idx_file).unwrap();
    let mut legacy_loader = NativeCollection::new(
        "ivf_colbert".to_string(),
        dim,
        Metric::Cosine,
        Some(col_path),
        false,
    )
    .unwrap();
    let loaded_count = legacy_loader.load::<PathBuf>(None).unwrap();
    assert_eq!(loaded_count, 32);
    assert!(legacy_loader.ivf.is_none());
}

#[test]
fn test_parallel_hnsw_batch_recall() {
    use _sutradb::distance::simd::normalize_copy;
    use _sutradb::index::hnsw::{HNSWConfig, HNSWIndex};
    use rand::{rngs::StdRng, Rng, SeedableRng};

    let n = 2000;
    let dim = 64;
    let mut rng = StdRng::seed_from_u64(42);
    // Clustered embeddings (standard ANN geometry; modulo-periodic sequences lack local neighborhood structure)
    let centers: Vec<Vec<f32>> = (0..20)
        .map(|_| (0..dim).map(|_| rng.gen_range(-1.0f32..1.0f32)).collect())
        .collect();
    let mut vecs: Vec<Vec<f32>> = Vec::with_capacity(n);
    for i in 0..n {
        let c = &centers[i % centers.len()];
        let v: Vec<f32> = c.iter().map(|&x| x + rng.gen_range(-0.35f32..0.35f32)).collect();
        vecs.push(normalize_copy(&v));
    }

    let cfg = HNSWConfig {
        m: 32,
        m0: 64,
        ef_construction: 200,
        ef_search: 128,
        ml: 1.0 / (32.0f64).ln(),
        seed: 42,
    };

    let mut seq_index = HNSWIndex::new(cfg.clone());
    for (i, v) in vecs.iter().enumerate() {
        seq_index.insert(i as u32, v, &vecs, Metric::Cosine, true).unwrap();
    }

    let mut par_index = HNSWIndex::new(cfg);
    let doc_ids: Vec<u32> = (0..n as u32).collect();
    par_index
        .build_batch(&doc_ids, &vecs, Metric::Cosine, true)
        .unwrap();
    assert_eq!(par_index.active_count(), n);

    let mut seq_hits = 0usize;
    let mut par_hits = 0usize;
    let num_queries = 40;
    for q_idx in 0..num_queries {
        let c = &centers[q_idx % centers.len()];
        let q: Vec<f32> = c.iter().map(|&x| x + rng.gen_range(-0.35f32..0.35f32)).collect();
        let q_norm = normalize_copy(&q);

        let mut exact: Vec<(u32, f32)> = vecs
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let s: f32 = q_norm.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
                (i as u32, s)
            })
            .collect();
        exact.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let truth: std::collections::HashSet<u32> = exact.iter().take(10).map(|&(id, _)| id).collect();

        for (id, _) in seq_index
            .search(&q_norm, &vecs, 10, 128, Metric::Cosine, true, None)
            .unwrap()
        {
            if truth.contains(&id) {
                seq_hits += 1;
            }
        }

        for (id, _) in par_index
            .search(&q_norm, &vecs, 10, 128, Metric::Cosine, true, None)
            .unwrap()
        {
            if truth.contains(&id) {
                par_hits += 1;
            }
        }
    }

    let seq_recall = seq_hits as f64 / (num_queries * 10) as f64;
    let par_recall = par_hits as f64 / (num_queries * 10) as f64;
    eprintln!(
        "HNSW Recall@10 (2K x 64d): sequential={:.2}%, parallel={:.2}%",
        seq_recall * 100.0,
        par_recall * 100.0
    );
    assert!(
        par_recall >= 0.98,
        "Expected >= 98% parallel HNSW Recall@10, got {:.2}% (seq={:.2}%)",
        par_recall * 100.0,
        seq_recall * 100.0
    );
}

#[test]
fn test_simd_odd_dimensions_and_nan_inf_safety() {
    use _sutradb::distance::sq8::sq8_score_slice;

    for dim in [1usize, 3, 7, 15, 17, 127] {
        let a: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.37).sin()).collect();
        let b: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.53 + 0.5).cos()).collect();

        // Scalar exact reference
        let dot_ref: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        let cos_ref = if na > 1e-12 && nb > 1e-12 {
            dot_ref / (na * nb)
        } else {
            0.0
        };
        let l2_sq_ref: f32 = a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum();
        let euc_ref = 1.0 / (1.0 + l2_sq_ref.sqrt());

        let dot_got = compute_vector_score(&a, &b, Metric::DotProduct, false).unwrap();
        let cos_got = compute_vector_score(&a, &b, Metric::Cosine, false).unwrap();
        let euc_got = compute_vector_score(&a, &b, Metric::Euclidean, false).unwrap();

        assert!(
            (dot_got - dot_ref).abs() < 1e-4,
            "dim={} dot mismatch: got={} ref={}",
            dim,
            dot_got,
            dot_ref
        );
        assert!(
            (cos_got - cos_ref).abs() < 1e-4,
            "dim={} cosine mismatch: got={} ref={}",
            dim,
            cos_got,
            cos_ref
        );
        assert!(
            (euc_got - euc_ref).abs() < 1e-4,
            "dim={} euclidean mismatch: got={} ref={}",
            dim,
            euc_got,
            euc_ref
        );

        let sq = SQ8Vector::quantize(&b);
        let q_sum: f32 = a.iter().sum();
        let sq_dot = sq8_score_slice(&sq.data, sq.min_val, sq.scale, &a, q_sum, Metric::DotProduct).unwrap();
        let sq_euc = sq8_score_slice(&sq.data, sq.min_val, sq.scale, &a, q_sum, Metric::Euclidean).unwrap();
        assert!(sq_dot.is_finite(), "dim={} sq8 dot not finite", dim);
        assert!(sq_euc.is_finite() && (0.0..=1.0).contains(&sq_euc), "dim={} sq8 euc out of range", dim);
    }

    // Zero-norm vector must safely score 0.0 for Cosine (no NaN)
    let zeros = vec![0.0f32; 17];
    let unit = vec![1.0f32; 17];
    let zero_cos = compute_vector_score(&zeros, &unit, Metric::Cosine, false).unwrap();
    assert_eq!(zero_cos, 0.0);

    // SQ8 quantization safely sanitizes NaN / Inf inputs
    let dirty_sq = SQ8Vector::quantize(&[f32::NAN, -2.0, f32::INFINITY, 2.0, f32::NEG_INFINITY]);
    assert!(dirty_sq.min_val.is_finite());
    assert!(dirty_sq.scale.is_finite());
    let all_nan_sq = SQ8Vector::quantize(&[f32::NAN, f32::INFINITY]);
    assert_eq!(all_nan_sq.min_val, 0.0);
    assert_eq!(all_nan_sq.scale, 0.0);
    assert_eq!(all_nan_sq.data, vec![0u8, 0u8]);

    // Collection insert & query reject non-finite dense vectors cleanly
    let mut col = NativeCollection::new("nan_guard".into(), 4, Metric::Cosine, None, false).unwrap();
    let doc = NativeDocument {
        id: "d_bad".into(),
        namespace: None,
        text: "bad".into(),
        metadata: json!({}),
        sparse_vector: None,
        colbert_tokens: None,
    };
    assert!(col.insert(vec![doc], vec![vec![1.0, f32::NAN, 0.0, 0.0]]).is_err());
    assert_eq!(col.count(), 0);
    assert!(col.query(Some(&[f32::INFINITY, 0.0, 0.0, 0.0]), None, None, None, None, None, 5, false, None, 60, 1.0, 0.0, 0.0, 0.0, false).is_err());
}

#[test]
fn test_corrupt_index_sidecar_pq_k0_and_hnsw_bounds_no_panic() {
    use crc32fast::Hasher;
    use _sutradb::storage::index_file::{index_sidecar_path, IDX_HEADER_SIZE};

    let tmp = tempdir().unwrap();
    let col_path = tmp.path().join("corrupt_idx.sutra");
    let mut col = NativeCollection::new("corrupt_idx".into(), 8, Metric::Cosine, Some(col_path.clone()), false).unwrap();
    let docs: Vec<NativeDocument> = (0..12)
        .map(|i| NativeDocument {
            id: format!("d{}", i),
            namespace: None,
            text: format!("doc {}", i),
            metadata: json!({}),
            sparse_vector: None,
            colbert_tokens: None,
        })
        .collect();
    let vecs: Vec<Vec<f32>> = (0..12)
        .map(|i| (0..8).map(|j| ((i * 8 + j) as f32 * 0.21).cos()).collect())
        .collect();
    col.insert(docs, vecs).unwrap();
    col.build_hnsw(None).unwrap();
    col.save(None::<&std::path::Path>).unwrap();

    let idx_path = index_sidecar_path(&col_path);
    let orig_bytes = std::fs::read(&idx_path).unwrap();
    assert!(orig_bytes.len() >= IDX_HEADER_SIZE);

    let write_single_section_sidecar = |tag: u8, payload: &[u8]| {
        let mut header = [0u8; IDX_HEADER_SIZE];
        header.copy_from_slice(&orig_bytes[..IDX_HEADER_SIZE]);
        header[24..28].copy_from_slice(&1u32.to_le_bytes()); // section_count = 1
        let mut h_hasher = Hasher::new();
        h_hasher.update(&header[0..60]);
        header[60..64].copy_from_slice(&h_hasher.finalize().to_le_bytes());

        let mut p_hasher = Hasher::new();
        p_hasher.update(payload);
        let p_crc = p_hasher.finalize();

        let mut out = Vec::with_capacity(IDX_HEADER_SIZE + 16 + payload.len());
        out.extend_from_slice(&header);
        out.extend_from_slice(&[tag, 0, 0, 0]);
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&p_crc.to_le_bytes());
        out.extend_from_slice(payload);
        std::fs::write(&idx_path, &out).unwrap();
    };

    // Case 1: Crafted valid-CRC PQ section with k == 0 (previously underflowed self.k - 1)
    let mut bad_pq = Vec::new();
    for val in [8u32, 4u32, 0u32, 2u32, 0u32] {
        // dimension=8, m=4, k=0, sub_dim=2, num_subs=0
        bad_pq.extend_from_slice(&val.to_le_bytes());
    }
    bad_pq.extend_from_slice(&4u32.to_le_bytes()); // arena_m = 4
    bad_pq.extend_from_slice(&0u64.to_le_bytes()); // codes_len = 0
    write_single_section_sidecar(4, &bad_pq);
    let mut reloaded_pq = NativeCollection::new("corrupt_idx".into(), 8, Metric::Cosine, None, false).unwrap();
    assert!(reloaded_pq.load(Some(&col_path)).is_err());

    // Case 2: Crafted valid-CRC HNSW section with out-of-bounds entry_point = 9999
    let mut bad_hnsw = Vec::new();
    for val in [16u32, 32u32, 64u32, 32u32] {
        bad_hnsw.extend_from_slice(&val.to_le_bytes());
    }
    bad_hnsw.extend_from_slice(&0.36f64.to_le_bytes());
    bad_hnsw.extend_from_slice(&42u64.to_le_bytes());
    bad_hnsw.push(1u8); // has_ep
    bad_hnsw.extend_from_slice(&9999u32.to_le_bytes()); // OOB entry_point
    bad_hnsw.extend_from_slice(&0u32.to_le_bytes()); // max_level = 0
    bad_hnsw.extend_from_slice(&1u32.to_le_bytes()); // node_levels_len = 1
    bad_hnsw.extend_from_slice(&0i32.to_le_bytes()); // level = 0
    bad_hnsw.extend_from_slice(&1u32.to_le_bytes()); // num_layers = 1
    bad_hnsw.extend_from_slice(&1u32.to_le_bytes()); // num_nodes = 1
    bad_hnsw.extend_from_slice(&0u32.to_le_bytes()); // deg = 0
    let mut empty_bm = Vec::new();
    roaring::RoaringBitmap::new().serialize_into(&mut empty_bm).unwrap();
    bad_hnsw.extend_from_slice(&(empty_bm.len() as u32).to_le_bytes());
    bad_hnsw.extend_from_slice(&empty_bm);
    write_single_section_sidecar(1, &bad_hnsw);
    let mut reloaded_hnsw = NativeCollection::new("corrupt_idx".into(), 8, Metric::Cosine, None, false).unwrap();
    assert!(reloaded_hnsw.load(Some(&col_path)).is_err());
}

#[test]
fn test_wal_drop_flushes_buffered_records() {
    let tmp = tempdir().unwrap();
    let wal_path = tmp.path().join("drop_flush.wal");
    {
        let mut wal = WriteAheadLog::open_with_sync(&wal_path, false).unwrap();
        wal.append(&WalRecord {
            op: "insert".into(),
            docs: vec![json!({"id": "buffered_doc", "text": "hello", "vector": [1.0, 0.0]})],
            ids: Vec::new(),
        })
        .unwrap();
        // Drop without calling explicit flush()
    }
    assert_eq!(WriteAheadLog::count_records_at(&wal_path), 1);
}

#[test]
fn test_v2_lazy_mmap_load_mutations_and_compact_roundtrip() {
    use _sutradb::distance::simd::normalize_copy;
    use _sutradb::distance::VectorStore;
    use _sutradb::storage::index_file::{index_sidecar_path, IDX_MAGIC, IDX_VERSION};

    let tmp = tempdir().unwrap();
    let col_path = tmp.path().join("lazy_v2.sutra");
    let dim = 16;
    let n = 64;

    let mut docs = Vec::with_capacity(n);
    let mut vecs = Vec::with_capacity(n);
    for i in 0..n {
        let mut v = vec![0.0f32; dim];
        v[i % dim] = 1.0;
        v[(i + 5) % dim] = 0.25 * ((i % 4 + 1) as f32);
        docs.push(NativeDocument {
            id: format!("doc_{:03}", i),
            namespace: if i % 10 == 0 { Some("vip".into()) } else { None },
            text: format!("zero copy mmap payload document number {}", i),
            metadata: json!({"bucket": i % 8, "score": i as f64}),
            sparse_vector: None,
            colbert_tokens: None,
        });
        vecs.push(normalize_copy(&v));
    }

    let mut col = NativeCollection::new(
        "lazy_v2".into(),
        dim,
        Metric::Cosine,
        Some(col_path.clone()),
        false,
    )
    .unwrap();
    col.insert(docs, vecs.clone()).unwrap();
    col.build_hnsw(Some(HNSWConfig {
        m: 16,
        m0: 32,
        ef_construction: 64,
        ef_search: 48,
        ..HNSWConfig::default()
    }))
    .unwrap();
    col.save::<PathBuf>(None).unwrap();
    drop(col);

    // Verify SUTRAIDX v2 header written
    let idx_bytes = std::fs::read(index_sidecar_path(&col_path)).unwrap();
    assert_eq!(&idx_bytes[0..8], IDX_MAGIC);
    let idx_ver = u32::from_le_bytes(idx_bytes[8..12].try_into().unwrap());
    assert_eq!(idx_ver, IDX_VERSION);

    // Cold reload using zero-copy mmap vectors + lazy document payloads
    let mut reloaded = NativeCollection::new(
        "lazy_v2".into(),
        dim,
        Metric::Cosine,
        Some(col_path.clone()),
        false,
    )
    .unwrap();
    let loaded_n = reloaded.load::<PathBuf>(None).unwrap();
    assert_eq!(loaded_n, n);
    assert!(reloaded.mmap_storage.is_some());
    assert!(reloaded.vectors.has_mmap_backing());
    assert!(reloaded.documents.is_lazy());
    assert_eq!(reloaded.stats()["vector_memory_bytes"].as_u64().unwrap(), 0);
    assert_eq!(
        reloaded.stats()["vector_mmap_bytes"].as_u64().unwrap(),
        (n * dim * 4) as u64
    );
    assert_eq!(reloaded.vectors.vec_slice(0), vecs[0].as_slice());

    // Filtered Roaring HNSW query + exact text/metadata payload hydration on top_k
    let q_res = reloaded
        .query(
            Some(&vecs[10]),
            None,
            None,
            None,
            None,
            Some(&json!({"bucket": 2})),
            5,
            false,
            None,
            60,
            1.0,
            1.0,
            1.0,
            1.0,
            true,
        )
        .unwrap();
    assert!(!q_res.is_empty());
    assert_eq!(q_res[0].id, "doc_010");
    assert_eq!(q_res[0].text, "zero copy mmap payload document number 10");
    assert_eq!(q_res[0].metadata["bucket"], 2);
    assert_eq!(q_res[0].namespace.as_deref(), Some("vip"));

    // Lazy get_document() + BM25 query
    let d5 = reloaded.get_document(5).unwrap();
    assert_eq!(d5.id, "doc_005");
    assert_eq!(d5.metadata["bucket"], 5);
    let bm25_hits = reloaded
        .query(
            None,
            Some("number 42"),
            None,
            None,
            None,
            None,
            3,
            false,
            None,
            60,
            1.0,
            1.0,
            1.0,
            1.0,
            false,
        )
        .unwrap();
    assert_eq!(bm25_hits[0].id, "doc_042");

    // Post-load mutations: insert new doc, update_metadata, delete, compact, save, reload
    let mut new_v = vec![0.0f32; dim];
    new_v[0] = 1.0;
    let new_v_norm = normalize_copy(&new_v);
    reloaded
        .insert(
            vec![NativeDocument {
                id: "doc_new".into(),
                namespace: Some("vip".into()),
                text: "newly appended delta document".into(),
                metadata: json!({"bucket": 99, "score": 999.0}),
                sparse_vector: None,
                colbert_tokens: None,
            }],
            vec![new_v_norm.clone()],
        )
        .unwrap();
    assert!(reloaded.update_metadata("doc_005", json!({"bucket": 77, "score": 5.0})).unwrap());
    assert_eq!(reloaded.delete(&["doc_001".into()]).unwrap(), 1);
    assert_eq!(reloaded.count(), n); // 64 - 1 + 1

    // Updated metadata filter finds doc_005 in new bucket and excludes old bucket
    let upd_hits = reloaded
        .query(
            Some(&vecs[5]),
            None,
            None,
            None,
            None,
            Some(&json!({"bucket": 77})),
            5,
            false,
            None,
            60,
            1.0,
            1.0,
            1.0,
            1.0,
            true,
        )
        .unwrap();
    assert_eq!(upd_hits.len(), 1);
    assert_eq!(upd_hits[0].id, "doc_005");

    // Compact + save + cold reload again
    reloaded.compact().unwrap();
    reloaded.save::<PathBuf>(None).unwrap();
    drop(reloaded);

    let mut reloaded2 = NativeCollection::new(
        "lazy_v2".into(),
        dim,
        Metric::Cosine,
        Some(col_path),
        false,
    )
    .unwrap();
    assert_eq!(reloaded2.load::<PathBuf>(None).unwrap(), n);
    assert!(!reloaded2.id_to_index.contains_key("doc_001"));
    let new_idx = *reloaded2.id_to_index.get("doc_new").unwrap();
    let new_doc = reloaded2.get_document(new_idx).unwrap();
    assert_eq!(new_doc.text, "newly appended delta document");
    assert_eq!(reloaded2.vectors.vec_slice(new_idx), new_v_norm.as_slice());
}

#[test]
fn test_legacy_sutra_without_v2_sidecar_and_v1_sidecar_compat() {
    use crc32fast::Hasher;
    use _sutradb::storage::index_file::{index_sidecar_path, IDX_HEADER_SIZE, IDX_VERSION_V1};
    use _sutradb::storage::MmapVectorStorage;

    let tmp = tempdir().unwrap();
    let col_path = tmp.path().join("legacy_compat.sutra");
    let dim = 8;

    let mut col = NativeCollection::new(
        "legacy_compat".into(),
        dim,
        Metric::Cosine,
        Some(col_path.clone()),
        false,
    )
    .unwrap();
    let docs: Vec<NativeDocument> = (0..16)
        .map(|i| NativeDocument {
            id: format!("leg_{}", i),
            namespace: None,
            text: format!("legacy compatibility entry {}", i),
            metadata: json!({"grp": i % 2}),
            sparse_vector: None,
            colbert_tokens: None,
        })
        .collect();
    let vecs: Vec<Vec<f32>> = (0..16)
        .map(|i| {
            let mut v = vec![0.0f32; dim];
            v[i % dim] = 1.0;
            v
        })
        .collect();
    col.insert(docs, vecs.clone()).unwrap();
    col.build_hnsw(None).unwrap();
    col.save::<PathBuf>(None).unwrap();
    drop(col);

    // 1. Delete .sutra.idx -> fallback loads legacy .sutra JSON + zero-copy mmap FP32 vectors cleanly
    let idx_path = index_sidecar_path(&col_path);
    std::fs::remove_file(&idx_path).unwrap();
    let mut no_idx = NativeCollection::new(
        "legacy_compat".into(),
        dim,
        Metric::Cosine,
        Some(col_path.clone()),
        false,
    )
    .unwrap();
    assert_eq!(no_idx.load::<PathBuf>(None).unwrap(), 16);
    assert!(!no_idx.documents.is_lazy());
    assert!(no_idx.vectors.has_mmap_backing());
    let hits = no_idx
        .query(
            Some(&vecs[3]),
            None,
            None,
            None,
            None,
            Some(&json!({"grp": 1})),
            3,
            false,
            None,
            60,
            1.0,
            1.0,
            1.0,
            1.0,
            false,
        )
        .unwrap();
    assert_eq!(hits[0].id, "leg_3");
    drop(no_idx);

    // 2. Write a minimal valid SUTRAIDX v1 sidecar (0 sections, version=1, matching header CRC)
    // and confirm v1 sidecar header is accepted with fallback document loading.
    let mmap = MmapVectorStorage::open_lazy(&col_path).unwrap();
    let mut hdr = [0u8; IDX_HEADER_SIZE];
    hdr[0..8].copy_from_slice(b"SUTRAIDX");
    hdr[8..12].copy_from_slice(&IDX_VERSION_V1.to_le_bytes());
    hdr[12..16].copy_from_slice(&16u32.to_le_bytes());
    hdr[16..20].copy_from_slice(&(dim as u32).to_le_bytes());
    hdr[20..24].copy_from_slice(&mmap.header().crc32.to_le_bytes());
    hdr[24..28].copy_from_slice(&0u32.to_le_bytes()); // section_count = 0
    let mut hasher = Hasher::new();
    hasher.update(&hdr[0..60]);
    hdr[60..64].copy_from_slice(&hasher.finalize().to_le_bytes());
    std::fs::write(&idx_path, hdr).unwrap();

    let mut v1_loader = NativeCollection::new(
        "legacy_compat".into(),
        dim,
        Metric::Cosine,
        Some(col_path),
        false,
    )
    .unwrap();
    assert_eq!(v1_loader.load::<PathBuf>(None).unwrap(), 16);
    assert!(!v1_loader.documents.is_lazy());
    assert!(v1_loader.vectors.has_mmap_backing());
}

// ============================================================================
// Phase 6A Multi-Segment LSM Storage Engine Tests
// ============================================================================

#[test]
fn test_lsm_multi_segment_flush_cross_segment_queries_and_upsert_delete_no_ghosts() {
    use _sutradb::index::hnsw::HNSWConfig;
    use _sutradb::storage::{lsm_dir_for_storage, manifest_path_for, CollectionManifest};

    let tmp = tempdir().unwrap();
    let col_path = tmp.path().join("lsm_multi.sutra");
    let dim = 16;

    let mut col = NativeCollection::new(
        "lsm_multi".into(),
        dim,
        Metric::Cosine,
        Some(col_path.clone()),
        true,
    )
    .unwrap();
    col.set_memtable_max_docs(500);
    col.build_hnsw(Some(HNSWConfig {
        m: 8,
        m0: 16,
        ef_construction: 32,
        ef_search: 32,
        ..HNSWConfig::default()
    }))
    .unwrap();

    // Insert 1,550 docs -> 3 flushed immutable sealed segments (500 each) + 50 live memtable docs
    let total = 1550;
    let mut docs = Vec::with_capacity(total);
    let mut vecs = Vec::with_capacity(total);
    for i in 0..total {
        let mut v = vec![0.05f32; dim];
        v[i % dim] = 1.0;
        let bucket = i % 100; // 1% selectivity per bucket across all 4 tiers (3 sealed + memtable)
        docs.push(NativeDocument {
            id: format!("lsm_{:04}", i),
            namespace: None,
            text: format!("segment doc {} rare_marker_{}", i, bucket),
            metadata: json!({
                "bucket": bucket,
                "seg_hint": i / 500,
                "generation": 1
            }),
            sparse_vector: None,
            colbert_tokens: None,
        });
        vecs.push(v);
    }

    let after_ins = col.insert(docs, vecs.clone()).unwrap();
    assert_eq!(after_ins, 1550);
    assert_eq!(col.sealed_segment_count(), 3);
    assert_eq!(col.count(), 1550);

    // 1. Cross-segment unfiltered HNSW query
    let mut qv = vec![0.05f32; dim];
    qv[7] = 1.0;
    let hnsw_hits = col
        .query(
            Some(&qv),
            None,
            None,
            None,
            None,
            None,
            10,
            false,
            None,
            60,
            1.0,
            0.0,
            0.0,
            0.0,
            true,
        )
        .unwrap();
    assert_eq!(hnsw_hits.len(), 10);

    // 2. Cross-segment 1%-filtered Roaring query hits sealed segments + memtable cleanly
    let filtered = col
        .query(
            Some(&qv),
            None,
            None,
            None,
            None,
            Some(&json!({"bucket": 7})),
            32,
            false,
            None,
            60,
            1.0,
            0.0,
            0.0,
            0.0,
            true,
        )
        .unwrap();
    assert_eq!(filtered.len(), 16); // indices 7, 107, ..., 1507 (last one is in memtable!)
    assert!(filtered.iter().any(|r| r.id == "lsm_1507"));
    assert!(filtered.iter().any(|r| r.id == "lsm_0007"));

    // 3. Cross-segment hybrid RRF query (vector + BM25 + filter)
    let hybrid_hits = col
        .query(
            Some(&qv),
            Some("rare_marker_7"),
            None,
            None,
            None,
            Some(&json!({"bucket": 7})),
            10,
            true,
            None,
            60,
            1.0,
            1.0,
            0.0,
            0.0,
            true,
        )
        .unwrap();
    assert_eq!(hybrid_hits.len(), 10);

    // 4. Delete across sealed Segment 1 and Segment 2 + Upsert in Segment 1 -> 0 ghost results
    assert_eq!(
        col.delete(&["lsm_0007".into(), "lsm_0507".into(), "lsm_1507".into()])
            .unwrap(),
        3
    );
    let mut up_vec = vec![0.05f32; dim];
    up_vec[7] = 1.0;
    col.upsert(
        vec![NativeDocument {
            id: "lsm_0107".into(),
            namespace: None,
            text: "updated version in memtable rare_marker_7".into(),
            metadata: json!({"bucket": 7, "generation": 2}),
            sparse_vector: None,
            colbert_tokens: None,
        }],
        vec![up_vec],
    )
    .unwrap();

    let after_mut = col
        .query(
            Some(&qv),
            None,
            None,
            None,
            None,
            Some(&json!({"bucket": 7})),
            32,
            false,
            None,
            60,
            1.0,
            0.0,
            0.0,
            0.0,
            true,
        )
        .unwrap();
    let ids: Vec<&str> = after_mut.iter().map(|r| r.id.as_str()).collect();
    assert!(!ids.contains(&"lsm_0007"));
    assert!(!ids.contains(&"lsm_0507"));
    assert!(!ids.contains(&"lsm_1507"));
    let u = after_mut.iter().find(|r| r.id == "lsm_0107").unwrap();
    assert_eq!(u.metadata["generation"], 2);
    assert_eq!(after_mut.iter().filter(|r| r.id == "lsm_0107").count(), 1);

    let lsm_dir = lsm_dir_for_storage(&col_path);
    let manifest = CollectionManifest::load(manifest_path_for(&lsm_dir)).unwrap().unwrap();
    assert_eq!(manifest.format_version, 6);
    assert_eq!(manifest.segments.len(), 3);
}

#[test]
fn test_lsm_non_blocking_background_compaction_reclaims_tombstones_cleanly() {
    let tmp = tempdir().unwrap();
    let col_path = tmp.path().join("lsm_compact.sutra");
    let dim = 8;

    let col_arc = std::sync::Arc::new(std::sync::RwLock::new({
        let mut c = NativeCollection::new(
            "lsm_compact".into(),
            dim,
            Metric::Cosine,
            Some(col_path.clone()),
            true,
        )
        .unwrap();
        c.set_memtable_max_docs(200);
        c
    }));

    // Insert 400 docs -> 2 sealed segments of 200 docs each
    {
        let mut guard = col_arc.write().unwrap();
        let docs: Vec<NativeDocument> = (0..400)
            .map(|i| NativeDocument {
                id: format!("c_{:04}", i),
                namespace: None,
                text: format!("compactable doc {}", i),
                metadata: json!({"keep": i >= 120}),
                sparse_vector: None,
                colbert_tokens: None,
            })
            .collect();
        let vecs: Vec<Vec<f32>> = (0..400)
            .map(|i| {
                let mut v = vec![0.0f32; dim];
                v[i % dim] = 1.0;
                v
            })
            .collect();
        guard.insert(docs, vecs).unwrap();
        assert_eq!(guard.sealed_segment_count(), 2);

        // Delete 100 docs from Segment 1 (50% tombstone ratio >= 0.20)
        let del_ids: Vec<String> = (0..100).map(|i| format!("c_{:04}", i)).collect();
        assert_eq!(guard.delete(&del_ids).unwrap(), 100);
        assert_eq!(guard.count(), 300);
    }

    // Spawn non-blocking background compaction and concurrently query + write to memtable
    let handle = NativeCollection::spawn_background_compaction(std::sync::Arc::clone(&col_arc), Some(0.20));

    // Concurrent read must succeed without blocking during heavy segment compaction
    {
        let rguard = col_arc.read().unwrap();
        let hits = rguard
            .query(
                Some(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                None,
                None,
                None,
                None,
                None,
                5,
                false,
                None,
                60,
                1.0,
                0.0,
                0.0,
                0.0,
                false,
            )
            .unwrap();
        assert_eq!(hits.len(), 5);
    }

    let compacted_segs = handle.join().unwrap().unwrap();
    assert_eq!(compacted_segs, 1);

    {
        let guard = col_arc.read().unwrap();
        assert_eq!(guard.count(), 300);
        // Tombstones reclaimed cleanly on compacted segment
        assert_eq!(guard.stats()["tombstones"].as_u64().unwrap(), 0);
        assert!(guard.get_document_by_id("c_0050").is_none());
        assert!(guard.get_document_by_id("c_0150").is_some());
    }

    // Superseded seg_000001 directory was removed after MANIFEST.json swap
    let segs_dir = _sutradb::storage::segments_dir_for(&_sutradb::storage::lsm_dir_for_storage(&col_path));
    assert!(!segs_dir.join("seg_000001").exists());
}

#[test]
fn test_lsm_legacy_v56_auto_migration_and_wal_lsn_crash_recovery() {
    use _sutradb::storage::{lsm_dir_for_storage, manifest_path_for, CollectionManifest};

    let tmp = tempdir().unwrap();
    let legacy_path = tmp.path().join("legacy_auto.sutra");
    let dim = 4;

    // 1. Create a legacy v5.6 single-file .sutra + .sutra.idx snapshot
    {
        let mut legacy = NativeCollection::new(
            "legacy_auto".into(),
            dim,
            Metric::Cosine,
            Some(legacy_path.clone()),
            false,
        )
        .unwrap();
        let docs: Vec<NativeDocument> = (0..10)
            .map(|i| NativeDocument {
                id: format!("leg_{}", i),
                namespace: None,
                text: format!("legacy entry {}", i),
                metadata: json!({"origin": "v5.6"}),
                sparse_vector: None,
                colbert_tokens: None,
            })
            .collect();
        let vecs = vec![vec![1.0, 0.0, 0.0, 0.0]; 10];
        legacy.insert(docs, vecs).unwrap();
        legacy.build_hnsw(None).unwrap();
        legacy.save::<PathBuf>(None).unwrap();
    }

    // 2. Open and auto-import into Segment 0 (seg_000000) without copying/rebuilding
    let lsm_dir = lsm_dir_for_storage(&legacy_path);
    assert!(!manifest_path_for(&lsm_dir).exists());

    {
        let mut col = NativeCollection::new(
            "legacy_auto".into(),
            dim,
            Metric::Cosine,
            Some(legacy_path.clone()),
            true,
        )
        .unwrap();
        assert_eq!(col.load::<PathBuf>(None).unwrap(), 10);
        let imported_meta = col.migrate_legacy_snapshot_to_segment().unwrap().unwrap();
        assert_eq!(imported_meta.segment_id, 0);
        assert_eq!(imported_meta.doc_count, 10);
        assert_eq!(col.sealed_segment_count(), 1);

        // Now flush a new memtable batch to seg_000001 + leave un-flushed LSN entries in WAL (crash sim!)
        col.set_memtable_max_docs(5);
        for batch in 0..2 {
            let docs: Vec<NativeDocument> = (0..5)
                .map(|j| NativeDocument {
                    id: format!("new_{}_{}", batch, j),
                    namespace: None,
                    text: format!("new entry {} {}", batch, j),
                    metadata: json!({"batch": batch}),
                    sparse_vector: None,
                    colbert_tokens: None,
                })
                .collect();
            let vecs = vec![vec![0.0, 1.0, 0.0, 0.0]; 5];
            col.insert(docs, vecs).unwrap();
        }
        // Memtable auto-flushed twice (batches 0 and 1); now insert 2 un-flushed docs + 1 delete in WAL only
        col.insert(
            vec![
                NativeDocument {
                    id: "crash_u1".into(),
                    namespace: None,
                    text: "unflushed crash survivors".into(),
                    metadata: json!({"wal": true}),
                    sparse_vector: None,
                    colbert_tokens: None,
                },
                NativeDocument {
                    id: "crash_u2".into(),
                    namespace: None,
                    text: "unflushed second".into(),
                    metadata: json!({"wal": true}),
                    sparse_vector: None,
                    colbert_tokens: None,
                },
            ],
            vec![vec![0.0, 0.0, 1.0, 0.0], vec![0.0, 0.0, 0.0, 1.0]],
        )
        .unwrap();
        col.delete(&["leg_0".into()]).unwrap();
    }

    // 3. Simulate cold restart after crash: load() restores sealed segments from MANIFEST.json
    // and replays ONLY WAL entries with lsn > manifest.flushed_lsn!
    {
        let mut recovered = NativeCollection::new(
            "legacy_auto".into(),
            dim,
            Metric::Cosine,
            Some(legacy_path),
            true,
        )
        .unwrap();
        assert_eq!(recovered.load::<PathBuf>(None).unwrap(), 21); // 10 (seg_0) - 1 (leg_0 deleted) + 10 (seg_1, seg_2) + 2 (WAL)
        assert_eq!(recovered.sealed_segment_count(), 3);
        assert!(recovered.get_document_by_id("leg_0").is_none());
        assert!(recovered.get_document_by_id("leg_9").is_some());
        assert!(recovered.get_document_by_id("new_1_4").is_some());
        assert!(recovered.get_document_by_id("crash_u1").is_some());
        assert!(recovered.get_document_by_id("crash_u2").is_some());

        let m = CollectionManifest::load(manifest_path_for(&lsm_dir)).unwrap().unwrap();
        assert!(m.flushed_lsn >= 2);
    }
}

fn gen_clustered_unit_dataset(
    n_docs: usize,
    dim: usize,
    n_clusters: usize,
    seed: u64,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next_f32 = || -> f32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((state >> 33) as f32) / (u32::MAX as f32);
        u * 2.0 - 1.0
    };

    let mut centroids = Vec::with_capacity(n_clusters);
    for _ in 0..n_clusters {
        let mut c: Vec<f32> = (0..dim).map(|_| next_f32()).collect();
        let norm: f32 = c.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        for x in &mut c {
            *x /= norm;
        }
        centroids.push(c);
    }

    // Scale perturbation with 1/sqrt(dim) so intra-cluster cosine (~0.85) stays dimension-invariant.
    let doc_noise = 0.65 / (dim as f32).sqrt();
    let mut docs = Vec::with_capacity(n_docs);
    for i in 0..n_docs {
        let c = &centroids[i % n_clusters];
        let mut v: Vec<f32> = c
            .iter()
            .map(|&cv| cv + doc_noise * next_f32())
            .collect();
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        for x in &mut v {
            *x /= norm;
        }
        docs.push(v);
    }

    let q_noise = 0.55 / (dim as f32).sqrt();
    let mut queries = Vec::with_capacity(25);
    for q in 0..25 {
        let c = &centroids[(q * 7) % n_clusters];
        let mut qv: Vec<f32> = c.iter().map(|&cv| cv + q_noise * next_f32()).collect();
        let norm: f32 = qv.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        for x in &mut qv {
            *x /= norm;
        }
        queries.push(qv);
    }

    (docs, queries)
}

fn build_docs_for_vectors(n: usize, prefix: &str) -> Vec<NativeDocument> {
    (0..n)
        .map(|i| NativeDocument {
            id: format!("{}_{:04}", prefix, i),
            namespace: None,
            text: format!("quantized vector doc {}", i),
            metadata: json!({"idx": i}),
            sparse_vector: None,
            colbert_tokens: None,
        })
        .collect()
}

fn recall_at_k(exact_ids: &[Vec<String>], approx_ids: &[Vec<String>], k: usize) -> f64 {
    let mut hits = 0usize;
    let mut total = 0usize;
    for (ex, ap) in exact_ids.iter().zip(approx_ids.iter()) {
        let ex_set: std::collections::HashSet<&str> = ex.iter().take(k).map(|s| s.as_str()).collect();
        let ap_set: std::collections::HashSet<&str> = ap.iter().take(k).map(|s| s.as_str()).collect();
        hits += ex_set.intersection(&ap_set).count();
        total += ex_set.len();
    }
    (hits as f64) / (total.max(1) as f64)
}

#[test]
fn test_sq8_hnsw_evicted_single_and_cold_load_recall_at_10() {
    use _sutradb::index::hnsw::{HNSWConfig, HnswQuantization};

    let tmp = tempdir().unwrap();
    let path = tmp.path().join("sq8_hnsw.sutra");
    let dim = 128;
    let n_docs = 1500;
    let (vecs, queries) = gen_clustered_unit_dataset(n_docs, dim, 30, 101);
    let docs = build_docs_for_vectors(n_docs, "sq8");

    let mut exact_ids = Vec::with_capacity(queries.len());
    let pre_save_ids: Vec<Vec<String>>;
    {
        let mut col = NativeCollection::new(
            "sq8_hnsw".into(),
            dim,
            Metric::Cosine,
            Some(path.clone()),
            false,
        )
        .unwrap();
        col.insert(docs, vecs).unwrap();

        let fp32_vec_bytes = col.vectors.heap_bytes();
        assert_eq!(fp32_vec_bytes, n_docs * dim * 4);

        for q in &queries {
            let res = col
                .query(Some(q), None, None, None, None, None, 10, false, None, 60, 1.0, 0.0, 0.0, 0.0, false)
                .unwrap();
            exact_ids.push(res.into_iter().map(|r| r.id).collect());
        }

        let cfg = HNSWConfig {
            m: 16,
            m0: 32,
            ef_construction: 200,
            ef_search: 128,
            ..HNSWConfig::default()
        };
        col.build_hnsw_with_quantization(Some(cfg), HnswQuantization::Sq8)
            .unwrap();
        col.save::<PathBuf>(None).unwrap();

        assert!(col.vectors_evicted, "SQ8-HNSW must evict FP32 vectors after save()");
        assert_eq!(col.vectors.heap_bytes(), 0);
        let stats = col.stats();
        assert_eq!(stats["vectors_evicted"], json!(true));
        assert_eq!(stats["hnsw"]["quantization"], json!("sq8"));
        let sq8_mem = stats["vector_memory_bytes"].as_u64().unwrap();
        println!(
            "SQ8-HNSW single-segment: fp32_bytes={}, sq8_vec_mem_bytes={}, ratio={:.2}x",
            fp32_vec_bytes,
            sq8_mem,
            (fp32_vec_bytes as f64) / (sq8_mem as f64)
        );
        assert!(sq8_mem < (fp32_vec_bytes as u64) / 3);

        let mut ap_ids = Vec::with_capacity(queries.len());
        for q in &queries {
            let res = col
                .query(Some(q), None, None, None, None, None, 10, false, None, 60, 1.0, 0.0, 0.0, 0.0, true)
                .unwrap();
            ap_ids.push(res.into_iter().map(|r| r.id).collect());
        }
        let recall = recall_at_k(&exact_ids, &ap_ids, 10);
        println!("SQ8-HNSW evicted single-segment Recall@10: {:.2}%", recall * 100.0);
        assert!(recall >= 0.97, "SQ8-HNSW Recall@10 must be >= 97%, got {:.2}%", recall * 100.0);
        pre_save_ids = ap_ids;
    }

    // Cold load must restore SQ8-HNSW with FP32 evicted from RAM and identical top-10 search results
    let mut loaded = NativeCollection::new(
        "sq8_hnsw".into(),
        dim,
        Metric::Cosine,
        Some(path),
        false,
    )
    .unwrap();
    assert_eq!(loaded.load::<PathBuf>(None).unwrap(), n_docs);
    assert!(loaded.vectors_evicted, "Cold load must keep FP32 vectors evicted for SQ8-HNSW");
    assert_eq!(loaded.vectors.heap_bytes(), 0);
    assert_eq!(loaded.hnsw.as_ref().unwrap().quantization, HnswQuantization::Sq8);

    let mut post_load_ids: Vec<Vec<String>> = Vec::with_capacity(queries.len());
    for q in &queries {
        let res = loaded
            .query(Some(q), None, None, None, None, None, 10, false, None, 60, 1.0, 0.0, 0.0, 0.0, true)
            .unwrap();
        post_load_ids.push(res.into_iter().map(|r| r.id).collect());
    }
    assert_eq!(pre_save_ids, post_load_ids);
}

#[test]
fn test_bq_hnsw_evicted_single_and_cold_load_recall_at_10() {
    use _sutradb::index::hnsw::{HNSWConfig, HnswQuantization};

    let tmp = tempdir().unwrap();
    let path = tmp.path().join("bq_hnsw.sutra");
    let dim = 384;
    let n_docs = 1500;
    let (vecs, queries) = gen_clustered_unit_dataset(n_docs, dim, 30, 202);
    let docs = build_docs_for_vectors(n_docs, "bq");

    // Verify BQ-HNSW rejects Metric::Euclidean explicitly
    {
        let mut euc = NativeCollection::new("euc".into(), 8, Metric::Euclidean, None, false).unwrap();
        assert!(euc.build_hnsw_with_quantization(None, HnswQuantization::Bq).is_err());
    }

    let mut exact_ids = Vec::with_capacity(queries.len());
    let pre_save_ids: Vec<Vec<String>>;
    {
        let mut col = NativeCollection::new(
            "bq_hnsw".into(),
            dim,
            Metric::Cosine,
            Some(path.clone()),
            false,
        )
        .unwrap();
        col.insert(docs, vecs).unwrap();

        let fp32_vec_bytes = col.vectors.heap_bytes();
        assert_eq!(fp32_vec_bytes, n_docs * dim * 4);

        for q in &queries {
            let res = col
                .query(Some(q), None, None, None, None, None, 10, false, None, 60, 1.0, 0.0, 0.0, 0.0, false)
                .unwrap();
            exact_ids.push(res.into_iter().map(|r| r.id).collect());
        }

        let cfg = HNSWConfig {
            m: 16,
            m0: 32,
            ef_construction: 200,
            ef_search: 256,
            ..HNSWConfig::default()
        };
        col.build_hnsw_with_quantization(Some(cfg), HnswQuantization::Bq)
            .unwrap();
        col.save::<PathBuf>(None).unwrap();

        assert!(col.vectors_evicted, "BQ-HNSW must evict FP32 vectors after save()");
        assert_eq!(col.vectors.heap_bytes(), 0);
        let stats = col.stats();
        assert_eq!(stats["vectors_evicted"], json!(true));
        assert_eq!(stats["hnsw"]["quantization"], json!("bq"));
        let bq_mem = stats["vector_memory_bytes"].as_u64().unwrap();
        println!(
            "BQ-HNSW single-segment: fp32_bytes={}, bq_vec_mem_bytes={}, ratio={:.2}x",
            fp32_vec_bytes,
            bq_mem,
            (fp32_vec_bytes as f64) / (bq_mem as f64)
        );
        assert!(bq_mem <= (fp32_vec_bytes as u64) / 20);

        let mut ap_ids = Vec::with_capacity(queries.len());
        for q in &queries {
            let res = col
                .query(Some(q), None, None, None, None, None, 10, false, None, 60, 1.0, 0.0, 0.0, 0.0, true)
                .unwrap();
            ap_ids.push(res.into_iter().map(|r| r.id).collect());
        }
        let recall = recall_at_k(&exact_ids, &ap_ids, 10);
        println!("BQ-HNSW evicted single-segment Recall@10: {:.2}%", recall * 100.0);
        assert!(recall >= 0.94, "BQ-HNSW Recall@10 must be >= 94%, got {:.2}%", recall * 100.0);
        pre_save_ids = ap_ids;
    }

    let mut loaded = NativeCollection::new(
        "bq_hnsw".into(),
        dim,
        Metric::Cosine,
        Some(path),
        false,
    )
    .unwrap();
    assert_eq!(loaded.load::<PathBuf>(None).unwrap(), n_docs);
    assert!(loaded.vectors_evicted, "Cold load must keep FP32 vectors evicted for BQ-HNSW");
    assert_eq!(loaded.vectors.heap_bytes(), 0);
    assert_eq!(loaded.hnsw.as_ref().unwrap().quantization, HnswQuantization::Bq);

    let mut post_load_ids: Vec<Vec<String>> = Vec::with_capacity(queries.len());
    for q in &queries {
        let res = loaded
            .query(Some(q), None, None, None, None, None, 10, false, None, 60, 1.0, 0.0, 0.0, 0.0, true)
            .unwrap();
        post_load_ids.push(res.into_iter().map(|r| r.id).collect());
    }
    assert_eq!(pre_save_ids, post_load_ids);
}

#[test]
fn test_quantized_hnsw_multi_segment_lsm_sq8_and_bq() {
    use _sutradb::index::hnsw::{HNSWConfig, HnswQuantization};

    for (quant, dim, ef_search, min_recall) in [
        (HnswQuantization::Sq8, 128usize, 128usize, 0.97f64),
        (HnswQuantization::Bq, 384usize, 256usize, 0.94f64),
    ] {
        let tmp = tempdir().unwrap();
        let path = tmp.path().join(format!("lsm_{}.sutra", quant.as_str()));
        let n_docs = 1200;
        let (vecs, queries) = gen_clustered_unit_dataset(n_docs, dim, 24, 303 + (dim as u64));
        let docs = build_docs_for_vectors(n_docs, "lsmq");

        let mut exact_ids = Vec::with_capacity(queries.len());
        let pre_load_ids: Vec<Vec<String>>;
        {
            let mut col = NativeCollection::new(
                "lsm_q".into(),
                dim,
                Metric::Cosine,
                Some(path.clone()),
                true,
            )
            .unwrap();
            col.set_memtable_max_docs(400);
            let cfg = HNSWConfig {
                m: 16,
                m0: 32,
                ef_construction: 200,
                ef_search,
                ..HNSWConfig::default()
            };
            col.build_hnsw_with_quantization(Some(cfg), quant).unwrap();
            col.insert(docs, vecs).unwrap();
            assert_eq!(col.sealed_segment_count(), 3);

            {
                let sealed_guard = col.sealed.read().unwrap();
                for seg in sealed_guard.iter() {
                    assert!(seg.vectors_evicted, "Segment must evict FP32 vectors in {:?}", quant);
                    assert_eq!(seg.vectors.heap_bytes(), 0);
                    assert_eq!(seg.hnsw.as_ref().unwrap().quantization, quant);
                }
            }
            let stats = col.stats();
            assert_eq!(stats["vectors_evicted"], json!(true));
            let fp32_total = (n_docs * dim * 4) as f64;
            let q_mem = stats["vector_memory_bytes"].as_u64().unwrap() as f64;
            println!(
                "LSM multi-segment {}-HNSW (dim={}): fp32_bytes={}, q_vec_mem_bytes={}, compression={:.2}x",
                quant.as_str(),
                dim,
                fp32_total as u64,
                q_mem as u64,
                fp32_total / q_mem.max(1.0)
            );

            for q in &queries {
                let res = col
                    .query(Some(q), None, None, None, None, None, 10, false, None, 60, 1.0, 0.0, 0.0, 0.0, false)
                    .unwrap();
                exact_ids.push(res.into_iter().map(|r| r.id).collect());
            }

            let mut ap_ids = Vec::with_capacity(queries.len());
            for q in &queries {
                let res = col
                    .query(Some(q), None, None, None, None, None, 10, false, None, 60, 1.0, 0.0, 0.0, 0.0, true)
                    .unwrap();
                ap_ids.push(res.into_iter().map(|r| r.id).collect());
            }
            let recall = recall_at_k(&exact_ids, &ap_ids, 10);
            println!("LSM multi-segment {}-HNSW Recall@10: {:.2}%", quant.as_str(), recall * 100.0);
            assert!(
                recall >= min_recall,
                "LSM {}-HNSW Recall@10 {:.2}% < {:.2}%",
                quant.as_str(),
                recall * 100.0,
                min_recall * 100.0
            );
            pre_load_ids = ap_ids;
        }

        // Cold load LSM MANIFEST.json and verify evicted quantized HNSW + identical top-10 results
        let mut loaded = NativeCollection::new(
            "lsm_q".into(),
            dim,
            Metric::Cosine,
            Some(path),
            true,
        )
        .unwrap();
        assert_eq!(loaded.load::<PathBuf>(None).unwrap(), n_docs);
        assert_eq!(loaded.sealed_segment_count(), 3);
        assert_eq!(loaded.stats()["vectors_evicted"], json!(true));
        {
            let sealed_guard = loaded.sealed.read().unwrap();
            for seg in sealed_guard.iter() {
                assert!(seg.vectors_evicted);
                assert_eq!(seg.vectors.heap_bytes(), 0);
                assert_eq!(seg.hnsw.as_ref().unwrap().quantization, quant);
            }
        }
        let mut post_load_ids: Vec<Vec<String>> = Vec::with_capacity(queries.len());
        for q in &queries {
            let res = loaded
                .query(Some(q), None, None, None, None, None, 10, false, None, 60, 1.0, 0.0, 0.0, 0.0, true)
                .unwrap();
            post_load_ids.push(res.into_iter().map(|r| r.id).collect());
        }
        assert_eq!(pre_load_ids, post_load_ids);
    }
}

#[test]
fn test_with_options_auto_wal_on_disk_recovers_without_save_and_honors_explicit_false() {
    use _sutradb::bm25::Analyzer;

    let tmp = tempdir().unwrap();
    let auto_path = tmp.path().join("auto_wal.sutra");
    {
        let mut col = NativeCollection::with_options(
            "auto_wal".to_string(),
            8,
            Metric::Cosine,
            Some(auto_path.clone()),
            None,
            Analyzer::default(),
        )
        .unwrap();
        assert_eq!(col.stats()["enable_wal"], json!(true));
        let docs: Vec<NativeDocument> = (0..12)
            .map(|i| NativeDocument {
                id: format!("d_{i}"),
                namespace: None,
                text: format!("durable doc {i}"),
                metadata: json!({"idx": i}),
                sparse_vector: None,
                colbert_tokens: None,
            })
            .collect();
        let vecs: Vec<Vec<f32>> = (0..12)
            .map(|i| {
                let mut v = vec![0.0f32; 8];
                v[i % 8] = 1.0;
                v
            })
            .collect();
        assert_eq!(col.insert(docs, vecs).unwrap(), 12);
        // Drop without calling save(): Drop flushes WAL and fresh open recovers 100% of docs.
    }

    let reopened = NativeCollection::with_options(
        "auto_wal".to_string(),
        8,
        Metric::Cosine,
        Some(auto_path),
        None,
        Analyzer::default(),
    )
    .unwrap();
    assert_eq!(reopened.stats()["enable_wal"], json!(true));
    assert_eq!(reopened.count(), 12);
    assert!(reopened.doc_locator.contains_key("d_11"));

    let explicit_off = NativeCollection::with_options(
        "wal_off_disk".to_string(),
        8,
        Metric::Cosine,
        Some(tmp.path().join("wal_off.sutra")),
        Some(false),
        Analyzer::default(),
    )
    .unwrap();
    assert_eq!(explicit_off.stats()["enable_wal"], json!(false));

    let in_mem = NativeCollection::with_options(
        "mem_auto".to_string(),
        8,
        Metric::Cosine,
        None,
        None,
        Analyzer::default(),
    )
    .unwrap();
    assert_eq!(in_mem.stats()["enable_wal"], json!(false));
}

#[test]
fn test_query_with_options_auto_ann_and_explicit_false() {
    use _sutradb::index::hnsw::{HNSWConfig, HnswQuantization};

    let dim = 16;
    let n = 120;
    let mut col =
        NativeCollection::new("auto_ann".into(), dim, Metric::Cosine, None, false).unwrap();

    let mut docs = Vec::with_capacity(n);
    let mut vecs = Vec::with_capacity(n);
    for i in 0..n {
        let mut v = vec![0.0f32; dim];
        v[i % dim] = 1.0;
        v[(i * 5 + 1) % dim] += 0.25;
        v[(i + 7) % dim] += (i as f32 + 1.0) * 0.01;
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in &mut v {
            *x /= norm;
        }
        docs.push(NativeDocument {
            id: format!("a_{i}"),
            namespace: None,
            text: format!("ann document {i}"),
            metadata: json!({"i": i}),
            sparse_vector: None,
            colbert_tokens: None,
        });
        vecs.push(v);
    }
    col.insert(docs, vecs.clone()).unwrap();

    // No index built yet -> resolve_use_ann(None) is false (brute force fallback)
    assert!(!col.resolve_use_ann(None));
    let before = col
        .query_with_options(
            Some(&vecs[42]),
            None,
            None,
            None,
            None,
            None,
            5,
            false,
            None,
            60,
            1.0,
            0.0,
            0.0,
            0.0,
            None,
            None,
        )
        .unwrap();
    assert_eq!(before[0].id, "a_42");

    // Once HNSW is built, None automatically routes through ANN while Some(false) keeps brute force
    col.build_hnsw_with_quantization(
        Some(HNSWConfig {
            m: 16,
            ef_construction: 100,
            ef_search: 64,
            ..Default::default()
        }),
        HnswQuantization::Fp32,
    )
    .unwrap();
    assert!(col.resolve_use_ann(None));
    assert!(!col.resolve_use_ann(Some(false)));

    let auto_hits = col
        .query_with_options(
            Some(&vecs[42]),
            None,
            None,
            None,
            None,
            None,
            5,
            false,
            None,
            60,
            1.0,
            0.0,
            0.0,
            0.0,
            None,
            None,
        )
        .unwrap();
    let exact_hits = col
        .query_with_options(
            Some(&vecs[42]),
            None,
            None,
            None,
            None,
            None,
            5,
            false,
            None,
            60,
            1.0,
            0.0,
            0.0,
            0.0,
            Some(false),
            None,
        )
        .unwrap();
    assert_eq!(auto_hits[0].id, "a_42");
    assert_eq!(exact_hits[0].id, "a_42");
}

// ============================================================================
// Core Engine Audit Regression Tests (TDD RED -> GREEN)
// ============================================================================

#[test]
fn test_audit_insert_chunking_validation_atomic_across_memtable_boundary() {
    let tmp = tempdir().unwrap();
    let col_path = tmp.path().join("chunk_atomic.sutra");
    let mut col = NativeCollection::new(
        "chunk_atomic".into(),
        4,
        Metric::Cosine,
        Some(col_path.clone()),
        true,
    )
    .unwrap();
    col.set_memtable_max_docs(3);

    // 5 docs (> memtable_max_docs = 3): doc 4 (chunk 1) has NaN -> entire batch MUST fail atomically
    let docs_nan: Vec<NativeDocument> = (0..5)
        .map(|i| NativeDocument {
            id: format!("d_{i}"),
            namespace: None,
            text: format!("doc {i}"),
            metadata: json!({"i": i}),
            sparse_vector: None,
            colbert_tokens: None,
        })
        .collect();
    let mut vecs_nan = vec![vec![1.0, 0.0, 0.0, 0.0]; 5];
    vecs_nan[4][2] = f32::NAN;

    assert!(col.insert(docs_nan, vecs_nan).is_err());
    assert_eq!(col.count(), 0, "Chunk 0 must NOT commit when Chunk 1 fails validation");
    assert_eq!(col.sealed_segment_count(), 0);

    // Same for bad ColBERT dimension in chunk 1
    let mut docs_cb: Vec<NativeDocument> = (0..5)
        .map(|i| NativeDocument {
            id: format!("cb_{i}"),
            namespace: None,
            text: format!("cb {i}"),
            metadata: json!({}),
            sparse_vector: None,
            colbert_tokens: None,
        })
        .collect();
    docs_cb[4].colbert_tokens = Some(vec![vec![1.0, 2.0]]);
    let vecs_cb = vec![vec![1.0, 0.0, 0.0, 0.0]; 5];
    assert!(col.insert(docs_cb, vecs_cb).is_err());
    assert_eq!(col.count(), 0);
    assert_eq!(col.sealed_segment_count(), 0);

    // Reopening from disk must also see 0 records (nothing written to WAL)
    drop(col);
    let mut reopened =
        NativeCollection::new("chunk_atomic".into(), 4, Metric::Cosine, Some(col_path), true)
            .unwrap();
    let _ = reopened.load::<PathBuf>(None);
    assert_eq!(reopened.count(), 0);
}

#[test]
fn test_audit_flush_memtable_all_tombstoned_and_wal_disabled_lsn_invariant() {
    use _sutradb::storage::{lsm_dir_for_storage, manifest_path_for, CollectionManifest};

    let tmp = tempdir().unwrap();
    let path_wal = tmp.path().join("tomb_flush.sutra");
    {
        let mut col = NativeCollection::new(
            "tomb_flush".into(),
            4,
            Metric::Cosine,
            Some(path_wal.clone()),
            true,
        )
        .unwrap();
        let docs: Vec<NativeDocument> = (0..4)
            .map(|i| NativeDocument {
                id: format!("a_{i}"),
                namespace: None,
                text: format!("alpha {i}"),
                metadata: json!({}),
                sparse_vector: None,
                colbert_tokens: None,
            })
            .collect();
        col.insert(docs, vec![vec![1.0, 0.0, 0.0, 0.0]; 4]).unwrap();
        col.flush_memtable_to_segment().unwrap();

        let docs2: Vec<NativeDocument> = (0..3)
            .map(|i| NativeDocument {
                id: format!("b_{i}"),
                namespace: None,
                text: format!("beta {i}"),
                metadata: json!({}),
                sparse_vector: None,
                colbert_tokens: None,
            })
            .collect();
        col.insert(docs2, vec![vec![0.0, 1.0, 0.0, 0.0]; 3]).unwrap();
        col.delete(&["b_0".into(), "b_1".into(), "b_2".into()]).unwrap();

        // All memtable docs are tombstoned; flush must reclaim dead memtable slots & advance flushed_lsn
        assert!(col.flush_memtable_to_segment().unwrap().is_none());
        assert_eq!(col.documents.len(), 0, "All-tombstoned memtable slots should be cleared");
        assert_eq!(col.count(), 4);

        let lsm_dir = lsm_dir_for_storage(&path_wal);
        let manifest = CollectionManifest::load(manifest_path_for(&lsm_dir)).unwrap().unwrap();
        assert_eq!(manifest.flushed_lsn, col.current_lsn);
    }

    // WAL disabled: repeated flushes must keep min_lsn <= max_lsn (both 0)
    let path_nowal = tmp.path().join("nowal_flush.sutra");
    let mut col_nw = NativeCollection::new(
        "nowal_flush".into(),
        4,
        Metric::Cosine,
        Some(path_nowal),
        false,
    )
    .unwrap();
    for batch in 0..2 {
        let doc = NativeDocument {
            id: format!("nw_{batch}"),
            namespace: None,
            text: "nw".into(),
            metadata: json!({}),
            sparse_vector: None,
            colbert_tokens: None,
        };
        col_nw.insert(vec![doc], vec![vec![1.0, 0.0, 0.0, 0.0]]).unwrap();
        let meta = col_nw.flush_memtable_to_segment().unwrap().unwrap();
        assert!(
            meta.min_lsn <= meta.max_lsn,
            "min_lsn ({}) must never exceed max_lsn ({})",
            meta.min_lsn,
            meta.max_lsn
        );
    }
}

#[test]
fn test_audit_update_metadata_sealed_crash_recovery_preserves_doc() {
    let tmp = tempdir().unwrap();
    let col_path = tmp.path().join("upd_sealed_crash.sutra");

    {
        let mut col = NativeCollection::new(
            "upd_sealed_crash".into(),
            4,
            Metric::Cosine,
            Some(col_path.clone()),
            true,
        )
        .unwrap();
        col.insert(
            vec![NativeDocument {
                id: "s1".into(),
                namespace: Some("ns1".into()),
                text: "persistent sealed payload".into(),
                metadata: json!({"v": 1}),
                sparse_vector: None,
                colbert_tokens: None,
            }],
            vec![vec![0.0, 1.0, 0.0, 0.0]],
        )
        .unwrap();
        col.flush_memtable_to_segment().unwrap();

        // Mutate metadata of sealed doc; promotes to memtable + tombstones sealed slot + logs WAL "update"
        assert!(col.update_metadata("s1", json!({"v": 2})).unwrap());
        // Simulate crash before next flush/save!
    }

    let mut recovered = NativeCollection::new(
        "upd_sealed_crash".into(),
        4,
        Metric::Cosine,
        Some(col_path),
        true,
    )
    .unwrap();
    assert_eq!(recovered.load::<PathBuf>(None).unwrap(), 1);
    let doc = recovered
        .get_document_by_id("s1")
        .expect("Sealed doc updated via update_metadata must NOT vanish after crash");
    assert_eq!(doc.metadata["v"], 2);
    assert_eq!(doc.text, "persistent sealed payload");
    assert_eq!(doc.namespace.as_deref(), Some("ns1"));
    assert!(recovered.get_vector_by_id("s1").is_some());
}

#[test]
fn test_audit_migrate_legacy_snapshot_preserves_wal_and_memtable_deltas() {
    let tmp = tempdir().unwrap();
    let legacy_path = tmp.path().join("leg_delta.sutra");

    // Step 1: Write legacy v5.6 snapshot with 4 docs
    {
        let mut leg = NativeCollection::new(
            "leg_delta".into(),
            4,
            Metric::Cosine,
            Some(legacy_path.clone()),
            false,
        )
        .unwrap();
        let docs: Vec<NativeDocument> = (0..4)
            .map(|i| NativeDocument {
                id: format!("leg_{i}"),
                namespace: None,
                text: format!("legacy {i}"),
                metadata: json!({"gen": 1}),
                sparse_vector: None,
                colbert_tokens: None,
            })
            .collect();
        leg.insert(docs, vec![vec![1.0, 0.0, 0.0, 0.0]; 4]).unwrap();
        leg.save::<PathBuf>(None).unwrap();
    }

    // Step 2: Load with WAL enabled, apply delete + update + insert WITHOUT saving, then migrate!
    {
        let mut col = NativeCollection::new(
            "leg_delta".into(),
            4,
            Metric::Cosine,
            Some(legacy_path.clone()),
            true,
        )
        .unwrap();
        assert_eq!(col.load::<PathBuf>(None).unwrap(), 4);
        col.delete(&["leg_0".into()]).unwrap();
        col.update_metadata("leg_1", json!({"gen": 2})).unwrap();
        col.insert(
            vec![NativeDocument {
                id: "new_wal".into(),
                namespace: None,
                text: "new unflushed doc".into(),
                metadata: json!({"gen": 3}),
                sparse_vector: None,
                colbert_tokens: None,
            }],
            vec![vec![0.0, 1.0, 0.0, 0.0]],
        )
        .unwrap();

        col.migrate_legacy_snapshot_to_segment().unwrap();

        assert_eq!(col.count(), 4);
        assert!(col.get_document_by_id("leg_0").is_none());
        assert_eq!(col.get_document_by_id("leg_1").unwrap().metadata["gen"], 2);
        assert!(col.get_document_by_id("new_wal").is_some());
    }

    // Step 3: Crash before flushing memtable -> cold restart MUST still preserve all deltas!
    let mut reopened =
        NativeCollection::new("leg_delta".into(), 4, Metric::Cosine, Some(legacy_path), true)
            .unwrap();
    assert_eq!(reopened.load::<PathBuf>(None).unwrap(), 4);
    assert!(reopened.get_document_by_id("leg_0").is_none());
    assert_eq!(reopened.get_document_by_id("leg_1").unwrap().metadata["gen"], 2);
    assert!(reopened.get_document_by_id("new_wal").is_some());
}

#[test]
fn test_audit_load_cleans_orphan_dirs_and_restores_pq_codebook() {
    use _sutradb::storage::{lsm_dir_for_storage, segments_dir_for};

    let tmp = tempdir().unwrap();
    let path = tmp.path().join("lsm_pq_orphan.sutra");
    let dim = 8;

    {
        let mut col =
            NativeCollection::new("lsm_pq_orphan".into(), dim, Metric::Cosine, Some(path.clone()), true)
                .unwrap();
        let docs: Vec<NativeDocument> = (0..16)
            .map(|i| NativeDocument {
                id: format!("p_{i}"),
                namespace: None,
                text: format!("pq doc {i}"),
                metadata: json!({}),
                sparse_vector: None,
                colbert_tokens: None,
            })
            .collect();
        let vecs: Vec<Vec<f32>> = (0..16)
            .map(|i| {
                let mut v = vec![0.1f32; dim];
                v[i % dim] = 1.0;
                normalize_copy(&v)
            })
            .collect();
        col.insert(docs, vecs).unwrap();
        col.train_pq(Some(2), Some(16)).unwrap();
        col.flush_memtable_to_segment().unwrap();
    }

    // Plant orphan .tmp and unreferenced seg_000099 dirs simulating crash mid-flush/compaction
    let segs_dir = segments_dir_for(&lsm_dir_for_storage(&path));
    let orphan_tmp = segs_dir.join(".tmp_seg_000099");
    let orphan_seg = segs_dir.join("seg_000099");
    std::fs::create_dir_all(&orphan_tmp).unwrap();
    std::fs::create_dir_all(&orphan_seg).unwrap();
    std::fs::write(orphan_tmp.join("junk"), b"x").unwrap();
    std::fs::write(orphan_seg.join("junk"), b"y").unwrap();

    let mut loaded =
        NativeCollection::new("lsm_pq_orphan".into(), dim, Metric::Cosine, Some(path), true)
            .unwrap();
    assert_eq!(loaded.load::<PathBuf>(None).unwrap(), 16);
    assert!(!orphan_tmp.exists(), "Orphan .tmp_* dir must be cleaned on load()");
    assert!(!orphan_seg.exists(), "Unreferenced seg_* dir must be cleaned on load()");
    assert!(loaded.use_pq);
    assert!(
        loaded.pq_codebook.is_some(),
        "LSM load() must restore pq_codebook when sealed segments use PQ"
    );

    // Insert into memtable and query across sealed + memtable with PQ active
    let mut mv = vec![0.0f32; dim];
    mv[0] = 1.0;
    loaded
        .insert(
            vec![NativeDocument {
                id: "mem_pq".into(),
                namespace: None,
                text: "mem pq".into(),
                metadata: json!({}),
                sparse_vector: None,
                colbert_tokens: None,
            }],
            vec![mv.clone()],
        )
        .unwrap();
    let hits = loaded
        .query(Some(&mv), None, None, None, None, None, 5, false, None, 60, 1.0, 0.0, 0.0, 0.0, false)
        .unwrap();
    assert!(hits.iter().any(|r| r.id == "mem_pq"));
}

#[test]
fn test_audit_load_quantized_hnsw_with_unflushed_wal_no_panic() {
    use _sutradb::index::hnsw::{HNSWConfig, HnswQuantization};

    for quant in [HnswQuantization::Sq8, HnswQuantization::Bq] {
        let tmp = tempdir().unwrap();
        let path = tmp.path().join(format!("qhnsw_wal_{}.sutra", quant.as_str()));
        let dim = 32;
        let n = 40;
        let (vecs, _) = gen_clustered_unit_dataset(n, dim, 4, 77);
        let docs = build_docs_for_vectors(n, "base");

        {
            let mut col = NativeCollection::new(
                "qhnsw_wal".into(),
                dim,
                Metric::Cosine,
                Some(path.clone()),
                true,
            )
            .unwrap();
            col.insert(docs, vecs.clone()).unwrap();
            col.build_hnsw_with_quantization(Some(HNSWConfig::default()), quant)
                .unwrap();
            col.save::<PathBuf>(None).unwrap();
        }

        // Write 3 more docs ONLY to WAL (no save!)
        {
            let mut col2 = NativeCollection::new(
                "qhnsw_wal".into(),
                dim,
                Metric::Cosine,
                Some(path.clone()),
                true,
            )
            .unwrap();
            col2.load::<PathBuf>(None).unwrap();
            let mut qv = vec![0.0f32; dim];
            qv[0] = 1.0;
            col2.insert(
                vec![NativeDocument {
                    id: "wal_tail_0".into(),
                    namespace: None,
                    text: "wal tail".into(),
                    metadata: json!({}),
                    sparse_vector: None,
                    colbert_tokens: None,
                }],
                vec![qv],
            )
            .unwrap();
        }

        // Cold load with quantized HNSW + WAL tail must NOT panic on OOB VectorArena/SQ8Arena
        let mut recovered = NativeCollection::new(
            "qhnsw_wal".into(),
            dim,
            Metric::Cosine,
            Some(path),
            true,
        )
        .unwrap();
        assert_eq!(recovered.load::<PathBuf>(None).unwrap(), n + 1);
        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        let hits = recovered
            .query(Some(&q), None, None, None, None, None, 5, false, None, 60, 1.0, 0.0, 0.0, 0.0, true)
            .unwrap();
        assert!(!hits.is_empty());
        assert!(recovered.get_vector_by_id("wal_tail_0").is_some());
    }
}

#[test]
fn test_audit_hnsw_acorn_large_k_and_quantized_dim_check() {
    use _sutradb::index::hnsw::{BqHnswSource, HNSWConfig, HNSWIndex, HnswVectorSource, Sq8HnswSource};
    use _sutradb::distance::{BQArena, SQ8Arena};
    use roaring::RoaringBitmap;

    let mut hnsw = HNSWIndex::new(HNSWConfig {
        m: 8,
        m0: 16,
        ef_construction: 32,
        ef_search: 16,
        ..Default::default()
    });
    let vecs: Vec<Vec<f32>> = (0..50)
        .map(|i| {
            let angle = (i as f32) * 0.1;
            vec![angle.cos(), angle.sin(), 0.0, 0.0]
        })
        .collect();
    for (i, v) in vecs.iter().enumerate() {
        hnsw.insert(i as u32, v, &vecs, Metric::Cosine, true).unwrap();
    }
    // 5/50 = 10% selectivity (< 0.25) with k = 1500 (> 1024) previously panicked in f32::clamp(1500.0, 1024.0)!
    let mut bm = RoaringBitmap::new();
    for i in 0..5u32 {
        bm.insert(i);
    }
    let res = hnsw
        .search_with_bitmap(&vecs[0], &vecs, 1500, 16, Metric::Cosine, true, Some(&bm))
        .unwrap();
    assert_eq!(res.len(), 5);

    // Dimension mismatch checks on Sq8HnswSource & BqHnswSource prepare_query
    let sq8 = SQ8Arena::new(4);
    let sq8_src = Sq8HnswSource { arena: &sq8, metric: Metric::Cosine };
    assert!(sq8_src.prepare_query(&[1.0, 2.0]).is_err());

    let bq = BQArena::new(4);
    let bq_src = BqHnswSource { arena: &bq, centroid: None, metric: Metric::Cosine };
    assert!(bq_src.prepare_query(&[1.0, 2.0]).is_err());
}

#[test]
fn test_audit_wand_no_infinite_loop_and_nan_safety() {
    use _sutradb::sparse::{SparseIndex, SparseVector};

    // Reproduce exact WAND infinite-loop case:
    // top_k = 1; doc 0 sets threshold = 0.8 via dim 10 (weight=0.8, max=0.8).
    // Next cursors: dim 10 finishes; dim 11 has doc 1 (ub=0.4, rem=1), dim 12 has doc 5 (ub=0.4, rem=50),
    // dim 13 has doc 5 (ub=0.4, rem=2). At p_idx=2, cursors[1] (dim 12) already has current_doc=5 == pivot_doc
    // and longer remaining list than cursors[0], causing jump_idx=1 seek_to(5) to be a no-op forever!
    let mut idx = SparseIndex::new();
    idx.add_document(0, &SparseVector::new(vec![10], vec![0.8]));
    idx.add_document(1, &SparseVector::new(vec![11], vec![0.4]));
    for d in 5..60u32 {
        let w = if d == 5 { 0.4 } else { 0.1 };
        idx.add_document(d, &SparseVector::new(vec![12], vec![w]));
    }
    idx.add_document(5, &SparseVector::new(vec![13], vec![0.4]));
    idx.add_document(6, &SparseVector::new(vec![13], vec![0.1]));

    let query = SparseVector::new(vec![10, 11, 12, 13], vec![1.0, 1.0, 1.0, 1.0]);
    let hits = idx.search(&query, 1, None);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].0, 0);
    assert!((hits[0].1 - 0.8).abs() < 1e-5);

    // NaN query weight must not break WAND
    let nan_query = SparseVector::new(vec![10, 11], vec![f32::NAN, 1.0]);
    let nan_hits = idx.search(&nan_query, 2, None);
    assert_eq!(nan_hits.len(), 1);
    assert_eq!(nan_hits[0].0, 1);
}

#[test]
fn test_audit_non_hybrid_multimodal_lsm_linear_fusion_and_geo_antipodal() {
    use _sutradb::collection::{merge_segment_query_outputs, NativeSearchResult};
    use _sutradb::distance::pq::{PQCodebook, PQConfig};
    use _sutradb::distance::simd::compute_vector_score;
    use _sutradb::distance::sq8::quantize_sq8_into;
    use _sutradb::filter::{haversine_distance, SecondaryMetadataIndex};
    use _sutradb::sparse::SparseVector;
    use _sutradb::storage::SegmentQueryOutput;

    // 1. Antipodal coordinates must NOT return NaN in haversine_distance or match $geo_within
    let d_anti = haversine_distance(0.0, 0.0, 0.0, 180.0);
    assert!(d_anti.is_finite() && d_anti > 19_000_000.0);
    let meta = json!({"loc": [0.0, 180.0]});
    let filter_geo = json!({
        "loc": {"$geo_within": {"center": [0.0, 0.0], "radius_meters": 1000.0}}
    });
    assert!(!FilterEngine::evaluate(Some(&meta), Some(&filter_geo)));

    // 2. SecondaryMetadataIndex re-indexing same doc_id cleans old keys & $and preserves pruning
    let mut sidx = SecondaryMetadataIndex::new();
    sidx.index_document(0, &json!({"tenant": "old", "name": "alice"}));
    sidx.index_document(0, &json!({"tenant": "new", "name": "alice"}));
    assert!(sidx
        .evaluate_filter(Some(&json!({"tenant": "old"})))
        .unwrap()
        .is_empty());
    let (bm, exact) = sidx
        .evaluate_filter_checked(Some(&json!({
            "$and": [{"tenant": "new"}, {"name": {"$regex": "^al"}}]
        })))
        .unwrap();
    assert!(!exact);
    assert!(bm.contains(0));

    // 3. Large-scale finite cosine & SQ8 scale overflow guards
    let big = vec![1e20f32, 1e20f32, 0.0, 0.0];
    let cos = compute_vector_score(&big, &big, Metric::Cosine, false).unwrap();
    assert!((cos - 1.0).abs() < 1e-5, "Expected ~1.0, got {cos}");

    let mut sq8_out = Vec::new();
    let (_min, scale) = quantize_sq8_into(&[-1e38f32, 1e38f32], &mut sq8_out);
    assert!(scale > 0.0 && scale.is_finite());
    assert_ne!(sq8_out[0], sq8_out[1]);

    // 4. PQ rejects NaN training vectors
    assert!(PQCodebook::train_flat(&[1.0, f32::NAN, 2.0, 3.0], 2, 2, PQConfig { m: 1, k: 2, ..Default::default() }).is_err());

    // 5. merge_segment_query_outputs single-item linear fusion matches fusion::linear_score_fusion
    let single_out = SegmentQueryOutput {
        direct_hits: Vec::new(),
        dense_candidates: vec![(
            NativeSearchResult {
                id: "only".into(),
                score: 0.9,
                text: "".into(),
                metadata: json!({}),
                dense_score: Some(0.9),
                bm25_score: None,
                sparse_score: None,
                colbert_score: None,
                namespace: None,
            },
            0.9,
        )],
        bm25_candidates: Vec::new(),
        sparse_candidates: Vec::new(),
        colbert_candidates: Vec::new(),
    };
    let fused = merge_segment_query_outputs(vec![single_out], 1, Some(0.6), 60, 1.0, 1.0, 0.0, 0.0);
    assert!((fused[0].score - 0.6).abs() < 1e-5);

    // 6. Non-hybrid multimodal query on LSM collection must return dense hits (not empty)
    let tmp = tempdir().unwrap();
    let lsm_path = tmp.path().join("nonhybrid_lsm.sutra");
    let mut col = NativeCollection::new(
        "nonhybrid_lsm".into(),
        4,
        Metric::Cosine,
        Some(lsm_path),
        true,
    )
    .unwrap();
    col.set_memtable_max_docs(2);
    let sp = SparseVector::new(vec![1], vec![1.0]);
    let docs: Vec<NativeDocument> = (0..3)
        .map(|i| NativeDocument {
            id: format!("nh_{i}"),
            namespace: None,
            text: format!("text {i}"),
            metadata: json!({}),
            sparse_vector: Some(sp.clone()),
            colbert_tokens: None,
        })
        .collect();
    col.insert(docs, vec![vec![1.0, 0.0, 0.0, 0.0]; 3]).unwrap();
    let nh_hits = col
        .query(
            Some(&[1.0, 0.0, 0.0, 0.0]),
            Some("text"),
            Some(&sp),
            None,
            None,
            None,
            3,
            false,
            None,
            60,
            1.0,
            1.0,
            1.0,
            0.0,
            false,
        )
        .unwrap();
    assert_eq!(nh_hits.len(), 3, "Non-hybrid multimodal query across LSM tiers must return hits");
}

#[test]
fn test_audit_lsm_save_relocate_and_all_tombstoned_compaction() {
    let tmp = tempdir().unwrap();
    let path1 = tmp.path().join("loc1.sutra");
    let path2 = tmp.path().join("loc2.sutra");

    let mut col =
        NativeCollection::new("reloc".into(), 4, Metric::Cosine, Some(path1), true).unwrap();
    col.set_memtable_max_docs(4);
    let docs: Vec<NativeDocument> = (0..6)
        .map(|i| NativeDocument {
            id: format!("r_{i}"),
            namespace: None,
            text: format!("reloc {i}"),
            metadata: json!({}),
            sparse_vector: None,
            colbert_tokens: None,
        })
        .collect();
    col.insert(docs, vec![vec![1.0, 0.0, 0.0, 0.0]; 6]).unwrap();

    // Save to a different path must copy sealed segments cleanly
    col.save(Some(&path2)).unwrap();
    let mut loaded2 =
        NativeCollection::new("reloc".into(), 4, Metric::Cosine, Some(path2), true).unwrap();
    assert_eq!(loaded2.load::<PathBuf>(None).unwrap(), 6);

    // All-tombstoned compaction removes segment cleanly
    loaded2
        .delete(&["r_0".into(), "r_1".into(), "r_2".into(), "r_3".into(), "r_4".into(), "r_5".into()])
        .unwrap();
    loaded2.compact_segments(Some(0.5)).unwrap();
    assert_eq!(loaded2.sealed_segment_count(), 0);
    assert_eq!(loaded2.count(), 0);
}

#[test]
fn test_v602_strict_filter_validation_and_depth_cap() {
    use _sutradb::error::SutraError;
    use _sutradb::filter::MAX_FILTER_DEPTH;

    let mut col = NativeCollection::new("flt_val".into(), 4, Metric::Cosine, None, false).unwrap();
    let bad_op = json!({"score": {"$gteq": 0.5}});
    let q_vec = [1.0, 0.0, 0.0, 0.0];

    // Rejected upfront even on an empty collection
    assert!(matches!(
        col.query_with_options(
            Some(&q_vec),
            None,
            None,
            None,
            None,
            Some(&bad_op),
            5,
            false,
            None,
            60,
            1.0,
            1.0,
            1.0,
            1.0,
            None,
            None,
        ),
        Err(SutraError::InvalidQuery(_))
    ));

    col.insert(
        vec![NativeDocument {
            id: "d1".into(),
            namespace: None,
            text: "rust vector".into(),
            metadata: json!({"score": 0.9}),
            sparse_vector: None,
            colbert_tokens: None,
        }],
        vec![vec![1.0, 0.0, 0.0, 0.0]],
    )
    .unwrap();

    // Unknown field operator and unknown top-level $ operator both return InvalidQuery
    assert!(matches!(
        FilterEngine::validate(Some(&bad_op)),
        Err(SutraError::InvalidQuery(_))
    ));
    let top_bad = json!({"$bad_logical": [{"score": 0.9}]});
    assert!(matches!(
        col.query_with_options(
            Some(&q_vec),
            None,
            None,
            None,
            None,
            Some(&top_bad),
            5,
            false,
            None,
            60,
            1.0,
            1.0,
            1.0,
            1.0,
            None,
            None,
        ),
        Err(SutraError::InvalidQuery(_))
    ));

    // Nesting <= MAX_FILTER_DEPTH succeeds; > MAX_FILTER_DEPTH returns InvalidQuery
    let mut ok_filter = json!({"score": {"$gte": 0.5}});
    for _ in 0..MAX_FILTER_DEPTH {
        ok_filter = json!({"$and": [ok_filter]});
    }
    let ok_hits = col
        .query_with_options(
            Some(&q_vec),
            None,
            None,
            None,
            None,
            Some(&ok_filter),
            5,
            false,
            None,
            60,
            1.0,
            1.0,
            1.0,
            1.0,
            None,
            None,
        )
        .unwrap();
    assert_eq!(ok_hits.len(), 1);

    let too_deep = json!({"$and": [ok_filter]});
    assert!(matches!(
        col.query_with_options(
            Some(&q_vec),
            None,
            None,
            None,
            None,
            Some(&too_deep),
            5,
            false,
            None,
            60,
            1.0,
            1.0,
            1.0,
            1.0,
            None,
            None,
        ),
        Err(SutraError::InvalidQuery(_))
    ));
}

#[test]
fn test_v602_will_auto_flush_churn_background_compaction_and_wal_metrics() {
    use std::sync::{Arc, RwLock};
    use std::time::{Duration, Instant};
    use _sutradb::storage::WriteAheadLog;

    let tmp = tempdir().unwrap();
    let path = tmp.path().join("churn_auto.sutra");
    let col_arc = Arc::new(RwLock::new({
        let mut c =
            NativeCollection::new("churn_auto".into(), 4, Metric::Cosine, Some(path.clone()), true)
                .unwrap();
        c.set_memtable_max_docs(5);
        c
    }));
    {
        let mut guard = col_arc.write().unwrap();
        guard.attach_weak_handle(Arc::downgrade(&col_arc));

        // Simulate insert/delete churn keeping active count < 5 while dead slots reach >= 5.
        for i in 0..10 {
            let doc = NativeDocument {
                id: format!("ch_{i}"),
                namespace: None,
                text: format!("churn doc {i}"),
                metadata: json!({"round": i}),
                sparse_vector: None,
                colbert_tokens: None,
            };
            guard.insert(vec![doc], vec![vec![1.0, 0.0, 0.0, 0.0]]).unwrap();
            if i % 2 == 0 {
                guard.delete(&[format!("ch_{i}")]).unwrap();
            }
        }
        assert!(
            guard.documents.len() < 5,
            "Dead memtable slots should auto-flush cleanly during churn instead of growing unboundedly"
        );
        assert!(guard.sealed_segment_count() >= 1);

        // Insert enough batches to trigger >= 8 segments -> background auto-compaction
        for batch in 0..8 {
            let docs: Vec<NativeDocument> = (0..5)
                .map(|j| NativeDocument {
                    id: format!("seg_{batch}_{j}"),
                    namespace: None,
                    text: format!("segment batch {batch} item {j}"),
                    metadata: json!({"batch": batch}),
                    sparse_vector: None,
                    colbert_tokens: None,
                })
                .collect();
            let vecs = vec![vec![1.0, 0.0, 0.0, 0.0]; 5];
            guard.insert(docs, vecs).unwrap();
        }
    }

    // Wait briefly for background compaction thread to finish and release compaction_in_flight guard
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let (in_flight, segs) = {
            let g = col_arc.read().unwrap();
            (
                g.compaction_in_flight.load(std::sync::atomic::Ordering::Acquire),
                g.sealed_segment_count(),
            )
        };
        if !in_flight && segs < 8 {
            break;
        }
        assert!(Instant::now() < deadline, "Auto background compaction timed out");
        std::thread::sleep(Duration::from_millis(20));
    }

    {
        let mut g = col_arc.write().unwrap();
        assert_eq!(g.count(), 45);
        assert!(g.sealed_segment_count() < 8);
        // WriteAheadLog pending_records atomic counter tracks un-flushed entries and resets on flush
        assert_eq!(g.wal.as_ref().unwrap().pending_records(), 0);
        g.insert(
            vec![NativeDocument {
                id: "wal_cnt_1".into(),
                namespace: None,
                text: "pending record check".into(),
                metadata: json!({}),
                sparse_vector: None,
                colbert_tokens: None,
            }],
            vec![vec![0.0, 1.0, 0.0, 0.0]],
        )
        .unwrap();
        assert_eq!(g.wal.as_ref().unwrap().pending_records(), 1);
        g.flush_memtable_to_segment().unwrap();
        assert_eq!(g.wal.as_ref().unwrap().pending_records(), 0);
    }

    // Verify first_vector_dimension returns dim without scanning unrelated tail
    let wal_probe_path = tmp.path().join("probe_dim.wal");
    {
        let mut w = WriteAheadLog::open(&wal_probe_path).unwrap();
        w.append(&WalRecord {
            op: "insert".into(),
            docs: vec![json!({"id": "p1", "vector": [1.0, 2.0, 3.0, 4.0, 5.0]})],
            ids: Vec::new(),
        })
        .unwrap();
        w.append(&WalRecord {
            op: "insert".into(),
            docs: vec![json!({"id": "p2", "vector": [9.0, 8.0]})],
            ids: Vec::new(),
        })
        .unwrap();
        assert_eq!(w.pending_records(), 2);
    }
    assert_eq!(
        WriteAheadLog::first_vector_dimension(&wal_probe_path).unwrap(),
        Some(5)
    );
}

#[test]
fn test_v602_single_memtable_hybrid_wand_and_colbert() {
    use _sutradb::sparse::SparseVector;

    let mut col = NativeCollection::new("wand_mem".into(), 4, Metric::Cosine, None, false).unwrap();
    let docs: Vec<NativeDocument> = (0..64)
        .map(|i| NativeDocument {
            id: format!("doc_{i:02}"),
            namespace: None,
            text: if i == 7 { "rust simd vector hybrid".into() } else { format!("filler item {i}") },
            metadata: json!({"idx": i}),
            sparse_vector: Some(if i == 7 {
                SparseVector::new(vec![10, 20], vec![5.0, 4.0])
            } else {
                SparseVector::new(vec![100 + (i as u32 % 5)], vec![0.1])
            }),
            colbert_tokens: Some(if i == 7 {
                vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]]
            } else {
                vec![vec![0.0, 0.0, 1.0, 0.0]]
            }),
        })
        .collect();
    let vecs: Vec<Vec<f32>> = (0..64)
        .map(|i| {
            if i == 7 {
                vec![1.0, 0.0, 0.0, 0.0]
            } else {
                vec![0.0, 0.0, 1.0, 0.0]
            }
        })
        .collect();
    col.insert(docs, vecs).unwrap();

    let q_sv = SparseVector::new(vec![10, 20], vec![2.0, 2.0]);
    let q_cb = vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]];
    let hits = col
        .query_with_options(
            Some(&[1.0, 0.0, 0.0, 0.0]),
            Some("rust simd"),
            Some(&q_sv),
            Some(&q_cb),
            None,
            None,
            3,
            true,
            None,
            60,
            1.0,
            1.0,
            1.0,
            1.0,
            None,
            Some(8),
        )
        .unwrap();
    assert_eq!(hits.len(), 3);
    assert_eq!(hits[0].id, "doc_07");
}

#[test]
fn test_v603_i64_precision_filter_and_secondary_index_roundtrip() {
    use _sutradb::filter::SecondaryMetadataIndex;

    let id_base: i64 = 9_007_199_254_740_992; // 2^53 (exact f64 boundary)
    let id_plus1: i64 = 9_007_199_254_740_993; // 2^53 + 1 (loses precision in f64)
    let id_plus2: i64 = 9_007_199_254_740_994; // 2^53 + 2
    let id_neg: i64 = -9_007_199_254_740_993;

    // 1. Direct FilterEngine scalar & range evaluation preserves full 64-bit precision
    let meta_a = json!({"snowflake": id_base});
    let meta_b = json!({"snowflake": id_plus1});
    assert!(FilterEngine::evaluate(Some(&meta_b), Some(&json!({"snowflake": id_plus1}))));
    assert!(!FilterEngine::evaluate(Some(&meta_a), Some(&json!({"snowflake": id_plus1}))));
    assert!(FilterEngine::evaluate(Some(&meta_b), Some(&json!({"snowflake": {"$gt": id_base}}))));
    assert!(!FilterEngine::evaluate(Some(&meta_a), Some(&json!({"snowflake": {"$gt": id_base}}))));
    assert!(FilterEngine::evaluate(Some(&meta_a), Some(&json!({"snowflake": {"$lt": id_plus1}}))));

    // 2. SecondaryMetadataIndex B-Tree distinguishes adjacent i64 > 2^53 exactly
    let mut idx = SecondaryMetadataIndex::new();
    idx.index_document(0, &json!({"snowflake": id_base}));
    idx.index_document(1, &json!({"snowflake": id_plus1}));
    idx.index_document(2, &json!({"snowflake": id_plus2}));
    idx.index_document(3, &json!({"snowflake": id_neg}));

    let (gt_bm, exact_gt) = idx
        .evaluate_filter_checked(Some(&json!({"snowflake": {"$gt": id_base}})))
        .expect("gt filter must evaluate");
    assert!(exact_gt, "i64 $gt must execute as exact bitmap index lookup");
    assert_eq!(gt_bm.iter().collect::<Vec<_>>(), vec![1, 2]);

    let (eq_bm, exact_eq) = idx
        .evaluate_filter_checked(Some(&json!({"snowflake": id_plus1})))
        .expect("eq filter must evaluate");
    assert!(exact_eq, "i64 $eq must execute as exact bitmap index lookup");
    assert_eq!(eq_bm.iter().collect::<Vec<_>>(), vec![1]);

    // 3. Persist through LSM segment + sidecar index and query after reopen
    let dir = tempdir().unwrap();
    let col_dir = dir.path().join("i64_col");
    {
        let mut col =
            NativeCollection::new("i64_col".into(), 4, Metric::Cosine, Some(col_dir.clone()), true)
                .unwrap();
        let docs = vec![
            NativeDocument {
                id: "s_base".into(),
                namespace: None,
                text: "base".into(),
                metadata: json!({"snowflake": id_base}),
                sparse_vector: None,
                colbert_tokens: None,
            },
            NativeDocument {
                id: "s_p1".into(),
                namespace: None,
                text: "plus1".into(),
                metadata: json!({"snowflake": id_plus1}),
                sparse_vector: None,
                colbert_tokens: None,
            },
            NativeDocument {
                id: "s_p2".into(),
                namespace: None,
                text: "plus2".into(),
                metadata: json!({"snowflake": id_plus2}),
                sparse_vector: None,
                colbert_tokens: None,
            },
            NativeDocument {
                id: "s_neg".into(),
                namespace: None,
                text: "neg".into(),
                metadata: json!({"snowflake": id_neg}),
                sparse_vector: None,
                colbert_tokens: None,
            },
        ];
        col.insert(docs, vec![vec![1.0, 0.0, 0.0, 0.0]; 4]).unwrap();
        col.flush_memtable_to_segment().unwrap();
        col.close().unwrap();
    }

    let mut reopened =
        NativeCollection::new("i64_col".into(), 4, Metric::Cosine, Some(col_dir), true).unwrap();
    assert_eq!(reopened.load::<PathBuf>(None).unwrap(), 4);
    let hits = reopened
        .query_with_options(
            Some(&[1.0, 0.0, 0.0, 0.0]),
            None,
            None,
            None,
            None,
            Some(&json!({"snowflake": {"$gte": id_plus1}})),
            10,
            false,
            None,
            60,
            1.0,
            0.0,
            0.0,
            0.0,
            None,
            None,
        )
        .unwrap();
    let mut ids: Vec<String> = hits.into_iter().map(|r| r.id).collect();
    ids.sort();
    assert_eq!(ids, vec!["s_p1", "s_p2"]);
}

#[test]
fn test_v603_iso8601_date_range_indexing_and_persistence() {
    use _sutradb::filter::{parse_iso8601_epoch_ms, SecondaryMetadataIndex};

    let z = parse_iso8601_epoch_ms("2025-01-15T12:30:00Z").unwrap();
    let plus2 = parse_iso8601_epoch_ms("2025-01-15T14:30:00+02:00").unwrap();
    assert_eq!(z, plus2);
    assert!(parse_iso8601_epoch_ms("2025-01-15").is_some());
    assert!(parse_iso8601_epoch_ms("hello-world").is_none());

    let mut idx = SecondaryMetadataIndex::new();
    idx.index_document(0, &json!({"created_at": "2025-01-01"}));
    idx.index_document(1, &json!({"created_at": "2025-01-15T12:00:00Z"}));
    idx.index_document(2, &json!({"created_at": "2025-01-15T15:00:00+02:00"})); // 13:00:00Z
    idx.index_document(3, &json!({"created_at": "not-a-date"}));

    // Notice "2025-01-15T15:00:00+02:00" > "2025-01-15T12:00:00Z" chronologically (13:00Z > 12:00Z)
    let (bm, exact) = idx
        .evaluate_filter_checked(Some(&json!({"created_at": {"$gt": "2025-01-15T12:00:00Z"}})))
        .expect("date range must evaluate");
    assert!(exact, "ISO-8601 range must use exact date_numerical index");
    assert_eq!(bm.iter().collect::<Vec<_>>(), vec![2]);

    // Non-date strings remain exact-matchable via $eq, while $gt does not do lexicographic string ordering
    assert!(FilterEngine::evaluate(
        Some(&json!({"created_at": "not-a-date"})),
        Some(&json!({"created_at": "not-a-date"}))
    ));
    assert!(!FilterEngine::evaluate(
        Some(&json!({"created_at": "not-a-date"})),
        Some(&json!({"created_at": {"$gt": "a"}}))
    ));

    // Persist through .sutra.idx save/load as well as LSM segment flush
    let dir = tempdir().unwrap();
    let col_dir = dir.path().join("dates_col");
    {
        let mut col =
            NativeCollection::new("dates_col".into(), 4, Metric::Cosine, Some(col_dir.clone()), false)
                .unwrap();
        let docs = vec![
            NativeDocument {
                id: "d_old".into(),
                namespace: None,
                text: "old".into(),
                metadata: json!({"created_at": "2025-01-01T00:00:00Z"}),
                sparse_vector: None,
                colbert_tokens: None,
            },
            NativeDocument {
                id: "d_mid".into(),
                namespace: None,
                text: "mid".into(),
                metadata: json!({"created_at": "2025-01-15T12:00:00Z"}),
                sparse_vector: None,
                colbert_tokens: None,
            },
            NativeDocument {
                id: "d_tz".into(),
                namespace: None,
                text: "tz".into(),
                metadata: json!({"created_at": "2025-01-15T15:00:00+02:00"}),
                sparse_vector: None,
                colbert_tokens: None,
            },
            NativeDocument {
                id: "d_txt".into(),
                namespace: None,
                text: "txt".into(),
                metadata: json!({"created_at": "not-a-date"}),
                sparse_vector: None,
                colbert_tokens: None,
            },
        ];
        col.insert(docs, vec![vec![1.0, 0.0, 0.0, 0.0]; 4]).unwrap();
        col.save(Some(&col_dir)).unwrap();
    }

    let mut reopened =
        NativeCollection::new("dates_col".into(), 4, Metric::Cosine, Some(col_dir.clone()), false)
            .unwrap();
    assert_eq!(reopened.load(Some(&col_dir)).unwrap(), 4);
    let hits = reopened
        .query_with_options(
            Some(&[1.0, 0.0, 0.0, 0.0]),
            None,
            None,
            None,
            None,
            Some(&json!({
                "created_at": {
                    "$gte": "2025-01-15T11:00:00Z",
                    "$lte": "2025-01-15T16:00:00+02:00"
                }
            })),
            10,
            false,
            None,
            60,
            1.0,
            0.0,
            0.0,
            0.0,
            None,
            None,
        )
        .unwrap();
    let mut ids: Vec<String> = hits.into_iter().map(|r| r.id).collect();
    ids.sort();
    assert_eq!(ids, vec!["d_mid", "d_tz"]);
}

#[test]
fn test_v603_time_decay_rrf_curves_and_large_topk_m_bound() {
    use _sutradb::filter::parse_iso8601_epoch_ms;
    use _sutradb::fusion::{TimeDecayConfig, TimeDecayCurve};

    let mut col = NativeCollection::new("decay_col".into(), 4, Metric::Cosine, None, false).unwrap();
    // doc_old has higher pure cosine (1.0 vs ~0.949) so without decay it ranks #1;
    // doc_new is at origin and must win once strong Exponential time decay is enabled.
    let origin_iso = "2026-06-15T00:00:00Z";
    let origin_s = parse_iso8601_epoch_ms(origin_iso).unwrap() as f64 / 1000.0;
    let docs = vec![
        NativeDocument {
            id: "doc_old".into(),
            namespace: None,
            text: "vector release notes".into(),
            metadata: json!({"published_at": "2026-01-01T00:00:00Z"}),
            sparse_vector: None,
            colbert_tokens: None,
        },
        NativeDocument {
            id: "doc_missing".into(),
            namespace: None,
            text: "vector release notes".into(),
            metadata: json!({"tag": "no-date"}),
            sparse_vector: None,
            colbert_tokens: None,
        },
        NativeDocument {
            id: "doc_new".into(),
            namespace: None,
            text: "vector release notes".into(),
            metadata: json!({"published_at": origin_iso}),
            sparse_vector: None,
            colbert_tokens: None,
        },
    ];
    let vecs = vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.96, 0.28, 0.0, 0.0],
        vec![0.95, 0.3122, 0.0, 0.0],
    ];
    col.insert(docs, vecs).unwrap();

    let baseline = col
        .query_with_options(
            Some(&[1.0, 0.0, 0.0, 0.0]),
            None,
            None,
            None,
            None,
            None,
            3,
            false,
            None,
            60,
            1.0,
            0.0,
            0.0,
            0.0,
            None,
            None,
        )
        .unwrap();
    assert_eq!(baseline[0].id, "doc_old");

    for curve in [TimeDecayCurve::Exponential, TimeDecayCurve::Linear, TimeDecayCurve::Gaussian] {
        let cfg = TimeDecayConfig {
            field: "published_at".into(),
            scale_seconds: 86_400.0,
            origin_epoch_s: Some(origin_s),
            curve,
            weight: 0.9,
        };
        let ranked = col
            .query_with_options_and_decay(
                Some(&[1.0, 0.0, 0.0, 0.0]),
                None,
                None,
                None,
                None,
                None,
                3,
                false,
                None,
                60,
                1.0,
                0.0,
                0.0,
                0.0,
                None,
                None,
                Some(&cfg),
            )
            .unwrap();
        assert_eq!(ranked[0].id, "doc_new", "doc_new must beat older docs for {:?}", curve);
        // doc_missing receives neutral 0.5 decay (score * (1 - 0.9 + 0.9 * 0.5) = score * 0.55)
        // whereas ~165-day-old doc_old decays near 0 -> score * ~0.10, so doc_missing beats doc_old!
        assert_eq!(ranked[1].id, "doc_missing", "neutral 0.5 fallback should outrank ancient doc_old for {:?}", curve);
        assert_eq!(ranked[2].id, "doc_old");
    }

    // Verify invalid TimeDecayConfig (e.g. negative weight) is rejected cleanly
    let bad_cfg = TimeDecayConfig {
        field: "published_at".into(),
        scale_seconds: 86_400.0,
        origin_epoch_s: Some(origin_s),
        curve: TimeDecayCurve::Exponential,
        weight: 1.5,
    };
    assert!(col
        .query_with_options_and_decay(
            Some(&[1.0, 0.0, 0.0, 0.0]),
            None,
            None,
            None,
            None,
            None,
            3,
            false,
            None,
            60,
            1.0,
            0.0,
            0.0,
            0.0,
            None,
            None,
            Some(&bad_cfg),
        )
        .is_err());

    // Verify m_bound floor Fix: reciprocal_rank_fusion with top_k = 250 (> 200) must return 250 items
    let dense: Vec<f32> = (0..300).map(|i| (300 - i) as f32).collect();
    let bm25: Vec<f32> = (0..300).map(|i| (i + 1) as f32 * 0.1).collect();
    let fused = reciprocal_rank_fusion(&dense, &bm25, 250, 60, 1.0, 1.0, None);
    assert_eq!(fused.len(), 250);
}

#[test]
fn test_v603_native_collection_close_idempotent() {
    let dir = tempdir().unwrap();
    let col_path = dir.path().join("close_col.sutra");
    {
        let mut col = NativeCollection::new(
            "close_col".into(),
            4,
            Metric::Cosine,
            Some(col_path.clone()),
            true,
        )
        .unwrap();
        col.insert(
            vec![NativeDocument {
                id: "c1".into(),
                namespace: None,
                text: "close persistence".into(),
                metadata: json!({"v": 1}),
                sparse_vector: None,
                colbert_tokens: None,
            }],
            vec![vec![1.0, 0.0, 0.0, 0.0]],
        )
        .unwrap();
        col.close().unwrap();
        // Idempotent second close must not fail
        col.close().unwrap();
    }

    // NativeCollection::new automatically replays the WAL flushed by close()
    let reopened =
        NativeCollection::new("close_col".into(), 4, Metric::Cosine, Some(col_path), true).unwrap();
    assert_eq!(reopened.count(), 1);
    assert!(reopened.get_document_by_id("c1").is_some());
}
