use _sutradb::cluster::hash_ring::ConsistentHashRing;
use _sutradb::cluster::raft::{ClusterCommand, MemoryRaftCluster, RaftRole};
use _sutradb::cluster::coordinator::ClusterCoordinator;
use _sutradb::collection::{NativeCollection, NativeDocument};
use _sutradb::distance::Metric;

#[test]
fn test_distributed_hash_ring_preference_and_failover() {
    let mut ring = ConsistentHashRing::new(64);
    ring.add_node("shard-0");
    ring.add_node("shard-1");
    ring.add_node("shard-2");

    assert_eq!(ring.node_count(), 3);

    // Replicate across 2 distinct nodes
    let pref = ring.get_preference_list("user_doc_12345", 2);
    assert_eq!(pref.len(), 2);
    assert_ne!(pref[0], pref[1]);

    // Primary shard failover
    let primary = ring.get_node("user_doc_12345").unwrap().to_string();
    assert!(ring.remove_node(&primary));
    assert_eq!(ring.node_count(), 2);

    let new_primary = ring.get_node("user_doc_12345").unwrap();
    assert_ne!(new_primary, &primary);
}

#[test]
fn test_raft_3_node_election_replication_failover() {
    let cluster = MemoryRaftCluster::new(&["raft-node-1", "raft-node-2", "raft-node-3"]);

    // 1. Initial Leader Election
    assert!(cluster.elect_leader("raft-node-1"));
    {
        let leader = cluster.nodes.get("raft-node-1").unwrap().lock().unwrap();
        assert_eq!(leader.role, RaftRole::Leader);
        assert_eq!(leader.current_term, 1);
    }

    // 2. Propose CreateCollection via consensus
    let create_cmd = ClusterCommand::CreateCollection {
        name: "events".to_string(),
        dimension: 4,
        metric: "cosine".to_string(),
    };
    let commit_idx1 = cluster.propose_and_commit("raft-node-1", create_cmd).unwrap();
    assert_eq!(commit_idx1, 1);

    // 3. Propose Insert via consensus
    let docs = vec![
        NativeDocument {
            id: "evt-1".to_string(),
            namespace: Some("tenant-prod".to_string()),
            text: "High load database query timeout alert".to_string(),
            metadata: serde_json::json!({"level": "critical", "code": 500}),
            sparse_vector: None,
            colbert_tokens: None,
        }
    ];
    let vecs = vec![vec![0.9, 0.1, 0.0, 0.0]];
    let insert_cmd = ClusterCommand::Insert {
        collection: "events".to_string(),
        documents: docs,
        vectors: vecs,
    };
    let commit_idx2 = cluster.propose_and_commit("raft-node-1", insert_cmd).unwrap();
    assert_eq!(commit_idx2, 2);

    // Verify all 3 nodes have committed and applied the documents
    for id in &["raft-node-1", "raft-node-2", "raft-node-3"] {
        let node = cluster.nodes.get(*id).unwrap().lock().unwrap();
        assert_eq!(node.commit_index, 2);
        assert_eq!(node.last_applied, 2);
        assert!(node.collections.contains_key("events"));
        assert_eq!(node.collections.get("events").unwrap().count(), 1);
    }

    // 4. Leader Failover: kill raft-node-1
    {
        let mut old_leader = cluster.nodes.get("raft-node-1").unwrap().lock().unwrap();
        old_leader.role = RaftRole::Follower; // Node-1 disconnected
    }

    // Node-2 detects timeout, starts election and wins with Node-3's vote
    assert!(cluster.elect_leader("raft-node-2"));
    {
        let new_leader = cluster.nodes.get("raft-node-2").unwrap().lock().unwrap();
        assert_eq!(new_leader.role, RaftRole::Leader);
        assert_eq!(new_leader.current_term, 2);
    }

    // 5. New leader processes writes and replicates to Node-3
    let new_doc = vec![
        NativeDocument {
            id: "evt-2".to_string(),
            namespace: Some("tenant-prod".to_string()),
            text: "Auto-remediation script executed successfully".to_string(),
            metadata: serde_json::json!({"level": "info", "code": 200}),
            sparse_vector: None,
            colbert_tokens: None,
        }
    ];
    let new_vec = vec![vec![0.1, 0.9, 0.0, 0.0]];
    let insert_cmd2 = ClusterCommand::Insert {
        collection: "events".to_string(),
        documents: new_doc,
        vectors: new_vec,
    };
    let commit_idx3 = cluster.propose_and_commit("raft-node-2", insert_cmd2).unwrap();
    assert_eq!(commit_idx3, 3);

    // Verify Node-2 and Node-3 have 2 documents
    for id in &["raft-node-2", "raft-node-3"] {
        let node = cluster.nodes.get(*id).unwrap().lock().unwrap();
        assert_eq!(node.commit_index, 3);
        assert_eq!(node.collections.get("events").unwrap().count(), 2);
    }
}

#[test]
fn test_distributed_scatter_gather_query_execution() {
    let coordinator = ClusterCoordinator::new("coord-us-east", 64);

    // Setup 4 shards
    for i in 0..4 {
        let shard_id = format!("shard-{}", i);
        let col = NativeCollection::new("telemetry".to_string(), 4, Metric::Cosine, None, false).unwrap();
        coordinator.register_shard(&shard_id, col);
    }

    let mut docs = Vec::new();
    let mut vecs = Vec::new();

    for i in 0..20 {
        docs.push(NativeDocument {
            id: format!("metric-{}", i),
            namespace: Some(format!("tenant-{}", i % 3)),
            text: format!("Server metric observation #{} CPU load average", i),
            metadata: serde_json::json!({"server_id": i, "val": i * 10}),
            sparse_vector: None,
            colbert_tokens: None,
        });
        vecs.push(vec![
            (i as f32) * 0.05,
            1.0 - (i as f32) * 0.05,
            0.0,
            0.0,
        ]);
    }

    let inserted = coordinator.insert_partitioned("telemetry", docs, vecs).unwrap();
    assert_eq!(inserted, 20);
    assert_eq!(coordinator.cluster_count("telemetry"), 20);

    // Parallel scatter-gather search across all 4 shards
    let query_vec = [0.5, 0.5, 0.0, 0.0];
    let top_results = coordinator.scatter_gather_query(
        "telemetry",
        Some(&query_vec),
        Some("CPU load average"),
        None,
        None,
        None,
        None,
        5,
        true,
    ).unwrap();

    assert_eq!(top_results.len(), 5);
    for r in &top_results {
        assert!(r.text.contains("CPU load average"));
        assert!(r.score > 0.0);
    }

    // Tenant-isolated scatter-gather query (tenant-1 only)
    let tenant_results = coordinator.scatter_gather_query(
        "telemetry",
        Some(&query_vec),
        None,
        None,
        None,
        Some("tenant-1"),
        None,
        10,
        false,
    ).unwrap();

    assert!(!tenant_results.is_empty());
    for r in &tenant_results {
        assert_eq!(r.namespace.as_deref(), Some("tenant-1"));
    }
}

async fn spawn_shard_server(
    collection_name: &str,
    dim: usize,
    bearer_token: Option<&str>,
) -> (
    std::net::SocketAddr,
    tokio::sync::watch::Sender<bool>,
    tokio::task::JoinHandle<()>,
) {
    use _sutradb::grpc::auth::AuthConfig;
    use _sutradb::grpc::{SutraGrpcService, SutraServiceServer};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);

    let auth = AuthConfig::from_parts(bearer_token, None).unwrap();

    let service = SutraGrpcService::with_auth(None, auth);
    let col = NativeCollection::new(collection_name.to_string(), dim, Metric::Cosine, None, false)
        .unwrap();
    service
        .add_collection(collection_name.to_string(), col)
        .await;

    let server = SutraServiceServer::new(service);
    let (shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);

    let handle = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(server)
            .serve_with_shutdown(addr, async move {
                while !*shutdown_rx.borrow() {
                    if shutdown_rx.changed().await.is_err() {
                        break;
                    }
                }
            })
            .await
            .unwrap();
    });

    tokio::time::sleep(std::time::Duration::from_millis(60)).await;
    (addr, shutdown_tx, handle)
}

#[tokio::test]
async fn test_networked_grpc_shards_global_bm25_and_global_rrf_parity() {
    let col_name = "dist_parity";
    let dim = 4;

    // Spin up 3 live Tonic gRPC shard nodes (shard-0 guarded with Bearer token)
    let (addr0, tx0, h0) = spawn_shard_server(col_name, dim, Some("shard0-secret")).await;
    let (addr1, tx1, h1) = spawn_shard_server(col_name, dim, None).await;
    let (addr2, tx2, h2) = spawn_shard_server(col_name, dim, None).await;

    let coord = ClusterCoordinator::new("coord-net", 64);
    coord.register_remote_shard(
        "shard-0",
        col_name,
        &format!("http://{}", addr0),
        Some("shard0-secret"),
        None,
    );
    coord.register_remote_shard(
        "shard-1",
        col_name,
        &format!("http://{}", addr1),
        None,
        None,
    );
    coord.register_remote_shard(
        "shard-2",
        col_name,
        &format!("http://{}", addr2),
        None,
        None,
    );

    // Corpus with skewed rare/common terms to test global 2-phase IDF vs local IDF distortion
    let docs = vec![
        NativeDocument { id: "d0".into(), namespace: Some("ns_a".into()), text: "rust simd vector index engine".into(), metadata: serde_json::json!({"g": 1}), sparse_vector: None, colbert_tokens: None },
        NativeDocument { id: "d1".into(), namespace: Some("ns_b".into()), text: "raft consensus storage log compaction".into(), metadata: serde_json::json!({"g": 2}), sparse_vector: None, colbert_tokens: None },
        NativeDocument { id: "d2".into(), namespace: Some("ns_c".into()), text: "rust raft quantum distributed shard".into(), metadata: serde_json::json!({"g": 1}), sparse_vector: None, colbert_tokens: None },
        NativeDocument { id: "d3".into(), namespace: Some("ns_a".into()), text: "python neural sparse wand retrieval".into(), metadata: serde_json::json!({"g": 3}), sparse_vector: None, colbert_tokens: None },
        NativeDocument { id: "d4".into(), namespace: Some("ns_b".into()), text: "rust mmap binary quantization popcnt".into(), metadata: serde_json::json!({"g": 1}), sparse_vector: None, colbert_tokens: None },
        NativeDocument { id: "d5".into(), namespace: Some("ns_c".into()), text: "grpc tonic scatter gather global".into(), metadata: serde_json::json!({"g": 2}), sparse_vector: None, colbert_tokens: None },
        NativeDocument { id: "d6".into(), namespace: Some("ns_d".into()), text: "rust storage segment lsm".into(), metadata: serde_json::json!({"g": 1}), sparse_vector: None, colbert_tokens: None },
        NativeDocument { id: "d7".into(), namespace: Some("ns_e".into()), text: "quantum quantum simd vector".into(), metadata: serde_json::json!({"g": 3}), sparse_vector: None, colbert_tokens: None },
    ];
    let vecs = vec![
        vec![0.95, 0.05, 0.0, 0.0],
        vec![0.20, 0.80, 0.0, 0.0],
        vec![0.70, 0.30, 0.0, 0.0],
        vec![0.0, 0.10, 0.90, 0.0],
        vec![0.60, 0.0, 0.40, 0.0],
        vec![0.10, 0.20, 0.70, 0.0],
        vec![0.50, 0.50, 0.0, 0.0],
        vec![0.85, 0.0, 0.0, 0.15],
    ];

    // Upsert/delete lifecycle over Tonic gRPC
    let mut single = NativeCollection::new(col_name.into(), dim, Metric::Cosine, None, false).unwrap();
    single.insert(docs.clone(), vecs.clone()).unwrap();
    single.delete(&["d6".into()]).unwrap();

    let extra_doc = vec![NativeDocument {
        id: "d4".into(),
        namespace: Some("ns_b".into()),
        text: "rust mmap binary quantization quantum".into(),
        metadata: serde_json::json!({"g": 1}),
        sparse_vector: None,
        colbert_tokens: None,
    }];
    let extra_vec = vec![vec![0.75, 0.05, 0.20, 0.0]];
    single.upsert(extra_doc.clone(), extra_vec.clone()).unwrap();

    assert_eq!(coord.insert_partitioned_async(col_name, docs, vecs).await.unwrap(), 8);
    assert_eq!(coord.cluster_count_async(col_name).await.unwrap(), 8);
    coord.delete_partitioned_async(col_name, &["d6".into()]).await.unwrap();
    coord.upsert_partitioned_async(col_name, extra_doc, extra_vec).await.unwrap();
    assert_eq!(coord.cluster_count_async(col_name).await.unwrap(), single.count());

    // 1. Phase 1 TermStats + Phase 2 Global BM25 parity
    let q_text = "rust quantum";
    let net_bm25 = coord
        .scatter_gather_query_async(col_name, None, Some(q_text), None, None, None, None, 5, false, false)
        .await
        .unwrap();
    let single_bm25 = single
        .query(None, Some(q_text), None, None, None, None, 5, false, None, 60, 1.0, 1.0, 1.0, 1.0, false)
        .unwrap();

    let net_ids: Vec<&str> = net_bm25.iter().map(|r| r.id.as_str()).collect();
    let single_ids: Vec<&str> = single_bm25.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(net_ids, single_ids);
    for (a, b) in net_bm25.iter().zip(single_bm25.iter()) {
        assert!(
            (a.score - b.score).abs() < 1e-4,
            "Global BM25 score mismatch for {}: net={} vs single={}",
            a.id,
            a.score,
            b.score
        );
    }

    // 2. Global Coordinator-level RRF parity (Vector + BM25)
    let q_vec = [0.80f32, 0.15, 0.05, 0.0];
    let net_rrf = coord
        .scatter_gather_query_async(
            col_name,
            Some(&q_vec),
            Some(q_text),
            None,
            None,
            None,
            None,
            5,
            true,
            false,
        )
        .await
        .unwrap();
    let single_rrf = single
        .query(Some(&q_vec), Some(q_text), None, None, None, None, 5, true, None, 60, 1.0, 1.0, 1.0, 1.0, false)
        .unwrap();

    let net_rrf_ids: Vec<&str> = net_rrf.iter().map(|r| r.id.as_str()).collect();
    let single_rrf_ids: Vec<&str> = single_rrf.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(net_rrf_ids, single_rrf_ids);
    for (a, b) in net_rrf.iter().zip(single_rrf.iter()) {
        assert!(
            (a.score - b.score).abs() < 1e-4,
            "Global RRF score mismatch for {}: net={} vs single={}",
            a.id,
            a.score,
            b.score
        );
    }

    let _ = tx0.send(true);
    let _ = tx1.send(true);
    let _ = tx2.send(true);
    let _ = h0.await;
    let _ = h1.await;
    let _ = h2.await;
}

#[tokio::test]
async fn test_persisted_raft_state_and_snapshot_recovery_across_restart() {
    use _sutradb::cluster::raft::{spawn_raft_loop, RaftNode};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    let tmp = tempfile::tempdir().unwrap();
    let raft_dir = tmp.path().join("raft_node_1");

    {
        let mut node = RaftNode::open_persistent("node-1", vec![], &raft_dir).unwrap();
        node.start_election();
        node.become_leader();
        assert_eq!(node.current_term, 1);

        node.propose(ClusterCommand::CreateCollection {
            name: "durable_kb".into(),
            dimension: 4,
            metric: "cosine".into(),
        })
        .unwrap();

        node.propose(ClusterCommand::Insert {
            collection: "durable_kb".into(),
            documents: vec![NativeDocument {
                id: "r1".into(),
                namespace: None,
                text: "snapshot persisted doc".into(),
                metadata: serde_json::json!({"v": 1}),
                sparse_vector: None,
                colbert_tokens: None,
            }],
            vectors: vec![vec![1.0, 0.0, 0.0, 0.0]],
        })
        .unwrap();

        // Compact entries 1..=2 into snapshot
        node.compact_snapshot(2).unwrap();
        assert_eq!(node.snapshot_index, 2);
        assert!(node.log.is_empty());

        // Propose one more entry AFTER snapshot compaction
        node.propose(ClusterCommand::Insert {
            collection: "durable_kb".into(),
            documents: vec![NativeDocument {
                id: "r2".into(),
                namespace: None,
                text: "post snapshot log doc".into(),
                metadata: serde_json::json!({"v": 2}),
                sparse_vector: None,
                colbert_tokens: None,
            }],
            vectors: vec![vec![0.0, 1.0, 0.0, 0.0]],
        })
        .unwrap();
        assert_eq!(node.commit_index, 3);
        assert_eq!(node.log.len(), 1);

        // Verify async Tokio heartbeat loop driver runs cleanly and exits on shutdown signal
        let ticks = Arc::new(AtomicUsize::new(0));
        let ticks_c = Arc::clone(&ticks);
        let shared = Arc::new(tokio::sync::Mutex::new(node));
        let (tx, rx) = tokio::sync::watch::channel(false);
        let loop_handle = spawn_raft_loop(
            Arc::clone(&shared),
            Duration::from_millis(15),
            Duration::from_millis(80),
            move |_n, _role| {
                let c = Arc::clone(&ticks_c);
                async move {
                    c.fetch_add(1, Ordering::Relaxed);
                }
            },
            rx,
        );
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert!(ticks.load(Ordering::Relaxed) >= 2);
        let _ = tx.send(true);
        let _ = loop_handle.await;
    }

    // Restart from disk and verify term, vote, snapshot, log tail, and state machine collections
    let recovered = RaftNode::open_persistent("node-1", vec![], &raft_dir).unwrap();
    assert_eq!(recovered.current_term, 1);
    assert_eq!(recovered.voted_for.as_deref(), Some("node-1"));
    assert_eq!(recovered.snapshot_index, 2);
    assert_eq!(recovered.commit_index, 3);
    assert_eq!(recovered.last_applied, 3);
    assert_eq!(recovered.log.len(), 1);
    let col = recovered.collections.get("durable_kb").unwrap();
    assert_eq!(col.count(), 2);
    assert!(col.get_document_by_id("r1").is_some());
    assert!(col.get_document_by_id("r2").is_some());
}

#[tokio::test]
async fn test_audit_coordinator_insert_counts_timeouts_missing_shards_and_raft_safety() {
    use _sutradb::cluster::raft::{spawn_raft_loop, AppendEntriesArgs, LogEntry, RaftNode};
    use _sutradb::error::SutraError;
    use std::sync::Arc;
    use std::time::Duration;

    // 1. Coordinator missing shards returns CollectionNotFound instead of silent Ok(0)
    let empty_coord = ClusterCoordinator::new("coord-empty", 16);
    let doc = NativeDocument {
        id: "d1".into(),
        namespace: None,
        text: "hello".into(),
        metadata: serde_json::json!({}),
        sparse_vector: None,
        colbert_tokens: None,
    };
    let err_sync = empty_coord
        .insert_partitioned("missing_col", vec![doc.clone()], vec![vec![1.0, 0.0]])
        .unwrap_err();
    assert!(matches!(err_sync, SutraError::CollectionNotFound(_)));

    let err_async = empty_coord
        .insert_partitioned_async("missing_col", vec![doc.clone()], vec![vec![1.0, 0.0]])
        .await
        .unwrap_err();
    assert!(matches!(err_async, SutraError::CollectionNotFound(_)));

    // 2. Remote gRPC insert returns exact batch count (not shard total count)
    let (addr0, tx0, h0) = spawn_shard_server("rem_col", 2, Some("tok0")).await;
    let coord = ClusterCoordinator::new("coord-1", 16);
    coord.register_remote_shard("s0", "rem_col", &format!("http://{}", addr0), Some("tok0"), None);
    let c1 = coord
        .insert_partitioned_async("rem_col", vec![doc.clone()], vec![vec![1.0, 0.0]])
        .await
        .unwrap();
    assert_eq!(c1, 1);
    let doc2 = NativeDocument {
        id: "d2".into(),
        namespace: None,
        text: "world".into(),
        metadata: serde_json::json!({}),
        sparse_vector: None,
        colbert_tokens: None,
    };
    let c2 = coord
        .insert_partitioned_async("rem_col", vec![doc2], vec![vec![0.0, 1.0]])
        .await
        .unwrap();
    assert_eq!(c2, 1);
    assert_eq!(coord.cluster_count_async("rem_col").await.unwrap(), 2);

    // Non-finite query vector rejected cleanly by scatter_gather_query_async
    assert!(coord
        .scatter_gather_query_async(
            "rem_col",
            Some(&[1.0, f32::NAN]),
            None,
            None,
            None,
            None,
            None,
            1,
            false,
            false,
        )
        .await
        .is_err());

    let _ = tx0.send(true);
    let _ = h0.await;

    // 3. RaftNode::open_persistent rejects corrupt gapped log and corrupt commit_index
    let tmp = tempfile::tempdir().unwrap();
    let corrupt_dir = tmp.path().join("corrupt_raft");
    std::fs::create_dir_all(&corrupt_dir).unwrap();
    std::fs::write(
        corrupt_dir.join("raft_state.json"),
        serde_json::json!({
            "current_term": 2,
            "voted_for": null,
            "commit_index": 0,
            "snapshot_index": 1,
            "snapshot_term": 1,
            "snapshot_collections": [],
            "log": []
        })
        .to_string(),
    )
    .unwrap();
    assert!(RaftNode::open_persistent("n1", vec![], &corrupt_dir).is_err());

    std::fs::write(
        corrupt_dir.join("raft_state.json"),
        serde_json::json!({
            "current_term": 2,
            "voted_for": null,
            "commit_index": 1,
            "snapshot_index": 0,
            "snapshot_term": 0,
            "snapshot_collections": [],
            "log": [{"index": 5, "term": 2, "command": "Noop"}]
        })
        .to_string(),
    )
    .unwrap();
    assert!(RaftNode::open_persistent("n1", vec![], &corrupt_dir).is_err());

    // 4. handle_append_entries rejects gapped entries without panicking later on propose
    let mut node = RaftNode::new("n1", vec!["n2".into()]);
    let gap_reply = node.handle_append_entries(&AppendEntriesArgs {
        term: 1,
        leader_id: "n2".into(),
        prev_log_index: 0,
        prev_log_term: 0,
        entries: vec![LogEntry {
            index: 5,
            term: 1,
            command: ClusterCommand::Noop,
        }],
        leader_commit: 0,
    });
    assert!(!gap_reply.success);
    assert!(node.log.is_empty());

    // 5. MemoryRaftCluster unknown node doesn't panic
    let mem = MemoryRaftCluster::new(&["a", "b", "c"]);
    assert!(!mem.elect_leader("nonexistent"));
    assert!(mem.propose_and_commit("nonexistent", ClusterCommand::Noop).is_err());

    // 6. spawn_raft_loop handles Duration::ZERO and exits cleanly when shutdown sender is dropped
    let shared = Arc::new(tokio::sync::Mutex::new(RaftNode::new("n1", vec![])));
    let (tx_drop, rx_drop) = tokio::sync::watch::channel(false);
    let handle = spawn_raft_loop(
        shared,
        Duration::ZERO,
        Duration::from_millis(50),
        |_n, _r| async {},
        rx_drop,
    );
    drop(tx_drop);
    tokio::time::timeout(Duration::from_secs(2), handle)
        .await
        .expect("spawn_raft_loop did not exit when shutdown sender dropped")
        .unwrap();
}
