use std::io::Write;
use std::net::SocketAddr;
use std::path::PathBuf;
use clap::Parser;
use tonic::transport::Server;
use _sutradb::grpc::{http_bridge, SutraGrpcService};

#[derive(Parser, Debug)]
#[command(name = "sutradb-server")]
#[command(author = "Samarth Nimangre <samarthknimangre@gmail.com>")]
#[command(version = env!("CARGO_PKG_VERSION"))]
#[command(about = "SutraDB Industrial High-Throughput Binary gRPC Vector Engine", long_about = None)]
struct Args {
    /// Host interface to bind to
    #[arg(short = 'H', long, default_value = "0.0.0.0")]
    host: String,

    /// Port to listen on
    #[arg(short, long, default_value_t = 50051)]
    port: u16,

    /// Persistent data directory for collections and WAL logs
    #[arg(short, long, default_value = "./sutra_data")]
    data_dir: PathBuf,

    /// Optional loopback HTTP/JSON control-plane bridge address (env: SUTRA_HTTP_BRIDGE_ADDR)
    #[arg(long, value_name = "ADDR")]
    http_bridge_addr: Option<String>,

    /// Explicitly permit unauthenticated non-loopback operation when no API keys are configured (env: SUTRA_ALLOW_INSECURE_NO_AUTH=true)
    #[arg(long, default_value_t = false)]
    allow_insecure_no_auth: bool,
}

const NON_LOOPBACK_TLS_WARNING: &str = "WARN: sutradb-server is listening on a non-loopback address without native TLS; put a TLS-terminating reverse proxy (Caddy, Nginx, Cloudflare, Render) in front so Bearer API keys are never sent in plaintext. Set SUTRA_BEHIND_TLS_PROXY=1 to silence this warning.";

fn is_truthy_env(value: Option<&str>) -> bool {
    value
        .map(|s| {
            matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn env_flag_true(key: &str) -> bool {
    is_truthy_env(std::env::var(key).ok().as_deref())
}

fn has_non_loopback_listener(grpc_addr: SocketAddr, bridge_addr: Option<SocketAddr>) -> bool {
    !grpc_addr.ip().is_loopback() || bridge_addr.is_some_and(|b| !b.ip().is_loopback())
}

fn should_warn_plaintext_non_loopback(
    grpc_addr: SocketAddr,
    bridge_addr: Option<SocketAddr>,
    behind_tls_proxy: Option<&str>,
) -> bool {
    has_non_loopback_listener(grpc_addr, bridge_addr) && !is_truthy_env(behind_tls_proxy)
}

async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("Failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut stream) => {
                stream.recv().await;
            }
            Err(e) => {
                eprintln!("[SutraDB] Warning: Failed to install SIGTERM handler: {}", e);
                std::future::pending::<()>().await;
            }
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {
            println!("\n[SutraDB] Received SIGINT (Ctrl+C). Initiating graceful shutdown...");
        },
        _ = terminate => {
            println!("\n[SutraDB] Received SIGTERM. Initiating graceful shutdown...");
        },
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let addr: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
    let bridge_addr_str = args
        .http_bridge_addr
        .or_else(|| {
            std::env::var("SUTRA_HTTP_BRIDGE_ADDR")
                .ok()
                .filter(|s| !s.trim().is_empty())
        });

    let bridge_listener = if let Some(ref b_str) = bridge_addr_str {
        let b_addr: SocketAddr = b_str.trim().parse()?;
        Some((b_addr, tokio::net::TcpListener::bind(b_addr).await?))
    } else {
        None
    };

    let allow_insecure =
        args.allow_insecure_no_auth || env_flag_true("SUTRA_ALLOW_INSECURE_NO_AUTH");

    if !args.data_dir.exists() {
        std::fs::create_dir_all(&args.data_dir)?;
    }

    let service = SutraGrpcService::new(Some(args.data_dir.clone()));
    let hydrated_count = service.hydrate_r2_catalog_if_empty().await;
    let bridge_addr = bridge_listener.as_ref().map(|(b, _)| *b);
    let binds_non_loopback = has_non_loopback_listener(addr, bridge_addr);

    if binds_non_loopback && !service.auth_registry().is_enabled() && !allow_insecure {
        service.set_fail_closed(true);
    }

    if should_warn_plaintext_non_loopback(
        addr,
        bridge_addr,
        std::env::var("SUTRA_BEHIND_TLS_PROXY").ok().as_deref(),
    ) {
        eprintln!("{}", NON_LOOPBACK_TLS_WARNING);
    }

    println!("========================================================");
    println!(
        "  SutraDB v{} Industrial Binary gRPC Engine",
        env!("CARGO_PKG_VERSION")
    );
    println!("  Listening on   : http://{}", addr);
    if let Some((b_addr, _)) = &bridge_listener {
        println!("  HTTP Bridge    : http://{}", b_addr);
    }
    println!("  Data directory : {:?}", args.data_dir);
    println!(
        "  Auth mode      : {}",
        if service.auth_registry().is_enabled() {
            "Hashed RBAC Enabled"
        } else if service.auth_registry().is_fail_closed() {
            "FAIL-CLOSED (401 on non-health routes; no API keys configured)"
        } else {
            "Open Dev Mode (--allow-insecure-no-auth / loopback)"
        }
    );
    println!(
        "  Pool limit     : max_resident={} collections",
        service.pool().max_resident_collections()
    );
    println!(
        "  R2 durability  : {}{}",
        if service.pool().r2_is_enabled() {
            "Enabled"
        } else {
            "Disabled"
        },
        if hydrated_count > 0 {
            format!(" (hydrated {} cold remote collections)", hydrated_count)
        } else {
            String::new()
        }
    );
    println!("  Protocol       : HTTP/2 gRPC Streaming over Protobuf (16 MiB cap)");
    println!("========================================================");
    let _ = std::io::stdout().flush();

    let server = service.clone().build_grpc_server();

    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let mut grpc_shutdown_rx = shutdown_rx.clone();
    let signal_shutdown_tx = shutdown_tx.clone();

    tokio::spawn(async move {
        shutdown_signal().await;
        let _ = signal_shutdown_tx.send(true);
    });

    service.spawn_r2_sync_worker(shutdown_rx.clone());
    if bridge_listener.is_none() {
        service.spawn_pool_reaper(shutdown_rx.clone());
    }

    let bridge_handle = bridge_listener.map(|(_, listener)| {
        let bridge_service = service.clone();
        let bridge_rx = shutdown_rx.clone();
        tokio::spawn(async move {
            if let Err(e) = http_bridge::serve_http_bridge(listener, bridge_service, bridge_rx).await
            {
                eprintln!("[SutraDB] HTTP bridge error: {}", e);
            }
        })
    });

    let grpc_res = Server::builder()
        .add_service(server)
        .serve_with_shutdown(addr, async move {
            while !*grpc_shutdown_rx.borrow() {
                if grpc_rx_wait(&mut grpc_shutdown_rx).await.is_err() {
                    break;
                }
            }
        })
        .await;

    let _ = shutdown_tx.send(true);
    if let Some(handle) = bridge_handle {
        let _ = handle.await;
    }

    service.flush_all_persistent_collections().await;

    grpc_res?;
    println!("[SutraDB] Server shutdown complete.");
    Ok(())
}

async fn grpc_rx_wait(
    rx: &mut tokio::sync::watch::Receiver<bool>,
) -> Result<(), tokio::sync::watch::error::RecvError> {
    rx.changed().await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warns_only_on_non_loopback_listeners() {
        let lo_grpc: SocketAddr = "127.0.0.1:50051".parse().unwrap();
        let lo_bridge: SocketAddr = "127.0.0.1:8765".parse().unwrap();
        let pub_grpc: SocketAddr = "0.0.0.0:50051".parse().unwrap();
        let pub_bridge: SocketAddr = "0.0.0.0:8765".parse().unwrap();
        let v6_lo: SocketAddr = "[::1]:50051".parse().unwrap();

        assert!(!should_warn_plaintext_non_loopback(lo_grpc, None, None));
        assert!(!should_warn_plaintext_non_loopback(
            lo_grpc,
            Some(lo_bridge),
            None
        ));
        assert!(!should_warn_plaintext_non_loopback(v6_lo, None, None));
        assert!(should_warn_plaintext_non_loopback(pub_grpc, None, None));
        assert!(should_warn_plaintext_non_loopback(
            lo_grpc,
            Some(pub_bridge),
            None
        ));
    }

    #[test]
    fn tls_proxy_env_flag_silences_warning_case_insensitively() {
        let lo_grpc: SocketAddr = "127.0.0.1:50051".parse().unwrap();
        let pub_bridge: SocketAddr = "0.0.0.0:8765".parse().unwrap();

        for truthy in ["1", "true", "TRUE", "Yes", " yes "] {
            assert!(!should_warn_plaintext_non_loopback(
                lo_grpc,
                Some(pub_bridge),
                Some(truthy)
            ));
        }

        for falsy in ["", "0", "false", "no"] {
            assert!(should_warn_plaintext_non_loopback(
                lo_grpc,
                Some(pub_bridge),
                Some(falsy)
            ));
        }
    }
}
