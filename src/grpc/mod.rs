#[allow(clippy::all, dead_code, unused_imports, non_snake_case)]
pub mod proto {
    include!("sutra_gen.rs");
}

pub mod auth;
pub mod http_bridge;
pub mod metrics;
pub mod pool;
pub mod service;

pub use auth::{ApiKeyPolicy, AuthConfig, AuthRegistry, CreateKeySpec, PublicKeyView, Role};
pub use metrics::MetricsRegistry;
pub use pool::{CollectionLease, CollectionPool, TenantUsageEntry, UsageSummary};
pub use proto::sutra_service_client::SutraServiceClient;
pub use proto::sutra_service_server::{SutraService, SutraServiceServer};
pub use proto::*;
pub use service::{SutraGrpcService, GRPC_MAX_MESSAGE_BYTES};
