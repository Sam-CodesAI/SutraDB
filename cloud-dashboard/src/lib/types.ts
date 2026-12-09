export type TierName = "hobby" | "pro" | "scale";

export interface Profile {
  id: string;
  github_username: string | null;
  avatar_url: string | null;
  tenant_namespace: string;
  tier: string;
  max_docs: number;
  max_collections: number;
  max_qps: number;
  created_at: string;
}

export interface ApiKeyRow {
  id: string;
  user_id: string;
  sutra_key_id: string;
  key_prefix: string;
  name: string;
  revoked_at: string | null;
  created_at: string;
}

export interface TenantUsageSnapshot {
  tenant_namespace: string;
  collections: number;
  docs: number;
  disk_bytes: number;
  queries_total: number;
  resident_collections: number;
}

export interface CollectionR2SyncItem {
  collection: string;
  generation: number;
  r2_synced_lsn: number;
  r2_last_sync_ts: number;
}

export interface DashboardUsageResponse {
  profile: {
    tenant_namespace: string;
    tier: string;
    max_docs: number;
    max_collections: number;
    max_qps: number;
  };
  usage: TenantUsageSnapshot;
  active_keys_count: number;
  r2_enabled: boolean;
  r2_collections: CollectionR2SyncItem[];
  engine_online: boolean;
  engine_standby: boolean;
  engine_error?: string;
}

export interface CollectionSummary {
  name: string;
  count: number;
  dimension: number;
  metric: string;
  enable_wal: boolean;
  disk_bytes: number;
  resident: boolean;
  has_hnsw?: boolean;
  quantization?: string;
  wal_records?: number;
  is_dirty?: boolean;
}

export interface CollectionsListResponse {
  collections: CollectionSummary[];
  engine_online: boolean;
  engine_standby: boolean;
  engine_error?: string;
}

export interface UpgradeRequestRow {
  id: string;
  user_id: string;
  target_tier: string;
  use_case: string;
  status: string;
  created_at: string;
}

export interface AdminKeyPolicyView {
  key_id: string;
  key_prefix: string;
  role: string;
  collections: string[] | null;
  prefixes: string[] | null;
  tenant_namespace: string | null;
  max_qps: number | null;
  max_docs: number | null;
  max_collections: number | null;
  expires_at: number | null;
}

export interface AdminOverviewResponse {
  engine_online: boolean;
  engine_standby: boolean;
  engine_error?: string;
  cluster: {
    tenants: TenantUsageSnapshot[];
    total_collections: number;
    resident_collections: number;
    total_docs: number;
    total_disk_bytes: number;
    total_queries: number;
    r2_enabled: boolean;
    r2_synced_lsn: number;
    r2_last_sync_ts: number;
    r2_collections: CollectionR2SyncItem[];
  };
  keys: AdminKeyPolicyView[];
  upgrade_requests: UpgradeRequestRow[];
}

export type TimeDecayCurve = "exponential" | "linear" | "gaussian";

export interface QueryLabTimeDecay {
  field: string;
  scale_seconds: number;
  curve: TimeDecayCurve;
  weight: number;
}

export interface QueryLabResultItem {
  id: string;
  score: number;
  text: string;
  metadata: Record<string, unknown>;
  dense_score: number | null;
  bm25_score: number | null;
  sparse_score: number | null;
  colbert_score: number | null;
  namespace: string | null;
}

export interface QueryLabUpstreamBody {
  count?: number;
  results?: QueryLabResultItem[];
  latency_micros?: number;
  error?: string;
  detail?: string;
  [key: string]: unknown;
}
