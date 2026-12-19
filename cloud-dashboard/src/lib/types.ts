export type TierName = "hobby" | "pro" | "scale";
export type ThemePreference = "dark" | "light" | "system";
export type ApiKeyRole = "read" | "admin";

export interface Profile {
  id: string;
  github_username: string | null;
  avatar_url: string | null;
  tenant_namespace: string;
  tier: string;
  max_docs: number;
  max_collections: number;
  max_qps: number;
  first_name: string | null;
  last_name: string | null;
  workspace_name: string | null;
  use_case: string | null;
  secondary_email: string | null;
  theme_preference: ThemePreference;
  onboarding_completed: boolean;
  created_at: string;
}

export interface ApiKeyRow {
  id: string;
  user_id: string;
  sutra_key_id: string;
  key_prefix: string;
  name: string;
  role?: ApiKeyRole;
  agent_id?: string | null;
  expires_at?: number | null;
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
  agent_id?: string | null;
}

export interface AdminUserSignupView {
  id: string;
  github_username: string | null;
  first_name: string | null;
  last_name: string | null;
  workspace_name: string | null;
  tenant_namespace: string;
  use_case: string | null;
  tier: string;
  onboarding_completed: boolean;
  created_at: string;
  active_keys_count: number;
  docs_count: number;
  collections_count: number;
}

export interface AdminOverviewResponse {
  engine_online: boolean;
  engine_standby: boolean;
  engine_error?: string;
  total_users: number;
  users: AdminUserSignupView[];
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

export interface CollectionDetailResponse {
  collection: CollectionSummary & {
    r2_enabled: boolean;
    generation: number;
    r2_synced_lsn: number;
    r2_last_sync_ts: number;
  };
  engine_online: boolean;
  engine_standby: boolean;
  engine_error?: string;
}

export interface QueryHistoryEntry {
  id: string;
  timestamp: string;
  method: "POST";
  collection: string;
  collectionSuffix: string;
  status: number;
  latency_ms: number | null;
  request_id: string | null;
  payload: Record<string, unknown>;
  response: QueryLabUpstreamBody;
}
