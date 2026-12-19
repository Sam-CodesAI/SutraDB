import { NextResponse } from "next/server";
import { isAdminUser } from "@/lib/admin";

export const maxDuration = 30;
import { getAuthenticatedProfile } from "@/lib/supabase/server";
import { fetchSutraJson, getSutraServerConfig } from "@/lib/sutradb";
import type {
  AdminKeyPolicyView,
  AdminOverviewResponse,
  AdminUserSignupView,
  CollectionR2SyncItem,
  TenantUsageSnapshot,
  UpgradeRequestRow,
} from "@/lib/types";

interface ProfileSummaryRow {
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
}

interface ActiveKeyUserRow {
  user_id: string;
}

function buildUsersList(
  profiles: ProfileSummaryRow[],
  activeKeyRows: ActiveKeyUserRow[],
  tenants: TenantUsageSnapshot[],
): AdminUserSignupView[] {
  const keyCounts = new Map<string, number>();
  for (const row of activeKeyRows) {
    keyCounts.set(row.user_id, (keyCounts.get(row.user_id) ?? 0) + 1);
  }
  const tenantUsage = new Map<string, TenantUsageSnapshot>();
  for (const t of tenants) {
    tenantUsage.set(t.tenant_namespace, t);
  }

  return profiles.map((p) => {
    const usage = tenantUsage.get(p.tenant_namespace);
    return {
      id: p.id,
      github_username: p.github_username,
      first_name: p.first_name,
      last_name: p.last_name,
      workspace_name: p.workspace_name,
      tenant_namespace: p.tenant_namespace,
      use_case: p.use_case,
      tier: p.tier,
      onboarding_completed: Boolean(p.onboarding_completed),
      created_at: p.created_at,
      active_keys_count: keyCounts.get(p.id) ?? 0,
      docs_count: usage?.docs ?? 0,
      collections_count: usage?.collections ?? 0,
    };
  });
}

export async function GET() {
  const auth = await getAuthenticatedProfile();
  if (!auth) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }
  if (!isAdminUser(auth.user)) {
    return NextResponse.json(
      { error: "Forbidden: owner admin access required" },
      { status: 403 },
    );
  }

  const { supabase } = auth;
  const profilesPromise = supabase
    .from("profiles")
    .select(
      "id, github_username, first_name, last_name, workspace_name, tenant_namespace, use_case, tier, onboarding_completed, created_at",
      { count: "exact" },
    )
    .order("created_at", { ascending: false })
    .limit(100);

  const activeKeysPromise = supabase
    .from("api_keys")
    .select("user_id")
    .is("revoked_at", null);

  const upgradePromise = supabase
    .from("upgrade_requests")
    .select("*")
    .order("created_at", { ascending: false })
    .limit(50);

  const emptyCluster = {
    tenants: [] as TenantUsageSnapshot[],
    total_collections: 0,
    resident_collections: 0,
    total_docs: 0,
    total_disk_bytes: 0,
    total_queries: 0,
    r2_enabled: false,
    r2_synced_lsn: 0,
    r2_last_sync_ts: 0,
    r2_collections: [] as CollectionR2SyncItem[],
  };

  let adminKey = "";
  try {
    adminKey = getSutraServerConfig().adminKey;
  } catch {
    const [profilesRes, activeKeysRes, upgradeRes] = await Promise.all([
      profilesPromise,
      activeKeysPromise,
      upgradePromise,
    ]);
    const profiles = (profilesRes.data ?? []) as ProfileSummaryRow[];
    const payload: AdminOverviewResponse = {
      engine_online: false,
      engine_standby: true,
      total_users: profilesRes.count ?? profiles.length,
      users: buildUsersList(
        profiles,
        (activeKeysRes.data ?? []) as ActiveKeyUserRow[],
        [],
      ),
      cluster: emptyCluster,
      keys: [],
      upgrade_requests: (upgradeRes.data ?? []) as UpgradeRequestRow[],
    };
    return NextResponse.json(payload, { status: 200 });
  }

  try {
    const [profilesRes, activeKeysRes, upgradeRes, usageRes, keysRes] =
      await Promise.all([
        profilesPromise,
        activeKeysPromise,
        upgradePromise,
        fetchSutraJson("/admin/usage", { method: "GET", bearerToken: adminKey }),
        fetchSutraJson("/admin/keys", { method: "GET", bearerToken: adminKey }),
      ]);

    const profiles = (profilesRes.data ?? []) as ProfileSummaryRow[];
    const activeKeys = (activeKeysRes.data ?? []) as ActiveKeyUserRow[];
    const upgrades = (upgradeRes.data ?? []) as UpgradeRequestRow[];

    if (usageRes.status !== 200 || keysRes.status !== 200) {
      const payload: AdminOverviewResponse = {
        engine_online: false,
        engine_standby: true,
        engine_error: `Engine returned usage HTTP ${usageRes.status}, keys HTTP ${keysRes.status}`,
        total_users: profilesRes.count ?? profiles.length,
        users: buildUsersList(profiles, activeKeys, []),
        cluster: emptyCluster,
        keys: [],
        upgrade_requests: upgrades,
      };
      return NextResponse.json(payload, { status: 200 });
    }

    const usageBody = (usageRes.data ?? {}) as Record<string, unknown>;
    const keysBody = (keysRes.data ?? {}) as { keys?: AdminKeyPolicyView[] };

    const tenantsRaw = Array.isArray(usageBody.tenants) ? usageBody.tenants : [];
    const tenants: TenantUsageSnapshot[] = tenantsRaw.map((t) => {
      const item = t as Record<string, unknown>;
      return {
        tenant_namespace: String(item.tenant_namespace ?? ""),
        collections: Number(item.collections ?? 0),
        docs: Number(item.docs ?? 0),
        disk_bytes: Number(item.disk_bytes ?? 0),
        queries_total: Number(item.queries_total ?? 0),
        resident_collections: Number(item.resident_collections ?? 0),
      };
    });

    const r2Raw = Array.isArray(usageBody.r2_collections) ? usageBody.r2_collections : [];
    const r2_collections: CollectionR2SyncItem[] = r2Raw.map((c) => {
      const item = c as Record<string, unknown>;
      return {
        collection: String(item.collection ?? ""),
        generation: Number(item.generation ?? 0),
        r2_synced_lsn: Number(item.r2_synced_lsn ?? 0),
        r2_last_sync_ts: Number(item.r2_last_sync_ts ?? 0),
      };
    });

    const payload: AdminOverviewResponse = {
      engine_online: true,
      engine_standby: false,
      total_users: profilesRes.count ?? profiles.length,
      users: buildUsersList(profiles, activeKeys, tenants),
      cluster: {
        tenants,
        total_collections: Number(usageBody.total_collections ?? 0),
        resident_collections: Number(usageBody.resident_collections ?? 0),
        total_docs: Number(usageBody.total_docs ?? 0),
        total_disk_bytes: Number(usageBody.total_disk_bytes ?? 0),
        total_queries: Number(usageBody.total_queries ?? 0),
        r2_enabled: Boolean(usageBody.r2_enabled ?? false),
        r2_synced_lsn: Number(usageBody.r2_synced_lsn ?? 0),
        r2_last_sync_ts: Number(usageBody.r2_last_sync_ts ?? 0),
        r2_collections,
      },
      keys: Array.isArray(keysBody.keys) ? keysBody.keys : [],
      upgrade_requests: upgrades,
    };

    return NextResponse.json(payload, { status: 200 });
  } catch (err) {
    const [profilesRes, activeKeysRes, upgradeRes] = await Promise.all([
      profilesPromise,
      activeKeysPromise,
      upgradePromise,
    ]);
    const profiles = (profilesRes.data ?? []) as ProfileSummaryRow[];
    const payload: AdminOverviewResponse = {
      engine_online: false,
      engine_standby: true,
      engine_error: err instanceof Error ? err.message : "Failed to reach SutraDB engine",
      total_users: profilesRes.count ?? profiles.length,
      users: buildUsersList(
        profiles,
        (activeKeysRes.data ?? []) as ActiveKeyUserRow[],
        [],
      ),
      cluster: emptyCluster,
      keys: [],
      upgrade_requests: (upgradeRes.data ?? []) as UpgradeRequestRow[],
    };
    return NextResponse.json(payload, { status: 200 });
  }
}
