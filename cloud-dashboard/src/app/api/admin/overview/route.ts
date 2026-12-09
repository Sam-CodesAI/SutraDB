import { NextResponse } from "next/server";
import { isAdminProfile } from "@/lib/admin";
import { getAuthenticatedProfile } from "@/lib/supabase/server";
import { fetchSutraJson, getSutraServerConfig } from "@/lib/sutradb";
import type {
  AdminKeyPolicyView,
  AdminOverviewResponse,
  CollectionR2SyncItem,
  TenantUsageSnapshot,
  UpgradeRequestRow,
} from "@/lib/types";

export async function GET() {
  const auth = await getAuthenticatedProfile();
  if (!auth) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }
  if (!isAdminProfile(auth.profile)) {
    return NextResponse.json({ error: "Forbidden: owner admin access required" }, { status: 403 });
  }

  const { supabase } = auth;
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
    const { data: upgrades } = await upgradePromise;
    const payload: AdminOverviewResponse = {
      engine_online: false,
      engine_standby: true,
      cluster: emptyCluster,
      keys: [],
      upgrade_requests: (upgrades ?? []) as UpgradeRequestRow[],
    };
    return NextResponse.json(payload, { status: 200 });
  }

  try {
    const [{ data: upgrades }, usageRes, keysRes] = await Promise.all([
      upgradePromise,
      fetchSutraJson("/admin/usage", { method: "GET", bearerToken: adminKey }),
      fetchSutraJson("/admin/keys", { method: "GET", bearerToken: adminKey }),
    ]);

    if (usageRes.status !== 200 || keysRes.status !== 200) {
      const payload: AdminOverviewResponse = {
        engine_online: false,
        engine_standby: true,
        engine_error: `Engine returned usage HTTP ${usageRes.status}, keys HTTP ${keysRes.status}`,
        cluster: emptyCluster,
        keys: [],
        upgrade_requests: (upgrades ?? []) as UpgradeRequestRow[],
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
      upgrade_requests: (upgrades ?? []) as UpgradeRequestRow[],
    };

    return NextResponse.json(payload, { status: 200 });
  } catch (err) {
    const { data: upgrades } = await upgradePromise;
    const payload: AdminOverviewResponse = {
      engine_online: false,
      engine_standby: true,
      engine_error: err instanceof Error ? err.message : "Failed to reach SutraDB engine",
      cluster: emptyCluster,
      keys: [],
      upgrade_requests: (upgrades ?? []) as UpgradeRequestRow[],
    };
    return NextResponse.json(payload, { status: 200 });
  }
}
