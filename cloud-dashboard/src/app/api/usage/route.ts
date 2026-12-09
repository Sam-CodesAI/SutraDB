import { NextResponse } from "next/server";
import { getAuthenticatedProfile } from "@/lib/supabase/server";
import { fetchSutraJson, getSutraServerConfig } from "@/lib/sutradb";
import type {
  CollectionR2SyncItem,
  DashboardUsageResponse,
  TenantUsageSnapshot,
} from "@/lib/types";

interface UpstreamUsageBody {
  tenants?: Array<{
    tenant_namespace?: string;
    collections?: number;
    docs?: number;
    disk_bytes?: number;
    queries_total?: number;
    resident_collections?: number;
  }>;
  r2_enabled?: boolean;
  r2_collections?: Array<{
    collection?: string;
    generation?: number;
    r2_synced_lsn?: number;
    r2_last_sync_ts?: number;
  }>;
  error?: string;
}

export async function GET() {
  const auth = await getAuthenticatedProfile();
  if (!auth) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const { supabase, user, profile } = auth;
  const zeroUsage: TenantUsageSnapshot = {
    tenant_namespace: profile.tenant_namespace,
    collections: 0,
    docs: 0,
    disk_bytes: 0,
    queries_total: 0,
    resident_collections: 0,
  };

  const countActiveKeysPromise = supabase
    .from("api_keys")
    .select("id", { count: "exact", head: true })
    .eq("user_id", user.id)
    .is("revoked_at", null);

  let adminKey = "";
  try {
    adminKey = getSutraServerConfig().adminKey;
  } catch {
    const { count: keyCount } = await countActiveKeysPromise;
    const payload: DashboardUsageResponse = {
      profile: {
        tenant_namespace: profile.tenant_namespace,
        tier: profile.tier,
        max_docs: profile.max_docs,
        max_collections: profile.max_collections,
        max_qps: profile.max_qps,
      },
      usage: zeroUsage,
      active_keys_count: keyCount ?? 0,
      r2_enabled: false,
      r2_collections: [],
      engine_online: false,
      engine_standby: true,
    };
    return NextResponse.json(payload, { status: 200 });
  }

  try {
    const [{ count: keyCount }, upstream] = await Promise.all([
      countActiveKeysPromise,
      fetchSutraJson("/admin/usage", {
        method: "GET",
        bearerToken: adminKey,
      }),
    ]);

    if (upstream.status !== 200 || typeof upstream.data !== "object" || upstream.data === null) {
      const errBody = upstream.data as UpstreamUsageBody | null;
      const payload: DashboardUsageResponse = {
        profile: {
          tenant_namespace: profile.tenant_namespace,
          tier: profile.tier,
          max_docs: profile.max_docs,
          max_collections: profile.max_collections,
          max_qps: profile.max_qps,
        },
        usage: zeroUsage,
        active_keys_count: keyCount ?? 0,
        r2_enabled: false,
        r2_collections: [],
        engine_online: false,
        engine_standby: true,
        engine_error: errBody?.error || `Engine returned HTTP ${upstream.status}`,
      };
      return NextResponse.json(payload, { status: 200 });
    }

    const body = upstream.data as UpstreamUsageBody;
    const matchedTenant = Array.isArray(body.tenants)
      ? body.tenants.find((t) => t.tenant_namespace === profile.tenant_namespace)
      : undefined;

    const usage: TenantUsageSnapshot = {
      tenant_namespace: profile.tenant_namespace,
      collections: Number(matchedTenant?.collections ?? 0),
      docs: Number(matchedTenant?.docs ?? 0),
      disk_bytes: Number(matchedTenant?.disk_bytes ?? 0),
      queries_total: Number(matchedTenant?.queries_total ?? 0),
      resident_collections: Number(matchedTenant?.resident_collections ?? 0),
    };

    const tenantPrefix = `${profile.tenant_namespace}_`;
    const r2Collections: CollectionR2SyncItem[] = Array.isArray(body.r2_collections)
      ? body.r2_collections
          .filter(
            (c): c is Required<typeof c> =>
              typeof c?.collection === "string" && c.collection.startsWith(tenantPrefix),
          )
          .map((c) => ({
            collection: c.collection,
            generation: Number(c.generation ?? 0),
            r2_synced_lsn: Number(c.r2_synced_lsn ?? 0),
            r2_last_sync_ts: Number(c.r2_last_sync_ts ?? 0),
          }))
      : [];

    const payload: DashboardUsageResponse = {
      profile: {
        tenant_namespace: profile.tenant_namespace,
        tier: profile.tier,
        max_docs: profile.max_docs,
        max_collections: profile.max_collections,
        max_qps: profile.max_qps,
      },
      usage,
      active_keys_count: keyCount ?? 0,
      r2_enabled: Boolean(body.r2_enabled),
      r2_collections: r2Collections,
      engine_online: true,
      engine_standby: false,
    };

    return NextResponse.json(payload, { status: 200 });
  } catch (err) {
    const { count: keyCount } = await countActiveKeysPromise;
    const message = err instanceof Error ? err.message : "Failed to reach SutraDB engine";
    const payload: DashboardUsageResponse = {
      profile: {
        tenant_namespace: profile.tenant_namespace,
        tier: profile.tier,
        max_docs: profile.max_docs,
        max_collections: profile.max_collections,
        max_qps: profile.max_qps,
      },
      usage: zeroUsage,
      active_keys_count: keyCount ?? 0,
      r2_enabled: false,
      r2_collections: [],
      engine_online: false,
      engine_standby: true,
      engine_error: message,
    };
    return NextResponse.json(payload, { status: 200 });
  }
}
