"use client";

import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Clock,
  Database,
  HardDrive,
  KeyRound,
  Loader2,
  RefreshCw,
  Shield,
  Trash2,
  Users,
} from "lucide-react";
import { PageHeader, SkeletonMetricRow, StatusPill, SurfaceCard } from "@/components/ui";
import type { AdminOverviewResponse } from "@/lib/types";

export function AdminClient() {
  const [data, setData] = useState<AdminOverviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [confirmKeyId, setConfirmKeyId] = useState<string | null>(null);
  const [revokingKeyId, setRevokingKeyId] = useState<string | null>(null);

  const loadOverview = useCallback(async (signal?: AbortSignal) => {
    const res = await fetch("/api/admin/overview", {
      method: "GET",
      cache: "no-store",
      headers: { "Cache-Control": "no-cache" },
      signal,
    });
    const raw = await res.text();
    let json: (AdminOverviewResponse & { error?: string }) | null = null;
    try {
      json = raw ? (JSON.parse(raw) as AdminOverviewResponse & { error?: string }) : null;
    } catch {
      json = null;
    }
    if (!res.ok) {
      throw new Error(json?.error || `Failed to load admin overview (HTTP ${res.status})`);
    }
    if (!json) {
      throw new Error("Received empty response from /api/admin/overview.");
    }
    return json;
  }, []);

  const refresh = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const json = await loadOverview();
      setData(json);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load cluster overview.");
    } finally {
      setLoading(false);
    }
  }, [loadOverview]);

  useEffect(() => {
    let active = true;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;
    const controller = new AbortController();

    const runFetch = (attempt: number) => {
      loadOverview(controller.signal)
        .then((json) => {
          if (!active) return;
          setData(json);
          setError(null);
          setLoading(false);
          // Auto-retry cleanly if Render free instance is still waking up
          if (json.engine_standby && json.engine_error && attempt < 2) {
            retryTimer = setTimeout(() => {
              if (active) runFetch(attempt + 1);
            }, (attempt + 1) * 2500);
          }
        })
        .catch((err: unknown) => {
          if (!active || (err instanceof Error && err.name === "AbortError")) return;
          if (attempt < 2) {
            retryTimer = setTimeout(() => {
              if (active) runFetch(attempt + 1);
            }, (attempt + 1) * 2000);
            return;
          }
          setError(err instanceof Error ? err.message : "Failed to load cluster overview.");
          setLoading(false);
        });
    };

    runFetch(0);

    return () => {
      active = false;
      controller.abort();
      if (retryTimer) clearTimeout(retryTimer);
    };
  }, [loadOverview]);

  const handleRevoke = async (keyId: string) => {
    setRevokingKeyId(keyId);
    setError(null);
    try {
      const res = await fetch(`/api/admin/keys/${encodeURIComponent(keyId)}`, {
        method: "DELETE",
      });
      const json = (await res.json()) as { error?: string };
      if (!res.ok) {
        setError(json.error || `Failed to revoke key (HTTP ${res.status})`);
        return;
      }
      setData((prev) =>
        prev
          ? {
              ...prev,
              keys: prev.keys.filter((k) => k.key_id !== keyId),
            }
          : prev,
      );
      setConfirmKeyId(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to revoke cluster key.");
    } finally {
      setRevokingKeyId(null);
    }
  };

  const cluster = data?.cluster;
  const users = data?.users ?? [];
  const totalUsers = data?.total_users ?? users.length;
  const onboardedUsers = users.filter((u) => u.onboarding_completed).length;
  const userLookup = new Map(users.map((u) => [u.id, u]));
  const totalDiskMb = ((cluster?.total_disk_bytes ?? 0) / (1024 * 1024)).toFixed(2);

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Owner Command Center"
        title="Cluster Operations"
        actions={
          <button
            type="button"
            onClick={() => void refresh()}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-[10px] border border-[var(--line)] bg-[var(--surface-1)] px-3 py-2 text-xs font-medium text-[var(--text)] hover:border-[var(--line-strong)] hover:bg-[var(--surface-2)] disabled:opacity-50 cursor-pointer whitespace-nowrap"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${loading ? "animate-spin text-[var(--brand)]" : "text-[var(--text-tertiary)]"}`}
              aria-hidden="true"
            />
            <span>Refresh Telemetry</span>
          </button>
        }
      />

      {data && !data.engine_online && (
        <div
          role="status"
          className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[var(--warning)]/40 bg-[var(--warning)]/10 px-4 py-3 text-xs text-[var(--text)]"
        >
          <div className="flex items-start gap-2">
            <Clock className="h-4 w-4 shrink-0 text-[var(--warning)] mt-0.5" aria-hidden="true" />
            <span>
              <strong className="text-[var(--warning)]">Engine Standby:</strong>{" "}
              {data.engine_error ||
                "Set SUTRADB_ADMIN_KEY & SUTRADB_ADMIN_URL to pull live SutraDB node telemetry."}
            </span>
          </div>
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-xl border border-[var(--danger)]/40 bg-[var(--danger)]/10 p-4 text-xs text-[var(--text)]"
        >
          <AlertTriangle className="h-4 w-4 shrink-0 text-[var(--danger)] mt-0.5" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      {loading && !data ? (
        <div className="space-y-4">
          <SkeletonMetricRow count={4} />
          <div className="h-56 rounded-2xl border border-[var(--line)] skeleton-shimmer" />
        </div>
      ) : (
        <>
          {/* Global Cluster Telemetry */}
          <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
            <SurfaceCard className="border-[var(--brand)]/35 p-4">
              <div className="flex items-center justify-between text-xs text-[var(--text-secondary)]">
                <span>Total Users</span>
                <Users className="h-4 w-4 text-[var(--brand)]" aria-hidden="true" />
              </div>
              <div className="mt-2 font-mono-tabular text-2xl font-semibold text-[var(--text)]">
                {totalUsers.toLocaleString()}
              </div>
              <p className="mt-1 font-mono-tabular text-[11px] text-[var(--text-tertiary)]">
                {onboardedUsers} / {users.length} onboarded
              </p>
            </SurfaceCard>

            <SurfaceCard className="p-4">
              <div className="flex items-center justify-between text-xs text-[var(--text-secondary)]">
                <span>Cluster Docs</span>
                <Database className="h-4 w-4 text-[var(--brand)]" aria-hidden="true" />
              </div>
              <div className="mt-2 font-mono-tabular text-2xl font-semibold text-[var(--text)]">
                {(cluster?.total_docs ?? 0).toLocaleString()}
              </div>
              <p className="mt-1 font-mono-tabular text-[11px] text-[var(--text-tertiary)]">
                {cluster?.resident_collections ?? 0} / {cluster?.total_collections ?? 0} resident
              </p>
            </SurfaceCard>

            <SurfaceCard className="p-4">
              <div className="flex items-center justify-between text-xs text-[var(--text-secondary)]">
                <span>Disk Footprint</span>
                <HardDrive className="h-4 w-4 text-[var(--brand)]" aria-hidden="true" />
              </div>
              <div className="mt-2 font-mono-tabular text-2xl font-semibold text-[var(--text)]">
                {totalDiskMb}{" "}
                <span className="text-xs font-normal text-[var(--text-tertiary)]">MB</span>
              </div>
              <p className="mt-1 font-mono-tabular text-[11px] text-[var(--text-tertiary)]">
                {cluster?.tenants.length ?? 0} active engine tenant(s)
              </p>
            </SurfaceCard>

            <SurfaceCard className="p-4">
              <div className="flex items-center justify-between text-xs text-[var(--text-secondary)]">
                <span>Total Queries</span>
                <Activity className="h-4 w-4 text-[var(--brand)]" aria-hidden="true" />
              </div>
              <div className="mt-2 font-mono-tabular text-2xl font-semibold text-[var(--text)]">
                {(cluster?.total_queries ?? 0).toLocaleString()}
              </div>
              <p className="mt-1 font-mono-tabular text-[11px] text-[var(--text-tertiary)]">
                Engine keys: {data?.keys.length ?? 0}
              </p>
            </SurfaceCard>

            <SurfaceCard className="p-4">
              <div className="flex items-center justify-between text-xs text-[var(--text-secondary)]">
                <span>R2 Sync Engine</span>
                <Shield
                  className={`h-4 w-4 ${cluster?.r2_enabled ? "text-[var(--success)]" : "text-[var(--warning)]"}`}
                  aria-hidden="true"
                />
              </div>
              <div className="mt-2 font-mono-tabular text-lg font-semibold text-[var(--text)]">
                {!data?.engine_online
                  ? "Pending"
                  : cluster?.r2_enabled
                    ? `LSN ${cluster.r2_synced_lsn}`
                    : "Disabled"}
              </div>
              <p className="mt-1 font-mono-tabular text-[11px] text-[var(--text-tertiary)] truncate">
                {cluster?.r2_last_sync_ts
                  ? new Date(cluster.r2_last_sync_ts * 1000).toISOString()
                  : "No remote ack yet"}
              </p>
            </SurfaceCard>
          </section>

          {/* Recent Signups Table (Supabase profiles) */}
          <section className="rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--line)] px-5 py-3.5">
              <div className="flex items-center gap-2">
                <Users className="h-4 w-4 text-[var(--brand)]" aria-hidden="true" />
                <h2 className="text-sm font-semibold text-[var(--text)]">
                  Recent Signups ({totalUsers.toLocaleString()})
                </h2>
              </div>
              <span className="font-mono text-[11px] text-[var(--text-tertiary)]">
                Showing latest {users.length}
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[680px] text-left text-xs">
                <thead className="border-b border-[var(--line)] bg-[var(--canvas-raised)] text-[var(--text-secondary)]">
                  <tr>
                    <th className="px-5 py-2.5 font-medium">User / Workspace</th>
                    <th className="px-5 py-2.5 font-medium">Workspace ID</th>
                    <th className="px-5 py-2.5 font-medium">Tier / Use Case</th>
                    <th className="px-5 py-2.5 font-medium">Onboarding</th>
                    <th className="px-5 py-2.5 font-medium">Keys / Usage</th>
                    <th className="px-5 py-2.5 font-medium">Signed Up</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--line)]">
                  {users.length === 0 ? (
                    <tr>
                      <td colSpan={6} className="px-5 py-6 text-center text-[var(--text-secondary)]">
                        No user profiles visible yet (confirm owner RLS policy is applied in
                        Supabase).
                      </td>
                    </tr>
                  ) : (
                    users.map((u) => {
                      const fullName = [u.first_name, u.last_name].filter(Boolean).join(" ");
                      const label = u.github_username
                        ? `@${u.github_username}`
                        : fullName || u.id.slice(0, 8);
                      return (
                        <tr key={u.id} className="hover:bg-[var(--surface-2)]/50">
                          <td className="px-5 py-3">
                            <div className="font-medium text-[var(--text)]">{label}</div>
                            <div className="text-[11px] text-[var(--text-tertiary)]">
                              {u.workspace_name || "Personal Workspace"}
                            </div>
                          </td>
                          <td className="px-5 py-3 font-mono text-[var(--brand)]">
                            {u.tenant_namespace}
                          </td>
                          <td className="px-5 py-3">
                            <StatusPill tone="neutral" className="uppercase text-[10px] py-0 px-2">
                              {u.tier}
                            </StatusPill>
                            {u.use_case && (
                              <div className="mt-1 text-[11px] text-[var(--text-secondary)]">
                                {u.use_case}
                              </div>
                            )}
                          </td>
                          <td className="px-5 py-3">
                            <StatusPill
                              tone={u.onboarding_completed ? "success" : "warning"}
                              className="text-[10px] py-0 px-2"
                            >
                              {u.onboarding_completed ? "Complete" : "Pending"}
                            </StatusPill>
                          </td>
                          <td className="px-5 py-3 font-mono-tabular text-[var(--text-secondary)]">
                            {u.active_keys_count} key(s) · {u.collections_count} col(s) ·{" "}
                            {u.docs_count.toLocaleString()} docs
                          </td>
                          <td className="px-5 py-3 font-mono-tabular text-[var(--text-secondary)]">
                            {new Date(u.created_at).toLocaleDateString("en-US", {
                              month: "short",
                              day: "numeric",
                              year: "numeric",
                            })}
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </section>

          {/* All Tenants Table */}
          <section className="rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] overflow-hidden">
            <div className="border-b border-[var(--line)] px-5 py-3.5">
              <h2 className="text-sm font-semibold text-[var(--text)]">
                Tenants ({cluster?.tenants.length ?? 0})
              </h2>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[580px] text-left text-xs">
                <thead className="border-b border-[var(--line)] bg-[var(--canvas-raised)] text-[var(--text-secondary)]">
                  <tr>
                    <th className="px-5 py-2.5 font-medium">Namespace</th>
                    <th className="px-5 py-2.5 font-medium">Collections</th>
                    <th className="px-5 py-2.5 font-medium">Docs</th>
                    <th className="px-5 py-2.5 font-medium">Disk (MB)</th>
                    <th className="px-5 py-2.5 font-medium">Queries</th>
                    <th className="px-5 py-2.5 font-medium">Resident</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--line)] font-mono-tabular">
                  {(cluster?.tenants ?? []).length === 0 ? (
                    <tr>
                      <td colSpan={6} className="px-5 py-6 text-center text-[var(--text-secondary)]">
                        No tenant telemetry reported yet.
                      </td>
                    </tr>
                  ) : (
                    cluster!.tenants.map((t) => (
                      <tr key={t.tenant_namespace} className="hover:bg-[var(--surface-2)]/50">
                        <td className="px-5 py-3 text-[var(--brand)]">{t.tenant_namespace}</td>
                        <td className="px-5 py-3 text-[var(--text)]">{t.collections}</td>
                        <td className="px-5 py-3 text-[var(--text)]">{t.docs.toLocaleString()}</td>
                        <td className="px-5 py-3 text-[var(--text-secondary)]">
                          {(t.disk_bytes / (1024 * 1024)).toFixed(2)}
                        </td>
                        <td className="px-5 py-3 text-[var(--text)]">
                          {t.queries_total.toLocaleString()}
                        </td>
                        <td className="px-5 py-3 text-[var(--text-secondary)]">
                          {t.resident_collections}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </section>

          {/* All Cluster Keys with Kill-Switch */}
          <section className="rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] overflow-hidden">
            <div className="flex items-center justify-between border-b border-[var(--line)] px-5 py-3.5">
              <div className="flex items-center gap-2">
                <KeyRound className="h-4 w-4 text-[var(--brand)]" aria-hidden="true" />
                <h2 className="text-sm font-semibold text-[var(--text)]">
                  Engine Keys ({data?.keys.length ?? 0})
                </h2>
              </div>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[680px] text-left text-xs">
                <thead className="border-b border-[var(--line)] bg-[var(--canvas-raised)] text-[var(--text-secondary)]">
                  <tr>
                    <th className="px-5 py-2.5 font-medium">Key ID</th>
                    <th className="px-5 py-2.5 font-medium">Prefix</th>
                    <th className="px-5 py-2.5 font-medium">Role</th>
                    <th className="px-5 py-2.5 font-medium">Tenant</th>
                    <th className="px-5 py-2.5 font-medium">Quotas</th>
                    <th className="px-5 py-2.5 text-right font-medium">Kill Switch</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--line)] font-mono-tabular">
                  {(data?.keys ?? []).length === 0 ? (
                    <tr>
                      <td colSpan={6} className="px-5 py-6 text-center text-[var(--text-secondary)]">
                        No keys returned from engine.
                      </td>
                    </tr>
                  ) : (
                    data!.keys.map((k) => {
                      const confirming = confirmKeyId === k.key_id;
                      const revoking = revokingKeyId === k.key_id;
                      const isEnvRoot = k.key_id.startsWith("env_") && !k.tenant_namespace;

                      return (
                        <tr key={k.key_id} className="hover:bg-[var(--surface-2)]/50">
                          <td className="px-5 py-3 text-[var(--text)]">
                            <div>{k.key_id}</div>
                            {(k.agent_id || typeof k.expires_at === "number") && (
                              <div className="mt-0.5 flex flex-wrap gap-1.5 text-[10px] text-[var(--text-tertiary)]">
                                {k.agent_id && (
                                  <span className="rounded border border-[var(--line)] bg-[var(--canvas)] px-1.5 py-0.5 text-[var(--text)]">
                                    agent:{k.agent_id}
                                  </span>
                                )}
                                {typeof k.expires_at === "number" && (
                                  <span>
                                    exp{" "}
                                    {new Date(k.expires_at * 1000).toISOString().slice(0, 16)}Z
                                  </span>
                                )}
                              </div>
                            )}
                          </td>
                          <td className="px-5 py-3 text-[var(--brand)]">{k.key_prefix}</td>
                          <td className="px-5 py-3 text-[var(--text)]">{k.role}</td>
                          <td className="px-5 py-3 text-[var(--text-secondary)]">
                            {k.tenant_namespace ?? "cluster-admin"}
                          </td>
                          <td className="px-5 py-3 text-[var(--text-secondary)]">
                            {k.max_qps ?? "∞"} QPS · {k.max_docs ?? "∞"} docs ·{" "}
                            {k.max_collections ?? "∞"} cols
                          </td>
                          <td className="px-5 py-3 text-right">
                            {isEnvRoot ? (
                              <span className="text-[11px] text-[var(--text-tertiary)]">
                                Env Root
                              </span>
                            ) : confirming ? (
                              <div className="inline-flex items-center gap-2">
                                <button
                                  type="button"
                                  onClick={() => void handleRevoke(k.key_id)}
                                  disabled={revoking}
                                  className="inline-flex items-center gap-1 rounded-lg bg-[var(--danger)] px-2.5 py-1 text-[11px] font-semibold text-[var(--on-danger)] hover:opacity-90 disabled:opacity-60 cursor-pointer"
                                >
                                  {revoking && (
                                    <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                                  )}
                                  <span>{revoking ? "Revoking..." : "Confirm"}</span>
                                </button>
                                <button
                                  type="button"
                                  onClick={() => setConfirmKeyId(null)}
                                  disabled={revoking}
                                  className="rounded-lg border border-[var(--line)] px-2 py-1 text-[11px] text-[var(--text-secondary)] hover:text-[var(--text)] cursor-pointer"
                                >
                                  Cancel
                                </button>
                              </div>
                            ) : (
                              <button
                                type="button"
                                onClick={() => setConfirmKeyId(k.key_id)}
                                className="inline-flex items-center gap-1 rounded-lg border border-[var(--danger)]/40 bg-[var(--danger)]/10 px-2.5 py-1 text-[11px] font-medium text-[var(--danger)] hover:bg-[var(--danger)] hover:text-[var(--on-danger)] transition-colors cursor-pointer"
                              >
                                <Trash2 className="h-3 w-3" aria-hidden="true" />
                                <span>Revoke Key</span>
                              </button>
                            )}
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </section>

          {/* Upgrade Requests from Supabase */}
          <section className="rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] overflow-hidden">
            <div className="border-b border-[var(--line)] px-5 py-3.5">
              <h2 className="text-sm font-semibold text-[var(--text)]">
                Upgrade Requests ({data?.upgrade_requests.length ?? 0})
              </h2>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[600px] text-left text-xs">
                <thead className="border-b border-[var(--line)] bg-[var(--canvas-raised)] text-[var(--text-secondary)]">
                  <tr>
                    <th className="px-5 py-2.5 font-medium">User ID</th>
                    <th className="px-5 py-2.5 font-medium">Target</th>
                    <th className="px-5 py-2.5 font-medium">Use Case</th>
                    <th className="px-5 py-2.5 font-medium">Status</th>
                    <th className="px-5 py-2.5 font-medium">Submitted</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--line)]">
                  {(data?.upgrade_requests ?? []).length === 0 ? (
                    <tr>
                      <td colSpan={5} className="px-5 py-6 text-center text-[var(--text-secondary)]">
                        No upgrade requests submitted yet.
                      </td>
                    </tr>
                  ) : (
                    data!.upgrade_requests.map((req) => {
                      const matchedUser = userLookup.get(req.user_id);
                      return (
                        <tr key={req.id} className="hover:bg-[var(--surface-2)]/50">
                          <td className="px-5 py-3">
                            {matchedUser ? (
                              <div>
                                <div className="font-medium text-[var(--text)]">
                                  {matchedUser.github_username
                                    ? `@${matchedUser.github_username}`
                                    : matchedUser.first_name || req.user_id.slice(0, 8)}
                                </div>
                                <div className="font-mono text-[11px] text-[var(--text-tertiary)]">
                                  {matchedUser.tenant_namespace}
                                </div>
                              </div>
                            ) : (
                              <span className="font-mono text-[var(--text-secondary)]">
                                {req.user_id}
                              </span>
                            )}
                          </td>
                          <td className="px-5 py-3 font-mono text-[var(--brand)]">
                            {req.target_tier}
                          </td>
                          <td className="px-5 py-3 text-[var(--text)] max-w-md">{req.use_case}</td>
                          <td className="px-5 py-3">
                            <StatusPill tone="brand" className="text-[10px] py-0 px-2">
                              {req.status}
                            </StatusPill>
                          </td>
                          <td className="px-5 py-3 font-mono-tabular text-[var(--text-secondary)]">
                            {new Date(req.created_at).toLocaleDateString()}
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
