"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import {
  AlertTriangle,
  ArrowLeft,
  Clock,
  CloudUpload,
  FlaskConical,
  HardDrive,
  Loader2,
  RefreshCw,
  Trash2,
} from "lucide-react";
import { useDashboard } from "@/components/DashboardContext";
import { SutraLoader } from "@/components/SutraLogo";
import { useToast } from "@/components/ToastProvider";
import type { CollectionDetailResponse } from "@/lib/types";

export function CollectionDetailClient({
  collectionName: propName,
}: {
  collectionName?: string;
} = {}) {
  const router = useRouter();
  const routeParams = useParams<{ name?: string }>();
  const rawParam = propName ?? routeParams?.name ?? "";
  const collectionName = decodeURIComponent(rawParam);
  const { profile, refreshUsage } = useDashboard();
  const { toast, countdownToast } = useToast();

  const [detail, setDetail] = useState<CollectionDetailResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [backingUp, setBackingUp] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [pendingDelete, setPendingDelete] = useState(false);

  const loadDetail = useCallback(async () => {
    const res = await fetch(
      `/api/collections/${encodeURIComponent(collectionName)}`,
      { method: "GET", cache: "no-store" },
    );
    const json = (await res.json()) as CollectionDetailResponse & { error?: string };
    if (!res.ok) {
      throw new Error(json.error || `Failed to inspect collection (HTTP ${res.status})`);
    }
    return json;
  }, [collectionName]);

  const refreshDetail = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const json = await loadDetail();
      setDetail(json);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load collection stats.");
    } finally {
      setLoading(false);
    }
  }, [loadDetail]);

  useEffect(() => {
    let active = true;
    loadDetail()
      .then((json) => {
        if (active) setDetail(json);
      })
      .catch((err: unknown) => {
        if (active) {
          setError(err instanceof Error ? err.message : "Failed to load collection stats.");
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [loadDetail]);

  const handleBackupNow = async () => {
    setBackingUp(true);
    try {
      const res = await fetch(
        `/api/collections/${encodeURIComponent(collectionName)}/backup`,
        { method: "POST" },
      );
      const data = (await res.json()) as {
        generation?: number;
        synced_lsn?: number;
        objects_uploaded?: number;
        etag?: string | null;
        error?: string;
      };
      if (!res.ok) {
        toast({
          variant: "error",
          title: "Cloudflare R2 backup failed",
          description: data.error || `HTTP ${res.status}`,
        });
        return;
      }

      toast({
        variant: "success",
        title: `Backed up to R2 (Gen #${data.generation ?? 0})`,
        description: `Synced LSN ${data.synced_lsn ?? 0} · ${data.objects_uploaded ?? 0} object(s) uploaded`,
        details: data.etag ? `ETag: ${data.etag}` : undefined,
      });

      await Promise.all([refreshDetail(), refreshUsage()]);
    } catch (err) {
      toast({
        variant: "error",
        title: "R2 backup failed",
        description: err instanceof Error ? err.message : "Network error",
      });
    } finally {
      setBackingUp(false);
    }
  };

  const scheduleDelete = () => {
    setConfirmDelete(false);
    setPendingDelete(true);

    countdownToast({
      title: `Deleting '${collectionName}'`,
      description: "Collection and its WAL/segment files will be dropped.",
      durationSeconds: 5,
      onUndo: () => {
        setPendingDelete(false);
        toast({
          variant: "info",
          title: "Deletion cancelled",
          description: `Kept '${collectionName}' intact.`,
        });
      },
      onCommit: async () => {
        try {
          const res = await fetch(
            `/api/collections/${encodeURIComponent(collectionName)}`,
            { method: "DELETE" },
          );
          const data = (await res.json()) as { error?: string };
          if (!res.ok) {
            setPendingDelete(false);
            toast({
              variant: "error",
              title: "Delete failed",
              description: data.error || `HTTP ${res.status}`,
            });
            return;
          }
          toast({
            variant: "success",
            title: "Collection deleted",
            description: collectionName,
          });
          void refreshUsage();
          router.push("/dashboard/collections");
        } catch (err) {
          setPendingDelete(false);
          toast({
            variant: "error",
            title: "Delete failed",
            description: err instanceof Error ? err.message : "Network error",
          });
        }
      },
    });
  };

  const suffix = collectionName.startsWith(`${profile.tenant_namespace}_`)
    ? collectionName.slice(`${profile.tenant_namespace}_`.length)
    : collectionName;

  if (loading) {
    return (
      <div className="flex min-h-[40vh] items-center justify-center rounded-lg border border-[#27272A] bg-[#111114]">
        <SutraLoader size="md" label={`Inspecting ${collectionName}...`} />
      </div>
    );
  }

  const col = detail?.collection;
  const standby = !detail || detail.engine_standby || !detail.engine_online;
  const diskMb = col ? (col.disk_bytes / (1024 * 1024)).toFixed(2) : "0.00";
  const lastSyncStr =
    col && col.r2_last_sync_ts > 0
      ? new Date(col.r2_last_sync_ts * 1000).toLocaleString()
      : "Not synced yet";

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <Link
            href="/dashboard/collections"
            className="inline-flex items-center gap-1.5 text-xs text-[#A1A1AA] hover:text-[#F59E0B] mb-2"
          >
            <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Back to Collections</span>
          </Link>
          <h1 className="font-mono text-xl sm:text-2xl font-semibold tracking-tight text-[#FAFAFA] break-all">
            {collectionName}
          </h1>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => void refreshDetail()}
            className="inline-flex items-center gap-1.5 rounded-md border border-[#27272A] bg-[#111114] px-3 py-2 text-xs font-medium text-[#FAFAFA] hover:border-[#3F3F46] whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RefreshCw className="h-3.5 w-3.5 text-[#A1A1AA]" aria-hidden="true" />
            <span>Refresh</span>
          </button>

          <Link
            href={`/dashboard/playground?collection=${encodeURIComponent(suffix)}`}
            className="inline-flex items-center gap-1.5 rounded-md bg-[#F59E0B] px-3.5 py-2 text-xs font-semibold text-[#09090B] hover:bg-[#D97706] whitespace-nowrap shrink-0"
          >
            <FlaskConical className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Query in Lab</span>
          </Link>
        </div>
      </div>

      {standby && (
        <div
          role="status"
          className="flex items-center gap-2.5 rounded-lg border border-[#F59E0B]/40 bg-[#F59E0B]/10 p-4 text-xs text-[#FDE68A]"
        >
          <Clock className="h-4 w-4 shrink-0 text-[#F59E0B]" aria-hidden="true" />
          <span>
            Engine Standby: {detail?.engine_error || "Configure SUTRADB_ADMIN_KEY/URL to inspect live stats."}
          </span>
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-lg border border-[#EF4444]/40 bg-[#EF4444]/10 p-4 text-xs text-[#FCA5A5]"
        >
          <AlertTriangle className="h-4 w-4 shrink-0 text-[#EF4444]" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      {col && (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-lg border border-[#27272A] bg-[#111114] p-5">
              <div className="text-xs text-[#A1A1AA]">Vector Dimension</div>
              <div className="mt-2 font-mono-tabular text-2xl font-semibold text-[#FAFAFA]">
                {col.dimension}d
              </div>
              <div className="mt-1 font-mono text-[11px] text-[#A1A1AA]">
                metric: {col.metric}
              </div>
            </div>

            <div className="rounded-lg border border-[#27272A] bg-[#111114] p-5">
              <div className="text-xs text-[#A1A1AA]">Documents</div>
              <div className="mt-2 font-mono-tabular text-2xl font-semibold text-[#FAFAFA]">
                {col.count.toLocaleString()}
              </div>
              <div className="mt-1 font-mono text-[11px] text-[#A1A1AA]">
                {col.resident ? "Warm in Pool" : "Cold on Disk"}
              </div>
            </div>

            <div className="rounded-lg border border-[#27272A] bg-[#111114] p-5">
              <div className="flex items-center justify-between text-xs text-[#A1A1AA]">
                <span>Disk Footprint</span>
                <HardDrive className="h-3.5 w-3.5 text-[#F59E0B]" aria-hidden="true" />
              </div>
              <div className="mt-2 font-mono-tabular text-2xl font-semibold text-[#FAFAFA]">
                {diskMb} MB
              </div>
              <div className="mt-1 font-mono-tabular text-[11px] text-[#A1A1AA]">
                {col.disk_bytes.toLocaleString()} bytes
              </div>
            </div>

            <div className="rounded-lg border border-[#27272A] bg-[#111114] p-5">
              <div className="text-xs text-[#A1A1AA]">R2 Generation #</div>
              <div className="mt-2 font-mono-tabular text-2xl font-semibold text-[#F59E0B]">
                Gen {col.generation}
              </div>
              <div className="mt-1 font-mono-tabular text-[11px] text-[#A1A1AA]">
                LSN: {col.r2_synced_lsn}
              </div>
            </div>
          </div>

          {/* R2 Snapshot Control */}
          <section className="rounded-lg border border-[#F59E0B]/35 bg-[#111114] p-6 flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
            <div className="space-y-1">
              <div className="flex items-center gap-2 text-sm font-semibold text-[#FAFAFA]">
                <CloudUpload className="h-4 w-4 text-[#F59E0B]" aria-hidden="true" />
                <h2>Cloudflare R2 Durability & Manual Snapshot</h2>
              </div>
              <p className="text-xs text-[#A1A1AA]">
                Flushes memtable/SWB2 WALs and pushes an atomic manifest CAS snapshot to R2.
                Last sync: <span className="font-mono text-[#FAFAFA]">{lastSyncStr}</span>
              </p>
            </div>

            <button
              type="button"
              disabled={backingUp || standby}
              onClick={() => void handleBackupNow()}
              className="inline-flex items-center gap-2 rounded-md bg-[#F59E0B] px-4 py-2.5 text-xs font-semibold text-[#09090B] hover:bg-[#D97706] disabled:opacity-50 disabled:cursor-not-allowed whitespace-nowrap shrink-0 cursor-pointer"
            >
              {backingUp ? (
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
              ) : (
                <CloudUpload className="h-4 w-4" aria-hidden="true" />
              )}
              <span>{backingUp ? "Backing up to R2..." : "Backup to R2 Now"}</span>
            </button>
          </section>

          {/* Danger Zone */}
          <section className="rounded-lg border border-[#EF4444]/40 bg-[#111114] p-6 flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
            <div className="space-y-1">
              <h2 className="text-sm font-semibold text-[#EF4444]">Danger Zone</h2>
              <p className="text-xs text-[#A1A1AA]">
                Drop <code className="font-mono text-[#FAFAFA]">{collectionName}</code> permanently
                from SutraDB Server (with a 5-second Undo countdown window).
              </p>
            </div>

            {pendingDelete ? (
              <span className="font-mono text-xs text-[#F59E0B]">Scheduled for deletion...</span>
            ) : confirmDelete ? (
              <div className="flex items-center gap-2 shrink-0">
                <button
                  type="button"
                  onClick={scheduleDelete}
                  className="rounded-md bg-[#EF4444] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[#DC2626] cursor-pointer"
                >
                  Confirm Delete
                </button>
                <button
                  type="button"
                  onClick={() => setConfirmDelete(false)}
                  className="rounded-md border border-[#27272A] px-3 py-2 text-xs text-[#A1A1AA] hover:text-[#FAFAFA] cursor-pointer"
                >
                  Cancel
                </button>
              </div>
            ) : (
              <button
                type="button"
                disabled={standby}
                onClick={() => setConfirmDelete(true)}
                className="inline-flex items-center gap-1.5 rounded-md border border-[#EF4444]/50 bg-[#EF4444]/10 px-4 py-2 text-xs font-semibold text-[#EF4444] hover:bg-[#EF4444] hover:text-white disabled:opacity-50 cursor-pointer shrink-0"
              >
                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Delete Collection</span>
              </button>
            )}
          </section>
        </>
      )}
    </div>
  );
}
