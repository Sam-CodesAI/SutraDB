"use client";

import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import {
  AlertTriangle,
  Clock,
  FlaskConical,
  Layers,
  Loader2,
  Plus,
  RefreshCw,
  Settings2,
  Trash2,
  X,
} from "lucide-react";
import { useDashboard } from "@/components/DashboardContext";
import { SutraLoader } from "@/components/SutraLogo";
import { useToast } from "@/components/ToastProvider";
import { EmptyState, PageHeader, StatusPill } from "@/components/ui";
import type { CollectionsListResponse, CollectionSummary } from "@/lib/types";

const DIMENSION_PRESETS = [128, 384, 768, 1536] as const;
const METRIC_OPTIONS = ["cosine", "dot", "euclidean"] as const;

export function CollectionsClient() {
  const { profile, refreshUsage } = useDashboard();
  const { toast, countdownToast } = useToast();
  const searchParams = useSearchParams();

  const initialDimParam = Number(searchParams.get("dim"));
  const initialDim = DIMENSION_PRESETS.includes(
    initialDimParam as (typeof DIMENSION_PRESETS)[number],
  )
    ? initialDimParam
    : 128;

  const [collections, setCollections] = useState<CollectionSummary[]>([]);
  const [engineOnline, setEngineOnline] = useState<boolean>(true);
  const [engineStandby, setEngineStandby] = useState<boolean>(false);
  const [engineError, setEngineError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Create Collection Modal State
  const [modalOpen, setModalOpen] = useState(() => searchParams.get("create") === "1");
  const [suffix, setSuffix] = useState("docs");
  const [dimension, setDimension] = useState<number>(initialDim);
  const [metric, setMetric] = useState<(typeof METRIC_OPTIONS)[number]>("cosine");
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);

  // 2-step delete + 5s undo state
  const [confirmDeleteName, setConfirmDeleteName] = useState<string | null>(null);
  const [pendingDeleteNames, setPendingDeleteNames] = useState<string[]>([]);

  const suffixInputRef = useRef<HTMLInputElement | null>(null);

  const fetchCollections = useCallback(async () => {
    const res = await fetch("/api/collections", { method: "GET", cache: "no-store" });
    const json = (await res.json()) as CollectionsListResponse & { error?: string };
    if (!res.ok) {
      throw new Error(json.error || `Failed to load collections (HTTP ${res.status})`);
    }
    return json;
  }, []);

  const refreshCollections = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const json = await fetchCollections();
      setCollections(json.collections);
      setEngineOnline(json.engine_online);
      setEngineStandby(json.engine_standby);
      setEngineError(json.engine_error ?? null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load collections.");
    } finally {
      setLoading(false);
    }
  }, [fetchCollections]);

  useEffect(() => {
    let active = true;
    fetchCollections()
      .then((json) => {
        if (!active) return;
        setCollections(json.collections);
        setEngineOnline(json.engine_online);
        setEngineStandby(json.engine_standby);
        setEngineError(json.engine_error ?? null);
        setError(null);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Failed to load collections.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [fetchCollections]);

  const closeModal = useCallback(() => {
    setModalOpen(false);
    setCreateError(null);
  }, []);

  useEffect(() => {
    if (!modalOpen) return;
    suffixInputRef.current?.focus();
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") closeModal();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [modalOpen, closeModal]);

  const handleCreate = async (e: FormEvent) => {
    e.preventDefault();
    setCreating(true);
    setCreateError(null);
    try {
      const res = await fetch("/api/collections", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          suffix: suffix.trim(),
          dimension,
          metric,
        }),
      });
      const data = (await res.json()) as { error?: string };
      if (!res.ok) {
        setCreateError(data.error || `Failed to create collection (HTTP ${res.status})`);
        return;
      }
      setModalOpen(false);
      setSuffix("docs");
      toast({
        variant: "success",
        title: "Collection created",
        description: `${profile.tenant_namespace}_${suffix.trim()} (${dimension}d · ${metric})`,
      });
      await Promise.all([refreshCollections(), refreshUsage()]);
    } catch (err) {
      setCreateError(err instanceof Error ? err.message : "Failed to create collection.");
    } finally {
      setCreating(false);
    }
  };

  const scheduleDelete = (fullName: string) => {
    setConfirmDeleteName(null);
    setError(null);
    setPendingDeleteNames((prev) => (prev.includes(fullName) ? prev : [...prev, fullName]));

    countdownToast({
      title: `Deleting '${fullName}'`,
      description: "Collection and its WAL/segment files will be dropped.",
      durationSeconds: 5,
      onUndo: () => {
        setPendingDeleteNames((prev) => prev.filter((n) => n !== fullName));
        toast({
          variant: "info",
          title: "Deletion cancelled",
          description: `Kept '${fullName}' intact.`,
        });
      },
      onCommit: async () => {
        try {
          const res = await fetch(`/api/collections/${encodeURIComponent(fullName)}`, {
            method: "DELETE",
          });
          const data = (await res.json()) as { error?: string };
          if (!res.ok) {
            const msg = data.error || `Failed to delete collection (HTTP ${res.status})`;
            setError(msg);
            toast({ variant: "error", title: "Delete failed", description: msg });
            return;
          }
          setCollections((prev) => prev.filter((c) => c.name !== fullName));
          toast({
            variant: "success",
            title: "Collection deleted",
            description: fullName,
          });
          void refreshUsage();
        } catch (err) {
          const msg = err instanceof Error ? err.message : "Failed to delete collection.";
          setError(msg);
          toast({ variant: "error", title: "Delete failed", description: msg });
        } finally {
          setPendingDeleteNames((prev) => prev.filter((n) => n !== fullName));
        }
      },
    });
  };

  const atLimit = collections.length >= profile.max_collections;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Collections"
        description={
          <>
            Manage isolated collections under{" "}
            <code className="font-mono text-[var(--brand)]">{profile.tenant_namespace}_*</code>.
          </>
        }
        actions={
          <>
            <span
              className={`rounded-lg border px-2.5 py-1.5 font-mono-tabular text-xs whitespace-nowrap shrink-0 ${
                atLimit
                  ? "border-[var(--danger)]/40 bg-[var(--danger)]/10 text-[var(--danger)]"
                  : "border-[var(--line)] bg-[var(--surface-1)] text-[var(--text-secondary)]"
              }`}
            >
              {collections.length} / {profile.max_collections} collections
            </span>

            <button
              type="button"
              onClick={() => void refreshCollections()}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-[10px] border border-[var(--line)] bg-[var(--surface-1)] px-3 py-2 text-xs font-medium text-[var(--text)] hover:border-[var(--line-strong)] hover:bg-[var(--surface-2)] disabled:opacity-50 whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${loading ? "animate-spin text-[var(--brand)]" : "text-[var(--text-tertiary)]"}`}
                aria-hidden="true"
              />
              <span>Refresh</span>
            </button>

            <button
              type="button"
              onClick={() => setModalOpen(true)}
              disabled={atLimit || !engineOnline || loading}
              className="btn-primary-brand inline-flex items-center gap-1.5 rounded-[10px] px-3.5 py-2 text-xs font-semibold transition-colors disabled:opacity-50 disabled:cursor-not-allowed whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Plus className="h-4 w-4" aria-hidden="true" />
              <span>Create Collection</span>
            </button>
          </>
        }
      />

      {!loading && (!engineOnline || engineStandby) && (
        <div
          role="status"
          className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[var(--warning)]/40 bg-[var(--warning)]/10 px-4 py-3 text-xs text-[var(--text)]"
        >
          <div className="flex items-start gap-2.5">
            <Clock className="h-4 w-4 shrink-0 text-[var(--warning)] mt-0.5" aria-hidden="true" />
            <span>
              <strong className="text-[var(--warning)]">Engine Standby:</strong>{" "}
              {engineError
                ? `Unable to reach SutraDB engine (${engineError}).`
                : "Configure `SUTRADB_ADMIN_KEY` and `SUTRADB_ADMIN_URL` on Vercel to create or inspect collections from this tab."}
            </span>
          </div>
          <button
            type="button"
            onClick={() => void refreshCollections()}
            className="rounded-lg border border-[var(--warning)]/45 px-2.5 py-1 font-medium text-[var(--warning)] hover:bg-[var(--warning)]/15 cursor-pointer"
          >
            Retry
          </button>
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

      <div className="rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] overflow-hidden">
        {loading ? (
          <div className="flex items-center justify-center p-10">
            <SutraLoader size="sm" label="Loading collections..." />
          </div>
        ) : collections.length === 0 ? (
          <EmptyState
            icon={<Layers className="h-5 w-5" aria-hidden="true" />}
            title="No collections yet"
            description={
              <>
                Create a collection with WAL persistence enabled or seed 7 sample docs (6 active) inside{" "}
                <Link href="/dashboard/playground" className="text-[var(--brand)] underline">
                  Query Lab
                </Link>
                .
              </>
            }
            action={
              engineOnline && !atLimit ? (
                <button
                  type="button"
                  onClick={() => setModalOpen(true)}
                  className="btn-primary-brand inline-flex items-center gap-1.5 rounded-[10px] px-4 py-2 text-xs font-semibold cursor-pointer"
                >
                  <Plus className="h-4 w-4" aria-hidden="true" />
                  <span>Create Collection</span>
                </button>
              ) : undefined
            }
            className="border-0 rounded-none"
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[640px] text-left text-xs">
              <thead className="border-b border-[var(--line)] bg-[var(--canvas-raised)] text-[var(--text-secondary)]">
                <tr>
                  <th className="px-5 py-3 font-medium">Name</th>
                  <th className="px-5 py-3 font-medium">Docs</th>
                  <th className="px-5 py-3 font-medium">Dim / Metric</th>
                  <th className="px-5 py-3 font-medium">WAL / State</th>
                  <th className="px-5 py-3 text-right font-medium">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--line)]">
                {collections.map((col) => {
                  const confirming = confirmDeleteName === col.name;
                  const pendingDelete = pendingDeleteNames.includes(col.name);
                  const suffixName = col.name.startsWith(`${profile.tenant_namespace}_`)
                    ? col.name.slice(`${profile.tenant_namespace}_`.length)
                    : col.name;

                  return (
                    <tr
                      key={col.name}
                      className={`hover:bg-[var(--surface-2)]/50 ${pendingDelete ? "opacity-50" : ""}`}
                    >
                      <td className="px-5 py-3.5 font-mono text-[var(--text)]">
                        <Link
                          href={`/dashboard/collections/${encodeURIComponent(col.name)}`}
                          className="text-[var(--text)] hover:text-[var(--brand)] underline-offset-4 hover:underline"
                        >
                          {col.name}
                        </Link>
                      </td>
                      <td className="px-5 py-3.5 font-mono-tabular text-[var(--text)]">
                        {col.count.toLocaleString()}
                      </td>
                      <td className="px-5 py-3.5 font-mono-tabular text-[var(--text-secondary)]">
                        {col.dimension}d · {col.metric}
                      </td>
                      <td className="px-5 py-3.5">
                        <div className="inline-flex items-center gap-1.5">
                          <StatusPill tone={col.enable_wal ? "success" : "neutral"}>
                            {col.enable_wal ? "WAL" : "Mem"}
                          </StatusPill>
                          <StatusPill tone="neutral">
                            {col.resident ? "Warm" : "Cold"}
                          </StatusPill>
                        </div>
                      </td>
                      <td className="px-5 py-3.5 text-right">
                        <div className="inline-flex items-center gap-2">
                          <Link
                            href={`/dashboard/collections/${encodeURIComponent(col.name)}`}
                            className="inline-flex items-center gap-1 rounded-lg border border-[var(--line)] bg-[var(--canvas)] px-2.5 py-1 text-[11px] font-medium text-[var(--text)] hover:border-[var(--brand)]/40 hover:text-[var(--brand)]"
                          >
                            <Settings2 className="h-3 w-3" aria-hidden="true" />
                            <span>Settings</span>
                          </Link>

                          <Link
                            href={`/dashboard/playground?collection=${encodeURIComponent(suffixName)}`}
                            className="inline-flex items-center gap-1 rounded-lg border border-[var(--line)] bg-[var(--canvas)] px-2.5 py-1 text-[11px] font-medium text-[var(--text)] hover:border-[var(--brand)]/40 hover:text-[var(--brand)]"
                          >
                            <FlaskConical className="h-3 w-3" aria-hidden="true" />
                            <span>Query</span>
                          </Link>

                          {pendingDelete ? (
                            <span className="font-mono text-[11px] text-[var(--warning)]">
                              Deleting in 5s...
                            </span>
                          ) : confirming ? (
                            <>
                              <button
                                type="button"
                                onClick={() => scheduleDelete(col.name)}
                                className="inline-flex items-center gap-1 rounded-lg bg-[var(--danger)] px-2.5 py-1 text-[11px] font-semibold text-[var(--on-danger)] hover:opacity-90 cursor-pointer"
                              >
                                <span>Confirm Delete</span>
                              </button>
                              <button
                                type="button"
                                onClick={() => setConfirmDeleteName(null)}
                                className="rounded-lg border border-[var(--line)] px-2 py-1 text-[11px] text-[var(--text-secondary)] hover:text-[var(--text)] cursor-pointer"
                              >
                                Cancel
                              </button>
                            </>
                          ) : (
                            <button
                              type="button"
                              onClick={() => setConfirmDeleteName(col.name)}
                              className="inline-flex items-center gap-1 rounded-lg border border-[var(--danger)]/40 bg-[var(--danger)]/10 px-2.5 py-1 text-[11px] font-medium text-[var(--danger)] hover:bg-[var(--danger)] hover:text-[var(--on-danger)] transition-colors cursor-pointer"
                            >
                              <Trash2 className="h-3 w-3" aria-hidden="true" />
                              <span>Delete</span>
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Create Collection Modal */}
      {modalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-[var(--dialog-backdrop)] px-4 backdrop-blur-xs"
          role="dialog"
          aria-modal="true"
          aria-labelledby="create-collection-title"
          onClick={(e) => {
            if (e.target === e.currentTarget) closeModal();
          }}
        >
          <div className="w-full max-w-md rounded-2xl border border-[var(--line-strong)] bg-[var(--surface-1)] p-6 shadow-2xl shadow-black/50">
            <div className="flex items-center justify-between">
              <h2
                id="create-collection-title"
                className="text-base font-semibold text-[var(--text)]"
              >
                Create Collection
              </h2>
              <button
                type="button"
                onClick={closeModal}
                aria-label="Close modal"
                className="rounded-lg p-1 text-[var(--text-tertiary)] hover:bg-[var(--surface-2)] hover:text-[var(--text)] cursor-pointer"
              >
                <X className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>

            <form onSubmit={handleCreate} className="mt-4 space-y-4">
              <div>
                <label
                  htmlFor="collection-suffix-input"
                  className="block text-xs font-medium text-[var(--text-secondary)]"
                >
                  Collection suffix
                </label>
                <div className="mt-1.5 flex items-stretch overflow-hidden rounded-[10px] border border-[var(--line)] bg-[var(--canvas)]">
                  <span className="flex items-center border-r border-[var(--line)] bg-[var(--surface-2)] px-3 font-mono text-xs text-[var(--brand)] select-none">
                    {profile.tenant_namespace}_
                  </span>
                  <input
                    ref={suffixInputRef}
                    id="collection-suffix-input"
                    type="text"
                    required
                    value={suffix}
                    onChange={(e) => setSuffix(e.target.value)}
                    placeholder="docs"
                    spellCheck={false}
                    className="w-full bg-transparent px-3 py-2 font-mono text-xs text-[var(--text)] placeholder:text-[var(--text-tertiary)] focus:outline-none"
                  />
                </div>
              </div>

              <div>
                <span className="block text-xs font-medium text-[var(--text-secondary)]">
                  Vector Dimension
                </span>
                <div className="mt-1.5 grid grid-cols-4 gap-2">
                  {DIMENSION_PRESETS.map((dim) => (
                    <button
                      key={dim}
                      type="button"
                      onClick={() => setDimension(dim)}
                      className={`rounded-lg border px-2 py-2 font-mono-tabular text-xs font-medium transition-colors cursor-pointer ${
                        dimension === dim
                          ? "border-[var(--brand)]/55 bg-[var(--brand)]/12 text-[var(--brand)]"
                          : "border-[var(--line)] bg-[var(--canvas)] text-[var(--text-secondary)] hover:text-[var(--text)]"
                      }`}
                    >
                      {dim}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <span className="block text-xs font-medium text-[var(--text-secondary)]">
                  Distance Metric
                </span>
                <div className="mt-1.5 grid grid-cols-3 gap-2">
                  {METRIC_OPTIONS.map((m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => setMetric(m)}
                      className={`rounded-lg border px-2 py-2 font-mono text-xs font-medium transition-colors cursor-pointer ${
                        metric === m
                          ? "border-[var(--brand)]/55 bg-[var(--brand)]/12 text-[var(--brand)]"
                          : "border-[var(--line)] bg-[var(--canvas)] text-[var(--text-secondary)] hover:text-[var(--text)]"
                      }`}
                    >
                      {m}
                    </button>
                  ))}
                </div>
              </div>

              {createError && (
                <div
                  role="alert"
                  className="rounded-xl border border-[var(--danger)]/40 bg-[var(--danger)]/10 p-3 text-xs text-[var(--text)]"
                >
                  {createError}
                </div>
              )}

              <div className="flex items-center justify-end gap-2 pt-2">
                <button
                  type="button"
                  onClick={closeModal}
                  className="rounded-[10px] border border-[var(--line)] px-3.5 py-2 text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text)] cursor-pointer"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={creating}
                  className="btn-primary-brand inline-flex items-center gap-2 rounded-[10px] px-4 py-2 text-xs font-semibold disabled:opacity-60 cursor-pointer"
                >
                  {creating && (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                  )}
                  <span>{creating ? "Creating..." : "Create with WAL"}</span>
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
