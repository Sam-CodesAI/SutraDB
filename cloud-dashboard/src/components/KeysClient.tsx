"use client";

import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import Link from "next/link";
import {
  AlertTriangle,
  KeyRound,
  Loader2,
  Plus,
  ShieldAlert,
  Trash2,
  X,
} from "lucide-react";
import { CopyButton } from "@/components/CopyButton";
import { useDashboard } from "@/components/DashboardContext";
import { SutraLoader } from "@/components/SutraLogo";
import type { ApiKeyRow } from "@/lib/types";

const HOBBY_MAX_ACTIVE = 2;

export function KeysClient() {
  const { profile, refreshUsage } = useDashboard();
  const [keys, setKeys] = useState<ApiKeyRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Create Modal State
  const [modalOpen, setModalOpen] = useState(false);
  const [keyName, setKeyName] = useState("");
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);
  const [mintedSecret, setMintedSecret] = useState<string | null>(null);
  const [savedChecked, setSavedChecked] = useState(false);

  // Revoke State
  const [confirmRevokeId, setConfirmRevokeId] = useState<string | null>(null);
  const [revokingId, setRevokingId] = useState<string | null>(null);

  const nameInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    let active = true;
    fetch("/api/keys", { method: "GET", cache: "no-store" })
      .then(async (res) => {
        const data = (await res.json()) as { keys?: ApiKeyRow[]; error?: string };
        if (!res.ok) {
          throw new Error(data.error || `Failed to load keys (HTTP ${res.status})`);
        }
        return data.keys ?? [];
      })
      .then((rows) => {
        if (!active) return;
        setKeys(rows);
        setError(null);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Failed to load API keys.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const closeModal = useCallback(() => {
    if (mintedSecret && !savedChecked) return;
    setModalOpen(false);
    setKeyName("");
    setCreateError(null);
    setMintedSecret(null);
    setSavedChecked(false);
  }, [mintedSecret, savedChecked]);

  useEffect(() => {
    if (!modalOpen) return;
    nameInputRef.current?.focus();
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        closeModal();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [modalOpen, closeModal]);

  const activeKeysCount = keys.filter((k) => k.revoked_at === null).length;
  const atHobbyCap = profile.tier === "hobby" && activeKeysCount >= HOBBY_MAX_ACTIVE;

  const handleCreate = async (e: FormEvent) => {
    e.preventDefault();
    setCreating(true);
    setCreateError(null);

    try {
      const res = await fetch("/api/keys", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: keyName.trim() || "Production Key" }),
      });
      const data = (await res.json()) as {
        key?: ApiKeyRow;
        api_key?: string;
        error?: string;
      };
      if (!res.ok || !data.key || !data.api_key) {
        setCreateError(data.error || `Failed to create API key (HTTP ${res.status})`);
        return;
      }
      setKeys((prev) => [data.key!, ...prev]);
      setMintedSecret(data.api_key);
      setSavedChecked(false);
      void refreshUsage();
    } catch (err) {
      setCreateError(
        err instanceof Error ? err.message : "Failed to mint API key.",
      );
    } finally {
      setCreating(false);
    }
  };

  const handleRevoke = async (id: string) => {
    setRevokingId(id);
    setError(null);
    try {
      const res = await fetch(`/api/keys/${encodeURIComponent(id)}`, {
        method: "DELETE",
      });
      const data = (await res.json()) as { key?: ApiKeyRow; error?: string };
      if (!res.ok || !data.key) {
        setError(data.error || `Failed to revoke key (HTTP ${res.status})`);
        return;
      }
      setKeys((prev) => prev.map((row) => (row.id === id ? data.key! : row)));
      setConfirmRevokeId(null);
      void refreshUsage();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to revoke API key.");
    } finally {
      setRevokingId(null);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-[#FAFAFA]">
            API Keys
          </h1>
          <p className="mt-1 text-sm text-[#A1A1AA]">
            All keys are scoped to prefix{" "}
            <code className="font-mono text-[#F59E0B]">{profile.tenant_namespace}_*</code>{" "}
            ({profile.max_qps} QPS per key).
          </p>
        </div>

        <div className="flex items-center gap-3 shrink-0">
          {profile.tier === "hobby" && (
            <span
              className={`rounded-md border px-2.5 py-1.5 font-mono-tabular text-xs whitespace-nowrap shrink-0 ${
                atHobbyCap
                  ? "border-[#EF4444]/40 bg-[#EF4444]/10 text-[#FCA5A5]"
                  : "border-[#27272A] bg-[#111114] text-[#A1A1AA]"
              }`}
            >
              {activeKeysCount} / {HOBBY_MAX_ACTIVE} active keys
            </span>
          )}

          <button
            type="button"
            onClick={() => setModalOpen(true)}
            disabled={atHobbyCap || loading}
            className="inline-flex items-center gap-2 rounded-md bg-[#F59E0B] px-3.5 py-2 text-xs font-semibold text-[#09090B] transition-colors hover:bg-[#D97706] disabled:opacity-50 disabled:cursor-not-allowed whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Plus className="h-4 w-4" aria-hidden="true" />
            <span>Create API Key</span>
          </button>
        </div>
      </div>

      {atHobbyCap && (
        <div className="flex items-center justify-between gap-4 rounded-lg border border-[#F59E0B]/30 bg-[#F59E0B]/10 px-4 py-3 text-xs text-[#FDE68A]">
          <span>
            You have reached the Hobby limit of {HOBBY_MAX_ACTIVE} active API keys. Revoke
            an unused key or upgrade to Pro.
          </span>
          <Link
            href="/dashboard/upgrade"
            className="shrink-0 font-semibold text-[#F59E0B] underline hover:text-[#D97706]"
          >
            Upgrade →
          </Link>
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-lg border border-[#EF4444]/40 bg-[#EF4444]/10 p-4 text-xs text-[#FCA5A5]"
        >
          <AlertTriangle className="h-4 w-4 shrink-0 text-[#EF4444] mt-0.5" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      <div className="rounded-lg border border-[#27272A] bg-[#111114] overflow-hidden">
        {loading ? (
          <div className="flex items-center justify-center p-10">
            <SutraLoader size="sm" label="Loading API keys..." />
          </div>
        ) : keys.length === 0 ? (
          <div className="p-10 text-center">
            <KeyRound className="mx-auto h-8 w-8 text-[#A1A1AA]" aria-hidden="true" />
            <h2 className="mt-3 text-sm font-semibold text-[#FAFAFA]">
              No API keys provisioned yet
            </h2>
            <p className="mt-1 text-xs text-[#A1A1AA]">
              Mint a tenant-isolated key to insert vectors or run queries in Query Lab.
            </p>
            <button
              type="button"
              onClick={() => setModalOpen(true)}
              className="mt-4 inline-flex items-center gap-1.5 rounded-md bg-[#F59E0B] px-3.5 py-2 text-xs font-semibold text-[#09090B] hover:bg-[#D97706] cursor-pointer"
            >
              <Plus className="h-4 w-4" aria-hidden="true" />
              <span>Create First Key</span>
            </button>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#27272A] bg-[#09090B] text-[#A1A1AA]">
                <tr>
                  <th className="px-5 py-3 font-medium">Name</th>
                  <th className="px-5 py-3 font-medium">Prefix</th>
                  <th className="px-5 py-3 font-medium">Status</th>
                  <th className="px-5 py-3 font-medium">Created</th>
                  <th className="px-5 py-3 text-right font-medium">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#27272A]">
                {keys.map((key) => {
                  const isRevoked = key.revoked_at !== null;
                  const confirming = confirmRevokeId === key.id;
                  const revoking = revokingId === key.id;

                  return (
                    <tr key={key.id} className="hover:bg-[#18181C]/60">
                      <td className="px-5 py-3.5 font-medium text-[#FAFAFA]">
                        {key.name}
                      </td>
                      <td className="px-5 py-3.5 font-mono text-[#F59E0B]">
                        {key.key_prefix}
                      </td>
                      <td className="px-5 py-3.5">
                        {isRevoked ? (
                          <span className="inline-flex items-center gap-1.5 rounded-full border border-[#EF4444]/40 bg-[#EF4444]/10 px-2 py-0.5 font-mono text-[11px] text-[#EF4444]">
                            Revoked
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1.5 rounded-full border border-[#22C55E]/40 bg-[#22C55E]/10 px-2 py-0.5 font-mono text-[11px] text-[#22C55E]">
                            <span
                              className="h-1.5 w-1.5 rounded-full bg-[#22C55E]"
                              aria-hidden="true"
                            />
                            Active
                          </span>
                        )}
                      </td>
                      <td className="px-5 py-3.5 font-mono-tabular text-[#A1A1AA]">
                        {new Date(key.created_at).toLocaleDateString("en-US", {
                          month: "short",
                          day: "numeric",
                          year: "numeric",
                        })}
                      </td>
                      <td className="px-5 py-3.5 text-right">
                        {isRevoked ? (
                          <span className="font-mono text-[11px] text-[#A1A1AA]">—</span>
                        ) : confirming ? (
                          <div className="inline-flex items-center gap-2">
                            <button
                              type="button"
                              onClick={() => void handleRevoke(key.id)}
                              disabled={revoking}
                              className="inline-flex items-center gap-1 rounded bg-[#EF4444] px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-[#DC2626] disabled:opacity-60 cursor-pointer"
                            >
                              {revoking ? (
                                <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                              ) : null}
                              <span>{revoking ? "Revoking..." : "Confirm"}</span>
                            </button>
                            <button
                              type="button"
                              onClick={() => setConfirmRevokeId(null)}
                              disabled={revoking}
                              className="rounded border border-[#27272A] px-2 py-1 text-[11px] text-[#A1A1AA] hover:text-[#FAFAFA] cursor-pointer"
                            >
                              Cancel
                            </button>
                          </div>
                        ) : (
                          <button
                            type="button"
                            onClick={() => setConfirmRevokeId(key.id)}
                            className="inline-flex items-center gap-1 rounded-md border border-[#EF4444]/40 bg-[#EF4444]/10 px-2.5 py-1 text-[11px] font-medium text-[#EF4444] hover:bg-[#EF4444] hover:text-white transition-colors cursor-pointer"
                          >
                            <Trash2 className="h-3 w-3" aria-hidden="true" />
                            <span>Revoke</span>
                          </button>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Create API Key Modal */}
      {modalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 px-4 backdrop-blur-xs"
          role="dialog"
          aria-modal="true"
          aria-labelledby="create-key-title"
          onClick={(e) => {
            if (e.target === e.currentTarget) {
              closeModal();
            }
          }}
        >
          <div className="w-full max-w-md rounded-lg border border-[#27272A] bg-[#111114] p-6">
            <div className="flex items-center justify-between">
              <h2 id="create-key-title" className="text-base font-semibold text-[#FAFAFA]">
                {mintedSecret ? "Save your API key" : "Create API Key"}
              </h2>
              {(!mintedSecret || savedChecked) && (
                <button
                  type="button"
                  onClick={closeModal}
                  aria-label="Close modal"
                  className="rounded p-1 text-[#A1A1AA] hover:bg-[#18181C] hover:text-[#FAFAFA] cursor-pointer"
                >
                  <X className="h-4 w-4" aria-hidden="true" />
                </button>
              )}
            </div>

            {!mintedSecret ? (
              <form onSubmit={handleCreate} className="mt-4 space-y-4">
                <div>
                  <label
                    htmlFor="api-key-name-input"
                    className="block text-xs font-medium text-[#A1A1AA]"
                  >
                    Key label
                  </label>
                  <input
                    ref={nameInputRef}
                    id="api-key-name-input"
                    type="text"
                    maxLength={64}
                    value={keyName}
                    onChange={(e) => setKeyName(e.target.value)}
                    placeholder="e.g. Production Vercel Edge"
                    className="mt-1.5 w-full rounded-md border border-[#27272A] bg-[#09090B] px-3 py-2 text-sm text-[#FAFAFA] placeholder:text-[#52525B]"
                  />
                  <p className="mt-1.5 font-mono text-[11px] text-[#A1A1AA]">
                    Prefix ACL: <code className="text-[#F59E0B]">{profile.tenant_namespace}_*</code>{" "}
                    · {profile.max_qps} QPS
                  </p>
                </div>

                {createError && (
                  <div
                    role="alert"
                    className="rounded-md border border-[#EF4444]/40 bg-[#EF4444]/10 p-3 text-xs text-[#FCA5A5]"
                  >
                    {createError}
                  </div>
                )}

                <div className="flex items-center justify-end gap-2 pt-2">
                  <button
                    type="button"
                    onClick={closeModal}
                    className="rounded-md border border-[#27272A] px-3.5 py-2 text-xs font-medium text-[#A1A1AA] hover:text-[#FAFAFA] cursor-pointer"
                  >
                    Cancel
                  </button>
                  <button
                    type="submit"
                    disabled={creating}
                    className="inline-flex items-center gap-2 rounded-md bg-[#F59E0B] px-4 py-2 text-xs font-semibold text-[#09090B] hover:bg-[#D97706] disabled:opacity-60 cursor-pointer"
                  >
                    {creating && <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
                    <span>{creating ? "Minting..." : "Mint Secret Key"}</span>
                  </button>
                </div>
              </form>
            ) : (
              <div className="mt-4 space-y-4">
                <div className="rounded-md border border-[#F59E0B]/50 bg-[#F59E0B]/10 p-4 space-y-3">
                  <div className="flex items-start gap-2 text-xs text-[#FDE68A]">
                    <ShieldAlert
                      className="h-4 w-4 shrink-0 text-[#F59E0B] mt-0.5"
                      aria-hidden="true"
                    />
                    <span>
                      This secret key is displayed <strong>only once</strong> and never
                      saved in Supabase. Copy it now.
                    </span>
                  </div>

                  <div className="flex items-center justify-between gap-2 rounded border border-[#27272A] bg-[#09090B] px-3 py-2">
                    <code className="overflow-x-auto font-mono text-xs text-[#F59E0B] select-all">
                      {mintedSecret}
                    </code>
                    <CopyButton value={mintedSecret} ariaLabel="Copy secret API key" />
                  </div>
                </div>

                <label className="flex items-center gap-2.5 text-xs text-[#FAFAFA] cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={savedChecked}
                    onChange={(e) => setSavedChecked(e.target.checked)}
                    className="h-4 w-4 rounded border-[#27272A] bg-[#09090B] accent-[#F59E0B]"
                  />
                  <span>I&apos;ve saved this key securely</span>
                </label>

                <div className="flex justify-end pt-1">
                  <button
                    type="button"
                    disabled={!savedChecked}
                    onClick={closeModal}
                    className="rounded-md bg-[#F59E0B] px-4 py-2 text-xs font-semibold text-[#09090B] hover:bg-[#D97706] disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
                  >
                    Done
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
