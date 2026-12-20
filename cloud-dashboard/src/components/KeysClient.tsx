"use client";

import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import {
  AlertTriangle,
  Bot,
  Braces,
  Check,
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
import { useToast } from "@/components/ToastProvider";
import { buildAgentSkillMarkdown, buildMcpConfigJson } from "@/lib/agentSkill";
import type { ApiKeyRole, ApiKeyRow } from "@/lib/types";

const HOBBY_MAX_ACTIVE = 2;

const EXPIRY_PRESETS = [
  { label: "Never (no expiration)", value: "" },
  { label: "1 hour", value: "3600" },
  { label: "24 hours", value: "86400" },
  { label: "7 days", value: "604800" },
  { label: "30 days", value: "2592000" },
] as const;

export function KeysClient() {
  const { profile, sutraPublicUrl, refreshUsage } = useDashboard();
  const { toast, countdownToast } = useToast();
  const searchParams = useSearchParams();

  const [keys, setKeys] = useState<ApiKeyRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Create Modal State
  const [modalOpen, setModalOpen] = useState(() => searchParams.get("create") === "1");
  const [keyName, setKeyName] = useState("");
  const [keyRole, setKeyRole] = useState<ApiKeyRole>("admin");
  const [agentId, setAgentId] = useState("");
  const [expiresInSecs, setExpiresInSecs] = useState("");
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);
  const [mintedSecret, setMintedSecret] = useState<string | null>(null);
  const [mintedRole, setMintedRole] = useState<ApiKeyRole>("admin");
  const [skillCopied, setSkillCopied] = useState(false);
  const [mcpCopied, setMcpCopied] = useState(false);
  const [savedChecked, setSavedChecked] = useState(false);

  // Revoke + 5s Undo State
  const [confirmRevokeId, setConfirmRevokeId] = useState<string | null>(null);
  const [pendingRevokeIds, setPendingRevokeIds] = useState<string[]>([]);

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
        // Non-blocking background metadata hydration (agent_id, expires_at)
        if (rows.length > 0) {
          void fetch("/api/keys?enrich=1", { method: "GET", cache: "no-store" })
            .then(async (r) => {
              if (!r.ok) return null;
              return (await r.json()) as {
                metadataByKeyId?: Record<
                  string,
                  { agent_id: string | null; expires_at: number | null }
                >;
              };
            })
            .then((metaPayload) => {
              const map = metaPayload?.metadataByKeyId;
              if (!active || !map) return;
              setKeys((prev) =>
                prev.map((row) =>
                  map[row.sutra_key_id]
                    ? {
                        ...row,
                        agent_id: map[row.sutra_key_id].agent_id,
                        expires_at: map[row.sutra_key_id].expires_at,
                      }
                    : row,
                ),
              );
            })
            .catch(() => {
              // Ignore optional enrichment failure when engine is standby
            });
        }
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
    setKeyRole("admin");
    setAgentId("");
    setExpiresInSecs("");
    setCreateError(null);
    setMintedSecret(null);
    setSkillCopied(false);
    setMcpCopied(false);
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
      const payload: Record<string, unknown> = {
        name: keyName.trim() || "Production Key",
        role: keyRole,
      };
      if (agentId.trim()) {
        payload.agent_id = agentId.trim();
      }
      if (expiresInSecs) {
        payload.expires_in_secs = Number(expiresInSecs);
      }

      const res = await fetch("/api/keys", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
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
      setMintedRole(keyRole);
      setSkillCopied(false);
      setMcpCopied(false);
      setSavedChecked(false);
      toast({
        variant: "success",
        title: "API Key created",
        description: `${data.key.name} (${keyRole === "read" ? "Read-Only" : "Full Access"}${
          data.key.agent_id ? ` · agent:${data.key.agent_id}` : ""
        })`,
      });
      void refreshUsage();
    } catch (err) {
      setCreateError(
        err instanceof Error ? err.message : "Failed to mint API key.",
      );
    } finally {
      setCreating(false);
    }
  };

  const handleCopyMcpConfig = async () => {
    if (!mintedSecret) return;
    const mcpJson = buildMcpConfigJson({
      publicUrl: sutraPublicUrl,
      tenantNamespace: profile.tenant_namespace,
      apiKey: mintedSecret,
      defaultCollection: "agent_memory",
    });
    try {
      await navigator.clipboard.writeText(mcpJson);
      setMcpCopied(true);
      toast({
        variant: "success",
        title: "MCP JSON copied (sutradb-mcp)",
        description:
          "Paste into claude_desktop_config.json, ~/.cursor/mcp.json, or Windsurf.",
      });
      setTimeout(() => setMcpCopied(false), 2000);
    } catch {
      toast({ variant: "error", title: "Failed to copy MCP JSON to clipboard." });
    }
  };

  const handleCopyAgentSkill = async () => {
    if (!mintedSecret) return;
    const skillText = buildAgentSkillMarkdown({
      publicUrl: sutraPublicUrl,
      tenantNamespace: profile.tenant_namespace,
      role: mintedRole,
      apiKey: mintedSecret,
    });
    try {
      await navigator.clipboard.writeText(skillText);
      setSkillCopied(true);
      toast({
        variant: "success",
        title: "AI Agent Skill copied",
        description: "Paste SKILL.md into Cursor, Claude Code, Windsurf, or Antigravity.",
      });
      setTimeout(() => setSkillCopied(false), 2000);
    } catch {
      toast({ variant: "error", title: "Failed to copy SKILL.md to clipboard." });
    }
  };

  const scheduleRevoke = (row: ApiKeyRow) => {
    setConfirmRevokeId(null);
    setError(null);
    setPendingRevokeIds((prev) => (prev.includes(row.id) ? prev : [...prev, row.id]));

    countdownToast({
      title: `Revoking '${row.name}'`,
      description: `Prefix ${row.key_prefix}... will stop authenticating requests.`,
      durationSeconds: 5,
      onUndo: () => {
        setPendingRevokeIds((prev) => prev.filter((id) => id !== row.id));
        toast({
          variant: "info",
          title: "Revocation cancelled",
          description: `Kept '${row.name}' active.`,
        });
      },
      onCommit: async () => {
        try {
          const res = await fetch(`/api/keys/${encodeURIComponent(row.id)}`, {
            method: "DELETE",
          });
          const data = (await res.json()) as { key?: ApiKeyRow; error?: string };
          if (!res.ok || !data.key) {
            const msg = data.error || `Failed to revoke key (HTTP ${res.status})`;
            setError(msg);
            toast({ variant: "error", title: "Revocation failed", description: msg });
            return;
          }
          setKeys((prev) => prev.map((item) => (item.id === row.id ? data.key! : item)));
          toast({
            variant: "success",
            title: "API Key revoked",
            description: `${row.name} (${row.key_prefix})`,
          });
          void refreshUsage();
        } catch (err) {
          const msg = err instanceof Error ? err.message : "Failed to revoke API key.";
          setError(msg);
          toast({ variant: "error", title: "Revocation failed", description: msg });
        } finally {
          setPendingRevokeIds((prev) => prev.filter((id) => id !== row.id));
        }
      },
    });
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
            <div className="mx-auto flex h-11 w-11 items-center justify-center rounded-xl border border-[#F59E0B]/30 bg-[#F59E0B]/10">
              <KeyRound className="h-5 w-5 text-[#F59E0B]" aria-hidden="true" />
            </div>
            <h2 className="mt-3.5 text-sm font-semibold text-[#FAFAFA]">
              No API keys provisioned yet
            </h2>
            <p className="mx-auto mt-1.5 max-w-md text-xs leading-relaxed text-[#A1A1AA]">
              <strong className="text-[#FAFAFA]">Step 1:</strong> Mint a workspace-scoped key below.{" "}
              <strong className="text-[#FAFAFA]">Step 2:</strong> Click{" "}
              <span className="font-mono text-[#F59E0B]">Copy MCP JSON</span> in the post-mint modal
              to wire Claude Desktop, Cursor, or Windsurf in seconds.
            </p>
            <button
              type="button"
              onClick={() => setModalOpen(true)}
              className="mt-5 inline-flex items-center gap-1.5 rounded-md bg-[#F59E0B] px-4 py-2 text-xs font-semibold text-[#09090B] hover:bg-[#D97706] cursor-pointer transition-colors"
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
                  <th className="px-5 py-3 font-medium">Scope</th>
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
                  const pendingRevoke = pendingRevokeIds.includes(key.id);
                  const roleLabel = key.role === "read" ? "Read-Only" : "Full Access";

                  return (
                    <tr
                      key={key.id}
                      className={`hover:bg-[#18181C]/60 ${pendingRevoke ? "opacity-50" : ""}`}
                    >
                      <td className="px-5 py-3.5">
                        <div className="font-medium text-[#FAFAFA]">{key.name}</div>
                        {(key.agent_id || typeof key.expires_at === "number") && (
                          <div className="mt-1 flex flex-wrap items-center gap-1.5 font-mono text-[10px] text-[#A1A1AA]">
                            {key.agent_id && (
                              <span className="rounded border border-[#27272A] bg-[#09090B] px-1.5 py-0.5 text-[#FAFAFA]">
                                agent:{key.agent_id}
                              </span>
                            )}
                            {typeof key.expires_at === "number" && (
                              <span className="rounded border border-[#27272A] bg-[#09090B] px-1.5 py-0.5">
                                exp{" "}
                                {new Date(key.expires_at * 1000).toLocaleDateString(
                                  "en-US",
                                  { month: "short", day: "numeric", year: "numeric" },
                                )}
                              </span>
                            )}
                          </div>
                        )}
                      </td>
                      <td className="px-5 py-3.5">
                        <span
                          className={`rounded border px-2 py-0.5 font-mono text-[10px] font-medium whitespace-nowrap ${
                            key.role === "read"
                              ? "border-[#27272A] bg-[#09090B] text-[#A1A1AA]"
                              : "border-[#F59E0B]/40 bg-[#F59E0B]/10 text-[#F59E0B]"
                          }`}
                        >
                          {roleLabel}
                        </span>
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
                        ) : pendingRevoke ? (
                          <span className="font-mono text-[11px] text-[#F59E0B]">
                            Revoking in 5s...
                          </span>
                        ) : confirming ? (
                          <div className="inline-flex items-center gap-2">
                            <button
                              type="button"
                              onClick={() => scheduleRevoke(key)}
                              className="inline-flex items-center gap-1 rounded bg-[#EF4444] px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-[#DC2626] cursor-pointer"
                            >
                              <span>Confirm</span>
                            </button>
                            <button
                              type="button"
                              onClick={() => setConfirmRevokeId(null)}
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

                <div>
                  <span className="block text-xs font-medium text-[#A1A1AA]">
                    Access Scope
                  </span>
                  <div className="mt-1.5 grid grid-cols-2 gap-2">
                    <button
                      type="button"
                      onClick={() => setKeyRole("admin")}
                      className={`rounded-md border p-3 text-left transition-colors cursor-pointer ${
                        keyRole === "admin"
                          ? "border-[#F59E0B] bg-[#F59E0B]/15"
                          : "border-[#27272A] bg-[#09090B] hover:border-[#3F3F46]"
                      }`}
                    >
                      <div className="text-xs font-semibold text-[#FAFAFA]">Full Access</div>
                      <div className="mt-0.5 text-[11px] text-[#A1A1AA]">
                        Create, insert, query & delete inside workspace
                      </div>
                    </button>
                    <button
                      type="button"
                      onClick={() => setKeyRole("read")}
                      className={`rounded-md border p-3 text-left transition-colors cursor-pointer ${
                        keyRole === "read"
                          ? "border-[#F59E0B] bg-[#F59E0B]/15"
                          : "border-[#27272A] bg-[#09090B] hover:border-[#3F3F46]"
                      }`}
                    >
                      <div className="text-xs font-semibold text-[#FAFAFA]">Read-Only</div>
                      <div className="mt-0.5 text-[11px] text-[#A1A1AA]">
                        Query & read docs only (no writes/drops)
                      </div>
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <div>
                    <label
                      htmlFor="api-key-agent-id"
                      className="block text-xs font-medium text-[#A1A1AA]"
                    >
                      Agent ID (optional)
                    </label>
                    <input
                      id="api-key-agent-id"
                      type="text"
                      maxLength={64}
                      value={agentId}
                      onChange={(e) => setAgentId(e.target.value)}
                      placeholder="e.g. cursor-planner"
                      className="mt-1.5 w-full rounded-md border border-[#27272A] bg-[#09090B] px-3 py-2 font-mono text-xs text-[#FAFAFA] placeholder:text-[#52525B]"
                    />
                  </div>
                  <div>
                    <label
                      htmlFor="api-key-expiry"
                      className="block text-xs font-medium text-[#A1A1AA]"
                    >
                      Expiration
                    </label>
                    <select
                      id="api-key-expiry"
                      value={expiresInSecs}
                      onChange={(e) => setExpiresInSecs(e.target.value)}
                      className="mt-1.5 w-full rounded-md border border-[#27272A] bg-[#09090B] px-3 py-2 text-xs text-[#FAFAFA]"
                    >
                      {EXPIRY_PRESETS.map((opt) => (
                        <option key={opt.label} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>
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

                <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() => void handleCopyMcpConfig()}
                      className="inline-flex items-center gap-1.5 rounded-md border border-[#22C55E]/40 bg-[#22C55E]/10 px-3 py-2 text-xs font-medium text-[#22C55E] hover:bg-[#22C55E]/20 cursor-pointer whitespace-nowrap"
                    >
                      {mcpCopied ? (
                        <Check className="h-3.5 w-3.5 text-[#22C55E]" aria-hidden="true" />
                      ) : (
                        <Braces className="h-3.5 w-3.5" aria-hidden="true" />
                      )}
                      <span>
                        {mcpCopied ? "Copied MCP JSON" : "Copy MCP JSON (sutradb-mcp)"}
                      </span>
                    </button>

                    <button
                      type="button"
                      onClick={() => void handleCopyAgentSkill()}
                      className="inline-flex items-center gap-1.5 rounded-md border border-[#F59E0B]/40 bg-[#F59E0B]/10 px-3 py-2 text-xs font-medium text-[#F59E0B] hover:bg-[#F59E0B]/20 cursor-pointer whitespace-nowrap"
                    >
                      {skillCopied ? (
                        <Check className="h-3.5 w-3.5 text-[#22C55E]" aria-hidden="true" />
                      ) : (
                        <Bot className="h-3.5 w-3.5" aria-hidden="true" />
                      )}
                      <span>{skillCopied ? "Copied SKILL.md" : "Copy AI Agent Skill"}</span>
                    </button>
                  </div>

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
