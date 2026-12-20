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
import { ConfirmDialog, EmptyState, PageHeader, StatusPill } from "@/components/ui";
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

  // Revoke ConfirmDialog + 5s Undo State
  const [revokeTarget, setRevokeTarget] = useState<ApiKeyRow | null>(null);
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
      setCreateError(err instanceof Error ? err.message : "Failed to mint API key.");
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
    setRevokeTarget(null);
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
      <PageHeader
        title="API Keys"
        description={
          <>
            All keys are scoped to prefix{" "}
            <code className="font-mono text-[var(--brand)]">{profile.tenant_namespace}_*</code> (
            {profile.max_qps} QPS per key).
          </>
        }
        actions={
          <>
            {profile.tier === "hobby" && (
              <span
                className={`rounded-lg border px-2.5 py-1.5 font-mono-tabular text-xs whitespace-nowrap shrink-0 ${
                  atHobbyCap
                    ? "border-[var(--danger)]/40 bg-[var(--danger)]/10 text-[var(--danger)]"
                    : "border-[var(--line)] bg-[var(--surface-1)] text-[var(--text-secondary)]"
                }`}
              >
                {activeKeysCount} / {HOBBY_MAX_ACTIVE} active keys
              </span>
            )}

            <button
              type="button"
              onClick={() => setModalOpen(true)}
              disabled={atHobbyCap || loading}
              className="btn-primary-brand inline-flex items-center gap-2 rounded-[10px] px-3.5 py-2 text-xs font-semibold transition-colors disabled:opacity-50 disabled:cursor-not-allowed whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Plus className="h-4 w-4" aria-hidden="true" />
              <span>Create API Key</span>
            </button>
          </>
        }
      />

      {atHobbyCap && (
        <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-[var(--warning)]/35 bg-[var(--warning)]/10 px-4 py-3 text-xs text-[var(--text)]">
          <span>
            You have reached the Hobby limit of {HOBBY_MAX_ACTIVE} active API keys. Revoke an unused
            key or upgrade to Pro.
          </span>
          <Link
            href="/dashboard/upgrade"
            className="shrink-0 font-semibold text-[var(--brand)] underline hover:opacity-85"
          >
            Upgrade →
          </Link>
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-xl border border-[var(--danger)]/40 bg-[var(--danger)]/10 p-4 text-xs text-[var(--text)]"
        >
          <AlertTriangle
            className="h-4 w-4 shrink-0 text-[var(--danger)] mt-0.5"
            aria-hidden="true"
          />
          <span>{error}</span>
        </div>
      )}

      <div className="rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] overflow-hidden">
        {loading ? (
          <div className="flex items-center justify-center p-10">
            <SutraLoader size="sm" label="Loading API keys..." />
          </div>
        ) : keys.length === 0 ? (
          <EmptyState
            icon={<KeyRound className="h-5 w-5" aria-hidden="true" />}
            title="No API keys provisioned yet"
            description={
              <>
                <strong className="text-[var(--text)]">Step 1:</strong> Mint a workspace-scoped key
                below. <strong className="text-[var(--text)]">Step 2:</strong> Click{" "}
                <span className="font-mono text-[var(--brand)]">Copy MCP JSON</span> in the
                post-mint modal to wire Claude Desktop, Cursor, or Windsurf in seconds.
              </>
            }
            action={
              <button
                type="button"
                onClick={() => setModalOpen(true)}
                className="btn-primary-brand inline-flex items-center gap-1.5 rounded-[10px] px-4 py-2 text-xs font-semibold cursor-pointer"
              >
                <Plus className="h-4 w-4" aria-hidden="true" />
                <span>Create First Key</span>
              </button>
            }
            className="border-0 rounded-none"
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[640px] text-left text-xs">
              <thead className="border-b border-[var(--line)] bg-[var(--canvas-raised)] text-[var(--text-secondary)]">
                <tr>
                  <th className="px-5 py-3 font-medium">Name</th>
                  <th className="px-5 py-3 font-medium">Scope</th>
                  <th className="px-5 py-3 font-medium">Prefix</th>
                  <th className="px-5 py-3 font-medium">Status</th>
                  <th className="px-5 py-3 font-medium">Created</th>
                  <th className="px-5 py-3 text-right font-medium">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--line)]">
                {keys.map((key) => {
                  const isRevoked = key.revoked_at !== null;
                  const pendingRevoke = pendingRevokeIds.includes(key.id);
                  const roleLabel = key.role === "read" ? "Read-Only" : "Full Access";

                  return (
                    <tr
                      key={key.id}
                      className={`hover:bg-[var(--surface-2)]/50 ${pendingRevoke ? "opacity-50" : ""}`}
                    >
                      <td className="px-5 py-3.5">
                        <div className="font-medium text-[var(--text)]">{key.name}</div>
                        {(key.agent_id || typeof key.expires_at === "number") && (
                          <div className="mt-1 flex flex-wrap items-center gap-1.5 font-mono text-[10px] text-[var(--text-tertiary)]">
                            {key.agent_id && (
                              <span className="rounded border border-[var(--line)] bg-[var(--canvas)] px-1.5 py-0.5 text-[var(--text)]">
                                agent:{key.agent_id}
                              </span>
                            )}
                            {typeof key.expires_at === "number" && (
                              <span className="rounded border border-[var(--line)] bg-[var(--canvas)] px-1.5 py-0.5">
                                exp{" "}
                                {new Date(key.expires_at * 1000).toLocaleDateString("en-US", {
                                  month: "short",
                                  day: "numeric",
                                  year: "numeric",
                                })}
                              </span>
                            )}
                          </div>
                        )}
                      </td>
                      <td className="px-5 py-3.5">
                        <StatusPill tone={key.role === "read" ? "neutral" : "brand"}>
                          {roleLabel}
                        </StatusPill>
                      </td>
                      <td className="px-5 py-3.5 font-mono text-[var(--brand)]">
                        {key.key_prefix}
                      </td>
                      <td className="px-5 py-3.5">
                        {isRevoked ? (
                          <StatusPill tone="danger">Revoked</StatusPill>
                        ) : (
                          <StatusPill tone="success" dot>
                            Active
                          </StatusPill>
                        )}
                      </td>
                      <td className="px-5 py-3.5 font-mono-tabular text-[var(--text-secondary)]">
                        {new Date(key.created_at).toLocaleDateString("en-US", {
                          month: "short",
                          day: "numeric",
                          year: "numeric",
                        })}
                      </td>
                      <td className="px-5 py-3.5 text-right">
                        {isRevoked ? (
                          <span className="font-mono text-[11px] text-[var(--text-tertiary)]">
                            —
                          </span>
                        ) : pendingRevoke ? (
                          <span className="font-mono text-[11px] text-[var(--warning)]">
                            Revoking in 5s...
                          </span>
                        ) : (
                          <button
                            type="button"
                            onClick={() => setRevokeTarget(key)}
                            className="inline-flex items-center gap-1 rounded-lg border border-[var(--danger)]/40 bg-[var(--danger)]/10 px-2.5 py-1 text-[11px] font-medium text-[var(--danger)] hover:bg-[var(--danger)] hover:text-[var(--on-danger)] transition-colors cursor-pointer"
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
          className="fixed inset-0 z-50 flex items-center justify-center bg-[var(--dialog-backdrop)] px-4 backdrop-blur-xs"
          role="dialog"
          aria-modal="true"
          aria-labelledby="create-key-title"
          onClick={(e) => {
            if (e.target === e.currentTarget) {
              closeModal();
            }
          }}
        >
          <div className="w-full max-w-md rounded-2xl border border-[var(--line-strong)] bg-[var(--surface-1)] p-6 shadow-2xl shadow-black/50">
            <div className="flex items-center justify-between">
              <h2 id="create-key-title" className="text-base font-semibold text-[var(--text)]">
                {mintedSecret ? "Save your API key" : "Create API Key"}
              </h2>
              {(!mintedSecret || savedChecked) && (
                <button
                  type="button"
                  onClick={closeModal}
                  aria-label="Close modal"
                  className="rounded-lg p-1 text-[var(--text-tertiary)] hover:bg-[var(--surface-2)] hover:text-[var(--text)] cursor-pointer"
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
                    className="block text-xs font-medium text-[var(--text-secondary)]"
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
                    className="mt-1.5 w-full rounded-[10px] border border-[var(--line)] bg-[var(--canvas)] px-3 py-2 text-sm text-[var(--text)] placeholder:text-[var(--text-tertiary)] focus:border-[var(--brand)]"
                  />
                  <p className="mt-1.5 font-mono text-[11px] text-[var(--text-tertiary)]">
                    Prefix ACL:{" "}
                    <code className="text-[var(--brand)]">{profile.tenant_namespace}_*</code> ·{" "}
                    {profile.max_qps} QPS
                  </p>
                </div>

                <div>
                  <span className="block text-xs font-medium text-[var(--text-secondary)]">
                    Access Scope
                  </span>
                  <div className="mt-1.5 grid grid-cols-2 gap-2">
                    <button
                      type="button"
                      onClick={() => setKeyRole("admin")}
                      className={`rounded-xl border p-3 text-left transition-colors cursor-pointer ${
                        keyRole === "admin"
                          ? "border-[var(--brand)]/55 bg-[var(--brand)]/10"
                          : "border-[var(--line)] bg-[var(--canvas)] hover:border-[var(--line-strong)]"
                      }`}
                    >
                      <div className="text-xs font-semibold text-[var(--text)]">Full Access</div>
                      <div className="mt-0.5 text-[11px] text-[var(--text-secondary)]">
                        Create, insert, query &amp; delete inside workspace
                      </div>
                    </button>
                    <button
                      type="button"
                      onClick={() => setKeyRole("read")}
                      className={`rounded-xl border p-3 text-left transition-colors cursor-pointer ${
                        keyRole === "read"
                          ? "border-[var(--brand)]/55 bg-[var(--brand)]/10"
                          : "border-[var(--line)] bg-[var(--canvas)] hover:border-[var(--line-strong)]"
                      }`}
                    >
                      <div className="text-xs font-semibold text-[var(--text)]">Read-Only</div>
                      <div className="mt-0.5 text-[11px] text-[var(--text-secondary)]">
                        Query &amp; read docs only (no writes/drops)
                      </div>
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <div>
                    <label
                      htmlFor="api-key-agent-id"
                      className="block text-xs font-medium text-[var(--text-secondary)]"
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
                      className="mt-1.5 w-full rounded-[10px] border border-[var(--line)] bg-[var(--canvas)] px-3 py-2 font-mono text-xs text-[var(--text)] placeholder:text-[var(--text-tertiary)]"
                    />
                  </div>
                  <div>
                    <label
                      htmlFor="api-key-expiry"
                      className="block text-xs font-medium text-[var(--text-secondary)]"
                    >
                      Expiration
                    </label>
                    <select
                      id="api-key-expiry"
                      value={expiresInSecs}
                      onChange={(e) => setExpiresInSecs(e.target.value)}
                      className="mt-1.5 w-full rounded-[10px] border border-[var(--line)] bg-[var(--canvas)] px-3 py-2 text-xs text-[var(--text)]"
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
                    {creating && <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
                    <span>{creating ? "Minting..." : "Mint Secret Key"}</span>
                  </button>
                </div>
              </form>
            ) : (
              <div className="mt-4 space-y-4">
                <div className="rounded-xl border border-[var(--warning)]/45 bg-[var(--warning)]/10 p-4 space-y-3">
                  <div className="flex items-start gap-2 text-xs text-[var(--text)]">
                    <ShieldAlert
                      className="h-4 w-4 shrink-0 text-[var(--warning)] mt-0.5"
                      aria-hidden="true"
                    />
                    <span>
                      This secret key is displayed <strong>only once</strong> and never saved in
                      Supabase. Copy it now.
                    </span>
                  </div>

                  <div className="flex items-center justify-between gap-2 rounded-lg border border-[var(--line)] bg-[var(--canvas)] px-3 py-2">
                    <code className="overflow-x-auto font-mono text-xs text-[var(--brand)] select-all">
                      {mintedSecret}
                    </code>
                    <CopyButton value={mintedSecret} ariaLabel="Copy secret API key" />
                  </div>
                </div>

                <label className="flex items-center gap-2.5 text-xs text-[var(--text)] cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={savedChecked}
                    onChange={(e) => setSavedChecked(e.target.checked)}
                    className="h-4 w-4 rounded border-[var(--line)] bg-[var(--canvas)] accent-[var(--brand)]"
                  />
                  <span>I&apos;ve saved this key securely</span>
                </label>

                <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() => void handleCopyMcpConfig()}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--success)]/40 bg-[var(--success)]/10 px-3 py-2 text-xs font-medium text-[var(--success)] hover:bg-[var(--success)]/20 cursor-pointer whitespace-nowrap"
                    >
                      {mcpCopied ? (
                        <Check className="h-3.5 w-3.5" aria-hidden="true" />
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
                      className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--brand)]/40 bg-[var(--brand)]/10 px-3 py-2 text-xs font-medium text-[var(--brand)] hover:bg-[var(--brand)]/18 cursor-pointer whitespace-nowrap"
                    >
                      {skillCopied ? (
                        <Check className="h-3.5 w-3.5 text-[var(--success)]" aria-hidden="true" />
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
                    className="btn-primary-brand rounded-[10px] px-4 py-2 text-xs font-semibold disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
                  >
                    Done
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      <ConfirmDialog
        open={revokeTarget !== null}
        title={revokeTarget ? `Revoke '${revokeTarget.name}'?` : "Revoke API key?"}
        description={
          revokeTarget
            ? `Prefix ${revokeTarget.key_prefix}... will stop authenticating requests after a 5-second Undo countdown window.`
            : ""
        }
        confirmLabel="Revoke Key"
        tone="danger"
        onConfirm={() => {
          if (revokeTarget) scheduleRevoke(revokeTarget);
        }}
        onCancel={() => setRevokeTarget(null)}
      />
    </div>
  );
}
