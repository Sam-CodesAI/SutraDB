"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  KeyRound,
  Layers,
  LayoutDashboard,
  Lock,
  Sparkles,
} from "lucide-react";
import { OnboardingStepper } from "@/components/auth";
import { SutraLoader, SutraLogo } from "@/components/SutraLogo";
import { useToast } from "@/components/ToastProvider";
import type { Profile } from "@/lib/types";

const USE_CASES = [
  "AI Agent Memory",
  "Hybrid RAG",
  "E-commerce",
  "Personal",
] as const;

const DIMENSION_PRESETS = [
  { dim: 128, hint: "Compact / Binary Quantized" },
  { dim: 384, hint: "all-MiniLM-L6-v2 / BGE-small" },
  { dim: 768, hint: "Ollama nomic-embed-text" },
  { dim: 1536, hint: "OpenAI text-embedding-3-small" },
] as const;

const WORKSPACE_ID_RE = /^[a-z0-9][a-z0-9-]{2,28}-[a-z0-9]{4}$/;

function buildSlugFromName(name: string, currentNs: string): string {
  const existingSuffix =
    currentNs.split("-").pop()?.toLowerCase().replace(/[^a-z0-9]/g, "") || "";
  const suffix =
    existingSuffix.length === 4 ? existingSuffix : Math.random().toString(36).slice(2, 6).padEnd(4, "0");

  const slugRaw = name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 24)
    .replace(/-+$/g, "");
  const cleanSlug = slugRaw.length >= 3 ? slugRaw : `${slugRaw || "ws"}000`.slice(0, 3);
  return `${cleanSlug}-${suffix}`;
}

export function OnboardingWizard({
  profile,
  hasApiKeys,
}: {
  profile: Profile;
  hasApiKeys: boolean;
}) {
  const router = useRouter();
  const { toast } = useToast();

  const [step, setStep] = useState<1 | 2 | 3>(1);
  const [firstName, setFirstName] = useState(profile.first_name || "");
  const [lastName, setLastName] = useState(profile.last_name || "");
  const [workspaceName, setWorkspaceName] = useState(
    profile.workspace_name ||
      (profile.github_username ? `${profile.github_username}'s Workspace` : "Acme AI"),
  );
  const [useCase, setUseCase] = useState<string>(profile.use_case || "AI Agent Memory");
  const [workspaceId, setWorkspaceId] = useState(profile.tenant_namespace);

  const [defaultDim, setDefaultDim] = useState<number>(1536);
  const [postLaunchDest, setPostLaunchDest] = useState<"dashboard" | "keys" | "collections">(
    "keys",
  );
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const workspaceIdValid = WORKSPACE_ID_RE.test(workspaceId.trim().toLowerCase());

  const handleStep1Next = () => {
    setErrorMsg(null);
    if (!firstName.trim()) {
      setErrorMsg("Please enter your first name.");
      return;
    }
    if (!workspaceName.trim()) {
      setErrorMsg("Please enter a Workspace Name.");
      return;
    }
    if (!hasApiKeys && !workspaceIdValid) {
      setErrorMsg(
        "Workspace ID must match slug-xxxx (lowercase letters/numbers/hyphens + 4-char suffix).",
      );
      return;
    }
    setStep(2);
  };

  const completeOnboarding = async (destination: "dashboard" | "keys" | "collections") => {
    setErrorMsg(null);
    setStep(3);

    const cleanNs = workspaceId.trim().toLowerCase();
    const payload: Record<string, unknown> = {
      first_name: firstName.trim() || null,
      last_name: lastName.trim() || null,
      workspace_name: workspaceName.trim() || "Personal Workspace",
      use_case: useCase,
      onboarding_completed: true,
    };

    if (!hasApiKeys && cleanNs && cleanNs !== profile.tenant_namespace) {
      payload.tenant_namespace = cleanNs;
    }

    const minDelay = new Promise((resolve) => setTimeout(resolve, 900));

    try {
      const [res] = await Promise.all([
        fetch("/api/profile", {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }),
        minDelay,
      ]);

      const data = (await res.json()) as { profile?: Profile; error?: string };
      if (!res.ok) {
        setStep(1);
        setErrorMsg(data.error || `Failed to save workspace setup (HTTP ${res.status})`);
        return;
      }

      try {
        window.localStorage.setItem("sutra-default-dimension", String(defaultDim));
      } catch {
        // Ignore storage write error
      }

      toast({
        variant: "success",
        title: `Welcome to ${workspaceName.trim() || "SutraDB Cloud"}!`,
        description: `Workspace ID ${data.profile?.tenant_namespace ?? cleanNs} is ready.`,
      });

      const target =
        destination === "keys"
          ? "/dashboard/keys?create=1"
          : destination === "collections"
            ? `/dashboard/collections?create=1&dim=${defaultDim}`
            : "/dashboard";

      router.push(target);
      router.refresh();
    } catch (err) {
      setStep(1);
      setErrorMsg(err instanceof Error ? err.message : "Failed to complete onboarding.");
    }
  };

  return (
    <div className="w-full space-y-5">
      {/* Header */}
      <div className="flex items-center gap-3">
        <SutraLogo size={36} />
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-[var(--text)]">
            Provision your workspace
          </h1>
          <p className="text-xs text-[var(--text-secondary)]">
            Set up your SutraDB Cloud identity and default search configuration
          </p>
        </div>
      </div>

      {/* Explicit 3-Step Stepper */}
      <OnboardingStepper currentStep={step} />

      {errorMsg && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-xl border border-[var(--danger)]/40 bg-[var(--danger)]/10 p-3.5 text-xs text-[var(--text)]"
        >
          <AlertTriangle className="h-4 w-4 shrink-0 text-[var(--danger)] mt-0.5" aria-hidden="true" />
          <span>{errorMsg}</span>
        </div>
      )}

      {step === 1 && (
        <div className="rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] p-5 sm:p-7 space-y-5">
          <div>
            <p className="font-mono text-[11px] font-semibold uppercase tracking-[0.12em] text-[var(--brand)]">
              Step 1 of 3 · Profile &amp; Workspace
            </p>
            <h2 className="mt-1 text-base font-semibold text-[var(--text)]">
              Tell us about your workspace
            </h2>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label htmlFor="onboard-first-name" className="block text-xs font-medium text-[var(--text-secondary)]">
                First Name
              </label>
              <input
                id="onboard-first-name"
                type="text"
                maxLength={64}
                value={firstName}
                onChange={(e) => setFirstName(e.target.value)}
                placeholder="Samarth"
                className="mt-1.5 w-full rounded-[10px] border border-[var(--line)] bg-[var(--canvas)] px-3 py-2 text-xs text-[var(--text)] placeholder:text-[var(--text-tertiary)] focus:border-[var(--brand)]"
              />
            </div>

            <div>
              <label htmlFor="onboard-last-name" className="block text-xs font-medium text-[var(--text-secondary)]">
                Last Name
              </label>
              <input
                id="onboard-last-name"
                type="text"
                maxLength={64}
                value={lastName}
                onChange={(e) => setLastName(e.target.value)}
                placeholder="Nimangre"
                className="mt-1.5 w-full rounded-[10px] border border-[var(--line)] bg-[var(--canvas)] px-3 py-2 text-xs text-[var(--text)] placeholder:text-[var(--text-tertiary)] focus:border-[var(--brand)]"
              />
            </div>
          </div>

          <div>
            <label htmlFor="onboard-workspace-name" className="block text-xs font-medium text-[var(--text-secondary)]">
              Workspace Name
            </label>
            <input
              id="onboard-workspace-name"
              type="text"
              maxLength={64}
              value={workspaceName}
              onChange={(e) => setWorkspaceName(e.target.value)}
              placeholder="Acme AI"
              className="mt-1.5 w-full rounded-[10px] border border-[var(--line)] bg-[var(--canvas)] px-3 py-2 text-xs text-[var(--text)] placeholder:text-[var(--text-tertiary)] focus:border-[var(--brand)]"
            />
          </div>

          <div>
            <span className="block text-xs font-medium text-[var(--text-secondary)]">
              Primary Use Case
            </span>
            <div className="mt-1.5 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
              {USE_CASES.map((item) => (
                <button
                  key={item}
                  type="button"
                  onClick={() => setUseCase(item)}
                  className={`rounded-[10px] border px-3 py-2.5 text-xs font-medium transition-colors cursor-pointer ${
                    useCase === item
                      ? "border-[var(--brand)]/50 bg-[var(--brand)]/12 text-[var(--brand)]"
                      : "border-[var(--line)] bg-[var(--canvas)] text-[var(--text-secondary)] hover:text-[var(--text)]"
                  }`}
                >
                  {item}
                </button>
              ))}
            </div>
          </div>

          <div>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <label htmlFor="onboard-workspace-id" className="block text-xs font-medium text-[var(--text-secondary)]">
                Workspace ID
              </label>
              {!hasApiKeys ? (
                <button
                  type="button"
                  onClick={() => setWorkspaceId(buildSlugFromName(workspaceName, workspaceId))}
                  className="text-[11px] font-medium text-[var(--brand)] hover:underline cursor-pointer"
                >
                  Generate from workspace name
                </button>
              ) : (
                <span className="inline-flex items-center gap-1 font-mono text-[10px] text-[var(--text-tertiary)]">
                  <Lock className="h-3 w-3" aria-hidden="true" />
                  <span>Locked (keys exist)</span>
                </span>
              )}
            </div>
            <input
              id="onboard-workspace-id"
              type="text"
              value={workspaceId}
              disabled={hasApiKeys}
              onChange={(e) => setWorkspaceId(e.target.value.toLowerCase())}
              spellCheck={false}
              className={`mt-1.5 w-full rounded-[10px] border px-3 py-2 font-mono text-xs text-[var(--brand)] bg-[var(--canvas)] disabled:opacity-60 ${
                workspaceIdValid ? "border-[var(--line)]" : "border-[var(--danger)]/60"
              }`}
            />
            <p className="mt-1.5 text-[11px] text-[var(--text-tertiary)]">
              Every collection is prefixed with{" "}
              <code className="font-mono text-[var(--text)]">{workspaceId.trim() || "slug-xxxx"}_</code>.
              Locked once onboarding completes or your first key is created.
            </p>
          </div>

          <div className="flex items-center justify-end gap-3 pt-4 border-t border-[var(--line)]">
            <button
              type="button"
              onClick={handleStep1Next}
              className="btn-primary-brand inline-flex items-center gap-2 rounded-[10px] px-5 py-2.5 text-xs font-semibold cursor-pointer"
            >
              <span>Continue to Quick Setup</span>
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
        </div>
      )}

      {step === 2 && (
        <div className="rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] p-5 sm:p-7 space-y-6">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <p className="font-mono text-[11px] font-semibold uppercase tracking-[0.12em] text-[var(--brand)]">
                Step 2 of 3 · Quick Setup (Optional)
              </p>
              <h2 className="mt-1 text-base font-semibold text-[var(--text)]">
                Pick your default embedding dimension
              </h2>
            </div>

            <button
              type="button"
              onClick={() => void completeOnboarding("dashboard")}
              className="rounded-[10px] border border-[var(--line)] bg-[var(--canvas)] px-3 py-1.5 text-xs font-medium text-[var(--text-secondary)] hover:border-[var(--line-strong)] hover:text-[var(--text)] cursor-pointer whitespace-nowrap"
            >
              Skip to Dashboard →
            </button>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            {DIMENSION_PRESETS.map(({ dim, hint }) => (
              <button
                key={dim}
                type="button"
                onClick={() => setDefaultDim(dim)}
                className={`rounded-xl border p-3.5 text-left transition-colors cursor-pointer ${
                  defaultDim === dim
                    ? "border-[var(--brand)]/55 bg-[var(--brand)]/10"
                    : "border-[var(--line)] bg-[var(--canvas)] hover:border-[var(--line-strong)]"
                }`}
              >
                <div className="font-mono-tabular text-sm font-semibold text-[var(--text)]">
                  {dim} dimensions
                </div>
                <div className="mt-0.5 text-[11px] text-[var(--text-secondary)]">{hint}</div>
              </button>
            ))}
          </div>

          {/* Review Panel: Workspace slug & selected dimension */}
          <div className="rounded-xl border border-[var(--line)] bg-[var(--canvas-raised)] p-4">
            <p className="font-mono text-[10px] font-semibold uppercase tracking-[0.12em] text-[var(--text-tertiary)]">
              Setup Review
            </p>
            <dl className="mt-2.5 grid grid-cols-1 gap-2 sm:grid-cols-3 text-xs">
              <div className="min-w-0">
                <dt className="text-[var(--text-tertiary)]">Workspace</dt>
                <dd className="truncate font-medium text-[var(--text)]">{workspaceName.trim()}</dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[var(--text-tertiary)]">Locked Prefix</dt>
                <dd className="truncate font-mono text-[var(--brand)]">
                  {workspaceId.trim().toLowerCase()}_
                </dd>
              </div>
              <div className="min-w-0">
                <dt className="text-[var(--text-tertiary)]">Default Dimension</dt>
                <dd className="font-mono-tabular font-semibold text-[var(--text)]">
                  {defaultDim}d (Cosine)
                </dd>
              </div>
            </dl>
          </div>

          <div className="space-y-2">
            <span className="block text-xs font-medium text-[var(--text-secondary)]">
              Where would you like to start after launch?
            </span>
            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
              {[
                { id: "keys", label: "Create First Key", icon: KeyRound },
                { id: "collections", label: "New Collection", icon: Layers },
                { id: "dashboard", label: "Open Overview", icon: LayoutDashboard },
              ].map(({ id, label, icon: Icon }) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setPostLaunchDest(id as typeof postLaunchDest)}
                  className={`inline-flex items-center justify-center gap-2 rounded-[10px] border px-3 py-2.5 text-xs font-medium transition-colors cursor-pointer ${
                    postLaunchDest === id
                      ? "border-[var(--brand)]/50 bg-[var(--brand)]/12 text-[var(--brand)]"
                      : "border-[var(--line)] bg-[var(--canvas)] text-[var(--text-secondary)] hover:text-[var(--text)]"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  <span>{label}</span>
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 pt-4 border-t border-[var(--line)]">
            <button
              type="button"
              onClick={() => setStep(1)}
              className="inline-flex items-center gap-1.5 rounded-[10px] border border-[var(--line)] bg-[var(--surface-2)] px-3.5 py-2 text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text)] cursor-pointer"
            >
              <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Back</span>
            </button>

            <button
              type="button"
              onClick={() => void completeOnboarding(postLaunchDest)}
              className="btn-primary-brand inline-flex items-center gap-2 rounded-[10px] px-5 py-2.5 text-xs font-semibold cursor-pointer"
            >
              <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Launch Workspace</span>
            </button>
          </div>
        </div>
      )}

      {step === 3 && (
        <div className="rounded-2xl border border-[var(--brand)]/35 bg-[var(--surface-1)] py-16 px-6 flex flex-col items-center justify-center">
          <SutraLoader size="lg" label="Provisioning your workspace..." />
        </div>
      )}
    </div>
  );
}
