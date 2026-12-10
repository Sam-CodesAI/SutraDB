"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  Check,
  KeyRound,
  Layers,
  LayoutDashboard,
  Sparkles,
} from "lucide-react";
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
    <div className="w-full max-w-2xl space-y-6">
      {/* Header & 3-Step Indicator */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-center gap-3">
          <SutraLogo size={38} />
          <div>
            <h1 className="text-xl font-semibold tracking-tight text-[#FAFAFA]">
              Provision your workspace
            </h1>
            <p className="text-xs text-[#A1A1AA]">
              Set up your SutraDB Cloud identity and default search configuration
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 font-mono text-[11px]">
          {[1, 2, 3].map((num) => (
            <span
              key={num}
              className={`inline-flex h-6 w-6 items-center justify-center rounded-full border font-semibold ${
                step > num
                  ? "border-[#22C55E] bg-[#22C55E]/15 text-[#22C55E]"
                  : step === num
                    ? "border-[#F59E0B] bg-[#F59E0B] text-[#09090B]"
                    : "border-[#27272A] bg-[#111114] text-[#A1A1AA]"
              }`}
            >
              {step > num ? <Check className="h-3.5 w-3.5" aria-hidden="true" /> : num}
            </span>
          ))}
        </div>
      </div>

      {errorMsg && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-lg border border-[#EF4444]/40 bg-[#EF4444]/10 p-3.5 text-xs text-[#FCA5A5]"
        >
          <AlertTriangle className="h-4 w-4 shrink-0 text-[#EF4444] mt-0.5" aria-hidden="true" />
          <span>{errorMsg}</span>
        </div>
      )}

      {step === 1 && (
        <div className="rounded-lg border border-[#27272A] bg-[#111114] p-6 sm:p-8 space-y-5">
          <div>
            <p className="font-mono text-[11px] uppercase tracking-wider text-[#F59E0B]">
              Step 1 of 3 · Profile & Workspace
            </p>
            <h2 className="mt-1 text-base font-semibold text-[#FAFAFA]">
              Tell us about your workspace
            </h2>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label htmlFor="onboard-first-name" className="block text-xs font-medium text-[#A1A1AA]">
                First Name
              </label>
              <input
                id="onboard-first-name"
                type="text"
                maxLength={64}
                value={firstName}
                onChange={(e) => setFirstName(e.target.value)}
                placeholder="Samarth"
                className="mt-1.5 w-full rounded-md border border-[#27272A] bg-[#09090B] px-3 py-2 text-xs text-[#FAFAFA] placeholder:text-[#52525B]"
              />
            </div>

            <div>
              <label htmlFor="onboard-last-name" className="block text-xs font-medium text-[#A1A1AA]">
                Last Name
              </label>
              <input
                id="onboard-last-name"
                type="text"
                maxLength={64}
                value={lastName}
                onChange={(e) => setLastName(e.target.value)}
                placeholder="Nimangre"
                className="mt-1.5 w-full rounded-md border border-[#27272A] bg-[#09090B] px-3 py-2 text-xs text-[#FAFAFA] placeholder:text-[#52525B]"
              />
            </div>
          </div>

          <div>
            <label htmlFor="onboard-workspace-name" className="block text-xs font-medium text-[#A1A1AA]">
              Workspace Name
            </label>
            <input
              id="onboard-workspace-name"
              type="text"
              maxLength={64}
              value={workspaceName}
              onChange={(e) => setWorkspaceName(e.target.value)}
              placeholder="Acme AI"
              className="mt-1.5 w-full rounded-md border border-[#27272A] bg-[#09090B] px-3 py-2 text-xs text-[#FAFAFA] placeholder:text-[#52525B]"
            />
          </div>

          <div>
            <span className="block text-xs font-medium text-[#A1A1AA]">Primary Use Case</span>
            <div className="mt-1.5 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
              {USE_CASES.map((item) => (
                <button
                  key={item}
                  type="button"
                  onClick={() => setUseCase(item)}
                  className={`rounded-md border px-3 py-2.5 text-xs font-medium transition-colors cursor-pointer ${
                    useCase === item
                      ? "border-[#F59E0B] bg-[#F59E0B]/15 text-[#F59E0B]"
                      : "border-[#27272A] bg-[#09090B] text-[#A1A1AA] hover:text-[#FAFAFA]"
                  }`}
                >
                  {item}
                </button>
              ))}
            </div>
          </div>

          <div>
            <div className="flex items-center justify-between gap-2">
              <label htmlFor="onboard-workspace-id" className="block text-xs font-medium text-[#A1A1AA]">
                Workspace ID
              </label>
              {!hasApiKeys && (
                <button
                  type="button"
                  onClick={() => setWorkspaceId(buildSlugFromName(workspaceName, workspaceId))}
                  className="text-[11px] font-medium text-[#F59E0B] hover:underline cursor-pointer"
                >
                  Generate from workspace name
                </button>
              )}
            </div>
            <input
              id="onboard-workspace-id"
              type="text"
              value={workspaceId}
              disabled={hasApiKeys}
              onChange={(e) => setWorkspaceId(e.target.value.toLowerCase())}
              spellCheck={false}
              className={`mt-1.5 w-full rounded-md border px-3 py-2 font-mono text-xs text-[#F59E0B] bg-[#09090B] disabled:opacity-60 ${
                workspaceIdValid ? "border-[#27272A]" : "border-[#EF4444]/60"
              }`}
            />
            <p className="mt-1.5 text-[11px] text-[#A1A1AA]">
              Every collection is prefixed with{" "}
              <code className="font-mono text-[#FAFAFA]">{workspaceId.trim() || "slug-xxxx"}_</code>.
              Locked once onboarding completes or your first key is created.
            </p>
          </div>

          <div className="flex items-center justify-end gap-3 pt-2 border-t border-[#27272A]">
            <button
              type="button"
              onClick={handleStep1Next}
              className="inline-flex items-center gap-2 rounded-md bg-[#F59E0B] px-5 py-2.5 text-xs font-semibold text-[#09090B] hover:bg-[#D97706] cursor-pointer"
            >
              <span>Continue to Quick Setup</span>
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
        </div>
      )}

      {step === 2 && (
        <div className="rounded-lg border border-[#27272A] bg-[#111114] p-6 sm:p-8 space-y-6">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <p className="font-mono text-[11px] uppercase tracking-wider text-[#F59E0B]">
                Step 2 of 3 · Quick Setup (Optional)
              </p>
              <h2 className="mt-1 text-base font-semibold text-[#FAFAFA]">
                Pick your default embedding dimension
              </h2>
            </div>

            <button
              type="button"
              onClick={() => void completeOnboarding("dashboard")}
              className="rounded-md border border-[#27272A] bg-[#09090B] px-3 py-1.5 text-xs font-medium text-[#A1A1AA] hover:border-[#3F3F46] hover:text-[#FAFAFA] cursor-pointer whitespace-nowrap"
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
                className={`rounded-md border p-3.5 text-left transition-colors cursor-pointer ${
                  defaultDim === dim
                    ? "border-[#F59E0B] bg-[#F59E0B]/10"
                    : "border-[#27272A] bg-[#09090B] hover:border-[#3F3F46]"
                }`}
              >
                <div className="font-mono-tabular text-sm font-semibold text-[#FAFAFA]">
                  {dim} dimensions
                </div>
                <div className="mt-0.5 text-[11px] text-[#A1A1AA]">{hint}</div>
              </button>
            ))}
          </div>

          <div className="space-y-2">
            <span className="block text-xs font-medium text-[#A1A1AA]">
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
                  className={`inline-flex items-center justify-center gap-2 rounded-md border px-3 py-2.5 text-xs font-medium transition-colors cursor-pointer ${
                    postLaunchDest === id
                      ? "border-[#F59E0B] bg-[#F59E0B]/15 text-[#F59E0B]"
                      : "border-[#27272A] bg-[#09090B] text-[#A1A1AA] hover:text-[#FAFAFA]"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  <span>{label}</span>
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center justify-between gap-3 pt-2 border-t border-[#27272A]">
            <button
              type="button"
              onClick={() => setStep(1)}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#27272A] px-3.5 py-2 text-xs font-medium text-[#A1A1AA] hover:text-[#FAFAFA] cursor-pointer"
            >
              <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Back</span>
            </button>

            <button
              type="button"
              onClick={() => void completeOnboarding(postLaunchDest)}
              className="inline-flex items-center gap-2 rounded-md bg-[#F59E0B] px-5 py-2.5 text-xs font-semibold text-[#09090B] hover:bg-[#D97706] cursor-pointer"
            >
              <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Launch Workspace</span>
            </button>
          </div>
        </div>
      )}

      {step === 3 && (
        <div className="rounded-lg border border-[#F59E0B]/40 bg-[#111114] py-16 px-6 flex flex-col items-center justify-center">
          <SutraLoader size="lg" label="Provisioning your workspace..." />
        </div>
      )}
    </div>
  );
}
