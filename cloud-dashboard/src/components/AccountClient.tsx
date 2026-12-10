"use client";

import { useCallback, useEffect, useState, type FormEvent } from "react";
import type { UserIdentity } from "@supabase/supabase-js";
import {
  AlertTriangle,
  CheckCircle2,
  KeyRound,
  Link2,
  Loader2,
  Mail,
  Monitor,
  Moon,
  ShieldAlert,
  ShieldCheck,
  Sun,
  Unlink,
  UserCog,
} from "lucide-react";
import { CopyButton } from "@/components/CopyButton";
import { useDashboard } from "@/components/DashboardContext";
import { OtpCodeInput, type OtpInputStatus } from "@/components/OtpCodeInput";
import { SutraLoader } from "@/components/SutraLogo";
import { useTheme } from "@/components/ThemeProvider";
import { useToast } from "@/components/ToastProvider";
import { createClient } from "@/lib/supabase/client";
import type { Profile, ThemePreference } from "@/lib/types";

interface VerifiedTotpFactor {
  id: string;
  friendlyName?: string;
  createdAt?: string;
}

interface PendingEnrollment {
  factorId: string;
  qrCode: string;
  secret: string;
  uri: string;
}

export function AccountClient() {
  const { profile, updateProfileLocal } = useDashboard();
  const { theme, setTheme } = useTheme();
  const { toast } = useToast();

  // Profile fields
  const [firstName, setFirstName] = useState(profile.first_name || "");
  const [lastName, setLastName] = useState(profile.last_name || "");
  const [username, setUsername] = useState(profile.github_username || "");
  const [secondaryEmail, setSecondaryEmail] = useState(profile.secondary_email || "");
  const [savingProfile, setSavingProfile] = useState(false);

  // Supabase Auth metadata (email, identities, MFA)
  const [loadingAuth, setLoadingAuth] = useState(true);
  const [primaryEmail, setPrimaryEmail] = useState("");
  const [newEmail, setNewEmail] = useState("");
  const [savingEmail, setSavingEmail] = useState(false);

  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [savingPassword, setSavingPassword] = useState(false);

  const [identities, setIdentities] = useState<UserIdentity[]>([]);
  const [linkingProvider, setLinkingProvider] = useState<"github" | "google" | null>(null);
  const [unlinkingId, setUnlinkingId] = useState<string | null>(null);

  const [verifiedFactor, setVerifiedFactor] = useState<VerifiedTotpFactor | null>(null);
  const [enrolling, setEnrolling] = useState<PendingEnrollment | null>(null);
  const [startingEnroll, setStartingEnroll] = useState(false);
  const [mfaCode, setMfaCode] = useState("");
  const [mfaStatus, setMfaStatus] = useState<OtpInputStatus>("idle");
  const [mfaError, setMfaError] = useState<string | null>(null);
  const [confirmDisable2fa, setConfirmDisable2fa] = useState(false);
  const [disabling2fa, setDisabling2fa] = useState(false);

  const fetchAccountSecurity = useCallback(async () => {
    const supabase = createClient();
    const [userRes, identitiesRes, factorsRes] = await Promise.all([
      supabase.auth.getUser(),
      supabase.auth.getUserIdentities(),
      supabase.auth.mfa.listFactors(),
    ]);
    const verified = (factorsRes.data?.totp ?? []).find((f) => f.status === "verified");
    return {
      email: userRes.data.user?.email || "",
      identities: identitiesRes.data?.identities ?? [],
      factor: verified
        ? {
            id: verified.id,
            friendlyName: verified.friendly_name,
            createdAt: verified.created_at,
          }
        : null,
    };
  }, []);

  const refreshAccountSecurity = useCallback(async () => {
    try {
      const data = await fetchAccountSecurity();
      if (data.email) {
        setPrimaryEmail(data.email);
        setNewEmail(data.email);
      }
      setIdentities(data.identities);
      setVerifiedFactor(data.factor);
    } catch {
      // Leave current UI state
    } finally {
      setLoadingAuth(false);
    }
  }, [fetchAccountSecurity]);

  useEffect(() => {
    let active = true;
    fetchAccountSecurity()
      .then((data) => {
        if (!active) return;
        if (data.email) {
          setPrimaryEmail(data.email);
          setNewEmail(data.email);
        }
        setIdentities(data.identities);
        setVerifiedFactor(data.factor);
      })
      .catch(() => {
        // Leave current UI state
      })
      .finally(() => {
        if (active) setLoadingAuth(false);
      });
    return () => {
      active = false;
    };
  }, [fetchAccountSecurity]);

  const handleSaveProfile = async (e: FormEvent) => {
    e.preventDefault();
    setSavingProfile(true);
    try {
      const res = await fetch("/api/profile", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          first_name: firstName.trim() || null,
          last_name: lastName.trim() || null,
          github_username: username.trim() || null,
          secondary_email: secondaryEmail.trim() || null,
        }),
      });
      const data = (await res.json()) as { profile?: Profile; error?: string };
      if (!res.ok || !data.profile) {
        toast({
          variant: "error",
          title: "Profile save failed",
          description: data.error || `HTTP ${res.status}`,
        });
        return;
      }
      updateProfileLocal(data.profile);
      toast({ variant: "success", title: "Account profile updated" });
    } catch (err) {
      toast({
        variant: "error",
        title: "Profile save failed",
        description: err instanceof Error ? err.message : "Network error",
      });
    } finally {
      setSavingProfile(false);
    }
  };

  const handleThemeSelect = async (next: ThemePreference) => {
    setTheme(next);
    updateProfileLocal({ theme_preference: next });
    try {
      await fetch("/api/profile", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ theme_preference: next }),
      });
      toast({
        variant: "info",
        title: `Theme set to ${next === "dark" ? "Dark Obsidian" : next === "light" ? "Crisp Light" : "System"}`,
      });
    } catch {
      // Local theme still applied cleanly
    }
  };

  const handleUpdateEmail = async (e: FormEvent) => {
    e.preventDefault();
    const clean = newEmail.trim();
    if (!clean || clean === primaryEmail) return;
    setSavingEmail(true);
    try {
      const supabase = createClient();
      const { error } = await supabase.auth.updateUser({ email: clean });
      if (error) {
        toast({ variant: "error", title: "Email update failed", description: error.message });
        return;
      }
      toast({
        variant: "info",
        title: "Confirmation email sent",
        description: `Verify the confirmation link sent to ${clean} to complete email change.`,
      });
    } catch (err) {
      toast({
        variant: "error",
        title: "Email update failed",
        description: err instanceof Error ? err.message : "Failed to update email",
      });
    } finally {
      setSavingEmail(false);
    }
  };

  const handleUpdatePassword = async (e: FormEvent) => {
    e.preventDefault();
    if (newPassword.length < 8) {
      toast({ variant: "error", title: "Password must be at least 8 characters." });
      return;
    }
    if (newPassword !== confirmPassword) {
      toast({ variant: "error", title: "Passwords do not match." });
      return;
    }
    setSavingPassword(true);
    try {
      const supabase = createClient();
      const { error } = await supabase.auth.updateUser({ password: newPassword });
      if (error) {
        toast({
          variant: "error",
          title: "Password update failed",
          description: error.message,
        });
        return;
      }
      setNewPassword("");
      setConfirmPassword("");
      toast({ variant: "success", title: "Password updated" });
    } catch (err) {
      toast({
        variant: "error",
        title: "Password update failed",
        description: err instanceof Error ? err.message : "Failed to update password",
      });
    } finally {
      setSavingPassword(false);
    }
  };

  const handleLinkIdentity = async (provider: "github" | "google") => {
    setLinkingProvider(provider);
    try {
      const supabase = createClient();
      const { error } = await supabase.auth.linkIdentity({
        provider,
        options: {
          redirectTo: `${window.location.origin}/auth/callback?next=${encodeURIComponent(
            "/dashboard/account",
          )}`,
        },
      });
      if (error) {
        toast({ variant: "error", title: `Failed to link ${provider}`, description: error.message });
        setLinkingProvider(null);
      }
    } catch (err) {
      toast({
        variant: "error",
        title: `Failed to link ${provider}`,
        description: err instanceof Error ? err.message : "Link failed",
      });
      setLinkingProvider(null);
    }
  };

  const handleUnlinkIdentity = async (identity: UserIdentity) => {
    setUnlinkingId(identity.identity_id);
    try {
      const supabase = createClient();
      const { error } = await supabase.auth.unlinkIdentity(identity);
      if (error) {
        toast({
          variant: "error",
          title: `Failed to unlink ${identity.provider}`,
          description: error.message,
        });
        return;
      }
      toast({ variant: "success", title: `Disconnected ${identity.provider}` });
      await refreshAccountSecurity();
    } catch (err) {
      toast({
        variant: "error",
        title: "Failed to unlink account",
        description: err instanceof Error ? err.message : "Unlink error",
      });
    } finally {
      setUnlinkingId(null);
    }
  };

  const handleStartMfaEnroll = async () => {
    setStartingEnroll(true);
    setMfaError(null);
    setMfaStatus("idle");
    setMfaCode("");
    try {
      const supabase = createClient();
      // Remove any dangling unverified TOTP enrollments cleanly before creating a fresh one
      const { data: existing } = await supabase.auth.mfa.listFactors();
      for (const f of existing?.all ?? []) {
        if (f.factor_type === "totp" && f.status === "unverified") {
          await supabase.auth.mfa.unenroll({ factorId: f.id });
        }
      }

      const { data, error } = await supabase.auth.mfa.enroll({
        factorType: "totp",
        friendlyName: `SutraDB Authenticator (${new Date().toISOString().slice(0, 10)})`,
      });
      if (error || !data || data.type !== "totp") {
        toast({
          variant: "error",
          title: "2FA enrollment failed",
          description: error?.message || "Could not initialize TOTP secret.",
        });
        return;
      }

      setEnrolling({
        factorId: data.id,
        qrCode: data.totp.qr_code,
        secret: data.totp.secret,
        uri: data.totp.uri,
      });
    } catch (err) {
      toast({
        variant: "error",
        title: "2FA enrollment failed",
        description: err instanceof Error ? err.message : "Enrollment error",
      });
    } finally {
      setStartingEnroll(false);
    }
  };

  const handleVerifyMfaEnroll = async (code: string) => {
    if (!enrolling) return;
    setMfaStatus("verifying");
    setMfaError(null);
    try {
      const supabase = createClient();
      const { error } = await supabase.auth.mfa.challengeAndVerify({
        factorId: enrolling.factorId,
        code,
      });
      if (error) {
        setMfaStatus("error");
        setMfaError("Invalid TOTP code. Check your authenticator clock and retry.");
        setMfaCode("");
        return;
      }

      setMfaStatus("success");
      toast({
        variant: "success",
        title: "2FA Enabled",
        description: "Authenticator App protection is now active on your account.",
      });
      setTimeout(() => {
        setEnrolling(null);
        setMfaCode("");
        setMfaStatus("idle");
        void refreshAccountSecurity();
      }, 500);
    } catch (err) {
      setMfaStatus("error");
      setMfaError(err instanceof Error ? err.message : "Failed to verify 2FA enrollment.");
      setMfaCode("");
    }
  };

  const handleDisable2fa = async () => {
    if (!verifiedFactor) return;
    setDisabling2fa(true);
    try {
      const supabase = createClient();
      const { error } = await supabase.auth.mfa.unenroll({ factorId: verifiedFactor.id });
      if (error) {
        toast({ variant: "error", title: "Failed to disable 2FA", description: error.message });
        return;
      }
      setVerifiedFactor(null);
      setConfirmDisable2fa(false);
      toast({ variant: "info", title: "Two-Factor Authentication disabled" });
    } catch (err) {
      toast({
        variant: "error",
        title: "Failed to disable 2FA",
        description: err instanceof Error ? err.message : "Disable error",
      });
    } finally {
      setDisabling2fa(false);
    }
  };

  const githubIdentity = identities.find((i) => i.provider === "github");
  const googleIdentity = identities.find((i) => i.provider === "google");

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-[#FAFAFA]">
          Account & Security
        </h1>
        <p className="mt-1 text-sm text-[#A1A1AA]">
          Manage personal profile details, theme preference, primary email/password, connected
          OAuth providers, and TOTP 2FA.
        </p>
      </div>

      {/* Appearance Theme Switcher */}
      <section className="rounded-lg border border-[#27272A] bg-[#111114] p-6 space-y-4">
        <div>
          <h2 className="text-sm font-semibold text-[#FAFAFA]">Theme Preference</h2>
          <p className="mt-0.5 text-xs text-[#A1A1AA]">
            Synced across this browser and saved to your user profile.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          {[
            { id: "dark", label: "Dark Obsidian", desc: "#09090B + Saffron #F59E0B", icon: Moon },
            { id: "light", label: "Crisp Light", desc: "#FAFAFA + Amber #D97706", icon: Sun },
            { id: "system", label: "System Default", desc: "Follow OS preference", icon: Monitor },
          ].map(({ id, label, desc, icon: Icon }) => {
            const active = theme === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => void handleThemeSelect(id as ThemePreference)}
                className={`flex items-start gap-3 rounded-md border p-3.5 text-left transition-colors cursor-pointer ${
                  active
                    ? "border-[#F59E0B] bg-[#F59E0B]/10"
                    : "border-[#27272A] bg-[#09090B] hover:border-[#3F3F46]"
                }`}
              >
                <Icon
                  className={`mt-0.5 h-4 w-4 shrink-0 ${
                    active ? "text-[#F59E0B]" : "text-[#A1A1AA]"
                  }`}
                  aria-hidden="true"
                />
                <div>
                  <div className="text-xs font-semibold text-[#FAFAFA]">{label}</div>
                  <div className="mt-0.5 text-[11px] text-[#A1A1AA]">{desc}</div>
                </div>
              </button>
            );
          })}
        </div>
      </section>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Profile Form */}
        <form
          onSubmit={handleSaveProfile}
          className="lg:col-span-6 rounded-lg border border-[#27272A] bg-[#111114] p-6 space-y-4"
        >
          <div className="flex items-center gap-2 text-sm font-semibold text-[#FAFAFA]">
            <UserCog className="h-4 w-4 text-[#F59E0B]" aria-hidden="true" />
            <h2>Personal Profile</h2>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label htmlFor="acc-first" className="block text-xs font-medium text-[#A1A1AA]">
                First Name
              </label>
              <input
                id="acc-first"
                type="text"
                maxLength={64}
                value={firstName}
                onChange={(e) => setFirstName(e.target.value)}
                className="mt-1.5 w-full rounded-md border border-[#27272A] bg-[#09090B] px-3 py-2 text-xs text-[#FAFAFA]"
              />
            </div>
            <div>
              <label htmlFor="acc-last" className="block text-xs font-medium text-[#A1A1AA]">
                Last Name
              </label>
              <input
                id="acc-last"
                type="text"
                maxLength={64}
                value={lastName}
                onChange={(e) => setLastName(e.target.value)}
                className="mt-1.5 w-full rounded-md border border-[#27272A] bg-[#09090B] px-3 py-2 text-xs text-[#FAFAFA]"
              />
            </div>
          </div>

          <div>
            <label htmlFor="acc-username" className="block text-xs font-medium text-[#A1A1AA]">
              Display Username
            </label>
            <input
              id="acc-username"
              type="text"
              maxLength={64}
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              className="mt-1.5 w-full rounded-md border border-[#27272A] bg-[#09090B] px-3 py-2 text-xs text-[#FAFAFA]"
            />
          </div>

          <div>
            <label htmlFor="acc-secondary-email" className="block text-xs font-medium text-[#A1A1AA]">
              Secondary / Notification Email
            </label>
            <input
              id="acc-secondary-email"
              type="email"
              value={secondaryEmail}
              onChange={(e) => setSecondaryEmail(e.target.value)}
              placeholder="alerts@company.com"
              className="mt-1.5 w-full rounded-md border border-[#27272A] bg-[#09090B] px-3 py-2 text-xs text-[#FAFAFA] placeholder:text-[#52525B]"
            />
          </div>

          <div className="flex justify-end border-t border-[#27272A] pt-4">
            <button
              type="submit"
              disabled={savingProfile}
              className="inline-flex items-center gap-2 rounded-md bg-[#F59E0B] px-4 py-2 text-xs font-semibold text-[#09090B] hover:bg-[#D97706] disabled:opacity-60 cursor-pointer"
            >
              {savingProfile && <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
              <span>{savingProfile ? "Saving..." : "Save Profile"}</span>
            </button>
          </div>
        </form>

        {/* Primary Email + Password */}
        <div className="lg:col-span-6 space-y-6">
          <form
            onSubmit={handleUpdateEmail}
            className="rounded-lg border border-[#27272A] bg-[#111114] p-6 space-y-4"
          >
            <div className="flex items-center gap-2 text-sm font-semibold text-[#FAFAFA]">
              <Mail className="h-4 w-4 text-[#F59E0B]" aria-hidden="true" />
              <h2>Primary Account Email</h2>
            </div>
            <div>
              <label htmlFor="acc-primary-email" className="block text-xs font-medium text-[#A1A1AA]">
                Email Address
              </label>
              <div className="mt-1.5 flex gap-2">
                <input
                  id="acc-primary-email"
                  type="email"
                  value={newEmail}
                  onChange={(e) => setNewEmail(e.target.value)}
                  placeholder={primaryEmail || "you@company.com"}
                  className="flex-1 rounded-md border border-[#27272A] bg-[#09090B] px-3 py-2 text-xs text-[#FAFAFA]"
                />
                <button
                  type="submit"
                  disabled={savingEmail || !newEmail.trim() || newEmail.trim() === primaryEmail}
                  className="inline-flex items-center gap-1.5 rounded-md border border-[#27272A] bg-[#09090B] px-3.5 py-2 text-xs font-medium text-[#FAFAFA] hover:border-[#F59E0B]/40 disabled:opacity-50 cursor-pointer whitespace-nowrap"
                >
                  {savingEmail && <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
                  <span>Update Email</span>
                </button>
              </div>
            </div>
          </form>

          <form
            onSubmit={handleUpdatePassword}
            className="rounded-lg border border-[#27272A] bg-[#111114] p-6 space-y-4"
          >
            <div className="flex items-center gap-2 text-sm font-semibold text-[#FAFAFA]">
              <KeyRound className="h-4 w-4 text-[#F59E0B]" aria-hidden="true" />
              <h2>Update Password</h2>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label htmlFor="acc-new-pw" className="block text-xs font-medium text-[#A1A1AA]">
                  New Password
                </label>
                <input
                  id="acc-new-pw"
                  type="password"
                  minLength={8}
                  value={newPassword}
                  onChange={(e) => setNewPassword(e.target.value)}
                  placeholder="Min 8 characters"
                  className="mt-1.5 w-full rounded-md border border-[#27272A] bg-[#09090B] px-3 py-2 text-xs text-[#FAFAFA]"
                />
              </div>
              <div>
                <label htmlFor="acc-confirm-pw" className="block text-xs font-medium text-[#A1A1AA]">
                  Confirm Password
                </label>
                <input
                  id="acc-confirm-pw"
                  type="password"
                  minLength={8}
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  placeholder="Repeat password"
                  className="mt-1.5 w-full rounded-md border border-[#27272A] bg-[#09090B] px-3 py-2 text-xs text-[#FAFAFA]"
                />
              </div>
            </div>

            <div className="flex justify-end">
              <button
                type="submit"
                disabled={savingPassword || !newPassword}
                className="inline-flex items-center gap-1.5 rounded-md border border-[#27272A] bg-[#09090B] px-3.5 py-2 text-xs font-medium text-[#FAFAFA] hover:border-[#F59E0B]/40 disabled:opacity-50 cursor-pointer"
              >
                {savingPassword && <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
                <span>Set Password</span>
              </button>
            </div>
          </form>
        </div>
      </div>

      {/* Connected Accounts & TOTP 2FA */}
      {loadingAuth ? (
        <div className="flex items-center justify-center rounded-lg border border-[#27272A] bg-[#111114] py-10">
          <SutraLoader size="sm" label="Loading security & connected identities..." />
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Connected OAuth Providers */}
          <section className="lg:col-span-5 rounded-lg border border-[#27272A] bg-[#111114] p-6 space-y-4">
            <div className="flex items-center gap-2 text-sm font-semibold text-[#FAFAFA]">
              <Link2 className="h-4 w-4 text-[#F59E0B]" aria-hidden="true" />
              <h2>Connected Accounts</h2>
            </div>
            <p className="text-xs text-[#A1A1AA]">
              Link GitHub or Google for seamless single sign-on. At least one identity or password
              must remain attached.
            </p>

            <div className="space-y-3">
              {[
                { key: "github" as const, label: "GitHub", linked: githubIdentity },
                { key: "google" as const, label: "Google", linked: googleIdentity },
              ].map(({ key, label, linked }) => (
                <div
                  key={key}
                  className="flex items-center justify-between gap-3 rounded-md border border-[#27272A] bg-[#09090B] px-3.5 py-3"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2 text-xs font-semibold text-[#FAFAFA]">
                      <span>{label}</span>
                      {linked && (
                        <span className="rounded-full border border-[#22C55E]/40 bg-[#22C55E]/10 px-2 py-0.5 font-mono text-[10px] text-[#22C55E]">
                          Connected
                        </span>
                      )}
                    </div>
                    <p className="mt-0.5 truncate font-mono text-[11px] text-[#A1A1AA]">
                      {linked
                        ? (linked.identity_data?.email as string | undefined) ||
                          (linked.identity_data?.user_name as string | undefined) ||
                          linked.identity_id
                        : "Not linked"}
                    </p>
                  </div>

                  {linked ? (
                    <button
                      type="button"
                      disabled={identities.length <= 1 || unlinkingId === linked.identity_id}
                      onClick={() => void handleUnlinkIdentity(linked)}
                      title={
                        identities.length <= 1
                          ? "Add another sign-in method before disconnecting your only provider"
                          : `Disconnect ${label}`
                      }
                      className="inline-flex items-center gap-1 rounded border border-[#27272A] px-2.5 py-1.5 text-[11px] font-medium text-[#A1A1AA] hover:border-[#EF4444]/40 hover:text-[#EF4444] disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer shrink-0"
                    >
                      {unlinkingId === linked.identity_id ? (
                        <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                      ) : (
                        <Unlink className="h-3 w-3" aria-hidden="true" />
                      )}
                      <span>Disconnect</span>
                    </button>
                  ) : (
                    <button
                      type="button"
                      disabled={linkingProvider !== null}
                      onClick={() => void handleLinkIdentity(key)}
                      className="inline-flex items-center gap-1 rounded border border-[#F59E0B]/40 bg-[#F59E0B]/10 px-2.5 py-1.5 text-[11px] font-semibold text-[#F59E0B] hover:bg-[#F59E0B] hover:text-[#09090B] disabled:opacity-50 cursor-pointer shrink-0"
                    >
                      {linkingProvider === key && (
                        <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                      )}
                      <span>Connect</span>
                    </button>
                  )}
                </div>
              ))}
            </div>
          </section>

          {/* Two-Factor Authentication (TOTP MFA) */}
          <section className="lg:col-span-7 rounded-lg border border-[#27272A] bg-[#111114] p-6 space-y-4">
            <div className="flex items-center justify-between gap-3">
              <div className="flex items-center gap-2 text-sm font-semibold text-[#FAFAFA]">
                <ShieldCheck className="h-4 w-4 text-[#F59E0B]" aria-hidden="true" />
                <h2>Two-Factor Authentication (TOTP 2FA)</h2>
              </div>

              {verifiedFactor && (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-[#22C55E]/40 bg-[#22C55E]/10 px-2.5 py-0.5 font-mono text-[11px] font-medium text-[#22C55E]">
                  <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
                  <span>Active (AAL2)</span>
                </span>
              )}
            </div>

            {verifiedFactor ? (
              <div className="space-y-4">
                <p className="text-xs leading-relaxed text-[#A1A1AA]">
                  Authenticator app 2FA is active (<code className="font-mono text-[#FAFAFA]">{verifiedFactor.friendlyName || "TOTP Factor"}</code>). Sign-ins require a 6-digit verification code on{" "}
                  <code className="font-mono text-[#F59E0B]">/mfa-verify</code>.
                </p>

                {confirmDisable2fa ? (
                  <div className="flex flex-wrap items-center gap-2 rounded-md border border-[#EF4444]/40 bg-[#EF4444]/10 p-3 text-xs text-[#FCA5A5]">
                    <AlertTriangle className="h-4 w-4 shrink-0 text-[#EF4444]" aria-hidden="true" />
                    <span className="flex-1">Disable TOTP 2FA on this account?</span>
                    <button
                      type="button"
                      disabled={disabling2fa}
                      onClick={() => void handleDisable2fa()}
                      className="rounded bg-[#EF4444] px-3 py-1 font-semibold text-white hover:bg-[#DC2626] disabled:opacity-60 cursor-pointer"
                    >
                      {disabling2fa ? "Disabling..." : "Confirm Disable"}
                    </button>
                    <button
                      type="button"
                      onClick={() => setConfirmDisable2fa(false)}
                      className="rounded border border-[#27272A] bg-[#09090B] px-2.5 py-1 text-[#A1A1AA] hover:text-[#FAFAFA] cursor-pointer"
                    >
                      Cancel
                    </button>
                  </div>
                ) : (
                  <button
                    type="button"
                    onClick={() => setConfirmDisable2fa(true)}
                    className="inline-flex items-center gap-1.5 rounded-md border border-[#EF4444]/40 bg-[#EF4444]/10 px-3.5 py-2 text-xs font-medium text-[#EF4444] hover:bg-[#EF4444] hover:text-white transition-colors cursor-pointer"
                  >
                    <ShieldAlert className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Disable 2FA</span>
                  </button>
                )}
              </div>
            ) : enrolling ? (
              <div className="space-y-4">
                <div className="flex flex-col gap-4 sm:flex-row sm:items-start rounded-md border border-[#F59E0B]/35 bg-[#09090B] p-4">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={enrolling.qrCode}
                    alt="Scan TOTP QR code with authenticator app"
                    className="h-40 w-40 shrink-0 rounded-md border border-[#27272A] bg-white p-2"
                  />
                  <div className="min-w-0 flex-1 space-y-3">
                    <div className="text-xs text-[#FAFAFA] font-medium">
                      1. Scan with 1Password, Google Authenticator, or Authy
                    </div>
                    <div>
                      <div className="text-[11px] text-[#A1A1AA]">Or enter secret manually:</div>
                      <div className="mt-1 flex items-center justify-between gap-2 rounded border border-[#27272A] bg-[#111114] px-2.5 py-1.5">
                        <code className="truncate font-mono text-[11px] text-[#F59E0B]">
                          {enrolling.secret}
                        </code>
                        <CopyButton value={enrolling.secret} iconOnly ariaLabel="Copy TOTP secret" />
                      </div>
                    </div>
                    <div className="text-xs text-[#A1A1AA]">
                      2. Enter the 6-digit code below to complete enrollment:
                    </div>
                  </div>
                </div>

                <OtpCodeInput
                  value={mfaCode}
                  onChange={(next) => {
                    setMfaCode(next);
                    if (mfaStatus === "error") {
                      setMfaStatus("idle");
                      setMfaError(null);
                    }
                  }}
                  onComplete={(completed) => void handleVerifyMfaEnroll(completed)}
                  status={mfaStatus}
                  errorMessage={mfaError}
                  label="Authenticator confirmation code"
                />

                <div className="flex justify-end">
                  <button
                    type="button"
                    onClick={() => {
                      setEnrolling(null);
                      setMfaCode("");
                      setMfaError(null);
                    }}
                    className="rounded-md border border-[#27272A] px-3 py-1.5 text-xs text-[#A1A1AA] hover:text-[#FAFAFA] cursor-pointer"
                  >
                    Cancel setup
                  </button>
                </div>
              </div>
            ) : (
              <div className="space-y-4">
                <p className="text-xs leading-relaxed text-[#A1A1AA]">
                  Protect your SutraDB Cloud workspace and API keys with a Time-based One-Time
                  Password (TOTP) authenticator app.
                </p>
                <button
                  type="button"
                  disabled={startingEnroll}
                  onClick={() => void handleStartMfaEnroll()}
                  className="inline-flex items-center gap-2 rounded-md bg-[#F59E0B] px-4 py-2 text-xs font-semibold text-[#09090B] hover:bg-[#D97706] disabled:opacity-60 cursor-pointer"
                >
                  {startingEnroll ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                  ) : (
                    <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                  <span>
                    {startingEnroll ? "Generating TOTP Secret..." : "Enable Authenticator App (2FA)"}
                  </span>
                </button>
              </div>
            )}
          </section>
        </div>
      )}
    </div>
  );
}
