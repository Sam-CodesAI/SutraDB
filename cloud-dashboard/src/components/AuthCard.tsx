"use client";

import { useState, type FormEvent } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  KeyRound,
  Loader2,
  Mail,
  ShieldCheck,
} from "lucide-react";
import { SutraLogo } from "@/components/SutraLogo";
import { createClient } from "@/lib/supabase/client";

type AuthMode = "login" | "signup";

export function AuthCard({ initialMode }: { initialMode: AuthMode }) {
  const router = useRouter();
  const searchParams = useSearchParams();
  const queryError = searchParams.get("error");
  const nextParam = searchParams.get("next");
  const safeNext =
    nextParam && nextParam.startsWith("/") && !nextParam.startsWith("//")
      ? nextParam
      : "/dashboard";

  const [oauthLoading, setOauthLoading] = useState<"github" | "google" | null>(null);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [forgotMode, setForgotMode] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string>("");
  const [infoMsg, setInfoMsg] = useState<string>("");
  const [needsEmailConfirm, setNeedsEmailConfirm] = useState(false);

  const displayedError = errorMsg || (!infoMsg ? queryError || "" : "");

  const handleOAuth = async (provider: "github" | "google") => {
    setOauthLoading(provider);
    setErrorMsg("");
    setInfoMsg("");
    try {
      const supabase = createClient();
      const redirectTo = `${window.location.origin}/auth/callback?next=${encodeURIComponent(
        safeNext,
      )}`;
      const { error } = await supabase.auth.signInWithOAuth({
        provider,
        options: { redirectTo },
      });
      if (error) {
        setErrorMsg(error.message);
        setOauthLoading(null);
      }
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : `Failed to start ${provider} sign-in.`,
      );
      setOauthLoading(null);
    }
  };

  const handleForgotSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setErrorMsg("");
    setInfoMsg("");
    const cleanEmail = email.trim();
    if (!cleanEmail) {
      setErrorMsg("Enter your email address to receive a password reset link.");
      return;
    }
    setSubmitting(true);
    try {
      const supabase = createClient();
      const { error } = await supabase.auth.resetPasswordForEmail(cleanEmail, {
        redirectTo: `${window.location.origin}/auth/callback?next=${encodeURIComponent(
          "/dashboard/account",
        )}`,
      });
      if (error) {
        setErrorMsg(error.message);
      } else {
        setInfoMsg(
          `Password reset link sent to ${cleanEmail}. Check your inbox and spam folder.`,
        );
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to send reset link.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleEmailSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setErrorMsg("");
    setInfoMsg("");
    setNeedsEmailConfirm(false);

    const cleanEmail = email.trim();
    if (!cleanEmail || !password) {
      setErrorMsg("Email and password are required.");
      return;
    }

    if (initialMode === "signup") {
      if (password.length < 8) {
        setErrorMsg("Password must be at least 8 characters long.");
        return;
      }
      if (password !== confirmPassword) {
        setErrorMsg("Passwords do not match.");
        return;
      }
    }

    setSubmitting(true);
    try {
      const supabase = createClient();

      if (initialMode === "signup") {
        const { data, error } = await supabase.auth.signUp({
          email: cleanEmail,
          password,
          options: {
            emailRedirectTo: `${window.location.origin}/auth/callback?next=${encodeURIComponent(
              safeNext,
            )}`,
          },
        });
        if (error) {
          setErrorMsg(error.message);
          return;
        }
        if (data.user && Array.isArray(data.user.identities) && data.user.identities.length === 0) {
          setErrorMsg("An account with this email already exists. Try signing in.");
          return;
        }
        if (data.session) {
          router.push("/onboarding");
          router.refresh();
          return;
        }
        router.push(
          `/verify-email?email=${encodeURIComponent(cleanEmail)}&next=${encodeURIComponent(
            safeNext,
          )}`,
        );
        return;
      }

      const { error } = await supabase.auth.signInWithPassword({
        email: cleanEmail,
        password,
      });

      if (error) {
        if (error.message.toLowerCase().includes("email not confirmed")) {
          setNeedsEmailConfirm(true);
        }
        setErrorMsg(error.message);
        return;
      }

      const { data: aal } = await supabase.auth.mfa.getAuthenticatorAssuranceLevel();
      if (aal?.currentLevel === "aal1" && aal?.nextLevel === "aal2") {
        router.push(`/mfa-verify?next=${encodeURIComponent(safeNext)}`);
        router.refresh();
        return;
      }

      const { data: userRes } = await supabase.auth.getUser();
      if (userRes.user) {
        const { data: profileRow } = await supabase
          .from("profiles")
          .select("onboarding_completed")
          .eq("id", userRes.user.id)
          .maybeSingle();

        if (!profileRow || profileRow.onboarding_completed === false) {
          router.push("/onboarding");
          router.refresh();
          return;
        }
      }

      router.push(safeNext);
      router.refresh();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Authentication request failed.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleGoVerifyEmail = async () => {
    const cleanEmail = email.trim();
    if (!cleanEmail) return;
    try {
      const supabase = createClient();
      await supabase.auth.resend({ type: "signup", email: cleanEmail });
    } catch {
      // Proceed to verify page regardless so user can click resend there
    }
    router.push(
      `/verify-email?email=${encodeURIComponent(cleanEmail)}&next=${encodeURIComponent(
        safeNext,
      )}`,
    );
  };

  return (
    <div className="w-full rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] p-6 sm:p-8 specular-top">
      <div className="flex items-center gap-3">
        <SutraLogo size={38} />
        <div className="min-w-0">
          <h1 className="text-lg font-semibold tracking-tight text-[var(--text)]">
            {forgotMode
              ? "Reset your password"
              : initialMode === "signup"
                ? "Create your SutraDB account"
                : "Sign in to SutraDB Cloud"}
          </h1>
          <p className="text-xs text-[var(--text-secondary)]">
            Auto-provisions your isolated Hobby workspace
          </p>
        </div>
      </div>

      {/* Auth Mode Switcher Tabs */}
      {!forgotMode && (
        <div className="mt-5 grid grid-cols-2 rounded-xl border border-[var(--line)] bg-[var(--canvas)] p-1 text-xs font-medium">
          <Link
            href={nextParam ? `/login?next=${encodeURIComponent(safeNext)}` : "/login"}
            className={`rounded-lg py-1.5 text-center transition-colors ${
              initialMode === "login"
                ? "border border-[var(--line-strong)] bg-[var(--surface-2)] text-[var(--text)]"
                : "border border-transparent text-[var(--text-secondary)] hover:text-[var(--text)]"
            }`}
          >
            Sign In
          </Link>
          <Link
            href={nextParam ? `/signup?next=${encodeURIComponent(safeNext)}` : "/signup"}
            className={`rounded-lg py-1.5 text-center transition-colors ${
              initialMode === "signup"
                ? "border border-[var(--line-strong)] bg-[var(--surface-2)] text-[var(--text)]"
                : "border border-transparent text-[var(--text-secondary)] hover:text-[var(--text)]"
            }`}
          >
            Create Account
          </Link>
        </div>
      )}

      {displayedError && (
        <div
          role="alert"
          className="mt-4 space-y-2 rounded-xl border border-[var(--danger)]/40 bg-[var(--danger)]/10 p-3 text-xs text-[var(--danger)]"
        >
          <div className="flex items-start gap-2.5">
            <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" aria-hidden="true" />
            <span className="text-[var(--text)]">{displayedError}</span>
          </div>
          {needsEmailConfirm && email.trim() && (
            <button
              type="button"
              onClick={() => void handleGoVerifyEmail()}
              className="ml-6 font-semibold text-[var(--brand)] underline hover:opacity-85 cursor-pointer"
            >
              Enter 6-digit email OTP code →
            </button>
          )}
        </div>
      )}

      {infoMsg && (
        <div
          role="status"
          className="mt-4 flex items-start gap-2.5 rounded-xl border border-[var(--success)]/40 bg-[var(--success)]/10 p-3 text-xs text-[var(--text)]"
        >
          <CheckCircle2 className="h-4 w-4 shrink-0 text-[var(--success)] mt-0.5" aria-hidden="true" />
          <span>{infoMsg}</span>
        </div>
      )}

      {!forgotMode ? (
        <>
          <div className="mt-5 grid grid-cols-1 gap-2.5 sm:grid-cols-2">
            <button
              type="button"
              onClick={() => void handleOAuth("github")}
              disabled={oauthLoading !== null || submitting}
              className="btn-primary-brand inline-flex items-center justify-center gap-2 rounded-[10px] px-3.5 py-2.5 text-xs font-semibold transition-colors disabled:opacity-60 cursor-pointer"
            >
              {oauthLoading === "github" ? (
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
              ) : (
                <svg viewBox="0 0 24 24" className="h-4 w-4 fill-current shrink-0" aria-hidden="true">
                  <path d="M12 .297c-6.63 0-12 5.373-12 12 0 5.303 3.438 9.8 8.205 11.385.6.113.82-.258.82-.577 0-.285-.01-1.04-.015-2.04-3.338.724-4.042-1.61-4.042-1.61C4.422 18.07 3.633 17.7 3.633 17.7c-1.087-.744.084-.729.084-.729 1.205.084 1.838 1.236 1.838 1.236 1.07 1.835 2.809 1.305 3.495.998.108-.776.417-1.305.76-1.605-2.665-.3-5.466-1.332-5.466-5.93 0-1.31.465-2.38 1.235-3.22-.135-.303-.54-1.523.105-3.176 0 0 1.005-.322 3.3 1.23.96-.267 1.98-.399 3-.405 1.02.006 2.04.138 3 .405 2.28-1.552 3.285-1.23 3.285-1.23.645 1.653.24 2.873.12 3.176.765.84 1.23 1.91 1.23 3.22 0 4.61-2.805 5.625-5.475 5.92.42.36.81 1.096.81 2.22 0 1.606-.015 2.896-.015 3.286 0 .315.21.69.825.57C20.565 22.092 24 17.592 24 12.297c0-6.627-5.373-12-12-12" />
                </svg>
              )}
              <span>GitHub</span>
            </button>

            <button
              type="button"
              onClick={() => void handleOAuth("google")}
              disabled={oauthLoading !== null || submitting}
              className="inline-flex items-center justify-center gap-2 rounded-[10px] border border-[var(--line-strong)] bg-[var(--canvas)] px-3.5 py-2.5 text-xs font-semibold text-[var(--text)] transition-colors hover:bg-[var(--surface-2)] disabled:opacity-60 cursor-pointer"
            >
              {oauthLoading === "google" ? (
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
              ) : (
                <svg viewBox="0 0 24 24" className="h-4 w-4 shrink-0" aria-hidden="true">
                  <path
                    fill="#EA4335"
                    d="M12 5c1.6 0 3 .6 4.1 1.6l3.1-3.1C17.3 1.7 14.8 1 12 1 7.4 1 3.5 3.6 1.6 7.4l3.7 2.8C6.2 7.2 8.9 5 12 5z"
                  />
                  <path
                    fill="#4285F4"
                    d="M23.5 12.3c0-.8-.1-1.6-.2-2.3H12v4.5h6.5c-.3 1.5-1.1 2.8-2.4 3.6l3.7 2.9c2.2-2 3.7-5 3.7-8.7z"
                  />
                  <path
                    fill="#FBBC05"
                    d="M5.3 14.8c-.2-.8-.4-1.6-.4-2.5s.2-1.7.4-2.5L1.6 7C.6 8.9 0 11.1 0 13.3s.6 4.4 1.6 6.3l3.7-2.8z"
                  />
                  <path
                    fill="#34A853"
                    d="M12 24c3.2 0 6-1.1 8-2.9l-3.7-2.9c-1.1.7-2.5 1.2-4.3 1.2-3.1 0-5.8-2.1-6.7-5l-3.7 2.8C3.5 21.1 7.4 24 12 24z"
                  />
                </svg>
              )}
              <span>Google</span>
            </button>
          </div>

          <div className="my-5 flex items-center gap-3 text-[11px] font-mono uppercase tracking-wider text-[var(--text-tertiary)]">
            <span className="h-px flex-1 bg-[var(--line)]" aria-hidden="true" />
            <span>or email</span>
            <span className="h-px flex-1 bg-[var(--line)]" aria-hidden="true" />
          </div>

          <form onSubmit={handleEmailSubmit} className="space-y-3.5">
            <div>
              <label htmlFor="auth-email" className="block text-xs font-medium text-[var(--text-secondary)]">
                Email address
              </label>
              <div className="relative mt-1.5">
                <Mail
                  className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-[var(--text-tertiary)]"
                  aria-hidden="true"
                />
                <input
                  id="auth-email"
                  type="email"
                  required
                  autoComplete="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="you@company.com"
                  className="w-full rounded-[10px] border border-[var(--line)] bg-[var(--canvas)] pl-9 pr-3 py-2 text-xs text-[var(--text)] placeholder:text-[var(--text-tertiary)] focus:border-[var(--brand)]"
                />
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between gap-2">
                <label htmlFor="auth-password" className="block text-xs font-medium text-[var(--text-secondary)]">
                  Password
                </label>
                {initialMode === "login" && (
                  <button
                    type="button"
                    onClick={() => {
                      setForgotMode(true);
                      setErrorMsg("");
                      setInfoMsg("");
                    }}
                    className="text-[11px] font-medium text-[var(--brand)] hover:underline cursor-pointer"
                  >
                    Forgot password?
                  </button>
                )}
              </div>
              <div className="relative mt-1.5">
                <KeyRound
                  className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-[var(--text-tertiary)]"
                  aria-hidden="true"
                />
                <input
                  id="auth-password"
                  type="password"
                  required
                  minLength={initialMode === "signup" ? 8 : 1}
                  autoComplete={initialMode === "signup" ? "new-password" : "current-password"}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder={initialMode === "signup" ? "Minimum 8 characters" : "••••••••"}
                  className="w-full rounded-[10px] border border-[var(--line)] bg-[var(--canvas)] pl-9 pr-3 py-2 text-xs text-[var(--text)] placeholder:text-[var(--text-tertiary)] focus:border-[var(--brand)]"
                />
              </div>
            </div>

            {initialMode === "signup" && (
              <div>
                <label
                  htmlFor="auth-password-confirm"
                  className="block text-xs font-medium text-[var(--text-secondary)]"
                >
                  Confirm password
                </label>
                <input
                  id="auth-password-confirm"
                  type="password"
                  required
                  minLength={8}
                  autoComplete="new-password"
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  placeholder="Repeat password"
                  className="mt-1.5 w-full rounded-[10px] border border-[var(--line)] bg-[var(--canvas)] px-3 py-2 text-xs text-[var(--text)] placeholder:text-[var(--text-tertiary)] focus:border-[var(--brand)]"
                />
              </div>
            )}

            <button
              type="submit"
              disabled={submitting || oauthLoading !== null}
              className="w-full inline-flex items-center justify-center gap-2 rounded-[10px] border border-[var(--brand)]/40 bg-[var(--brand)]/12 px-4 py-2.5 text-xs font-semibold text-[var(--brand)] transition-colors hover:bg-[var(--brand)] hover:text-[#041418] disabled:opacity-60 cursor-pointer"
            >
              {submitting && <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
              <span>
                {submitting
                  ? initialMode === "signup"
                    ? "Creating account..."
                    : "Signing in..."
                  : initialMode === "signup"
                    ? "Sign Up with Email OTP"
                    : "Sign In with Email"}
              </span>
            </button>
          </form>
        </>
      ) : (
        <form onSubmit={handleForgotSubmit} className="mt-5 space-y-4">
          <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
            Enter the email address registered to your SutraDB account and we will send you a
            password recovery link.
          </p>
          <div>
            <label htmlFor="reset-email" className="block text-xs font-medium text-[var(--text-secondary)]">
              Email address
            </label>
            <input
              id="reset-email"
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="you@company.com"
              className="mt-1.5 w-full rounded-[10px] border border-[var(--line)] bg-[var(--canvas)] px-3 py-2 text-xs text-[var(--text)] placeholder:text-[var(--text-tertiary)] focus:border-[var(--brand)]"
            />
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setForgotMode(false);
                setErrorMsg("");
                setInfoMsg("");
              }}
              className="rounded-[10px] border border-[var(--line)] bg-[var(--surface-2)] px-3.5 py-2 text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text)] cursor-pointer"
            >
              Back
            </button>
            <button
              type="submit"
              disabled={submitting}
              className="btn-primary-brand flex-1 inline-flex items-center justify-center gap-2 rounded-[10px] px-4 py-2 text-xs font-semibold disabled:opacity-60 cursor-pointer"
            >
              {submitting && <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
              <span>{submitting ? "Sending..." : "Send Reset Link"}</span>
            </button>
          </div>
        </form>
      )}

      <div className="mt-6 rounded-xl border border-[var(--line)] bg-[var(--canvas)] p-3.5 text-xs text-[var(--text-secondary)] space-y-1">
        <div className="flex items-center gap-2 font-medium text-[var(--text)]">
          <ShieldCheck className="h-3.5 w-3.5 text-[var(--success)]" aria-hidden="true" />
          <span>Zero raw secret storage &amp; TOTP 2FA ready</span>
        </div>
        <p className="leading-relaxed">
          API secrets (<code className="font-mono text-[var(--brand)]">sk_sutra_...</code>) are
          hashed via SHA-256 inside SutraDB and revealed once upon creation.
        </p>
      </div>

      <div className="mt-5 flex items-center justify-between text-xs text-[var(--text-secondary)]">
        <Link
          href="/"
          className="inline-flex items-center gap-1.5 hover:text-[var(--text)] transition-colors"
        >
          <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Back to home</span>
        </Link>
        <a
          href="https://sutradb-playground.onrender.com"
          target="_blank"
          rel="noopener noreferrer"
          className="hover:text-[var(--brand)] transition-colors"
        >
          Public Playground ↗
        </a>
      </div>
    </div>
  );
}
