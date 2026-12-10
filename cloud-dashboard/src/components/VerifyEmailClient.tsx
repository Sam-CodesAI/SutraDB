"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { ArrowLeft, MailCheck, RefreshCw } from "lucide-react";
import { OtpCodeInput, type OtpInputStatus } from "@/components/OtpCodeInput";
import { SutraLogo } from "@/components/SutraLogo";
import { useToast } from "@/components/ToastProvider";
import { createClient } from "@/lib/supabase/client";

export function VerifyEmailClient() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const { toast } = useToast();

  const initialEmail = searchParams.get("email") || "";
  const nextParam = searchParams.get("next");
  const safeNext =
    nextParam && nextParam.startsWith("/") && !nextParam.startsWith("//")
      ? nextParam
      : "/onboarding";

  const [email, setEmail] = useState(initialEmail);
  const [code, setCode] = useState("");
  const [status, setStatus] = useState<OtpInputStatus>("idle");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [cooldown, setCooldown] = useState(60);
  const [resending, setResending] = useState(false);

  useEffect(() => {
    if (cooldown <= 0) return;
    const timer = setInterval(() => {
      setCooldown((prev) => Math.max(0, prev - 1));
    }, 1000);
    return () => clearInterval(timer);
  }, [cooldown]);

  const handleVerify = async (token: string) => {
    const cleanEmail = email.trim();
    if (!cleanEmail) {
      setStatus("error");
      setErrorMsg("Enter the email address you signed up with.");
      setCode("");
      return;
    }

    setStatus("verifying");
    setErrorMsg(null);
    try {
      const supabase = createClient();
      const { error } = await supabase.auth.verifyOtp({
        email: cleanEmail,
        token,
        type: "signup",
      });

      if (error) {
        setStatus("error");
        setErrorMsg(error.message);
        setCode("");
        return;
      }

      setStatus("success");
      toast({
        variant: "success",
        title: "Email verified",
        description: "Let's configure your SutraDB Cloud workspace.",
      });

      const { data: aal } = await supabase.auth.mfa.getAuthenticatorAssuranceLevel();
      const target =
        aal?.currentLevel === "aal1" && aal?.nextLevel === "aal2"
          ? `/mfa-verify?next=${encodeURIComponent(safeNext)}`
          : "/onboarding";

      setTimeout(() => {
        router.push(target);
        router.refresh();
      }, 450);
    } catch (err) {
      setStatus("error");
      setErrorMsg(err instanceof Error ? err.message : "Failed to verify OTP code.");
      setCode("");
    }
  };

  const handleResend = async () => {
    const cleanEmail = email.trim();
    if (!cleanEmail || cooldown > 0 || resending) return;

    setResending(true);
    setErrorMsg(null);
    try {
      const supabase = createClient();
      const { error } = await supabase.auth.resend({
        type: "signup",
        email: cleanEmail,
      });
      if (error) {
        setErrorMsg(error.message);
      } else {
        setCooldown(60);
        toast({
          variant: "info",
          title: "Verification code resent",
          description: `Check ${cleanEmail} for your fresh 6-digit OTP.`,
        });
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to resend code.");
    } finally {
      setResending(false);
    }
  };

  return (
    <div className="w-full max-w-md rounded-lg border border-[#27272A] bg-[#111114] p-6 sm:p-8 shadow-2xl shadow-black/50 space-y-6">
      <div className="flex items-center gap-3">
        <SutraLogo size={40} />
        <div>
          <h1 className="text-lg font-semibold text-[#FAFAFA]">Verify your email</h1>
          <p className="text-xs text-[#A1A1AA]">
            Paste or enter the 6-digit code sent to your inbox
          </p>
        </div>
      </div>

      <div className="space-y-2">
        <label htmlFor="verify-email-input" className="block text-xs font-medium text-[#A1A1AA]">
          Account Email
        </label>
        <div className="relative">
          <MailCheck
            className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-[#F59E0B]"
            aria-hidden="true"
          />
          <input
            id="verify-email-input"
            type="email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            placeholder="you@company.com"
            className="w-full rounded-md border border-[#27272A] bg-[#09090B] pl-9 pr-3 py-2 text-xs text-[#FAFAFA] placeholder:text-[#52525B]"
          />
        </div>
      </div>

      <OtpCodeInput
        value={code}
        onChange={(next) => {
          setCode(next);
          if (status === "error") {
            setStatus("idle");
            setErrorMsg(null);
          }
        }}
        onComplete={(completed) => void handleVerify(completed)}
        status={status}
        errorMessage={errorMsg}
        label="Email verification code"
      />

      <div className="flex items-center justify-between gap-3 border-t border-[#27272A] pt-4 text-xs">
        <button
          type="button"
          onClick={() => void handleResend()}
          disabled={cooldown > 0 || resending || !email.trim()}
          className="inline-flex items-center gap-1.5 font-medium text-[#F59E0B] hover:text-[#D97706] disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${resending ? "animate-spin" : ""}`} aria-hidden="true" />
          <span>
            {cooldown > 0 ? `Resend code in ${cooldown}s` : "Resend verification code"}
          </span>
        </button>

        <Link
          href="/signup"
          className="inline-flex items-center gap-1 text-[#A1A1AA] hover:text-[#FAFAFA]"
        >
          <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Back</span>
        </Link>
      </div>
    </div>
  );
}
