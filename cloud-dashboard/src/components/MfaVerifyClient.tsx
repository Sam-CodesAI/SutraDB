"use client";

import { useEffect, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { LogOut, ShieldCheck } from "lucide-react";
import { OtpCodeInput, type OtpInputStatus } from "@/components/OtpCodeInput";
import { SutraLoader, SutraLogo } from "@/components/SutraLogo";
import { useToast } from "@/components/ToastProvider";
import { createClient } from "@/lib/supabase/client";

export function MfaVerifyClient() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const { toast } = useToast();

  const nextParam = searchParams.get("next");
  const safeNext =
    nextParam && nextParam.startsWith("/") && !nextParam.startsWith("//")
      ? nextParam
      : "/dashboard";

  const [factorId, setFactorId] = useState<string | null>(null);
  const [loadingFactor, setLoadingFactor] = useState(true);
  const [code, setCode] = useState("");
  const [status, setStatus] = useState<OtpInputStatus>("idle");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const init = async () => {
      try {
        const supabase = createClient();
        const { data, error } = await supabase.auth.mfa.listFactors();
        if (!active) return;
        if (error) {
          setErrorMsg(error.message);
          setLoadingFactor(false);
          return;
        }
        const verifiedTotp = (data?.totp ?? []).find((f) => f.status === "verified");
        if (!verifiedTotp) {
          router.replace(safeNext);
          return;
        }
        setFactorId(verifiedTotp.id);
      } catch (err) {
        if (active) {
          setErrorMsg(err instanceof Error ? err.message : "Failed to initialize 2FA challenge.");
        }
      } finally {
        if (active) setLoadingFactor(false);
      }
    };
    void init();
    return () => {
      active = false;
    };
  }, [router, safeNext]);

  const handleVerifyTotp = async (token: string) => {
    if (!factorId) return;
    setStatus("verifying");
    setErrorMsg(null);
    try {
      const supabase = createClient();
      const { error } = await supabase.auth.mfa.challengeAndVerify({
        factorId,
        code: token,
      });

      if (error) {
        setStatus("error");
        setErrorMsg("Invalid authenticator code. Please try again.");
        setCode("");
        return;
      }

      setStatus("success");
      toast({
        variant: "success",
        title: "2FA verified",
        description: "Session upgraded to AAL2.",
      });

      const { data: userRes } = await supabase.auth.getUser();
      let dest = safeNext;
      if (userRes.user) {
        const { data: profileRow } = await supabase
          .from("profiles")
          .select("onboarding_completed")
          .eq("id", userRes.user.id)
          .maybeSingle();
        if (profileRow && profileRow.onboarding_completed === false) {
          dest = "/onboarding";
        }
      }

      setTimeout(() => {
        router.push(dest);
        router.refresh();
      }, 400);
    } catch (err) {
      setStatus("error");
      setErrorMsg(err instanceof Error ? err.message : "2FA verification failed.");
      setCode("");
    }
  };

  const handleSignOut = async () => {
    const supabase = createClient();
    await supabase.auth.signOut();
    router.push("/login");
    router.refresh();
  };

  if (loadingFactor) {
    return (
      <div className="w-full max-w-md rounded-lg border border-[#27272A] bg-[#111114] p-10 flex items-center justify-center">
        <SutraLoader size="md" label="Checking 2FA security status..." />
      </div>
    );
  }

  return (
    <div className="w-full max-w-md rounded-lg border border-[#27272A] bg-[#111114] p-6 sm:p-8 shadow-2xl shadow-black/50 space-y-6">
      <div className="flex items-center gap-3">
        <SutraLogo size={40} />
        <div>
          <h1 className="text-lg font-semibold text-[#FAFAFA]">Two-Factor Authentication</h1>
          <p className="text-xs text-[#A1A1AA]">
            Enter the 6-digit code from your authenticator app
          </p>
        </div>
      </div>

      <div className="flex items-center gap-2 rounded-md border border-[#F59E0B]/30 bg-[#F59E0B]/10 px-3 py-2 text-xs text-[#FDE68A]">
        <ShieldCheck className="h-4 w-4 shrink-0 text-[#F59E0B]" aria-hidden="true" />
        <span>Your account is protected with TOTP 2FA verification.</span>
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
        onComplete={(completed) => void handleVerifyTotp(completed)}
        status={status}
        errorMessage={errorMsg}
        label="Authenticator 6-digit code"
      />

      <div className="flex items-center justify-end border-t border-[#27272A] pt-4">
        <button
          type="button"
          onClick={() => void handleSignOut()}
          className="inline-flex items-center gap-1.5 text-xs text-[#A1A1AA] hover:text-[#FAFAFA] cursor-pointer"
        >
          <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Switch account</span>
        </button>
      </div>
    </div>
  );
}
