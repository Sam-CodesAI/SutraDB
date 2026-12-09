"use client";

import { useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { AlertTriangle, ArrowLeft, Database, ShieldCheck } from "lucide-react";
import { GitHubSignInButton } from "@/components/GitHubSignInButton";

export function LoginCard() {
  const searchParams = useSearchParams();
  const queryError = searchParams.get("error");
  const nextParam = searchParams.get("next");
  const safeNext =
    nextParam && nextParam.startsWith("/") && !nextParam.startsWith("//")
      ? nextParam
      : "/dashboard";

  const [oauthError, setOauthError] = useState<string>("");
  const displayedError = oauthError || queryError || "";

  return (
    <div className="w-full max-w-md rounded-lg border border-[#27272A] bg-[#111114] p-6 sm:p-8">
      <div className="flex items-center gap-3">
        <div className="flex h-10 w-10 items-center justify-center rounded-md border border-[#F59E0B]/40 bg-[#F59E0B]/10 text-[#F59E0B]">
          <Database className="h-5 w-5" aria-hidden="true" />
        </div>
        <div>
          <h1 className="text-lg font-semibold text-[#FAFAFA]">Sign in to SutraDB Cloud</h1>
          <p className="text-xs text-[#A1A1AA]">
            Auto-provisions your isolated Hobby namespace
          </p>
        </div>
      </div>

      {displayedError && (
        <div
          role="alert"
          className="mt-5 flex items-start gap-2.5 rounded-md border border-[#EF4444]/40 bg-[#EF4444]/10 p-3 text-xs text-[#FCA5A5]"
        >
          <AlertTriangle className="h-4 w-4 shrink-0 text-[#EF4444] mt-0.5" aria-hidden="true" />
          <span>{displayedError}</span>
        </div>
      )}

      <div className="mt-6 flex flex-col">
        <GitHubSignInButton
          label="Continue with GitHub"
          nextPath={safeNext}
          className="w-full py-3"
          onErrorMessage={setOauthError}
        />
      </div>

      <div className="mt-6 rounded-md border border-[#27272A] bg-[#09090B] p-3.5 text-xs text-[#A1A1AA] space-y-1.5">
        <div className="flex items-center gap-2 font-medium text-[#FAFAFA]">
          <ShieldCheck className="h-3.5 w-3.5 text-[#22C55E]" aria-hidden="true" />
          <span>Zero raw secret storage</span>
        </div>
        <p className="leading-relaxed">
          API secrets (<code className="font-mono text-[#F59E0B]">sk_sutra_...</code>) are
          hashed via SHA-256 inside SutraDB and revealed once upon creation.
        </p>
      </div>

      <div className="mt-6 flex items-center justify-between text-xs text-[#A1A1AA]">
        <Link
          href="/"
          className="inline-flex items-center gap-1.5 hover:text-[#FAFAFA] transition-colors"
        >
          <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Back to home</span>
        </Link>
        <a
          href="https://sutradb-playground.onrender.com"
          target="_blank"
          rel="noopener noreferrer"
          className="hover:text-[#F59E0B] transition-colors"
        >
          Public Playground ↗
        </a>
      </div>
    </div>
  );
}
