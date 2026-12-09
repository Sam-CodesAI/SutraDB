"use client";

import { useState } from "react";
import { Loader2 } from "lucide-react";
import { createClient } from "@/lib/supabase/client";

interface GitHubSignInButtonProps {
  label?: string;
  nextPath?: string;
  className?: string;
  onErrorMessage?: (message: string) => void;
}

export function GitHubSignInButton({
  label = "Sign in with GitHub",
  nextPath = "/dashboard",
  className = "",
  onErrorMessage,
}: GitHubSignInButtonProps) {
  const [loading, setLoading] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  const handleSignIn = async () => {
    setLoading(true);
    setLocalError(null);
    onErrorMessage?.("");

    try {
      const supabase = createClient();
      const callbackUrl = `${window.location.origin}/auth/callback?next=${encodeURIComponent(
        nextPath,
      )}`;
      const { error } = await supabase.auth.signInWithOAuth({
        provider: "github",
        options: {
          redirectTo: callbackUrl,
        },
      });
      if (error) {
        setLocalError(error.message);
        onErrorMessage?.(error.message);
        setLoading(false);
      }
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : "Failed to start GitHub OAuth sign-in.";
      setLocalError(msg);
      onErrorMessage?.(msg);
      setLoading(false);
    }
  };

  return (
    <div className="inline-flex flex-col items-stretch">
      <button
        type="button"
        onClick={handleSignIn}
        disabled={loading}
        className={`inline-flex items-center justify-center gap-2 rounded-md bg-[#F59E0B] px-4 py-2.5 text-sm font-semibold text-[#09090B] transition-colors hover:bg-[#D97706] disabled:opacity-60 disabled:cursor-not-allowed cursor-pointer ${className}`}
      >
        {loading ? (
          <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
        ) : (
          <svg
            viewBox="0 0 24 24"
            className="h-4 w-4 fill-current shrink-0"
            aria-hidden="true"
          >
            <path d="M12 .297c-6.63 0-12 5.373-12 12 0 5.303 3.438 9.8 8.205 11.385.6.113.82-.258.82-.577 0-.285-.01-1.04-.015-2.04-3.338.724-4.042-1.61-4.042-1.61C4.422 18.07 3.633 17.7 3.633 17.7c-1.087-.744.084-.729.084-.729 1.205.084 1.838 1.236 1.838 1.236 1.07 1.835 2.809 1.305 3.495.998.108-.776.417-1.305.76-1.605-2.665-.3-5.466-1.332-5.466-5.93 0-1.31.465-2.38 1.235-3.22-.135-.303-.54-1.523.105-3.176 0 0 1.005-.322 3.3 1.23.96-.267 1.98-.399 3-.405 1.02.006 2.04.138 3 .405 2.28-1.552 3.285-1.23 3.285-1.23.645 1.653.24 2.873.12 3.176.765.84 1.23 1.91 1.23 3.22 0 4.61-2.805 5.625-5.475 5.92.42.36.81 1.096.81 2.22 0 1.606-.015 2.896-.015 3.286 0 .315.21.69.825.57C20.565 22.092 24 17.592 24 12.297c0-6.627-5.373-12-12-12" />
          </svg>
        )}
        <span>{loading ? "Redirecting to GitHub..." : label}</span>
      </button>
      {localError && !onErrorMessage && (
        <p className="mt-2 text-xs text-[#EF4444]" role="alert">
          {localError}
        </p>
      )}
    </div>
  );
}
