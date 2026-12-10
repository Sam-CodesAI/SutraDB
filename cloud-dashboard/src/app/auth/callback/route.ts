import type { EmailOtpType } from "@supabase/supabase-js";
import { NextResponse, type NextRequest } from "next/server";
import { createClient, extractUserSeedProfile } from "@/lib/supabase/server";

function safeRedirectPath(raw: string | null): string {
  if (!raw || !raw.startsWith("/") || raw.startsWith("//") || raw.includes("\\")) {
    return "/dashboard";
  }
  return raw;
}

export async function GET(request: NextRequest) {
  const { searchParams, origin } = new URL(request.url);
  const code = searchParams.get("code");
  const tokenHash = searchParams.get("token_hash");
  const otpType = searchParams.get("type") as EmailOtpType | null;
  const requestedNext = searchParams.get("next");
  const nextPath = safeRedirectPath(requestedNext);

  try {
    const supabase = await createClient();

    if (code) {
      const { error } = await supabase.auth.exchangeCodeForSession(code);
      if (error) {
        return NextResponse.redirect(
          `${origin}/login?error=${encodeURIComponent(error.message)}`,
        );
      }
    } else if (tokenHash && otpType) {
      const { error } = await supabase.auth.verifyOtp({
        token_hash: tokenHash,
        type: otpType,
      });
      if (error) {
        return NextResponse.redirect(
          `${origin}/login?error=${encodeURIComponent(error.message)}`,
        );
      }
    } else {
      return NextResponse.redirect(`${origin}/login?error=missing_oauth_code`);
    }

    const {
      data: { user },
    } = await supabase.auth.getUser();

    if (user) {
      const seed = extractUserSeedProfile(user);
      await supabase.from("profiles").upsert(
        {
          id: user.id,
          github_username: seed.username,
          avatar_url: seed.avatarUrl,
          first_name: seed.firstName,
          last_name: seed.lastName,
          workspace_name: seed.workspaceName,
          tenant_namespace: seed.tenantNamespace,
          onboarding_completed: false,
        },
        { onConflict: "id", ignoreDuplicates: true },
      );

      const { data: aal } = await supabase.auth.mfa.getAuthenticatorAssuranceLevel();
      if (aal?.currentLevel === "aal1" && aal?.nextLevel === "aal2") {
        return NextResponse.redirect(
          `${origin}/mfa-verify?next=${encodeURIComponent(nextPath)}`,
        );
      }

      if (!requestedNext) {
        const { data: profileRow } = await supabase
          .from("profiles")
          .select("onboarding_completed")
          .eq("id", user.id)
          .maybeSingle();

        if (profileRow && profileRow.onboarding_completed === false) {
          return NextResponse.redirect(`${origin}/onboarding`);
        }
      }
    }

    return NextResponse.redirect(`${origin}${nextPath}`);
  } catch (err) {
    const message = err instanceof Error ? err.message : "oauth_callback_failed";
    return NextResponse.redirect(
      `${origin}/login?error=${encodeURIComponent(message)}`,
    );
  }
}
