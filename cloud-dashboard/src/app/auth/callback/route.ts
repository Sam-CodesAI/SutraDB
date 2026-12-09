import { NextResponse, type NextRequest } from "next/server";
import { createClient, deriveTenantNamespace } from "@/lib/supabase/server";

function safeRedirectPath(raw: string | null): string {
  if (!raw || !raw.startsWith("/") || raw.startsWith("//") || raw.includes("\\")) {
    return "/dashboard";
  }
  return raw;
}

export async function GET(request: NextRequest) {
  const { searchParams, origin } = new URL(request.url);
  const code = searchParams.get("code");
  const nextPath = safeRedirectPath(searchParams.get("next"));

  if (!code) {
    return NextResponse.redirect(`${origin}/login?error=missing_oauth_code`);
  }

  try {
    const supabase = await createClient();
    const { error } = await supabase.auth.exchangeCodeForSession(code);

    if (error) {
      return NextResponse.redirect(
        `${origin}/login?error=${encodeURIComponent(error.message)}`,
      );
    }

    const {
      data: { user },
    } = await supabase.auth.getUser();

    if (user) {
      const meta = (user.user_metadata ?? {}) as Record<string, unknown>;
      const githubUsername =
        (typeof meta.user_name === "string" && meta.user_name) ||
        (typeof meta.preferred_username === "string" && meta.preferred_username) ||
        (typeof meta.name === "string" && meta.name) ||
        (user.email ? user.email.split("@")[0] : null);
      const avatarUrl = typeof meta.avatar_url === "string" ? meta.avatar_url : null;

      await supabase.from("profiles").upsert(
        {
          id: user.id,
          github_username: githubUsername,
          avatar_url: avatarUrl,
          tenant_namespace: deriveTenantNamespace(user.id),
        },
        { onConflict: "id", ignoreDuplicates: true },
      );
    }

    return NextResponse.redirect(`${origin}${nextPath}`);
  } catch (err) {
    const message = err instanceof Error ? err.message : "oauth_callback_failed";
    return NextResponse.redirect(
      `${origin}/login?error=${encodeURIComponent(message)}`,
    );
  }
}
