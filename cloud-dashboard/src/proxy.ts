import { createServerClient } from "@supabase/ssr";
import { NextResponse, type NextRequest } from "next/server";

const PROTECTED_PREFIXES = ["/dashboard", "/admin", "/onboarding", "/mfa-verify"];
const AUTH_ENTRY_PATHS = new Set(["/login", "/signup", "/verify-email"]);

function isProtectedPath(pathname: string): boolean {
  return PROTECTED_PREFIXES.some(
    (prefix) => pathname === prefix || pathname.startsWith(`${prefix}/`),
  );
}

export async function proxy(request: NextRequest) {
  const url = process.env.NEXT_PUBLIC_SUPABASE_URL?.trim();
  const anonKey = process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY?.trim();

  if (!url || !anonKey) {
    return NextResponse.next({ request });
  }

  let response = NextResponse.next({ request });

  const supabase = createServerClient(url, anonKey, {
    cookies: {
      getAll() {
        return request.cookies.getAll();
      },
      setAll(cookiesToSet) {
        cookiesToSet.forEach(({ name, value }) => request.cookies.set(name, value));
        response = NextResponse.next({ request });
        cookiesToSet.forEach(({ name, value, options }) =>
          response.cookies.set(name, value, options),
        );
      },
    },
  });

  const {
    data: { user },
  } = await supabase.auth.getUser();

  const { pathname } = request.nextUrl;

  if (pathname.startsWith("/api/") || pathname.startsWith("/auth/")) {
    return response;
  }

  if (!user) {
    if (isProtectedPath(pathname)) {
      const loginUrl = request.nextUrl.clone();
      loginUrl.pathname = "/login";
      loginUrl.searchParams.set("next", pathname);
      return NextResponse.redirect(loginUrl);
    }
    return response;
  }

  // Enforce TOTP AAL2 when enrolled before entering workspace/onboarding
  const { data: aal } = await supabase.auth.mfa.getAuthenticatorAssuranceLevel();
  const needsMfa = aal?.currentLevel === "aal1" && aal?.nextLevel === "aal2";

  if (needsMfa) {
    if (pathname !== "/mfa-verify") {
      const mfaUrl = request.nextUrl.clone();
      mfaUrl.pathname = "/mfa-verify";
      if (pathname.startsWith("/dashboard") || pathname.startsWith("/admin")) {
        mfaUrl.searchParams.set("next", pathname);
      } else {
        mfaUrl.searchParams.delete("next");
      }
      return NextResponse.redirect(mfaUrl);
    }
    return response;
  }

  if (pathname === "/mfa-verify") {
    const dashUrl = request.nextUrl.clone();
    dashUrl.pathname = "/dashboard";
    dashUrl.searchParams.delete("next");
    return NextResponse.redirect(dashUrl);
  }

  // Enforce onboarding completion for new users on /dashboard* and /admin*
  if (
    isProtectedPath(pathname) ||
    AUTH_ENTRY_PATHS.has(pathname)
  ) {
    const { data: profileRow } = await supabase
      .from("profiles")
      .select("onboarding_completed")
      .eq("id", user.id)
      .maybeSingle();

    const onboarded =
      typeof profileRow?.onboarding_completed === "boolean"
        ? profileRow.onboarding_completed
        : !profileRow
          ? false
          : true;

    if (!onboarded) {
      if (pathname.startsWith("/dashboard") || pathname.startsWith("/admin") || AUTH_ENTRY_PATHS.has(pathname)) {
        const onboardUrl = request.nextUrl.clone();
        onboardUrl.pathname = "/onboarding";
        onboardUrl.searchParams.delete("next");
        return NextResponse.redirect(onboardUrl);
      }
    } else if (pathname === "/onboarding" || AUTH_ENTRY_PATHS.has(pathname)) {
      const dashUrl = request.nextUrl.clone();
      dashUrl.pathname = "/dashboard";
      dashUrl.searchParams.delete("next");
      return NextResponse.redirect(dashUrl);
    }
  }

  return response;
}

export const config = {
  matcher: [
    "/((?!_next/static|_next/image|favicon.ico|.*\\.(?:svg|png|jpg|jpeg|gif|webp)$).*)",
  ],
};
