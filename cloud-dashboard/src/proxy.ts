import { createServerClient } from "@supabase/ssr";
import { NextResponse, type NextRequest } from "next/server";
import { isMfaVerificationRequired } from "@/lib/safeRedirect";

const PROTECTED_PREFIXES = ["/dashboard", "/admin", "/onboarding", "/mfa-verify"];
const AUTH_ENTRY_PATHS = new Set(["/login", "/signup", "/verify-email"]);
const PUBLIC_SHORTCIRCUIT_PATHS = new Set(["/", "/docs", "/privacy", "/terms"]);

function isProtectedPath(pathname: string): boolean {
  return PROTECTED_PREFIXES.some(
    (prefix) => pathname === prefix || pathname.startsWith(`${prefix}/`),
  );
}

function hasSupabaseAuthCookie(request: NextRequest): boolean {
  return request.cookies
    .getAll()
    .some((cookie) => cookie.name.startsWith("sb-") && cookie.name.includes("-auth-token"));
}

export async function proxy(request: NextRequest) {
  const { pathname } = request.nextUrl;

  if (pathname.startsWith("/api/") || pathname.startsWith("/auth/")) {
    return NextResponse.next({ request });
  }

  const url = process.env.NEXT_PUBLIC_SUPABASE_URL?.trim();
  const anonKey = process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY?.trim();

  if (!url || !anonKey) {
    return NextResponse.next({ request });
  }

  const hasSessionCookie = hasSupabaseAuthCookie(request);

  if (!hasSessionCookie) {
    if (isProtectedPath(pathname)) {
      const loginUrl = request.nextUrl.clone();
      loginUrl.pathname = "/login";
      loginUrl.searchParams.set("next", pathname);
      return NextResponse.redirect(loginUrl);
    }
    if (PUBLIC_SHORTCIRCUIT_PATHS.has(pathname) || AUTH_ENTRY_PATHS.has(pathname)) {
      return NextResponse.next({ request });
    }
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

  if (!user) {
    if (isProtectedPath(pathname)) {
      const loginUrl = request.nextUrl.clone();
      loginUrl.pathname = "/login";
      loginUrl.searchParams.set("next", pathname);
      return NextResponse.redirect(loginUrl);
    }
    return response;
  }

  const needsProfileCheck = isProtectedPath(pathname) || AUTH_ENTRY_PATHS.has(pathname);

  // Run TOTP AAL2 check and onboarding profile lookup concurrently once user is known
  const [{ data: aal, error: aalError }, profileLookup] = await Promise.all([
    supabase.auth.mfa.getAuthenticatorAssuranceLevel(),
    needsProfileCheck
      ? supabase
          .from("profiles")
          .select("onboarding_completed")
          .eq("id", user.id)
          .maybeSingle()
      : Promise.resolve({ data: null }),
  ]);

  const needsMfa = Boolean(aalError) || isMfaVerificationRequired(aal);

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
  if (needsProfileCheck) {
    const profileRow = profileLookup.data;
    const onboarded =
      typeof profileRow?.onboarding_completed === "boolean"
        ? profileRow.onboarding_completed
        : !profileRow
          ? false
          : true;

    if (!onboarded) {
      if (
        pathname.startsWith("/dashboard") ||
        pathname.startsWith("/admin") ||
        AUTH_ENTRY_PATHS.has(pathname)
      ) {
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
