import { NextResponse, type NextRequest } from "next/server";

/**
 * Rejects cross-site browser requests to mutating `/api/*` routes while still
 * allowing same-origin browser requests and non-browser server-to-server calls.
 */
export function assertSameOrigin(request: NextRequest): NextResponse | null {
  const secFetchSite = request.headers.get("sec-fetch-site")?.trim().toLowerCase();
  if (secFetchSite === "cross-site") {
    return NextResponse.json(
      { error: "Forbidden: cross-site request rejected." },
      { status: 403 },
    );
  }

  const originHeader = request.headers.get("origin")?.trim();
  if (!originHeader) {
    return null;
  }

  let originHost: string;
  try {
    originHost = new URL(originHeader).host.toLowerCase();
  } catch {
    return NextResponse.json(
      { error: "Forbidden: invalid Origin header." },
      { status: 403 },
    );
  }

  const forwardedHost = request.headers
    .get("x-forwarded-host")
    ?.split(",")[0]
    ?.trim()
    .toLowerCase();
  const hostHeader = request.headers.get("host")?.trim().toLowerCase();
  const expectedHost = forwardedHost || hostHeader || request.nextUrl.host.toLowerCase();

  if (!expectedHost || originHost !== expectedHost) {
    return NextResponse.json(
      { error: "Forbidden: cross-origin request rejected." },
      { status: 403 },
    );
  }

  return null;
}
