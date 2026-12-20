/**
 * Validates that a redirect target is a strictly relative same-origin path.
 * Rejects protocol-relative URLs (`//`), backslashes (`\`), and ASCII control characters.
 */
export function safeRedirectPath(raw: string | null | undefined, fallback = "/dashboard"): string {
  if (!raw) return fallback;
  if (!raw.startsWith("/") || raw.startsWith("//") || raw.includes("\\")) {
    return fallback;
  }
  if (/[\x00-\x1f\x7f]/.test(raw)) {
    return fallback;
  }
  return raw;
}

/**
 * Safely decodes a URI component, returning `null` instead of throwing `URIError`.
 */
export function safeDecodeURIComponent(raw: string): string | null {
  try {
    return decodeURIComponent(raw);
  } catch {
    return null;
  }
}

/**
 * Returns true when the user has verified MFA enrolled (`nextLevel === "aal2"`)
 * but the current session has not yet been elevated to `aal2`.
 */
export function isMfaVerificationRequired(
  aal: { currentLevel?: string | null; nextLevel?: string | null } | null | undefined,
): boolean {
  return Boolean(aal && aal.nextLevel === "aal2" && aal.currentLevel !== "aal2");
}
