import type { User } from "@supabase/supabase-js";

export function getAdminGithubUsername(): string {
  return process.env.ADMIN_GITHUB_USERNAME?.trim() || "Sam-CodesAI";
}

/**
 * Verifies the owner using Supabase's immutable GitHub OAuth identity record
 * rather than user-mutable `user_metadata` or `profiles.github_username`.
 */
export function isAdminUser(
  user: Pick<User, "identities"> | null | undefined,
): boolean {
  const expected = getAdminGithubUsername().toLowerCase();
  if (!user) return false;

  return (user.identities ?? []).some((ident) => {
    if (ident.provider !== "github") return false;
    const data = (ident.identity_data ?? {}) as Record<string, unknown>;
    const userName = typeof data.user_name === "string" ? data.user_name.toLowerCase() : "";
    const preferred =
      typeof data.preferred_username === "string" ? data.preferred_username.toLowerCase() : "";
    return userName === expected || preferred === expected;
  });
}
