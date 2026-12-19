import type { User } from "@supabase/supabase-js";
import type { Profile } from "@/lib/types";

export function getAdminGithubUsername(): string {
  return process.env.ADMIN_GITHUB_USERNAME?.trim() || "Sam-CodesAI";
}

/**
 * Verifies the owner using Supabase's immutable GitHub identity / OAuth metadata
 * rather than user-editable `profiles.github_username`.
 */
export function isAdminUser(
  user: Pick<User, "app_metadata" | "user_metadata" | "identities"> | null | undefined,
  profile?: Pick<Profile, "github_username"> | null,
): boolean {
  const expected = getAdminGithubUsername();
  if (!user) return false;

  const githubIdentityMatch = (user.identities ?? []).some((ident) => {
    if (ident.provider !== "github") return false;
    const data = (ident.identity_data ?? {}) as Record<string, unknown>;
    return (
      data.user_name === expected ||
      data.preferred_username === expected
    );
  });
  if (githubIdentityMatch) {
    return true;
  }

  const providers = Array.isArray(user.app_metadata?.providers)
    ? (user.app_metadata.providers as unknown[])
    : [];
  const hasGithubProvider =
    user.app_metadata?.provider === "github" || providers.includes("github");
  const meta = (user.user_metadata ?? {}) as Record<string, unknown>;

  return Boolean(
    hasGithubProvider &&
      (meta.user_name === expected ||
        meta.preferred_username === expected ||
        profile?.github_username === expected),
  );
}

export function isAdminProfile(profile: Pick<Profile, "github_username">): boolean {
  const expected = getAdminGithubUsername();
  return Boolean(profile.github_username && profile.github_username === expected);
}
