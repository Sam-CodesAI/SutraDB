import type { Profile } from "@/lib/types";

export function getAdminGithubUsername(): string {
  return process.env.ADMIN_GITHUB_USERNAME?.trim() || "Sam-CodesAI";
}

export function isAdminProfile(profile: Pick<Profile, "github_username">): boolean {
  const expected = getAdminGithubUsername();
  return Boolean(profile.github_username && profile.github_username === expected);
}
