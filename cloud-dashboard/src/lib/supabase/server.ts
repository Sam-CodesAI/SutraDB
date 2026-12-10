import { createServerClient } from "@supabase/ssr";
import type { SupabaseClient, User } from "@supabase/supabase-js";
import { cookies } from "next/headers";
import type { Profile } from "@/lib/types";

export const WORKSPACE_ID_RE = /^[a-z0-9][a-z0-9-]{2,28}-[a-z0-9]{4}$/;

export function getSupabasePublicConfig(): { url: string; anonKey: string } | null {
  const url = process.env.NEXT_PUBLIC_SUPABASE_URL?.trim();
  const anonKey = process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY?.trim();
  if (!url || !anonKey) {
    return null;
  }
  return { url, anonKey };
}

export async function createClient(): Promise<SupabaseClient> {
  const config = getSupabasePublicConfig();
  if (!config) {
    throw new Error(
      "Missing NEXT_PUBLIC_SUPABASE_URL or NEXT_PUBLIC_SUPABASE_ANON_KEY environment variables.",
    );
  }

  const cookieStore = await cookies();

  return createServerClient(config.url, config.anonKey, {
    cookies: {
      getAll() {
        return cookieStore.getAll();
      },
      setAll(cookiesToSet) {
        try {
          cookiesToSet.forEach(({ name, value, options }) =>
            cookieStore.set(name, value, options),
          );
        } catch {
          // Called from a Server Component where mutating response cookies is a no-op;
          // src/proxy.ts handles session cookie writes during page navigation.
        }
      },
    },
  });
}

export interface AuthProfileResult {
  supabase: SupabaseClient;
  user: User;
  profile: Profile;
}

export function deriveSlugNamespace(seed: string | null | undefined, userId: string): string {
  const rawSlug = (seed || "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 24)
    .replace(/-+$/g, "");
  const cleanSlug = rawSlug.length >= 3 ? rawSlug : `${rawSlug || "ws"}000`.slice(0, 3);
  const suffix = userId.replace(/-/g, "").toLowerCase().slice(0, 4) || "0000";
  return `${cleanSlug}-${suffix}`;
}

export function extractUserSeedProfile(user: User): {
  username: string | null;
  firstName: string | null;
  lastName: string | null;
  avatarUrl: string | null;
  workspaceName: string;
  tenantNamespace: string;
} {
  const meta = (user.user_metadata ?? {}) as Record<string, unknown>;
  const username =
    (typeof meta.user_name === "string" && meta.user_name) ||
    (typeof meta.preferred_username === "string" && meta.preferred_username) ||
    (typeof meta.name === "string" && meta.name) ||
    (user.email ? user.email.split("@")[0] : null);

  const fullNameRaw =
    (typeof meta.full_name === "string" && meta.full_name.trim()) ||
    (typeof meta.name === "string" && meta.name.trim()) ||
    "";
  const parts = fullNameRaw ? fullNameRaw.split(/\s+/) : [];
  const firstName = parts[0] || null;
  const lastName = parts.length > 1 ? parts.slice(1).join(" ") : null;

  const avatarUrl =
    (typeof meta.avatar_url === "string" && meta.avatar_url) ||
    (typeof meta.picture === "string" && meta.picture) ||
    null;

  const tenantNamespace = deriveSlugNamespace(username, user.id);
  const workspaceName = username ? `${username}'s Workspace` : "Personal Workspace";

  return {
    username,
    firstName,
    lastName,
    avatarUrl,
    workspaceName,
    tenantNamespace,
  };
}

export async function getAuthenticatedProfile(): Promise<AuthProfileResult | null> {
  const config = getSupabasePublicConfig();
  if (!config) {
    return null;
  }

  const supabase = await createClient();
  const {
    data: { user },
    error: authError,
  } = await supabase.auth.getUser();

  if (authError || !user) {
    return null;
  }

  const { data: existingProfile, error: profileError } = await supabase
    .from("profiles")
    .select("*")
    .eq("id", user.id)
    .maybeSingle();

  if (existingProfile) {
    return {
      supabase,
      user,
      profile: {
        ...(existingProfile as Profile),
        theme_preference:
          (existingProfile as Partial<Profile>).theme_preference || "dark",
        onboarding_completed:
          typeof (existingProfile as Partial<Profile>).onboarding_completed === "boolean"
            ? Boolean((existingProfile as Partial<Profile>).onboarding_completed)
            : true,
      },
    };
  }

  // Fallback self-heal if trigger ran before schema update or profile row was omitted
  if (!profileError) {
    const seed = extractUserSeedProfile(user);

    const { data: insertedProfile } = await supabase
      .from("profiles")
      .upsert(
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
        { onConflict: "id" },
      )
      .select("*")
      .single();

    if (insertedProfile) {
      return {
        supabase,
        user,
        profile: insertedProfile as Profile,
      };
    }
  }

  return null;
}
