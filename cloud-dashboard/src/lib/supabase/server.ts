import { createServerClient } from "@supabase/ssr";
import type { SupabaseClient, User } from "@supabase/supabase-js";
import { cookies } from "next/headers";
import type { Profile } from "@/lib/types";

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

export function deriveTenantNamespace(userId: string): string {
  return `t_${userId.replace(/-/g, "").slice(0, 10)}`;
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
      profile: existingProfile as Profile,
    };
  }

  // Fallback self-heal if trigger ran before schema update or profile row was omitted
  if (!profileError) {
    const meta = (user.user_metadata ?? {}) as Record<string, unknown>;
    const githubUsername =
      (typeof meta.user_name === "string" && meta.user_name) ||
      (typeof meta.preferred_username === "string" && meta.preferred_username) ||
      (typeof meta.name === "string" && meta.name) ||
      (user.email ? user.email.split("@")[0] : null);
    const avatarUrl = typeof meta.avatar_url === "string" ? meta.avatar_url : null;
    const tenantNamespace = deriveTenantNamespace(user.id);

    const { data: insertedProfile } = await supabase
      .from("profiles")
      .upsert(
        {
          id: user.id,
          github_username: githubUsername,
          avatar_url: avatarUrl,
          tenant_namespace: tenantNamespace,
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
