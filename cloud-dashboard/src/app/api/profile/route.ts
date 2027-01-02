import { NextResponse, type NextRequest } from "next/server";
import { isAdminUser } from "@/lib/admin";
import { assertSameOrigin } from "@/lib/csrf";
import { requireApiAuth, WORKSPACE_ID_RE } from "@/lib/supabase/server";
import type { Profile, ThemePreference } from "@/lib/types";

const ALLOWED_THEMES = new Set<ThemePreference>(["dark", "light", "system"]);
const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
const FORBIDDEN_FIELDS = ["tier", "max_docs", "max_collections", "max_qps", "id", "created_at"];

export async function GET() {
  const gate = await requireApiAuth();
  if (!gate.ok) {
    return gate.response;
  }
  const { auth } = gate;

  const { supabase, user, profile } = auth;
  const { count } = await supabase
    .from("api_keys")
    .select("id", { count: "exact", head: true })
    .eq("user_id", user.id);

  return NextResponse.json(
    {
      profile,
      has_api_keys: (count ?? 0) > 0,
      can_edit_github_username: isAdminUser(user),
    },
    { status: 200 },
  );
}

export async function PATCH(request: NextRequest) {
  const csrfErr = assertSameOrigin(request);
  if (csrfErr) {
    return csrfErr;
  }
  const gate = await requireApiAuth();
  if (!gate.ok) {
    return gate.response;
  }
  const { auth } = gate;

  let rawBody: Record<string, unknown>;
  try {
    rawBody = (await request.json()) as Record<string, unknown>;
  } catch {
    return NextResponse.json({ error: "Invalid JSON payload." }, { status: 400 });
  }

  for (const field of FORBIDDEN_FIELDS) {
    if (field in rawBody) {
      return NextResponse.json(
        { error: `Forbidden: '${field}' cannot be modified via profile settings.` },
        { status: 403 },
      );
    }
  }

  const { supabase, user, profile } = auth;
  const updates: Record<string, unknown> = {};

  if ("first_name" in rawBody) {
    const val = typeof rawBody.first_name === "string" ? rawBody.first_name.trim() : "";
    if (val.length > 64) {
      return NextResponse.json({ error: "First name must be at most 64 characters." }, { status: 400 });
    }
    updates.first_name = val || null;
  }

  if ("last_name" in rawBody) {
    const val = typeof rawBody.last_name === "string" ? rawBody.last_name.trim() : "";
    if (val.length > 64) {
      return NextResponse.json({ error: "Last name must be at most 64 characters." }, { status: 400 });
    }
    updates.last_name = val || null;
  }

  if ("github_username" in rawBody) {
    const val = typeof rawBody.github_username === "string" ? rawBody.github_username.trim() : "";
    const normalized = val || null;
    if (val.length > 64) {
      return NextResponse.json({ error: "Username must be at most 64 characters." }, { status: 400 });
    }
    if (normalized !== (profile.github_username ?? null)) {
      if (!isAdminUser(user)) {
        return NextResponse.json(
          { error: "Forbidden: github_username is managed by your identity provider." },
          { status: 403 },
        );
      }
      updates.github_username = normalized;
    }
  }

  if ("workspace_name" in rawBody) {
    const val = typeof rawBody.workspace_name === "string" ? rawBody.workspace_name.trim() : "";
    if (!val || val.length > 64) {
      return NextResponse.json(
        { error: "Workspace name is required (max 64 characters)." },
        { status: 400 },
      );
    }
    updates.workspace_name = val;
  }

  if ("use_case" in rawBody) {
    const val = typeof rawBody.use_case === "string" ? rawBody.use_case.trim() : "";
    if (val.length > 64) {
      return NextResponse.json({ error: "Use case must be at most 64 characters." }, { status: 400 });
    }
    updates.use_case = val || null;
  }

  if ("secondary_email" in rawBody) {
    const val = typeof rawBody.secondary_email === "string" ? rawBody.secondary_email.trim() : "";
    if (val && !EMAIL_RE.test(val)) {
      return NextResponse.json({ error: "Secondary email format is invalid." }, { status: 400 });
    }
    updates.secondary_email = val || null;
  }

  if ("theme_preference" in rawBody) {
    const val = rawBody.theme_preference;
    if (typeof val !== "string" || !ALLOWED_THEMES.has(val as ThemePreference)) {
      return NextResponse.json(
        { error: "theme_preference must be 'dark', 'light', or 'system'." },
        { status: 400 },
      );
    }
    updates.theme_preference = val;
  }

  if ("tenant_namespace" in rawBody) {
    const nextNs =
      typeof rawBody.tenant_namespace === "string"
        ? rawBody.tenant_namespace.trim().toLowerCase()
        : "";
    if (nextNs !== profile.tenant_namespace) {
      if (profile.onboarding_completed) {
        return NextResponse.json(
          { error: "Workspace ID is immutable after onboarding completes." },
          { status: 403 },
        );
      }
      if (!WORKSPACE_ID_RE.test(nextNs)) {
        return NextResponse.json(
          {
            error:
              "Workspace ID must match slug-xxxx format (3-29 lowercase alphanumeric/hyphen chars + -xxxx).",
          },
          { status: 400 },
        );
      }
      const { count } = await supabase
        .from("api_keys")
        .select("id", { count: "exact", head: true })
        .eq("user_id", user.id);
      if ((count ?? 0) > 0) {
        return NextResponse.json(
          { error: "Workspace ID cannot be changed after API keys are created." },
          { status: 409 },
        );
      }
      updates.tenant_namespace = nextNs;
    }
  }

  if ("onboarding_completed" in rawBody) {
    if (typeof rawBody.onboarding_completed !== "boolean") {
      return NextResponse.json(
        { error: "onboarding_completed must be a boolean." },
        { status: 400 },
      );
    }
    if (!rawBody.onboarding_completed && profile.onboarding_completed) {
      return NextResponse.json(
        { error: "Cannot revert completed onboarding state." },
        { status: 400 },
      );
    }
    updates.onboarding_completed = rawBody.onboarding_completed;
  }

  if (Object.keys(updates).length === 0) {
    return NextResponse.json({ profile }, { status: 200 });
  }

  const { data: updated, error } = await supabase
    .from("profiles")
    .update(updates)
    .eq("id", user.id)
    .select("*")
    .single();

  if (error) {
    const status = error.code === "23505" ? 409 : 400;
    const message =
      error.code === "23505"
        ? "That Workspace ID is already taken. Try a different suffix."
        : error.message;
    return NextResponse.json({ error: message }, { status });
  }

  return NextResponse.json({ profile: updated as Profile }, { status: 200 });
}
