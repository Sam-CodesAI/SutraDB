import { NextResponse, type NextRequest } from "next/server";
import { assertSameOrigin } from "@/lib/csrf";
import { requireApiAuth } from "@/lib/supabase/server";
import type { UpgradeRequestRow } from "@/lib/types";

export async function GET() {
  const gate = await requireApiAuth();
  if (!gate.ok) {
    return gate.response;
  }
  const { auth } = gate;

  const { supabase, user } = auth;
  const { data, error } = await supabase
    .from("upgrade_requests")
    .select("*")
    .eq("user_id", user.id)
    .order("created_at", { ascending: false })
    .limit(5);

  if (error) {
    return NextResponse.json({ error: error.message }, { status: 500 });
  }

  return NextResponse.json(
    { requests: (data ?? []) as UpgradeRequestRow[] },
    { status: 200 },
  );
}

export async function POST(request: NextRequest) {
  const csrfErr = assertSameOrigin(request);
  if (csrfErr) {
    return csrfErr;
  }
  const gate = await requireApiAuth();
  if (!gate.ok) {
    return gate.response;
  }
  const { auth } = gate;

  const { supabase, user } = auth;

  let body: { use_case?: unknown; target_tier?: unknown } = {};
  try {
    body = (await request.json()) as { use_case?: unknown; target_tier?: unknown };
  } catch {
    return NextResponse.json({ error: "Invalid JSON request body." }, { status: 400 });
  }

  const useCase = typeof body.use_case === "string" ? body.use_case.trim() : "";
  if (useCase.length < 10) {
    return NextResponse.json(
      { error: "Please describe your use case (at least 10 characters)." },
      { status: 400 },
    );
  }
  if (useCase.length > 2000) {
    return NextResponse.json(
      { error: "Use case description must be at most 2000 characters." },
      { status: 400 },
    );
  }

  const { data, error } = await supabase
    .from("upgrade_requests")
    .insert({
      user_id: user.id,
      target_tier: "pro",
      use_case: useCase,
    })
    .select("*")
    .single();

  if (error || !data) {
    return NextResponse.json(
      { error: error?.message || "Failed to submit Pro access request." },
      { status: 500 },
    );
  }

  return NextResponse.json({ request: data as UpgradeRequestRow }, { status: 201 });
}
