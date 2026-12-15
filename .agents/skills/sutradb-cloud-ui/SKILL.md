---
name: sutradb-cloud-ui
description: >-
  Use when building or modifying pages, API route handlers, Supabase schemas/RLS,
  auth/MFA flows, or styling inside cloud-dashboard/ (Next.js 16 App Router, Tailwind v4,
  Supabase SSR, Dark Obsidian + Saffron Amber theme).
---

# SutraDB Cloud Control Plane & UI

Engineering standards for `cloud-dashboard/` (`Next.js 16.5.1`, `React 19.3.1`, Tailwind CSS v4, `@supabase/ssr`, `pnpm@12.3.4`).

## Environment & Security Boundaries (`cloud-dashboard/.env.example`, `src/lib/sutradb.ts`)
- **Server-only env vars** (never expose to browser or client bundles):
  - `SUTRADB_ADMIN_URL` (upstream engine base URL, default `http://127.0.0.1:8765`)
  - `SUTRADB_ADMIN_KEY` (cluster-admin secret)
  - `ADMIN_GITHUB_USERNAME` (owner console allowlist, default `Sam-CodesAI` in `src/lib/admin.ts`)
- **Browser-safe env vars**:
  - `NEXT_PUBLIC_SUPABASE_URL`
  - `NEXT_PUBLIC_SUPABASE_ANON_KEY`
  - `NEXT_PUBLIC_SUTRADB_PUBLIC_URL`
- Upstream fetch helper (`fetchSutraJson` in `src/lib/sutradb.ts`):
  - Trims token, rejects CR/LF characters, applies `10_000 ms` `AbortController` timeout.
  - Sends **only** `Authorization: Bearer <token>` (never send duplicate `X-API-Key`).
  - Validates tenant collection suffixes via `resolveTenantCollection(tenantNamespace, input)` (`^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$`, max 128 chars, blocks `/`, `\`, `..`).

## Next.js App Routes & Server Proxy Map (`cloud-dashboard/src/app/`)
| Route Handler | Responsibility | Guardrails |
| :--- | :--- | :--- |
| `/api/usage` | Tenant quotas + R2 sync status | Extracts matching `tenant_namespace` from `/admin/usage` |
| `/api/keys`, `/api/keys/[id]` | List, mint, revoke user keys | Hobby max `2` active keys; forwards quotas + `<ns>_` prefix |
| `/api/collections`, `/api/collections/[name]` | Tenant collection CRUD + details | Forces `resolveTenantCollection(ns, input)` |
| `/api/query-lab`, `/api/query-lab/seed` | Server-side query + 5-doc sample seed | Holds pasted `sk_sutra_*` key in React state only |
| `/api/profile`, `/api/upgrade` | Profile edits & Pro upgrade inquiries | Authenticated `auth.uid()` session only |
| `/api/admin/overview` | Owner telemetry & upgrade queue | Enforces `isAdminProfile(profile)` (`403` otherwise) |

- Every API handler MUST call `getAuthenticatedProfile()` (`@/lib/supabase/server`) and return `401` if unauthenticated.
- Key minting (`src/app/api/keys/route.ts`) accepts `role` in `'read' | 'admin'`, sends `tenant_namespace`, `prefixes: [`${tenant_namespace}_`]`, `max_qps`, `max_docs`, `max_collections`, persists only `sutra_key_id`, `key_prefix`, `name`, `role` in Supabase, and returns raw `api_key` once.
- App page map:
  - Public: `/` (hero, benchmarks, 3 tiers, FAQ), `/login`, `/signup`, `/verify-email`, `/mfa-verify`, `/docs`, `/privacy`, `/terms`
  - Auth / Onboarding: `/auth/callback`, `/onboarding`
  - Authenticated Console: `/dashboard`, `/dashboard/{collections,playground,keys,integrations,account,settings,upgrade}`, plus owner-only `/admin`

## Supabase Schema, Triggers & RLS (`cloud-dashboard/supabase/schema.sql`)
- Tables (RLS enabled on all three): `public.profiles`, `public.api_keys`, `public.upgrade_requests`.
- `on_auth_user_created` (`handle_new_user()`):
  - Generates `slug-xxxx` via `generate_workspace_slug()`, sets `onboarding_completed = false`.
  - Sets Hobby defaults: `max_docs = 50000`, `max_collections = 3`, `max_qps = 10`, `theme_preference = 'dark'`.
- `guard_profile_update()` (`BEFORE UPDATE`):
  - Blocks user-session edits to `tier`, `max_docs`, `max_collections`, and `max_qps`.
  - Locks `tenant_namespace` immutably once `onboarding_completed = true` or any `api_keys` row exists (`slug-xxxx` regex verified before lock).
- RLS policies scope reads/writes strictly to `auth.uid()` (+ owner `select` on `upgrade_requests` for `github_username = 'Sam-CodesAI'`).
- `src/proxy.ts` enforces AAL2 TOTP checks (`/mfa-verify`) and first-time `/onboarding` completion.

## Design System & UI Craft (`src/app/globals.css`, `src/components/`)
- **Dark Obsidian** (`:root`, `html.dark`): canvas `#09090B`, surface `#111114`, hover `#18181C`, hairline `#27272A`, text `#FAFAFA` / `#A1A1AA`, Saffron Amber CTA `#F59E0B` (`#D97706` hover).
- **Semantic Status**: `#22C55E` strictly for live healthy / R2-synced badges; `#EF4444` strictly for destructive revoke actions and quota alerts; **Crisp Light** via `html.light`.
- **Typography**: `Inter` UI + `JetBrains Mono` (`tabular-nums`) for counts, latencies, `Workspace ID`s, prefixes, API keys, and code blocks.
- Label tenant identifiers cleanly as `Workspace ID` in UI; avoid raw `NAMESPACE` jargon.
- Add `whitespace-nowrap shrink-0` on header action buttons/quota badges and `overflow-x-auto max-w-full` on `/docs` code cards.
- Protect destructive actions with 2-step confirmation or 5s Undo toasts (`ToastProvider.tsx`); ensure `CommandPalette.tsx` closes on `Escape`, clicking `ESC`, and backdrop click.
- **Query Lab & Onboarding**:
  - `QueryLabClient.tsx` submits to `/api/query-lab` with `time_decay` (`field`, `scale_seconds`, `curve`, `weight`) and toggles `Cards | Raw JSON` showing `latency_micros` and `X-Request-Id`.
  - `/api/query-lab/seed` creates `${tenant_namespace}_${suffix}` (`dim=128`, `cosine`, `enable_wal=true`) and inserts 5 dated sample docs.
  - `OnboardingWizard` transitions `onboarding_completed = true` only after step completion or explicit skip.

## Anti-Rationalization & Verification Gate
| Excuse | Required Reality |
| :--- | :--- |
| "Call `sutradb.onrender.com` directly from browser." | CORS and admin secrets require routing through `src/app/api/*` server handlers. |
| "Cache the minted `sk_sutra_*` in `localStorage`." | Raw secrets must stay ephemeral in React state for Query Lab and never persist. |
| "TypeScript looks fine without `next typegen`." | Always run full typegen, typecheck, lint, and Next build together before commit. |

```bash
cd cloud-dashboard && pnpm exec next typegen && pnpm exec tsc --noEmit && pnpm run lint && npm run build
```

## Never Do
- **Never** prefix `SUTRADB_ADMIN_KEY` or Supabase service-role keys with `NEXT_PUBLIC_`.
- **Never** store raw `sk_sutra_...` API keys in Supabase tables, cookies, URL params, or `localStorage`.
- **Never** send duplicate `Authorization` and `X-API-Key` headers upstream.
- **Never** weaken `guard_profile_update()` or RLS policies in `schema.sql`.
