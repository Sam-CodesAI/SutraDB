# SutraDB Cloud — Dark Product Redesign Specification

**Status:** Implementation-ready design and engineering brief  
**Target:** `cloud-dashboard/`  
**Branch:** `redesign/sutracloud-dark-overhaul`  
**Product scope:** Public marketing site, developer documentation, authentication, onboarding, authenticated Cloud console, account/workspace settings, and admin surfaces.  
**Visual direction:** Dark-first, premium infrastructure UI.  
**Non-negotiable:** Preserve existing product behavior, routes, API contracts, authorization, database logic, and billing semantics. This specification is a presentation-layer redesign, not a backend rewrite.

---

## 1. Product experience

SutraDB Cloud should feel like a serious developer infrastructure product: precise, calm, fast, and technically credible. The experience must explain the value before exposing implementation details, then let developers verify the product with real code, reproducible measurements, and a working playground.

### Positioning

**Primary line:** Persistent memory and hybrid retrieval for AI applications.

**Supporting line:** One Rust-powered engine for vector search, BM25, metadata filtering, time-aware ranking, and durable agent memory — locally or through SutraDB Cloud.

Avoid leading with a single benchmark multiplier. Performance numbers are proof, not the entire product identity.

### Experience principles

1. **Show the product, not just claims.** Use authentic console UI, query flows, code examples, and architecture diagrams.
2. **Progressive disclosure.** Lead with outcomes; expose advanced query controls and storage internals deeper in the page.
3. **One coherent system.** Marketing, docs, onboarding, auth, and console share tokens, components, navigation language, and interaction rules.
4. **Developer-first conversion.** Optimize for the first successful collection, insert, and query—not a click on a pricing CTA.
5. **Trust through precision.** Every benchmark, availability indicator, security statement, and pricing limit must map to a real source of truth.
6. **Mobile is a first-class layout.** No desktop-only navigation, horizontally overflowing cards, or unreadably small technical text.

---

## 2. Visual system

### Color tokens

Use CSS variables in `src/app/globals.css`; do not scatter new raw hex values across page components.

| Token | Value | Use |
|---|---|---|
| `--canvas` | `#07090D` | App/page background |
| `--canvas-raised` | `#0B0F16` | Hero and elevated page regions |
| `--surface-1` | `#101722` | Main cards and panels |
| `--surface-2` | `#151F2D` | Hover, selected and nested surfaces |
| `--surface-3` | `#1B2838` | Popovers and elevated menus |
| `--line` | `rgba(163,184,207,.13)` | Default borders |
| `--line-strong` | `rgba(163,184,207,.23)` | Emphasized borders |
| `--text` | `#F3F7FC` | Primary text |
| `--text-secondary` | `#A7B4C5` | Body copy |
| `--text-tertiary` | `#718096` | Hints, labels, metadata |
| `--brand` | `#64D8E8` | Primary brand accent |
| `--brand-strong` | `#29B9D0` | Hover/active accent |
| `--violet` | `#9A8CFF` | Secondary AI/semantic accent |
| `--amber` | `#F2B766` | Attention, benchmark highlights |
| `--success` | `#42D69A` | Healthy/success |
| `--warning` | `#F4C66A` | Warning/degraded |
| `--danger` | `#FF7185` | Error/destructive |

Use cyan as the dominant interactive accent, violet sparingly for semantic/AI concepts, and amber for important benchmark or caution callouts. Do not use a rainbow-gradient treatment on every card. Glow effects should be subtle and localized.

### Typography

- UI and marketing: Inter (already installed through `next/font`).
- Code, IDs, metrics, timestamps: JetBrains Mono.
- Marketing H1: clamp 2.8rem–5.4rem, tight line-height (1.0–1.08), max width around 12–14 words per line.
- Section H2: clamp 1.9rem–3rem.
- Console page title: 1.5rem–2rem.
- Body: 14–16px; dense metadata may use 12px but never as the only explanation.
- Use tabular numerals for metrics and quotas.

### Shape, spacing, depth

- Marketing content max width: 1200–1280px.
- Console content max width: 1440px; responsive side gutters 24px desktop / 16px mobile.
- Spacing scale: 4, 8, 12, 16, 24, 32, 48, 64, 88, 112px.
- Cards: 14–18px radius; inputs/buttons: 9–11px radius; pills: full radius.
- Borders first, shadows second. Use a soft ambient shadow only for overlays and hero product preview.
- Avoid excessive nested card-within-card layouts.

### Motion

- 160–220ms for hover/focus and small state transitions.
- 240–360ms for menus, drawers, and tab panels.
- Hero ambient background may drift slowly; do not animate core text or continuously pulse every badge.
- Respect `prefers-reduced-motion`; every animation must have a static fallback.
- Loading states use skeletons with restrained shimmer; no blocking intro animation.

### Iconography

Continue using `lucide-react`. Use consistent 16px icons in controls and 18–20px icons in navigation. Icons must always have an accessible label when no visible text accompanies them.

---

## 3. Information architecture and route inventory

Do not rename or remove current routes. Redesign their presentation in place.

### Public site

- `/` — marketing homepage
- `/docs` — developer documentation
- `/privacy` — privacy policy
- `/terms` — terms of service

### Authentication and account entry

- `/login`
- `/signup`
- `/verify-email`
- `/mfa-verify`
- `/auth/callback` (behavior only; keep callback semantics and safe redirect handling)

### Onboarding

- `/onboarding`

### Authenticated Cloud console

- `/dashboard` — overview
- `/dashboard/collections`
- `/dashboard/collections/[name]`
- `/dashboard/playground` — Query Lab
- `/dashboard/keys`
- `/dashboard/integrations`
- `/dashboard/settings` — workspace settings
- `/dashboard/account`
- `/dashboard/upgrade`

### Admin

- `/admin` — preserve current owner/admin-only visibility and access checks.

### API

All `/api/**` handlers, Supabase interactions, server actions, auth callbacks, database schema, storage behavior, quotas, and engine integrations are out of scope for visual changes. Do not move API routes or alter request/response shapes as part of this redesign.

---

## 4. Public marketing website

### Navigation

Create a responsive marketing header with:
- Left: SutraDB mark + wordmark.
- Center/desktop: Product, Architecture, Benchmarks, Docs, Pricing.
- Right: Playground (secondary), Sign in (quiet), Start free (primary).
- Mobile: wordmark + menu trigger. Open a full-height or anchored accessible drawer with all navigation and CTA links.
- Sticky header uses translucent dark surface and blur, with a visible border. Do not compress desktop nav into tiny text on mobile.

### Hero

Two-column desktop / stacked mobile.

**Eyebrow:** Rust-powered retrieval infrastructure  
**Headline:** “Give your AI apps memory that actually lasts.”  
**Subhead:** “Hybrid vector + BM25 retrieval, time-aware ranking, and durable agent memory—one engine, from local development to managed cloud.”  
**Primary CTA:** Start free  
**Secondary CTA:** Explore live playground

Below CTA show concise proof points: Open source, Local-first, MCP-ready, managed cloud. Keep version and registry badges secondary.

Right-side product visual:
- A high-fidelity console preview, not a giant raw JSON block.
- Show a query input, hybrid retrieval mode, latency result, ranked records, and a small retrieval pipeline.
- Use realistic illustrative sample data clearly marked as demo data.
- The preview can be static or interactive; it must not pretend to call production APIs unless it really does.
- Keep a compact copyable quickstart below the hero or in a tabbed panel.

### Homepage section order

1. Hero + console preview.
2. Trust strip (open-source repo, package registries, MCP ecosystem; only verified badges).
3. “One engine, three ways to build” — Core / Cloud / MCP.
4. Interactive retrieval explainer: dense + lexical → fusion → time decay → ranked results.
5. Benchmark section with reproducibility context.
6. Architecture section: isolation/auth, filtering/indexes, ranking, persistence/backup.
7. Developer workflow: install → create collection → upsert → query.
8. Integrations / SDKs: Python, Node.js, Rust, MCP, REST; only supported integrations.
9. Pricing.
10. FAQ.
11. Final CTA and structured footer.

### Benchmarks

- Keep all current benchmark values sourced from the existing reproducible results file. Do not silently edit values or make claims stronger than the source.
- Each comparison must state workload, dataset size/dimensions, metric (P50/P99), recall, runtime mode, and whether network/client-server overhead is included.
- Visually distinguish same-process embedded tests from client-server comparisons.
- Link directly to the reproducible results and scripts.
- Use a horizontal bar chart only when scales are comparable; add exact numeric labels so the chart is not the sole source.
- Avoid implying a universal speed ratio from a single workload.
- Include a concise methodology disclosure and “How to reproduce” link.

### Architecture

Use a visual four-stage flow:
1. Authenticate + isolate tenant.
2. Filter and retrieve (metadata/TTL + vector + BM25).
3. Fuse and rank (RRF + optional time decay).
4. Persist and recover (LSM/WAL + object storage, where configured).

Under the diagram, provide expandable technical details. Keep architecture terms accurate to the implementation and avoid implying that a cloud provider feature exists if it is not configured.

### Pricing

Keep existing plan names and amounts unless product/business decisions explicitly change them:
- Hobby — $0 / forever
- Pro — $19 / month
- Scale — $79 / month

Retain current quotas and feature descriptions as the source of truth. Improve scannability with:
- One emphasized recommended plan.
- A short “best for” statement.
- Grouped limits: documents, collections, throughput, durability/support.
- Clear billing cadence.
- FAQ links for quota and backup details.

CTA destinations must be corrected only after confirming the intended flow:
- Hobby → account creation/login with safe next destination.
- Pro → authenticated upgrade/request flow (not merely a generic login if an upgrade request route exists).
- Scale → a real contact/request path or a clearly labeled email/contact destination.
Do not invent billing APIs, Stripe flows, or sales inboxes. If no implementation exists, keep the current safe route and record the gap for a product decision.

### Footer

Group links into Product, Developers, Company/Legal. Include GitHub, docs, package registries, playground, privacy, and terms. Keep external links clearly marked.

---

## 5. Auth and onboarding

### Auth visual shell

- Centered, responsive two-panel composition: brand/benefit panel on wide screens and focused form panel; single-column on mobile.
- Keep the existing GitHub and Google OAuth handlers, email/password flow, email confirmation, password reset, MFA checks, error states, and safe `next` redirect behavior.
- Do not change Supabase auth calls or callback URLs.
- Inputs require visible labels, helper text, password visibility toggle if implemented, validation and clear pending states.
- Error and success feedback must be announced with `role=alert` / `role=status`.
- Never show a fake successful state while the auth request is pending.

### Onboarding wizard

Preserve the current three-step flow, workspace name/slug validation and lock rules, embedding-dimension selection, optional quick setup, API key provisioning, and dashboard completion behavior.

Redesign as:
- Stepper with explicit progress and step names.
- One main decision per step.
- Persistent “you can change this later” or lock explanation only where accurate.
- A review panel showing workspace slug and selected dimension.
- Clear skip/continue actions with no accidental destructive defaults.
- Mobile: single-column form with sticky bottom action row that does not obscure fields.

---

## 6. Authenticated console

### App shell

Desktop:
- Left sidebar: 248px expanded / 76px collapsed.
- Top bar: breadcrumbs, workspace switcher/context, engine and backup status, command search (Cmd/Ctrl+K), account menu.
- Main content: fluid area with max-width and consistent page gutters.
- Sidebar groups: Workspace (Overview, Collections, Query Lab), Developer (API Keys, Integrations, Docs), Settings (Workspace, Account); Admin appears only under the existing authorization condition.

Tablet/mobile:
- Sidebar becomes an accessible slide-over drawer.
- Top bar retains page title and menu button; workspace context can collapse into a compact selector.
- Bottom navigation is optional only for the 3–4 highest-frequency destinations; do not duplicate every sidebar item.
- Ensure all pages work at 360px viewport width and at 200% zoom.

### Overview

Prioritize the developer's next action:
- Greeting + workspace context.
- Engine/backup state with real data and clear unknown/loading/error states.
- Usage cards: documents, collections, QPS/limits, storage/backup only when data exists.
- Quick actions: Create collection, Open Query Lab, Create API key, Read quickstart.
- Recent collections / recent activity only if supported by current API.
- First-run empty state with a 3-step checklist and a copyable code example.
- Do not invent fake activity, fake uptime, or fake usage.

### Collections

- Table/list with collection name, dimensions, document count, status, and actions where supported by current data.
- Search and sorting only if the existing client supports or can safely derive them.
- Empty state explains what a collection is and gives a create action.
- Create/edit/delete dialogs must preserve existing validation and API calls.
- Collection detail page: clear header, collection metadata, document/record view if supported, and actions. Keep destructive actions visually separated and confirmed.

### Query Lab

- Treat this as a core product surface.
- Desktop split: query editor/configuration on left, results/diagnostics on right.
- Mobile stacks editor above results with sticky “Run query” action.
- Provide language/request tabs only for existing supported modes.
- Clearly label dense, lexical, hybrid, filters, ranking, time decay and top-k controls only where supported by the existing query contract.
- Show request duration, result count, score fields and raw response in expandable details.
- Keep existing fetch behavior, validation, error handling, and query payload semantics unchanged.

### API Keys

- Show key name/agent, scope, expiry, creation metadata, and status only when available.
- Mask secrets by default. Show/copy full secret only in the one-time creation flow if that is current behavior.
- Preserve create/revoke/expiry flows and agent scoping.
- Destructive confirmation for revoke; no secret in logs or analytics.

### Integrations

- Cards for supported SDKs, REST, MCP and connection methods.
- Each card contains install command, minimal example, docs link, and copy action.
- Do not label an integration “official” or “verified” unless the repository/source confirms it.
- Cloud endpoint and environment-variable names must match current SDK and MCP contracts.

### Workspace settings

- Organize general, isolation/namespace, usage/quotas, and durability/backup settings only if those settings exist.
- Preserve current save semantics and validation.
- Clearly differentiate workspace slug/namespace from collection name and API key.

### Account

- Profile identity, email/provider, MFA/security, theme preference, and sign-out as currently supported.
- Keep the existing theme preference feature but make dark the default visual experience. Do not remove stored preference or profile sync behavior.
- Keep all security-sensitive actions behind current server-side checks.

### Upgrade

- Show current plan, usage against limits, plan comparison, and upgrade/request controls based on existing implementation.
- Do not imply payment has completed unless the billing system confirms it.

### Admin

- Preserve owner-only visibility and server authorization. Redesign only presentation.
- Admin tools must not become reachable merely because a navigation link is hidden.

---

## 7. Documentation

Keep the current documentation content and technical terminology; redesign the information architecture and presentation without deleting technical coverage.

- Desktop: left navigation rail, central reading column, optional right-side “On this page”.
- Mobile: collapsible docs navigation and readable code blocks.
- Add a visible version selector only if multiple documentation versions actually exist.
- Add copy buttons to code blocks; provide language labels.
- Use callouts for warnings, notes and security requirements.
- Keep anchors stable so existing deep links continue to work.
- Keep quickstart, SDK install, MCP server, benchmarks, hybrid/time-decay ranking, filters, REST API, self-hosting/TLS and agent skill content.
- Replace generic starter README text with product-specific developer documentation as a separate cleanup task.

---

## 8. Component architecture

Prefer shared components over duplicated page markup. Keep server components as server components unless interactivity requires a client component.

Suggested additions/refactors:
- `MarketingHeader`, `MarketingFooter`, `MobileNavDrawer`
- `SectionHeading`, `Eyebrow`, `PrimaryButton`, `SecondaryButton`
- `SurfaceCard`, `MetricCard`, `StatusPill`, `CodeBlock`, `CopyCommand`
- `ProductConsolePreview`, `RetrievalFlow`, `BenchmarkChart`
- `DashboardShell` (refine existing), `SidebarNav`, `Topbar`, `Breadcrumbs`, `WorkspaceMenu`
- `PageHeader`, `EmptyState`, `ErrorState`, `Skeleton`, `ConfirmDialog`
- `AuthLayout`, `AuthFormField`, `OnboardingStepper`
- `DocsLayout`, `DocsSidebar`, `DocsToc`

Use existing `SutraLogo`, `LandingFaq`, `LandingQuickstart`, `DashboardContext`, `ToastProvider`, `CommandPalette`, and existing functional client components where practical. Do not rewrite them merely to change class names if the behavior is complex.

### Dependency policy

Current stack includes Next.js 16, React 19, Tailwind CSS 4, lucide-react, Supabase SSR and Supabase JS. Prefer this stack. Do not add a component library, animation framework, chart package, or state library without a demonstrated need. Use CSS/SVG for simple diagrams and charts where accessible.

---

## 9. Engineering guardrails

1. Read the current Next.js 16 project guidance before changing framework-specific code. The repository's `cloud-dashboard/AGENTS.md` explicitly warns that this version has breaking changes; consult the installed Next.js docs in the project before implementation.
2. Keep existing route files and server/client boundaries intact unless a specific change is necessary.
3. Do not edit `src/app/api/**`, Supabase migrations, `src/lib/**`, auth callback logic, or database schema as part of the visual redesign.
4. Preserve all existing URL paths and deep links.
5. Keep all external navigation destinations and rel attributes correct.
6. Preserve keyboard navigation, focus visibility, semantic headings, labels, and screen-reader announcements.
7. Use real server/client data. No fabricated metrics, customer logos, testimonials, status, activity, or pricing limits.
8. Keep loading, empty, error, disabled, success and destructive states designed—not just the happy path.
9. Use responsive layouts, not desktop screenshots squeezed into mobile.
10. Do not use fixed viewport heights that clip content or sticky actions that cover fields.
11. Avoid layout shift: reserve space for charts, code previews and logos.
12. Keep secrets out of UI logs and never expose environment values.

---

## 10. Implementation sequence

### Phase 0 — Baseline and safety
- Record current route list and screenshot baseline.
- Run current lint/build and record existing failures before changing code.
- Inspect all client components and server actions involved in each surface.
- Confirm current CTA destinations and benchmark sources.
- Create a route/behavior checklist.

### Phase 1 — Design foundation
- Introduce tokens, typography, surfaces, buttons, form controls, badges, cards, dialogs and responsive primitives.
- Keep dark as default; preserve current theme preference behavior.
- Add global focus, reduced-motion, selection, scrollbar and responsive rules.

### Phase 2 — Public site
- Refactor homepage sections into focused components.
- Build responsive header/footer and product preview.
- Rework benchmarks and architecture storytelling without changing source values.
- Refine pricing and CTA routing only after confirming current destination behavior.

### Phase 3 — Console shell and core flows
- Refine dashboard shell, sidebar, top bar, mobile drawer and command palette.
- Redesign overview, collections, collection detail, Query Lab and API Keys.
- Verify every mutation and query still calls the same existing handler with the same payload.

### Phase 4 — Supporting console and account flows
- Redesign integrations, workspace settings, account, upgrade and admin.
- Redesign login, signup, email verification, MFA and onboarding.
- Preserve all auth redirects and security boundaries.

### Phase 5 — Documentation and polish
- Redesign docs navigation, code blocks, callouts, anchors and mobile reading.
- Update project README separately.
- Add empty/loading/error states and motion/accessibility polish.

### Phase 6 — Validation
- Run lint, TypeScript checks and production build.
- Run route smoke tests for every route in section 3.
- Test OAuth, email signup/login, reset, verification, MFA, sign-out and safe `next` redirects.
- Test onboarding step completion, skip behavior, workspace slug validation and API key provisioning.
- Test create/list/detail/delete collection, query execution, key creation/revocation, settings save and upgrade request.
- Test Cmd/Ctrl+K, mobile drawer, collapsed sidebar, theme preference, copy buttons and toasts.
- Verify at 360px, 390px, 768px, 1024px and 1440px widths; also keyboard-only and reduced-motion.
- Compare benchmark labels and values against the canonical results file.

---

## 11. Definition of done

The redesign is complete only when:

- All existing routes remain reachable and preserve their behavior.
- Marketing, docs, auth, onboarding, console and admin share the new design system.
- No horizontal overflow at 360px width.
- No critical accessibility regressions; all interactive elements are keyboard operable and visibly focused.
- Loading, empty, error and success states are intentionally designed.
- No invented benchmark, customer, availability, usage, billing or security claims.
- Existing Supabase/auth/API integrations continue to work without contract changes.
- Lint, typecheck and production build pass, or any pre-existing failures are explicitly documented.
- The first-time developer path from homepage → account → onboarding → first collection/key → first successful query is clear and testable.

---

## 12. Suggested homepage copy (starting point)

**Eyebrow:** MEMORY INFRASTRUCTURE FOR AI APPLICATIONS

**Headline:** Give your AI apps memory that lasts.

**Subheadline:** Hybrid vector and BM25 retrieval, time-aware ranking, and durable agent memory—powered by Rust and available locally or through SutraDB Cloud.

**Primary CTA:** Start building  
**Secondary CTA:** Open the playground

**Proof strip:** Open-source core · Local-first development · MCP server · Managed cloud

**Core value cards:**
- Hybrid retrieval — Combine semantic similarity and lexical relevance in one query.
- Persistent agent memory — Store, recall, correct and expire memories with explicit lifecycle controls.
- Time-aware ranking — Bring recent and relevant context forward with configurable decay.
- Built for developers — Use Python, Node.js, Rust, REST and the MCP server.

Copy is provisional. Keep all claims aligned with the current implementation and benchmark evidence.

---

## 13. Final instruction to the implementation agent

Implement this redesign in the existing `cloud-dashboard` application. Start by reading `AGENTS.md` and the installed Next.js 16 documentation, then inspect each route and its client component before editing. Work in small, reviewable phases. Preserve existing behavior and API contracts. Do not replace functional pages with static mockups. Build reusable components and apply the design system consistently. After each phase, run the relevant checks and test the actual flows. If a requested visual affordance requires backend functionality that does not exist, present the current capability honestly and document the gap rather than faking it.
