import type { ReactNode } from "react";
import Link from "next/link";
import { ArrowLeft, Database, KeyRound, ShieldCheck } from "lucide-react";
import { SutraLogo } from "@/components/SutraLogo";

export interface AuthLayoutProps {
  children: ReactNode;
  eyebrow?: string;
  headline?: string;
  description?: string;
  wide?: boolean;
}

const BENEFITS = [
  {
    icon: ShieldCheck,
    title: "Zero raw secret storage",
    detail: "API keys are hashed with SHA-256 in SutraDB and revealed once on creation. TOTP 2FA supported.",
  },
  {
    icon: KeyRound,
    title: "Strict tenant isolation",
    detail: "Every collection lives under your workspace prefix with per-key QPS rate limiting and expiry.",
  },
  {
    icon: Database,
    title: "Local-to-cloud parity",
    detail: "Switch seamlessly between embedded sutradb-core, npx -y sutradb-mcp, and managed cloud.",
  },
];

export function AuthLayout({
  children,
  eyebrow = "SutraDB Cloud · v6.3",
  headline = "Memory infrastructure built for durability and speed.",
  description = "Provision an isolated namespace in seconds with hybrid vector + BM25 retrieval, Time-Decay RRF, and object-storage backups.",
  wide = false,
}: AuthLayoutProps) {
  return (
    <div className="min-h-screen bg-[var(--canvas)] text-[var(--text)] flex flex-col lg:flex-row overflow-x-clip">
      {/* Left Brand / Benefit Panel (Desktop Only) */}
      <aside className="relative hidden lg:flex lg:w-[44%] xl:w-[46%] flex-col justify-between overflow-hidden border-r border-[var(--line)] bg-[var(--canvas-raised)] p-10 xl:p-14">
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 bg-arch-grid opacity-70"
        />
        <div
          aria-hidden="true"
          className="pointer-events-none absolute -top-24 -left-16 h-[380px] w-[380px] rounded-full bg-[var(--brand)]/10 blur-3xl"
        />

        <div className="relative z-10">
          <Link
            href="/"
            className="inline-flex items-center gap-2.5 text-[var(--text)] hover:opacity-90 transition-opacity"
          >
            <SutraLogo size={34} />
            <span className="flex items-baseline gap-1.5">
              <span className="text-base font-semibold tracking-tight">SutraDB</span>
              <span className="font-mono text-[11px] font-medium uppercase tracking-wider text-[var(--brand)]">
                Cloud
              </span>
            </span>
          </Link>
        </div>

        <div className="relative z-10 space-y-8 max-w-md">
          <div className="space-y-3">
            <p className="font-mono text-[11px] font-semibold uppercase tracking-[0.14em] text-[var(--brand)]">
              {eyebrow}
            </p>
            <h2 className="text-3xl font-semibold leading-[1.12] tracking-[-0.028em] text-[var(--text)]">
              {headline}
            </h2>
            <p className="text-sm leading-relaxed text-[var(--text-secondary)]">
              {description}
            </p>
          </div>

          <ul className="space-y-4">
            {BENEFITS.map((item) => {
              const Icon = item.icon;
              return (
                <li key={item.title} className="flex items-start gap-3">
                  <span className="mt-0.5 inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-[var(--line)] bg-[var(--surface-1)] text-[var(--brand)]">
                    <Icon className="h-4 w-4" aria-hidden="true" />
                  </span>
                  <div className="min-w-0">
                    <div className="text-xs font-semibold text-[var(--text)]">{item.title}</div>
                    <p className="mt-0.5 text-xs leading-relaxed text-[var(--text-secondary)]">
                      {item.detail}
                    </p>
                  </div>
                </li>
              );
            })}
          </ul>
        </div>

        <div className="relative z-10 flex items-center justify-between gap-4 border-t border-[var(--line)] pt-5 text-[11px] font-mono text-[var(--text-tertiary)]">
          <span>Free Hobby tier · 50K docs · 3 collections</span>
          <Link href="/docs" className="text-[var(--brand)] hover:underline whitespace-nowrap">
            Docs ↗
          </Link>
        </div>
      </aside>

      {/* Right Focused Form Column */}
      <div className="flex flex-1 flex-col min-w-0">
        {/* Compact Mobile Top Bar */}
        <header className="flex items-center justify-between border-b border-[var(--line)] px-4 py-3 lg:hidden">
          <Link href="/" className="inline-flex items-center gap-2 text-[var(--text)]">
            <SutraLogo size={28} />
            <span className="text-sm font-semibold tracking-tight">SutraDB Cloud</span>
          </Link>
          <Link
            href="/"
            className="inline-flex items-center gap-1 rounded-lg border border-[var(--line)] bg-[var(--surface-1)] px-2.5 py-1 text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text)]"
          >
            <ArrowLeft className="h-3 w-3" aria-hidden="true" />
            <span>Home</span>
          </Link>
        </header>

        <main className="flex flex-1 items-center justify-center px-4 py-8 sm:px-6 lg:py-12">
          <div className={`w-full min-w-0 ${wide ? "max-w-2xl" : "max-w-md"}`}>{children}</div>
        </main>
      </div>
    </div>
  );
}
