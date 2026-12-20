import Link from "next/link";
import { ExternalLink } from "lucide-react";
import { SutraLogo } from "@/components/SutraLogo";

interface FooterLink {
  label: string;
  href: string;
  external?: boolean;
}

const PRODUCT_LINKS: FooterLink[] = [
  { label: "Cloud Console", href: "/dashboard" },
  {
    label: "Live Playground",
    href: "https://sutradb-playground.onrender.com",
    external: true,
  },
  { label: "Benchmarks", href: "/#benchmarks" },
  { label: "Pricing", href: "/#pricing" },
];

const DEVELOPER_LINKS: FooterLink[] = [
  { label: "Documentation", href: "/docs" },
  {
    label: "Glama (Rated A)",
    href: "https://glama.ai/mcp/servers/Sam-CodesAI/SutraDB",
    external: true,
  },
  {
    label: "PyPI (sutradb-core)",
    href: "https://pypi.org/project/sutradb-core/",
    external: true,
  },
  {
    label: "npm (sutradb-core)",
    href: "https://www.npmjs.com/package/sutradb-core",
    external: true,
  },
  {
    label: "crates.io (sutradb-core)",
    href: "https://crates.io/crates/sutradb-core",
    external: true,
  },
  {
    label: "GitHub",
    href: "https://github.com/Sam-CodesAI/SutraDB",
    external: true,
  },
];

const LEGAL_LINKS: FooterLink[] = [
  { label: "Self-Hosting & TLS", href: "/docs#self-hosting-tls" },
  { label: "Privacy Policy", href: "/privacy" },
  { label: "Terms of Service", href: "/terms" },
];

function FooterColumn({ title, links }: { title: string; links: FooterLink[] }) {
  return (
    <div className="space-y-3">
      <div className="font-mono text-[11px] font-semibold uppercase tracking-[0.12em] text-[var(--text)]">
        {title}
      </div>
      <ul className="space-y-2 text-xs text-[var(--text-secondary)]">
        {links.map((link) => (
          <li key={link.label}>
            {link.external ? (
              <a
                href={link.href}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 transition-colors hover:text-[var(--brand)]"
              >
                <span>{link.label}</span>
                <ExternalLink className="h-3 w-3 opacity-70" aria-hidden="true" />
              </a>
            ) : (
              <Link
                href={link.href}
                className="transition-colors hover:text-[var(--brand)]"
              >
                {link.label}
              </Link>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}

export function MarketingFooter() {
  return (
    <footer className="border-t border-[var(--line)] bg-[var(--canvas)]">
      <div className="mx-auto max-w-[1240px] px-4 py-12 sm:px-6">
        <div className="grid grid-cols-1 gap-8 sm:grid-cols-2 lg:grid-cols-12">
          <div className="lg:col-span-5 space-y-3">
            <Link
              href="/"
              className="inline-flex items-center gap-2.5 text-[var(--text)] hover:opacity-90 transition-opacity"
            >
              <SutraLogo size={28} />
              <span className="text-sm font-semibold tracking-tight">SutraDB Cloud</span>
            </Link>
            <p className="max-w-xs text-xs leading-relaxed text-[var(--text-secondary)]">
              Persistent memory and hybrid retrieval for AI applications. Built on Rust
              SIMD, 32× BQ-HNSW, TTL/superseding, and object-storage durability.
            </p>
            <p className="font-mono text-[11px] text-[var(--text-tertiary)]">
              © 2026 SutraDB · Engine v6.3.0 (MIT)
            </p>
          </div>

          <div className="lg:col-span-2">
            <FooterColumn title="Product" links={PRODUCT_LINKS} />
          </div>
          <div className="lg:col-span-3">
            <FooterColumn title="Developers" links={DEVELOPER_LINKS} />
          </div>
          <div className="lg:col-span-2">
            <FooterColumn title="Company & Legal" links={LEGAL_LINKS} />
          </div>
        </div>
      </div>
    </footer>
  );
}
