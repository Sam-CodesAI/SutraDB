import { ShieldCheck } from "lucide-react";
import { MarketingFooter, MarketingHeader } from "@/components/marketing";
import { Eyebrow } from "@/components/ui";

export const metadata = {
  title: "Privacy Policy",
  description:
    "SutraDB Cloud Privacy Policy covering account metadata, storage locations, sub-processors, and our Zero AI Model Training Pledge.",
  alternates: {
    canonical: "https://sutradb-cloud.vercel.app/privacy",
  },
  openGraph: {
    title: "Privacy Policy · SutraDB Cloud",
    description:
      "Account metadata, tenant isolation, storage locations, and Zero AI Model Training Pledge.",
    url: "https://sutradb-cloud.vercel.app/privacy",
    siteName: "SutraDB Cloud",
    type: "website",
  },
  twitter: {
    card: "summary",
    title: "Privacy Policy · SutraDB Cloud",
    description: "Zero AI Model Training Pledge and tenant isolation details.",
  },
};

export default function PrivacyPage() {
  return (
    <div className="min-h-screen bg-[var(--canvas)] text-[var(--text)] flex flex-col overflow-x-clip">
      <MarketingHeader />

      <main className="mx-auto flex-1 w-full max-w-[780px] px-4 py-12 sm:px-6 lg:py-16">
        <header className="space-y-2.5 border-b border-[var(--line)] pb-6">
          <Eyebrow>Effective Date: April 2026</Eyebrow>
          <h1 className="text-[clamp(1.9rem,3.4vw,2.6rem)] font-semibold tracking-[-0.025em] text-[var(--text)]">
            Privacy Policy
          </h1>
          <p className="text-sm text-[var(--text-secondary)]">
            How SutraDB Cloud collects, isolates, stores, and deletes account and vector search
            data.
          </p>
        </header>

        <div className="mt-8 space-y-8 text-sm leading-relaxed text-[var(--text-secondary)]">
          <section className="rounded-2xl border border-[var(--brand)]/35 bg-[var(--surface-1)] p-5">
            <div className="flex items-center gap-2 text-[var(--text)] font-semibold">
              <ShieldCheck className="h-4 w-4 text-[var(--brand)]" aria-hidden="true" />
              <h2>Zero AI Model Training Pledge</h2>
            </div>
            <p className="mt-2 text-xs sm:text-sm text-[var(--text)]/90 leading-relaxed">
              SutraDB Cloud <strong className="text-[var(--brand)]">never</strong> uses your
              vectors, text documents, metadata payloads, filters, or search queries to train,
              fine-tune, or evaluate AI or machine learning models—neither internal models nor
              third-party models.
            </p>
          </section>

          <section className="space-y-3">
            <h2 className="text-lg font-semibold text-[var(--text)]">1. Data We Collect</h2>
            <ul className="list-disc pl-5 space-y-2">
              <li>
                <strong className="text-[var(--text)]">Account &amp; Authentication Data:</strong>{" "}
                When you sign in via GitHub OAuth, Google OAuth, or Email/Password (+ OTP) through
                Supabase Auth, we store your account handle or email, avatar URL, generated{" "}
                <code className="font-mono text-[var(--brand)]">tenant_namespace</code>, plan tier,
                and quota limits.
              </li>
              <li>
                <strong className="text-[var(--text)]">API Key Metadata Only:</strong> We store the
                key name, short prefix (
                <code className="font-mono text-[var(--brand)]">sk_sutra_...</code>), Sutra key ID,
                and revocation timestamps. Raw API key secrets are returned once at creation and
                verified on <code className="font-mono text-[var(--text)]">sutradb-server</code>{" "}
                only via SHA-256 hashes; they are never persisted in our control-plane database or
                logs.
              </li>
              <li>
                <strong className="text-[var(--text)]">Customer Workload Payloads:</strong>{" "}
                Collections, dense/sparse vectors, text fields, and metadata JSON uploaded under your{" "}
                <code className="font-mono text-[var(--brand)]">tenant_namespace</code> prefix.
              </li>
              <li>
                <strong className="text-[var(--text)]">Operational Logs:</strong> Structured request
                logs (<code className="font-mono">req_id</code>,{" "}
                <code className="font-mono">key_id</code>, HTTP method/path, status code, latency)
                for rate-limit enforcement, abuse prevention, and debugging—never raw vector bodies.
              </li>
            </ul>
          </section>

          <section className="space-y-3">
            <h2 className="text-lg font-semibold text-[var(--text)]">
              2. Infrastructure &amp; Storage Locations
            </h2>
            <p>
              Control-plane profiles and API key metadata reside in Supabase Postgres hosted in{" "}
              <strong className="text-[var(--text)]">Mumbai (ap-south-1)</strong> with Row-Level
              Security (RLS) scoped strictly to <code className="font-mono">auth.uid()</code>.
              Vector collections run on hosted <code className="font-mono">sutradb-server v6.3</code>{" "}
              infrastructure (Render) with durable LSM segment, SWB2 WAL, and CRC32 tombstone
              snapshots synced to S3-compatible object storage (Cloudflare R2 or Backblaze B2).
            </p>
          </section>

          <section className="space-y-3">
            <h2 className="text-lg font-semibold text-[var(--text)]">3. Sub-Processors</h2>
            <div className="overflow-x-auto rounded-2xl border border-[var(--line)] bg-[var(--surface-1)]">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-[var(--line)] bg-[var(--canvas-raised)] text-[var(--text)]">
                    <th className="px-4 py-2.5 font-semibold">Sub-Processor</th>
                    <th className="px-4 py-2.5 font-semibold">Role</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--line)]">
                  <tr>
                    <td className="px-4 py-2.5 font-medium text-[var(--text)]">Vercel</td>
                    <td className="px-4 py-2.5">
                      Next.js dashboard hosting, SSR API proxy, and TLS edge termination
                    </td>
                  </tr>
                  <tr>
                    <td className="px-4 py-2.5 font-medium text-[var(--text)]">Render</td>
                    <td className="px-4 py-2.5">
                      Hosted <code className="font-mono">sutradb-server</code> engine compute,
                      persistent disk, and TLS edge termination
                    </td>
                  </tr>
                  <tr>
                    <td className="px-4 py-2.5 font-medium text-[var(--text)]">Supabase</td>
                    <td className="px-4 py-2.5">
                      GitHub OAuth, Google OAuth, and Email/OTP session management plus Postgres
                      control-plane storage (ap-south-1)
                    </td>
                  </tr>
                  <tr>
                    <td className="px-4 py-2.5 font-medium text-[var(--text)]">
                      Cloudflare / Backblaze
                    </td>
                    <td className="px-4 py-2.5">
                      Cloudflare R2 or Backblaze B2 durable object backups for LSM segments and
                      rotated WAL files
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </section>

          <section className="space-y-3">
            <h2 className="text-lg font-semibold text-[var(--text)]">
              4. Data Deletion &amp; Retention Rights
            </h2>
            <p>
              You may revoke API keys or delete any collection immediately from your SutraDB Cloud
              dashboard (<code className="font-mono">/dashboard/collections</code> and{" "}
              <code className="font-mono">/dashboard/keys</code>). Deleting a collection removes
              local <code className="font-mono">.lsm</code> segments, WALs, and scheduled object
              storage backups (R2 / B2) after the manifest garbage-collection window. To request
              complete account erasure across Supabase and R2 / B2 backups, email{" "}
              <a
                href="mailto:samarthknimangre@gmail.com"
                className="text-[var(--brand)] hover:underline"
              >
                samarthknimangre@gmail.com
              </a>
              .
            </p>
          </section>

          <section className="space-y-2">
            <h2 className="text-lg font-semibold text-[var(--text)]">5. Contact</h2>
            <p>
              Questions about this Privacy Policy can be directed to{" "}
              <a
                href="mailto:samarthknimangre@gmail.com"
                className="text-[var(--brand)] hover:underline"
              >
                samarthknimangre@gmail.com
              </a>
              .
            </p>
          </section>
        </div>
      </main>

      <MarketingFooter />
    </div>
  );
}
