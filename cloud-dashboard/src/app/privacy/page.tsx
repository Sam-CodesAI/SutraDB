import Link from "next/link";
import { ArrowLeft, ShieldCheck } from "lucide-react";
import { SutraLogo } from "@/components/SutraLogo";

export const metadata = {
  title: "Privacy Policy",
  description:
    "SutraDB Cloud Privacy Policy covering account metadata, storage locations, sub-processors, and our Zero AI Model Training Pledge.",
};

export default function PrivacyPage() {
  return (
    <div className="min-h-screen bg-[#09090B] text-[#FAFAFA] flex flex-col">
      <header className="border-b border-[#27272A] bg-[#09090B]/90 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-4xl items-center justify-between px-4 sm:px-6">
          <Link href="/" className="flex items-center gap-2.5 hover:opacity-95">
            <SutraLogo size={28} />
            <span className="text-sm font-semibold tracking-tight text-[#FAFAFA]">
              SutraDB Cloud
            </span>
          </Link>
          <div className="flex items-center gap-4 text-xs text-[#A1A1AA]">
            <Link href="/docs" className="hover:text-[#FAFAFA] transition-colors">
              Docs
            </Link>
            <Link href="/terms" className="hover:text-[#FAFAFA] transition-colors">
              Terms
            </Link>
            <Link
              href="/"
              className="inline-flex items-center gap-1 rounded-md border border-[#27272A] bg-[#111114] px-2.5 py-1.5 font-medium text-[#FAFAFA] hover:border-[#3F3F46]"
            >
              <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Home</span>
            </Link>
          </div>
        </div>
      </header>

      <main className="mx-auto flex-1 w-full max-w-4xl px-4 py-12 sm:px-6">
        <div className="space-y-2 border-b border-[#27272A] pb-6">
          <p className="font-mono text-xs uppercase tracking-wider text-[#F59E0B]">
            Effective Date: April 2026
          </p>
          <h1 className="text-3xl font-semibold tracking-tight text-[#FAFAFA]">Privacy Policy</h1>
          <p className="text-sm text-[#A1A1AA]">
            How SutraDB Cloud collects, isolates, stores, and deletes account and vector search
            data.
          </p>
        </div>

        <div className="mt-8 space-y-8 text-sm leading-relaxed text-[#A1A1AA]">
          <section className="rounded-lg border border-[#F59E0B]/40 bg-[#111114] p-5">
            <div className="flex items-center gap-2 text-[#FAFAFA] font-semibold">
              <ShieldCheck className="h-4 w-4 text-[#F59E0B]" aria-hidden="true" />
              <h2>Zero AI Model Training Pledge</h2>
            </div>
            <p className="mt-2 text-xs sm:text-sm text-[#FAFAFA]/90 leading-relaxed">
              SutraDB Cloud <strong className="text-[#F59E0B]">never</strong> uses your vectors,
              text documents, metadata payloads, filters, or search queries to train, fine-tune, or
              evaluate AI or machine learning models—neither internal models nor third-party models.
            </p>
          </section>

          <section className="space-y-3">
            <h2 className="text-lg font-semibold text-[#FAFAFA]">1. Data We Collect</h2>
            <ul className="list-disc pl-5 space-y-2">
              <li>
                <strong className="text-[#FAFAFA]">Account & Authentication Data:</strong> When you
                sign in via GitHub OAuth through Supabase Auth, we store your GitHub username, avatar
                URL, generated <code className="font-mono text-[#F59E0B]">tenant_namespace</code>,
                plan tier, and quota limits.
              </li>
              <li>
                <strong className="text-[#FAFAFA]">API Key Metadata Only:</strong> We store the
                key name, short prefix (<code className="font-mono text-[#F59E0B]">sk_sutra_...</code>
                ), Sutra key ID, and revocation timestamps. Raw API key secrets are returned once at
                creation and verified on <code className="font-mono text-[#FAFAFA]">sutradb-server</code>{" "}
                only via SHA-256 hashes; they are never persisted in our control-plane database or
                logs.
              </li>
              <li>
                <strong className="text-[#FAFAFA]">Customer Workload Payloads:</strong> Collections,
                dense/sparse vectors, text fields, and metadata JSON uploaded under your{" "}
                <code className="font-mono text-[#F59E0B]">tenant_namespace</code> prefix.
              </li>
              <li>
                <strong className="text-[#FAFAFA]">Operational Logs:</strong> Structured request
                logs (<code className="font-mono">req_id</code>,{" "}
                <code className="font-mono">key_id</code>, HTTP method/path, status code, latency)
                for rate-limit enforcement, abuse prevention, and debugging—never raw vector bodies.
              </li>
            </ul>
          </section>

          <section className="space-y-3">
            <h2 className="text-lg font-semibold text-[#FAFAFA]">
              2. Infrastructure & Storage Locations
            </h2>
            <p>
              Control-plane profiles and API key metadata reside in Supabase Postgres hosted in{" "}
              <strong className="text-[#FAFAFA]">Mumbai (ap-south-1)</strong> with Row-Level Security
              (RLS) scoped strictly to <code className="font-mono">auth.uid()</code>. Vector
              collections run on a dedicated cloud VPS running{" "}
              <code className="font-mono">sutradb-server v6.2</code> with durable LSM segment,
              SWB2 WAL, and CRC32 tombstone snapshots synced to Cloudflare R2 object storage.
            </p>
          </section>

          <section className="space-y-3">
            <h2 className="text-lg font-semibold text-[#FAFAFA]">3. Sub-Processors</h2>
            <div className="overflow-x-auto rounded-lg border border-[#27272A] bg-[#111114]">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-[#27272A] text-[#FAFAFA]">
                    <th className="px-4 py-2.5 font-semibold">Sub-Processor</th>
                    <th className="px-4 py-2.5 font-semibold">Role</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#27272A]">
                  <tr>
                    <td className="px-4 py-2.5 font-medium text-[#FAFAFA]">Vercel</td>
                    <td className="px-4 py-2.5">
                      Next.js dashboard hosting, SSR API proxy, and TLS edge termination
                    </td>
                  </tr>
                  <tr>
                    <td className="px-4 py-2.5 font-medium text-[#FAFAFA]">Supabase</td>
                    <td className="px-4 py-2.5">
                      GitHub OAuth session management and Postgres control-plane storage (ap-south-1)
                    </td>
                  </tr>
                  <tr>
                    <td className="px-4 py-2.5 font-medium text-[#FAFAFA]">Cloudflare</td>
                    <td className="px-4 py-2.5">
                      Cloudflare R2 durable object backups for LSM segments and rotated WAL files
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </section>

          <section className="space-y-3">
            <h2 className="text-lg font-semibold text-[#FAFAFA]">
              4. Data Deletion & Retention Rights
            </h2>
            <p>
              You may revoke API keys or delete any collection immediately from your SutraDB Cloud
              dashboard (<code className="font-mono">/dashboard/collections</code> and{" "}
              <code className="font-mono">/dashboard/keys</code>). Deleting a collection removes
              local <code className="font-mono">.lsm</code> segments, WALs, and scheduled R2
              objects after the manifest garbage-collection window. To request complete account
              erasure across Supabase and R2 backups, email{" "}
              <a
                href="mailto:samarthknimangre@gmail.com"
                className="text-[#F59E0B] hover:underline"
              >
                samarthknimangre@gmail.com
              </a>
              .
            </p>
          </section>

          <section className="space-y-2">
            <h2 className="text-lg font-semibold text-[#FAFAFA]">5. Contact</h2>
            <p>
              Questions about this Privacy Policy can be directed to{" "}
              <a
                href="mailto:samarthknimangre@gmail.com"
                className="text-[#F59E0B] hover:underline"
              >
                samarthknimangre@gmail.com
              </a>
              .
            </p>
          </section>
        </div>
      </main>

      <footer className="border-t border-[#27272A] py-6 text-center text-xs text-[#71717A]">
        <span>© 2026 SutraDB · </span>
        <Link href="/terms" className="hover:text-[#F59E0B]">
          Terms of Service
        </Link>
        <span> · </span>
        <Link href="/" className="hover:text-[#F59E0B]">
          Back to Cloud
        </Link>
      </footer>
    </div>
  );
}
