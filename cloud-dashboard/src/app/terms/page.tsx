import Link from "next/link";
import { ArrowLeft } from "lucide-react";
import { SutraLogo } from "@/components/SutraLogo";

export const metadata = {
  title: "Terms of Service",
  description:
    "SutraDB Cloud Terms of Service covering customer data ownership, acceptable use, Hobby tier limits, liability, and governing law.",
};

export default function TermsPage() {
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
            <Link href="/privacy" className="hover:text-[#FAFAFA] transition-colors">
              Privacy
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
          <h1 className="text-3xl font-semibold tracking-tight text-[#FAFAFA]">Terms of Service</h1>
          <p className="text-sm text-[#A1A1AA]">
            Terms governing access to and use of SutraDB Cloud and hosted API endpoints.
          </p>
        </div>

        <div className="mt-8 space-y-8 text-sm leading-relaxed text-[#A1A1AA]">
          <section className="space-y-3">
            <h2 className="text-lg font-semibold text-[#FAFAFA]">1. Customer Data Ownership</h2>
            <p>
              You retain 100% ownership and intellectual property rights over all vectors,
              documents, metadata payloads, schemas, and query inputs stored or processed in your
              SutraDB Cloud workspace. You grant SutraDB only the limited technical right to host,
              index, replicate to Cloudflare R2 backups, and execute searches on your behalf.
            </p>
          </section>

          <section className="space-y-3">
            <h2 className="text-lg font-semibold text-[#FAFAFA]">2. Acceptable Use</h2>
            <p>You agree not to use SutraDB Cloud to:</p>
            <ul className="list-disc pl-5 space-y-1.5">
              <li>
                Store or distribute illegal content, malware, exploit payloads, or unauthorized
                personal data.
              </li>
              <li>
                Bypass tenant isolation boundaries, probe cluster-admin routes, or circumvent per-key
                QPS, collection, or document quotas (for example, automating multi-account farming).
              </li>
              <li>
                Launch denial-of-service traffic or intentionally degrade shared cloud engine
                resources.
              </li>
            </ul>
          </section>

          <section className="space-y-3">
            <h2 className="text-lg font-semibold text-[#FAFAFA]">
              3. Hobby Tier Limits & Enforcement
            </h2>
            <p>
              The free Hobby tier (up to 50,000 documents, 3 collections, 10 QPS per key, and max 2
              active keys) is provided <strong className="text-[#FAFAFA]">&ldquo;AS IS&rdquo;</strong>{" "}
              without a commercial uptime SLA. We reserve the right to throttle traffic (HTTP 429),
              enforce document/collection caps (HTTP 403), or suspend/revoke API keys and accounts
              that violate these Terms or jeopardize service stability for other tenants.
            </p>
          </section>

          <section className="space-y-3">
            <h2 className="text-lg font-semibold text-[#FAFAFA]">
              4. Open-Source Engine vs. Hosted Control Plane
            </h2>
            <p>
              The underlying SutraDB Core engine published on PyPI, npm, crates.io, and GitHub is
              governed by its repository open-source license. These Terms govern only the managed
              SutraDB Cloud dashboard and hosted SaaS endpoints.
            </p>
          </section>

          <section className="space-y-3">
            <h2 className="text-lg font-semibold text-[#FAFAFA]">5. Limitation of Liability</h2>
            <p>
              To the maximum extent permitted by applicable law, SutraDB Cloud and its operators
              shall not be liable for any indirect, incidental, special, consequential, or punitive
              damages, or loss of data, revenue, or profits arising out of your use of the service.
              Aggregate liability for any claim relating to the service is capped at the amounts
              paid by you to SutraDB Cloud during the twelve (12) months preceding the claim (or USD
              $50 for Hobby tier accounts).
            </p>
          </section>

          <section className="space-y-3">
            <h2 className="text-lg font-semibold text-[#FAFAFA]">6. Governing Law & Contact</h2>
            <p>
              These Terms are governed by the laws of{" "}
              <strong className="text-[#FAFAFA]">India</strong>, without regard to conflict-of-law
              principles. For legal inquiries or abuse reports, contact{" "}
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
        <Link href="/privacy" className="hover:text-[#F59E0B]">
          Privacy Policy
        </Link>
        <span> · </span>
        <Link href="/" className="hover:text-[#F59E0B]">
          Back to Cloud
        </Link>
      </footer>
    </div>
  );
}
