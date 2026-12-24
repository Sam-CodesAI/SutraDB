import { MarketingFooter, MarketingHeader } from "@/components/marketing";
import { Eyebrow } from "@/components/ui";

export const metadata = {
  title: "Terms of Service",
  description:
    "SutraDB Cloud Terms of Service covering customer data ownership, acceptable use, Hobby tier limits, liability, and governing law.",
  alternates: {
    canonical: "https://sutradb-cloud.vercel.app/terms",
  },
  openGraph: {
    title: "Terms of Service · SutraDB Cloud",
    description:
      "Customer data ownership, acceptable use, Hobby tier limits, and governing law.",
    url: "https://sutradb-cloud.vercel.app/terms",
    siteName: "SutraDB Cloud",
    type: "website",
  },
  twitter: {
    card: "summary",
    title: "Terms of Service · SutraDB Cloud",
    description: "Terms governing SutraDB Cloud and hosted API endpoints.",
  },
};

export default function TermsPage() {
  return (
    <div className="min-h-screen bg-[var(--canvas)] text-[var(--text)] flex flex-col overflow-x-clip">
      <MarketingHeader />

      <main className="mx-auto flex-1 w-full max-w-[780px] px-4 py-12 sm:px-6 lg:py-16">
        <header className="space-y-2.5 border-b border-[var(--line)] pb-6">
          <Eyebrow>Effective Date: April 2026</Eyebrow>
          <h1 className="text-[clamp(1.9rem,3.4vw,2.6rem)] font-semibold tracking-[-0.025em] text-[var(--text)]">
            Terms of Service
          </h1>
          <p className="text-sm text-[var(--text-secondary)]">
            Terms governing access to and use of SutraDB Cloud and hosted API endpoints.
          </p>
        </header>

        <div className="mt-8 space-y-8 text-sm leading-relaxed text-[var(--text-secondary)]">
          <section className="space-y-3">
            <h2 className="text-lg font-semibold text-[var(--text)]">1. Customer Data Ownership</h2>
            <p>
              You retain 100% ownership and intellectual property rights over all vectors,
              documents, metadata payloads, schemas, and query inputs stored or processed in your
              SutraDB Cloud workspace. You grant SutraDB only the limited technical right to host,
              index, replicate to Cloudflare R2 backups, and execute searches on your behalf.
            </p>
          </section>

          <section className="space-y-3">
            <h2 className="text-lg font-semibold text-[var(--text)]">2. Acceptable Use</h2>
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
            <h2 className="text-lg font-semibold text-[var(--text)]">
              3. Hobby Tier Limits &amp; Enforcement
            </h2>
            <p>
              The free Hobby tier (up to 50,000 documents, 3 collections, 10 QPS per key, and max 2
              active keys) is provided <strong className="text-[var(--text)]">&ldquo;AS IS&rdquo;</strong>{" "}
              without a commercial uptime SLA. We reserve the right to throttle traffic (HTTP 429),
              enforce document/collection caps (HTTP 403), or suspend/revoke API keys and accounts
              that violate these Terms or jeopardize service stability for other tenants.
            </p>
          </section>

          <section className="space-y-3">
            <h2 className="text-lg font-semibold text-[var(--text)]">
              4. Open-Source Engine vs. Hosted Control Plane
            </h2>
            <p>
              The underlying SutraDB Core engine published on PyPI, npm, crates.io, and GitHub is
              governed by its repository open-source license. These Terms govern only the managed
              SutraDB Cloud dashboard and hosted SaaS endpoints.
            </p>
          </section>

          <section className="space-y-3">
            <h2 className="text-lg font-semibold text-[var(--text)]">5. Limitation of Liability</h2>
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
            <h2 className="text-lg font-semibold text-[var(--text)]">6. Governing Law &amp; Contact</h2>
            <p>
              These Terms are governed by the laws of{" "}
              <strong className="text-[var(--text)]">India</strong>, without regard to conflict-of-law
              principles. For legal inquiries or abuse reports, contact{" "}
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
