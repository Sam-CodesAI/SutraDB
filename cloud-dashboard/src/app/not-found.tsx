import Link from "next/link";
import { ArrowLeft } from "lucide-react";
import { SutraLogo } from "@/components/SutraLogo";

export default function NotFound() {
  return (
    <main className="flex min-h-screen flex-col items-center justify-center bg-[var(--canvas)] px-4 text-[var(--text)]">
      <div className="w-full max-w-md rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] p-8 text-center">
        <div className="mx-auto mb-5 flex w-fit items-center gap-2.5">
          <SutraLogo size={28} />
          <span className="text-sm font-semibold tracking-tight text-[var(--text)]">
            SutraDB Cloud
          </span>
        </div>
        <p className="font-mono text-xs font-medium tracking-[0.14em] text-[var(--brand)]">
          404 · NOT FOUND
        </p>
        <h1 className="mt-2 text-2xl font-semibold tracking-tight">Page not found</h1>
        <p className="mt-2 text-sm leading-relaxed text-[var(--text-secondary)]">
          The page you requested does not exist or may have moved.
        </p>
        <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
          <Link
            href="/"
            className="btn-primary-brand inline-flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium"
          >
            <ArrowLeft className="h-4 w-4" aria-hidden="true" />
            Back to home
          </Link>
          <Link
            href="/docs"
            className="inline-flex items-center rounded-lg border border-[var(--line)] bg-[var(--surface-2)] px-4 py-2 text-sm font-medium text-[var(--text)] transition-colors hover:border-[var(--line-strong)]"
          >
            Read docs
          </Link>
        </div>
      </div>
    </main>
  );
}
