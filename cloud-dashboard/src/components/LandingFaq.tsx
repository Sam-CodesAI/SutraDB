"use client";

import { useState } from "react";
import { ChevronDown } from "lucide-react";

interface FaqItem {
  question: string;
  answer: string;
}

const FAQ_ITEMS: FaqItem[] = [
  {
    question: "Do I need a credit card to start on the Hobby tier?",
    answer:
      "No. Sign in with GitHub or Google to provision an isolated tenant namespace with up to 50,000 documents, 3 collections, and 10 QPS per key completely free—no credit card or billing setup required.",
  },
  {
    question: "How does SutraDB Cloud guarantee durability on a single VPS?",
    answer:
      "Every write is appended to a binary SWB2 Write-Ahead Log with CRC32 frames, flushed into immutable LSM segments, and synced asynchronously to Cloudflare R2 with optimistic manifest CAS fencing and versioned tombstones. Even a full local disk wipe cold-restores deterministically from R2.",
  },
  {
    question: "Can I self-host SutraDB instead of using SutraDB Cloud?",
    answer:
      "Yes. SutraDB Core is open source (MIT) and ships native binaries on PyPI (sutradb-core==6.3.0), npm (sutradb-core@6.3.0), and crates.io (sutradb-core). You can run embedded in-process databases or self-host sutradb-server with --features cloud-r2 behind a TLS reverse proxy like Caddy.",
  },
  {
    question: "Does SutraDB generate embeddings or do I bring my own?",
    answer:
      "Bring your own embeddings from OpenAI, Gemini, Cohere, Voyage, or local models—or use the zero-dependency Embedder / createEmbedder helper (Gemini → OpenAI → $0 local deterministic fallback). SutraDB also computes BM25 lexical scoring natively from each document's text field.",
  },
  {
    question: "How easy is migrating from ChromaDB or Qdrant?",
    answer:
      "Most migrations take under 10 minutes. Export your IDs, vectors, texts, and metadata dicts, call create_collection(..., enable_wal=True), and batch insert through SutraClient or POST /collections/{name}/insert. All metadata fields are automatically indexed into RoaringBitmap and 64-bit B-tree range indexes.",
  },
];

export function LandingFaq() {
  const [openIndex, setOpenIndex] = useState<number | null>(0);

  return (
    <div className="divide-y divide-[var(--line)] rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] overflow-hidden">
      {FAQ_ITEMS.map((item, idx) => {
        const isOpen = openIndex === idx;
        const panelId = `faq-panel-${idx}`;
        const buttonId = `faq-button-${idx}`;

        return (
          <div key={item.question}>
            <button
              id={buttonId}
              type="button"
              aria-expanded={isOpen}
              aria-controls={panelId}
              onClick={() => setOpenIndex(isOpen ? null : idx)}
              className="flex w-full items-center justify-between gap-4 px-5 py-4 text-left transition-colors hover:bg-[var(--surface-2)]/65 cursor-pointer"
            >
              <span className="text-sm font-medium text-[var(--text)] sm:text-[15px]">
                {item.question}
              </span>
              <ChevronDown
                className={`h-4 w-4 shrink-0 text-[var(--text-tertiary)] transition-transform duration-200 ${
                  isOpen ? "rotate-180 text-[var(--brand)]" : ""
                }`}
                aria-hidden="true"
              />
            </button>
            {isOpen && (
              <div
                id={panelId}
                role="region"
                aria-labelledby={buttonId}
                className="px-5 pb-4 text-sm leading-relaxed text-[var(--text-secondary)]"
              >
                {item.answer}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
