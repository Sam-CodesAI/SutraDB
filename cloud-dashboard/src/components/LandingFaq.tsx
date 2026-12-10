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
      "No. Sign in with GitHub to provision an isolated tenant namespace with up to 50,000 documents, 3 collections, and 10 QPS per key completely free—no credit card or billing setup required.",
  },
  {
    question: "How does SutraDB Cloud guarantee durability on a single VPS?",
    answer:
      "Every write is appended to a binary SWB2 Write-Ahead Log with CRC32 frames, flushed into immutable LSM segments, and synced asynchronously to Cloudflare R2 with optimistic manifest CAS fencing and versioned tombstones. Even a full local disk wipe cold-restores deterministically from R2.",
  },
  {
    question: "Can I self-host SutraDB instead of using SutraDB Cloud?",
    answer:
      "Yes. SutraDB Core is open source and ships native binaries on PyPI (sutradb-core==6.2.0), npm (sutradb-core@6.2.0), and crates.io (sutradb-core). You can run embedded in-process databases or self-host sutradb-server with --features cloud-r2 on your own infrastructure.",
  },
  {
    question: "Does SutraDB generate embeddings or do I bring my own?",
    answer:
      "Bring your own embeddings from OpenAI, Cohere, Voyage, or local models like Ollama and SentenceTransformers. SutraDB also computes BM25 lexical scoring natively from each document's text field, so text-only and hybrid search work immediately alongside your vectors.",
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
    <div className="divide-y divide-[#27272A] rounded-lg border border-[#27272A] bg-[#111114]">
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
              className="flex w-full items-center justify-between gap-4 px-5 py-4 text-left transition-colors hover:bg-[#18181C] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#F59E0B] cursor-pointer"
            >
              <span className="text-sm font-medium text-[#FAFAFA] sm:text-base">
                {item.question}
              </span>
              <ChevronDown
                className={`h-4 w-4 shrink-0 text-[#A1A1AA] transition-transform duration-200 ${
                  isOpen ? "rotate-180 text-[#F59E0B]" : ""
                }`}
                aria-hidden="true"
              />
            </button>
            {isOpen && (
              <div
                id={panelId}
                role="region"
                aria-labelledby={buttonId}
                className="px-5 pb-4 text-sm leading-relaxed text-[#A1A1AA]"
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
