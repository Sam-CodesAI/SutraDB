"use client";

import { useCallback, useState, type KeyboardEvent } from "react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { Terminal } from "lucide-react";
import { CopyButton } from "@/components/CopyButton";
import { SlidingTabPill } from "@/components/motion";

type QuickstartId = "mcp" | "python" | "node" | "rust";

interface QuickstartTab {
  id: QuickstartId;
  label: string;
  filename: string;
  installCmd: string;
  code: string;
}

const TABS: QuickstartTab[] = [
  {
    id: "mcp",
    label: "MCP",
    filename: "mcp.json",
    installCmd: "npx -y sutradb-mcp",
    code: `{
  "mcpServers": {
    "sutradb": {
      "command": "npx",
      "args": ["-y", "sutradb-mcp"],
      "env": {
        "SUTRA_URL": "https://sutradb.onrender.com",
        "SUTRA_API_KEY": "sk_sutra_your_key",
        "SUTRA_NAMESPACE": "t_9f1a",
        "SUTRA_COLLECTION": "agent_memory"
      }
    }
  }
}
// Omit SUTRA_* env vars for $0 local embedded mode`,
  },
  {
    id: "python",
    label: "Python",
    filename: "quickstart.py",
    installCmd: "pip install sutradb-core==6.3.0",
    code: `from sutradb import Embedder, SutraClient

vec = Embedder().embed("preferred deployment region")
db = SutraClient("https://api.sutradb.dev", api_key="sk_...")

db.upsert("t_9f1a_memory", [{
    "id": "pref_region",
    "vector": vec,
    "text": "Deploy staging workloads to eu-west-1",
    "logical_key": "deploy_region",
    "ttl_secs": 2592000,
}])

hits = db.query("t_9f1a_memory", vector=vec, text="eu-west-1", hybrid=True)`,
  },
  {
    id: "node",
    label: "Node",
    filename: "quickstart.ts",
    installCmd: "npm install sutradb-core@6.3.0",
    code: `import { SutraClient, createEmbedder } from "sutradb-core";

const vec = await createEmbedder().embed("preferred deployment region");
const db = new SutraClient({
  baseUrl: "https://api.sutradb.dev",
  apiKey: process.env.SUTRA_API_KEY!,
});

const hits = await db.query("t_9f1a_memory", {
  vector: vec,
  text: "eu-west-1",
  hybrid: true,
  topK: 5,
  timeDecay: { field: "created_at", scaleSeconds: 86400, curve: "exponential", weight: 0.65 },
});`,
  },
  {
    id: "rust",
    label: "Rust",
    filename: "Cargo.toml / main.rs",
    installCmd: 'sutradb-core = "6.3.0"',
    code: `// Cargo.toml: sutradb-core = { version = "6.3.0", default-features = false }
// Standalone binary: cargo install sutradb-core --no-default-features

use _sutradb::{CollectionConfig, DistanceMetric, NativeCollection};

let mut col = NativeCollection::new(
    "agent_memory".into(),
    CollectionConfig::new(384, DistanceMetric::Cosine),
)?;
// Insert dense vectors + text + metadata, enable 32x BQ-HNSW,
// then query with RoaringBitmap filters, TTL, and RRF Time-Decay.`,
  },
];

export function LandingQuickstart() {
  const reduced = useReducedMotion();
  const [activeId, setActiveId] = useState<QuickstartId>("mcp");
  const current = TABS.find((t) => t.id === activeId) ?? TABS[0];

  const onKeyDown = useCallback((e: KeyboardEvent<HTMLButtonElement>, idx: number) => {
    if (e.key === "ArrowRight") {
      e.preventDefault();
      setActiveId(TABS[(idx + 1) % TABS.length].id);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      setActiveId(TABS[(idx - 1 + TABS.length) % TABS.length].id);
    }
  }, []);

  return (
    <div className="min-w-0 max-w-full rounded-2xl border border-[var(--line)] bg-[var(--canvas-raised)] overflow-hidden">
      {/* Tab Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--line)] bg-[var(--surface-1)] px-3 py-2">
        <div
          role="tablist"
          aria-label="Quickstart language"
          className="flex items-center gap-1 overflow-x-auto min-w-0"
        >
          {TABS.map((tab, idx) => {
            const active = tab.id === activeId;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                id={`qs-tab-${tab.id}`}
                aria-selected={active}
                aria-controls={`qs-panel-${tab.id}`}
                onClick={() => setActiveId(tab.id)}
                onKeyDown={(e) => onKeyDown(e, idx)}
                className={`relative rounded-lg px-2.5 py-1 font-mono text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  active
                    ? "text-[var(--brand)]"
                    : "text-[var(--text-secondary)] hover:text-[var(--text)]"
                }`}
              >
                {active && (
                  <SlidingTabPill
                    layoutId="quickstart-tab-pill"
                    className="border border-[var(--brand)]/40 bg-[var(--brand)]/12"
                  />
                )}
                <span className="relative z-10">{tab.label}</span>
              </button>
            );
          })}
        </div>

        <CopyButton
          value={current.code}
          label="Copy"
          ariaLabel={`Copy ${current.label} quickstart snippet`}
          className="py-1 px-2 text-[11px] shrink-0 !border-[var(--line)] !bg-[var(--surface-2)] !text-[var(--text)] hover:!border-[var(--line-strong)] hover:!bg-[var(--surface-3)]"
        />
      </div>

      {/* Install Command Strip */}
      <div className="flex items-center justify-between gap-2 border-b border-[var(--line)] bg-[var(--canvas)]/85 px-4 py-2">
        <div className="flex items-center gap-2 min-w-0">
          <Terminal className="h-3.5 w-3.5 shrink-0 text-[var(--brand)]" aria-hidden="true" />
          <code className="truncate font-mono text-[11px] text-[var(--text)]">
            {current.installCmd}
          </code>
        </div>
        <span className="hidden sm:inline font-mono text-[10px] text-[var(--text-tertiary)] shrink-0">
          {current.filename}
        </span>
      </div>

      {/* Code Panel */}
      <div
        role="tabpanel"
        id={`qs-panel-${current.id}`}
        aria-labelledby={`qs-tab-${current.id}`}
        className="w-full max-w-full overflow-x-auto bg-[var(--canvas)]"
      >
        <AnimatePresence mode="wait">
          <motion.pre
            key={current.id}
            initial={reduced ? false : { opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={reduced ? undefined : { opacity: 0, y: -4 }}
            transition={
              reduced
                ? { duration: 0 }
                : { duration: 0.18, ease: [0.22, 1, 0.36, 1] }
            }
            className="w-max min-w-full p-4 sm:p-5 font-mono text-xs leading-relaxed text-[var(--text)]"
          >
            <code>{current.code}</code>
          </motion.pre>
        </AnimatePresence>
      </div>
    </div>
  );
}
