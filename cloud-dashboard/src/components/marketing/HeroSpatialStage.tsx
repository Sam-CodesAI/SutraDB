"use client";

import { useRef, useState, type PointerEvent } from "react";
import { ArrowRight, ExternalLink, Sparkles } from "lucide-react";
import { ProductConsolePreview } from "@/components/marketing/ProductConsolePreview";
import {
  HeroWordReveal,
  PerspectiveStage,
  SpatialMemoryCore,
} from "@/components/motion";
import { Eyebrow, PrimaryButton, SecondaryButton } from "@/components/ui";

export interface HeroSpatialStageProps {
  playgroundUrl: string;
}

export function HeroSpatialStage({ playgroundUrl }: HeroSpatialStageProps) {
  const [pulseTrigger, setPulseTrigger] = useState(0);
  const orbitRef = useRef<{
    addImpulse: (dx: number, dy: number) => void;
    setPointer: (x: number, y: number, active: boolean) => void;
  } | null>(null);
  const dragRef = useRef<{ active: boolean; lastX: number; lastY: number }>({
    active: false,
    lastX: 0,
    lastY: 0,
  });

  const handlePointerDown = (e: PointerEvent<HTMLElement>) => {
    // Only orbit when dragging the background, never block links/buttons/interactive console
    const target = e.target as HTMLElement | null;
    if (target?.closest("a, button, [role='tab'], input, textarea, select")) {
      return;
    }
    dragRef.current = { active: true, lastX: e.clientX, lastY: e.clientY };
  };

  const handlePointerMove = (e: PointerEvent<HTMLElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    orbitRef.current?.setPointer(e.clientX - rect.left, e.clientY - rect.top, true);

    if (dragRef.current.active) {
      const dx = e.clientX - dragRef.current.lastX;
      const dy = e.clientY - dragRef.current.lastY;
      dragRef.current.lastX = e.clientX;
      dragRef.current.lastY = e.clientY;
      orbitRef.current?.addImpulse(dx, dy);
    }
  };

  const handlePointerUp = () => {
    dragRef.current.active = false;
  };

  const handlePointerLeave = () => {
    dragRef.current.active = false;
    orbitRef.current?.setPointer(-9999, -9999, false);
  };

  return (
    <section
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
      onPointerLeave={handlePointerLeave}
      className="relative overflow-hidden border-b border-[var(--line)] select-auto"
    >
      {/* Architectural Grid + Volumetric Top Light Cone */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 bg-arch-grid opacity-75"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-0 -top-24 h-[520px] hero-light-cone"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-0 -top-24 h-[460px] aurora-drift"
      />

      {/* Custom 60fps Projected-3D HNSW Memory Core */}
      <div className="pointer-events-none absolute inset-0 opacity-95">
        <SpatialMemoryCore pulseTrigger={pulseTrigger} orbitRef={orbitRef} />
      </div>

      {/* Subtle bottom vignette fade */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-0 bottom-0 h-28 bg-gradient-to-t from-[var(--canvas)] to-transparent"
      />

      <div className="relative z-10 mx-auto max-w-[1240px] px-4 pt-12 pb-16 sm:px-6 lg:pt-20 lg:pb-20">
        <div className="grid grid-cols-1 gap-10 lg:grid-cols-12 lg:items-center lg:gap-12">
          <div className="lg:col-span-6 space-y-6 min-w-0">
            <Eyebrow>MEMORY INFRASTRUCTURE FOR AI APPLICATIONS</Eyebrow>

            <HeroWordReveal
              text="Give your AI apps"
              highlight="memory that lasts."
              className="text-[clamp(2.6rem,5.4vw,4.55rem)] font-semibold leading-[1.03] tracking-[-0.038em] text-[var(--text)]"
            />

            <p className="max-w-xl text-base leading-relaxed text-[var(--text-secondary)] sm:text-[17px]">
              Hybrid vector and BM25 retrieval, time-aware ranking, and durable agent
              memory—powered by Rust and available locally or through SutraDB Cloud.
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <PrimaryButton href="/login" size="lg">
                <span>Start building</span>
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </PrimaryButton>
              <SecondaryButton href={playgroundUrl} external size="lg">
                <Sparkles className="h-4 w-4 text-[var(--brand)]" aria-hidden="true" />
                <span>Open the playground</span>
                <ExternalLink
                  className="h-3.5 w-3.5 text-[var(--text-tertiary)]"
                  aria-hidden="true"
                />
              </SecondaryButton>
            </div>

            <div className="flex flex-wrap items-center gap-x-4 gap-y-2 pt-1 font-mono text-xs text-[var(--text-tertiary)]">
              <span>Open-source core · Local-first · MCP server · Managed cloud</span>
            </div>
          </div>

          <div className="lg:col-span-6 min-w-0 space-y-2.5">
            <PerspectiveStage>
              <ProductConsolePreview
                onPresetSelect={() => setPulseTrigger((prev) => prev + 1)}
              />
            </PerspectiveStage>
            <p className="text-center font-mono text-[10px] tracking-wide text-[var(--text-tertiary)] lg:text-right">
              Drag background to orbit · Click preset to trace
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
