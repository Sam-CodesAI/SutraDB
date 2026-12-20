"use client";

import { useEffect, useState, type MouseEvent, type ReactNode } from "react";
import { motion, useMotionValue, useReducedMotion, useSpring } from "motion/react";

export interface TiltSpotlightCardProps {
  children: ReactNode;
  featured?: boolean;
  className?: string;
  tiltMaxDeg?: number;
}

export function TiltSpotlightCard({
  children,
  featured = false,
  className = "",
  tiltMaxDeg = 4,
}: TiltSpotlightCardProps) {
  const reduced = useReducedMotion();
  const [canTilt, setCanTilt] = useState(false);

  const rawRotateX = useMotionValue(0);
  const rawRotateY = useMotionValue(0);
  const rotateX = useSpring(rawRotateX, { stiffness: 280, damping: 24, mass: 0.5 });
  const rotateY = useSpring(rawRotateY, { stiffness: 280, damping: 24, mass: 0.5 });

  useEffect(() => {
    if (reduced || typeof window === "undefined") return;
    const finePointer = window.matchMedia?.("(hover: hover) and (pointer: fine)").matches ?? false;
    if (!finePointer) return;
    const raf = window.requestAnimationFrame(() => setCanTilt(true));
    return () => window.cancelAnimationFrame(raf);
  }, [reduced]);

  const handleMouseMove = (e: MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    e.currentTarget.style.setProperty("--mx", `${px}px`);
    e.currentTarget.style.setProperty("--my", `${py}px`);

    if (canTilt && !reduced && rect.width > 0 && rect.height > 0) {
      const nx = (px / rect.width - 0.5) * 2;
      const ny = (py / rect.height - 0.5) * 2;
      rawRotateY.set(nx * tiltMaxDeg);
      rawRotateX.set(-ny * tiltMaxDeg);
    }
  };

  const handleMouseLeave = () => {
    rawRotateX.set(0);
    rawRotateY.set(0);
  };

  return (
    <motion.div
      onMouseMove={handleMouseMove}
      onMouseLeave={handleMouseLeave}
      style={
        canTilt && !reduced
          ? {
              rotateX,
              rotateY,
              transformPerspective: 920,
              transformStyle: "preserve-3d",
            }
          : undefined
      }
      className={`spotlight-card specular-top min-w-0 rounded-2xl border transition-colors duration-200 ${
        featured
          ? "border-[var(--brand)]/50 bg-[var(--surface-1)] shadow-[inset_0_1px_0_rgba(100,216,232,0.34),0_24px_64px_-24px_rgba(41,185,208,0.22)]"
          : "border-[var(--line)] bg-[var(--surface-1)] hover:border-[var(--line-strong)]"
      } ${className}`}
    >
      {children}
    </motion.div>
  );
}
