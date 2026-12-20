"use client";

import { useRef, type ReactNode } from "react";
import {
  motion,
  useReducedMotion,
  useScroll,
  useTransform,
} from "motion/react";

export interface HeroWordRevealProps {
  text: string;
  highlight?: string;
  className?: string;
}

export function HeroWordReveal({
  text,
  highlight,
  className = "",
}: HeroWordRevealProps) {
  const reduced = useReducedMotion();
  const baseWords = text.trim().split(/\s+/).filter(Boolean);
  const highlightWords = highlight ? highlight.trim().split(/\s+/).filter(Boolean) : [];

  if (reduced) {
    return (
      <h1 className={className}>
        <span>{text}</span>
        {highlight && (
          <>
            {" "}
            <span className="text-specular-gradient">{highlight}</span>
          </>
        )}
      </h1>
    );
  }

  return (
    <h1 className={className} aria-label={`${text}${highlight ? ` ${highlight}` : ""}`}>
      {baseWords.map((word, idx) => (
        <span key={`b-${word}-${idx}`} className="inline-block overflow-hidden align-bottom mr-[0.26em] pb-[0.06em]">
          <motion.span
            aria-hidden="true"
            initial={{ y: "92%", opacity: 0, filter: "blur(6px)" }}
            animate={{ y: "0%", opacity: 1, filter: "blur(0px)" }}
            transition={{
              duration: 0.56,
              delay: idx * 0.055,
              ease: [0.22, 1, 0.36, 1],
            }}
            className="inline-block will-change-transform"
          >
            {word}
          </motion.span>
        </span>
      ))}
      {highlightWords.map((word, idx) => {
        const order = baseWords.length + idx;
        return (
          <span
            key={`h-${word}-${idx}`}
            className={`inline-block overflow-hidden align-bottom pb-[0.06em] ${
              idx < highlightWords.length - 1 ? "mr-[0.26em]" : ""
            }`}
          >
            <motion.span
              aria-hidden="true"
              initial={{ y: "92%", opacity: 0, filter: "blur(6px)" }}
              animate={{ y: "0%", opacity: 1, filter: "blur(0px)" }}
              transition={{
                duration: 0.62,
                delay: order * 0.055,
                ease: [0.22, 1, 0.36, 1],
              }}
              className="inline-block text-specular-gradient will-change-transform"
            >
              {word}
            </motion.span>
          </span>
        );
      })}
    </h1>
  );
}

export interface PerspectiveStageProps {
  children: ReactNode;
  className?: string;
}

export function PerspectiveStage({ children, className = "" }: PerspectiveStageProps) {
  const ref = useRef<HTMLDivElement | null>(null);
  const reduced = useReducedMotion();
  const { scrollYProgress } = useScroll({
    target: ref,
    offset: ["start 92%", "center 42%"],
  });

  const rotateX = useTransform(scrollYProgress, [0, 1], [6.5, 0]);
  const scale = useTransform(scrollYProgress, [0, 1], [0.975, 1]);
  const y = useTransform(scrollYProgress, [0, 1], [14, 0]);

  if (reduced) {
    return <div className={className}>{children}</div>;
  }

  return (
    <div ref={ref} style={{ perspective: 1200 }} className={className}>
      <motion.div
        style={{ rotateX, scale, y, transformOrigin: "50% 0%" }}
        className="will-change-transform"
      >
        {children}
      </motion.div>
    </div>
  );
}

export interface SpringStaggerProps {
  children: ReactNode;
  className?: string;
  stagger?: number;
}

export function SpringStagger({
  children,
  className = "",
  stagger = 0.075,
}: SpringStaggerProps) {
  const reduced = useReducedMotion();
  if (reduced) {
    return <div className={className}>{children}</div>;
  }

  return (
    <motion.div
      initial="hidden"
      whileInView="visible"
      viewport={{ once: true, amount: 0.12 }}
      variants={{
        hidden: {},
        visible: {
          transition: { staggerChildren: stagger },
        },
      }}
      className={className}
    >
      {children}
    </motion.div>
  );
}

export interface SpringItemProps {
  children: ReactNode;
  className?: string;
}

export function SpringItem({ children, className = "" }: SpringItemProps) {
  const reduced = useReducedMotion();
  if (reduced) {
    return <div className={className}>{children}</div>;
  }

  return (
    <motion.div
      variants={{
        hidden: { opacity: 0, y: 18, scale: 0.985 },
        visible: {
          opacity: 1,
          y: 0,
          scale: 1,
          transition: { type: "spring", stiffness: 260, damping: 24, mass: 0.8 },
        },
      }}
      className={className}
    >
      {children}
    </motion.div>
  );
}

export interface SlidingTabPillProps {
  layoutId: string;
  className?: string;
}

export function SlidingTabPill({ layoutId, className = "" }: SlidingTabPillProps) {
  const reduced = useReducedMotion();
  return (
    <motion.span
      layoutId={reduced ? undefined : layoutId}
      aria-hidden="true"
      transition={{ type: "spring", stiffness: 380, damping: 30 }}
      className={`pointer-events-none absolute inset-0 rounded-[inherit] ${className}`}
    />
  );
}
