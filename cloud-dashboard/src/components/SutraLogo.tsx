import { useId } from "react";

interface SutraLogoProps {
  size?: number;
  className?: string;
}

export function SutraLogo({ size = 32, className = "" }: SutraLogoProps) {
  const uid = useId().replace(/:/g, "");
  const glowId = `sutra-glow-${uid}`;

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 40 40"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={`shrink-0 ${className}`}
      aria-hidden="true"
    >
      <defs>
        <radialGradient id={glowId} cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#F59E0B" stopOpacity="0.45" />
          <stop offset="100%" stopColor="#F59E0B" stopOpacity="0" />
        </radialGradient>
      </defs>

      {/* Hexagonal Obsidian Badge */}
      <path
        d="M18.6 2.8 C19.45 2.3 20.55 2.3 21.4 2.8 L34.2 10.2 C35.05 10.7 35.5 11.6 35.5 12.6 L35.5 27.4 C35.5 28.4 35.05 29.3 34.2 29.8 L21.4 37.2 C20.55 37.7 19.45 37.7 18.6 37.2 L5.8 29.8 C4.95 29.3 4.5 28.4 4.5 27.4 L4.5 12.6 C4.5 11.6 4.95 10.7 5.8 10.2 Z"
        fill="#111114"
        stroke="#27272A"
        strokeWidth="1.5"
      />

      {/* S-Curve Vector Thread */}
      <path
        d="M 12.5 27.5 C 12.5 17, 27.5 23, 27.5 12.5"
        stroke="#F59E0B"
        strokeWidth="2.5"
        strokeLinecap="round"
      />

      {/* Center Highlight Bridge */}
      <path
        d="M 16.5 22.8 C 18.2 20.5, 21.8 19.5, 23.5 17.2"
        stroke="#FDE68A"
        strokeWidth="1.25"
        strokeLinecap="round"
        strokeOpacity="0.85"
      />

      {/* Center Glowing Vector Node */}
      <circle cx="20" cy="20" r="6" fill={`url(#${glowId})`} />
      <circle cx="20" cy="20" r="3.4" fill="#F59E0B" />

      {/* Endpoint Vector Nodes */}
      <circle
        cx="27.5"
        cy="12.5"
        r="3.1"
        fill="#09090B"
        stroke="#F59E0B"
        strokeWidth="2"
      />
      <circle
        cx="12.5"
        cy="27.5"
        r="3.1"
        fill="#09090B"
        stroke="#F59E0B"
        strokeWidth="2"
      />
    </svg>
  );
}

interface SutraLoaderProps {
  label?: string;
  size?: "sm" | "md" | "lg";
  className?: string;
}

const LOADER_SIZES: Record<NonNullable<SutraLoaderProps["size"]>, number> = {
  sm: 28,
  md: 44,
  lg: 60,
};

export function SutraLoader({
  label = "Loading SutraDB Cloud...",
  size = "md",
  className = "",
}: SutraLoaderProps) {
  const px = LOADER_SIZES[size];

  return (
    <div
      role="status"
      aria-live="polite"
      className={`inline-flex flex-col items-center justify-center gap-3 ${className}`}
    >
      <svg
        width={px}
        height={px}
        viewBox="0 0 40 40"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        aria-hidden="true"
      >
        <path
          d="M18.6 2.8 C19.45 2.3 20.55 2.3 21.4 2.8 L34.2 10.2 C35.05 10.7 35.5 11.6 35.5 12.6 L35.5 27.4 C35.5 28.4 35.05 29.3 34.2 29.8 L21.4 37.2 C20.55 37.7 19.45 37.7 18.6 37.2 L5.8 29.8 C4.95 29.3 4.5 28.4 4.5 27.4 L4.5 12.6 C4.5 11.6 4.95 10.7 5.8 10.2 Z"
          fill="#111114"
          stroke="#27272A"
          strokeWidth="1.5"
        />

        {/* Dim Base Thread */}
        <path
          d="M 12.5 27.5 C 12.5 17, 27.5 23, 27.5 12.5"
          stroke="#F59E0B"
          strokeOpacity="0.25"
          strokeWidth="2.5"
          strokeLinecap="round"
        />

        {/* Animated Saffron Pulse Traveling Along S-Thread */}
        <path
          d="M 12.5 27.5 C 12.5 17, 27.5 23, 27.5 12.5"
          stroke="#F59E0B"
          strokeWidth="2.6"
          strokeLinecap="round"
          strokeDasharray="12 24"
          className="sutra-thread-pulse"
        />

        {/* Sequential Vector Nodes */}
        <circle
          cx="12.5"
          cy="27.5"
          r="3.1"
          fill="#09090B"
          stroke="#F59E0B"
          strokeWidth="2"
          className="sutra-node-seq-1"
        />
        <circle
          cx="20"
          cy="20"
          r="3.5"
          fill="#F59E0B"
          className="sutra-node-seq-2"
        />
        <circle
          cx="27.5"
          cy="12.5"
          r="3.1"
          fill="#09090B"
          stroke="#F59E0B"
          strokeWidth="2"
          className="sutra-node-seq-3"
        />
      </svg>

      {label && (
        <span className="font-mono text-xs text-[#A1A1AA]">{label}</span>
      )}
    </div>
  );
}
