interface SutraLogoProps {
  size?: number;
  className?: string;
}

export function SutraLogo({ size = 32, className = "" }: SutraLogoProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="68 42 100 108"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={`shrink-0 ${className}`}
      aria-hidden="true"
    >
      <polygon
        points="118,50 158,73 158,119 118,142 78,119 78,73"
        fill="#111114"
        stroke="#27272A"
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
      <path
        d="M 140 72 L 106 72 C 92 72 92 96 108 96 L 128 96 C 144 96 144 120 130 120 L 96 120"
        fill="none"
        stroke="#F59E0B"
        strokeWidth="6.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M 108 96 L 128 96"
        fill="none"
        stroke="#FDE68A"
        strokeWidth="2"
        strokeLinecap="round"
      />
      <circle
        cx="140"
        cy="72"
        r="5.5"
        fill="#09090B"
        stroke="#F59E0B"
        strokeWidth="2.5"
      />
      <circle
        cx="118"
        cy="96"
        r="6.5"
        fill="#F59E0B"
        stroke="#09090B"
        strokeWidth="2"
      />
      <circle
        cx="96"
        cy="120"
        r="5.5"
        fill="#09090B"
        stroke="#F59E0B"
        strokeWidth="2.5"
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
        viewBox="68 42 100 108"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        aria-hidden="true"
      >
        <polygon
          points="118,50 158,73 158,119 118,142 78,119 78,73"
          fill="#111114"
          stroke="#27272A"
          strokeWidth="1.5"
          strokeLinejoin="round"
        />

        {/* Dim Base Thread */}
        <path
          d="M 140 72 L 106 72 C 92 72 92 96 108 96 L 128 96 C 144 96 144 120 130 120 L 96 120"
          fill="none"
          stroke="#F59E0B"
          strokeOpacity="0.25"
          strokeWidth="6.5"
          strokeLinecap="round"
          strokeLinejoin="round"
        />

        {/* Animated Saffron Pulse Traveling Along S-Thread */}
        <path
          d="M 140 72 L 106 72 C 92 72 92 96 108 96 L 128 96 C 144 96 144 120 130 120 L 96 120"
          fill="none"
          stroke="#F59E0B"
          strokeWidth="6.5"
          strokeLinecap="round"
          strokeLinejoin="round"
          strokeDasharray="42 124"
          className="sutra-thread-pulse"
        />

        <path
          d="M 108 96 L 128 96"
          fill="none"
          stroke="#FDE68A"
          strokeWidth="2"
          strokeLinecap="round"
        />

        {/* Sequential Vector Nodes */}
        <circle
          cx="140"
          cy="72"
          r="5.5"
          fill="#09090B"
          stroke="#F59E0B"
          strokeWidth="2.5"
          className="sutra-node-seq-1"
        />
        <circle
          cx="118"
          cy="96"
          r="6.5"
          fill="#F59E0B"
          stroke="#09090B"
          strokeWidth="2"
          className="sutra-node-seq-2"
        />
        <circle
          cx="96"
          cy="120"
          r="5.5"
          fill="#09090B"
          stroke="#F59E0B"
          strokeWidth="2.5"
          className="sutra-node-seq-3"
        />
      </svg>

      {label && (
        <span className="font-mono text-xs text-[#A1A1AA]">{label}</span>
      )}
    </div>
  );
}
