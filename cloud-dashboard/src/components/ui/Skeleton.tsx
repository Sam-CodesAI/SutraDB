export interface SkeletonProps {
  className?: string;
}

export function Skeleton({ className = "h-4 w-full" }: SkeletonProps) {
  return (
    <div
      aria-hidden="true"
      className={`skeleton-shimmer rounded-lg ${className}`}
    />
  );
}

export function SkeletonCard({ className = "" }: SkeletonProps) {
  return (
    <div
      aria-hidden="true"
      className={`rounded-2xl border border-[var(--line)] bg-[var(--surface-1)] p-5 space-y-3 ${className}`}
    >
      <Skeleton className="h-3 w-24" />
      <Skeleton className="h-7 w-32" />
      <Skeleton className="h-3 w-44" />
    </div>
  );
}

export function SkeletonMetricRow({ count = 4 }: { count?: number }) {
  return (
    <div
      role="status"
      aria-label="Loading metrics"
      className={`grid grid-cols-1 gap-4 sm:grid-cols-2 ${
        count === 3 ? "lg:grid-cols-3" : count === 5 ? "lg:grid-cols-5" : "lg:grid-cols-4"
      }`}
    >
      {Array.from({ length: count }).map((_, idx) => (
        <SkeletonCard key={idx} />
      ))}
      <span className="sr-only">Loading metrics...</span>
    </div>
  );
}
