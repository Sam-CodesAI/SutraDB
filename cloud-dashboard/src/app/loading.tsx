import { SutraLoader } from "@/components/SutraLogo";

export default function RootLoading() {
  return (
    <div className="min-h-screen bg-[var(--canvas)] flex items-center justify-center px-4">
      <SutraLoader size="lg" label="Connecting to SutraDB Cloud..." />
    </div>
  );
}
