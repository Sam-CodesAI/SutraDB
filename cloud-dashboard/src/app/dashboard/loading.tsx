import { SutraLoader } from "@/components/SutraLogo";

export default function DashboardLoading() {
  return (
    <div className="min-h-[60vh] flex items-center justify-center">
      <SutraLoader size="md" label="Loading workspace telemetry..." />
    </div>
  );
}
