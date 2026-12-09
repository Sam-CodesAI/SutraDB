import { Suspense } from "react";
import { LoginCard } from "@/components/LoginCard";

function LoginCardSkeleton() {
  return (
    <div className="w-full max-w-md rounded-lg border border-[#27272A] bg-[#111114] p-8 animate-pulse">
      <div className="h-10 w-48 rounded bg-[#18181C]" />
      <div className="mt-6 h-11 w-full rounded bg-[#18181C]" />
      <div className="mt-6 h-20 w-full rounded bg-[#18181C]" />
    </div>
  );
}

export default function LoginPage() {
  return (
    <div className="min-h-screen bg-[#09090B] px-4 py-12 flex items-center justify-center">
      <Suspense fallback={<LoginCardSkeleton />}>
        <LoginCard />
      </Suspense>
    </div>
  );
}
