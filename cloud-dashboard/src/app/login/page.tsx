import { Suspense } from "react";
import { AuthLayout } from "@/components/auth";
import { LoginCard } from "@/components/LoginCard";
import { SkeletonCard } from "@/components/ui";

export default function LoginPage() {
  return (
    <AuthLayout>
      <Suspense fallback={<SkeletonCard />}>
        <LoginCard />
      </Suspense>
    </AuthLayout>
  );
}
