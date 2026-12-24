import type { Metadata } from "next";
import { Suspense } from "react";
import { AuthLayout } from "@/components/auth";
import { LoginCard } from "@/components/LoginCard";
import { SkeletonCard } from "@/components/ui";

export const metadata: Metadata = {
  title: "Sign In",
  robots: { index: false, follow: false },
};

export default function LoginPage() {
  return (
    <AuthLayout>
      <Suspense fallback={<SkeletonCard />}>
        <LoginCard />
      </Suspense>
    </AuthLayout>
  );
}
