import { Suspense } from "react";
import { AuthCard } from "@/components/AuthCard";
import { AuthLayout } from "@/components/auth";
import { SkeletonCard } from "@/components/ui";

export const metadata = {
  title: "Create Account",
  robots: { index: false, follow: false },
};

export default function SignupPage() {
  return (
    <AuthLayout
      headline="Start building with persistent AI memory."
      description="Create a free Hobby workspace with 50,000 documents, 3 isolated collections, and 10 QPS per key—no credit card required."
    >
      <Suspense fallback={<SkeletonCard />}>
        <AuthCard initialMode="signup" />
      </Suspense>
    </AuthLayout>
  );
}
