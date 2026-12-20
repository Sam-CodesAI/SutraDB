import { Check } from "lucide-react";

export interface OnboardingStepperProps {
  currentStep: 1 | 2 | 3;
}

const STEPS = [
  { num: 1, title: "Workspace", caption: "Identity & slug" },
  { num: 2, title: "Quick setup", caption: "Dimension & launch" },
  { num: 3, title: "Provision", caption: "Ready to build" },
] as const;

export function OnboardingStepper({ currentStep }: OnboardingStepperProps) {
  return (
    <nav aria-label="Onboarding progress" className="w-full">
      <ol className="grid grid-cols-3 gap-2 sm:gap-3">
        {STEPS.map((s) => {
          const done = currentStep > s.num;
          const active = currentStep === s.num;
          return (
            <li
              key={s.num}
              aria-current={active ? "step" : undefined}
              className={`rounded-xl border px-3 py-2.5 transition-colors ${
                done
                  ? "border-[var(--success)]/35 bg-[var(--success)]/8"
                  : active
                    ? "border-[var(--brand)]/45 bg-[var(--brand)]/10"
                    : "border-[var(--line)] bg-[var(--surface-1)]"
              }`}
            >
              <div className="flex items-center gap-2">
                <span
                  className={`inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full font-mono text-[11px] font-semibold ${
                    done
                      ? "bg-[var(--success)] text-[#04140D]"
                      : active
                        ? "bg-[var(--brand)] text-[#041418]"
                        : "bg-[var(--surface-2)] text-[var(--text-tertiary)]"
                  }`}
                >
                  {done ? <Check className="h-3 w-3" aria-hidden="true" /> : s.num}
                </span>
                <span
                  className={`truncate text-xs font-medium ${
                    active || done ? "text-[var(--text)]" : "text-[var(--text-tertiary)]"
                  }`}
                >
                  {s.title}
                </span>
              </div>
              <p className="mt-1 hidden sm:block truncate font-mono text-[10px] text-[var(--text-tertiary)]">
                {s.caption}
              </p>
            </li>
          );
        })}
      </ol>
    </nav>
  );
}
