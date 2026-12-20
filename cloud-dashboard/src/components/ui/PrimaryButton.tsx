import Link from "next/link";
import type { ComponentProps, ReactNode } from "react";

type ButtonSize = "sm" | "md" | "lg";

const SIZE_CLASSES: Record<ButtonSize, string> = {
  sm: "px-3 py-1.5 text-xs gap-1.5",
  md: "px-4 py-2 text-sm gap-2",
  lg: "px-5 py-2.5 text-sm gap-2",
};

const BASE_CLASSES =
  "btn-primary-brand inline-flex items-center justify-center rounded-[10px] font-semibold whitespace-nowrap shrink-0 " +
  "bg-[var(--brand)] text-[var(--canvas)] transition-all duration-200 " +
  "hover:bg-[var(--brand-strong)] hover:shadow-[0_0_24px_-6px_var(--brand)] " +
  "active:scale-[0.98] disabled:opacity-50 disabled:cursor-not-allowed disabled:hover:shadow-none cursor-pointer";

type PrimaryAsButton = ComponentProps<"button"> & {
  href?: undefined;
  size?: ButtonSize;
  children: ReactNode;
};

type PrimaryAsLink = ComponentProps<"a"> & {
  href: string;
  external?: boolean;
  size?: ButtonSize;
  children: ReactNode;
};

export type PrimaryButtonProps = PrimaryAsButton | PrimaryAsLink;

export function PrimaryButton(props: PrimaryButtonProps) {
  if (typeof props.href === "string") {
    const { href, external, size = "md", className = "", children, ...rest } = props;
    const classes = `${BASE_CLASSES} ${SIZE_CLASSES[size]} ${className}`;
    if (external) {
      return (
        <a
          href={href}
          target="_blank"
          rel="noopener noreferrer"
          className={classes}
          {...rest}
        >
          {children}
        </a>
      );
    }
    return (
      <Link href={href} className={classes} {...rest}>
        {children}
      </Link>
    );
  }

  const { size = "md", className = "", type = "button", children, ...rest } = props;
  return (
    <button
      type={type}
      className={`${BASE_CLASSES} ${SIZE_CLASSES[size]} ${className}`}
      {...rest}
    >
      {children}
    </button>
  );
}
