import Link from "next/link";
import type { ComponentProps, ReactNode } from "react";

type ButtonSize = "sm" | "md" | "lg";
type SecondaryTone = "default" | "quiet";

const SIZE_CLASSES: Record<ButtonSize, string> = {
  sm: "px-3 py-1.5 text-xs gap-1.5",
  md: "px-4 py-2 text-sm gap-2",
  lg: "px-5 py-2.5 text-sm gap-2",
};

const TONE_CLASSES: Record<SecondaryTone, string> = {
  default:
    "border border-[var(--line-strong)] bg-[var(--surface-1)] text-[var(--text)] " +
    "hover:bg-[var(--surface-2)] hover:border-[var(--brand)]/45",
  quiet:
    "border border-transparent bg-transparent text-[var(--text-secondary)] " +
    "hover:bg-[var(--surface-2)] hover:text-[var(--text)]",
};

const BASE_CLASSES =
  "inline-flex items-center justify-center rounded-[10px] font-medium whitespace-nowrap shrink-0 " +
  "transition-all duration-200 active:scale-[0.98] disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer";

type SecondaryAsButton = ComponentProps<"button"> & {
  href?: undefined;
  size?: ButtonSize;
  tone?: SecondaryTone;
  children: ReactNode;
};

type SecondaryAsLink = ComponentProps<"a"> & {
  href: string;
  external?: boolean;
  size?: ButtonSize;
  tone?: SecondaryTone;
  children: ReactNode;
};

export type SecondaryButtonProps = SecondaryAsButton | SecondaryAsLink;

export function SecondaryButton(props: SecondaryButtonProps) {
  if (typeof props.href === "string") {
    const {
      href,
      external,
      size = "md",
      tone = "default",
      className = "",
      children,
      ...rest
    } = props;
    const classes = `${BASE_CLASSES} ${SIZE_CLASSES[size]} ${TONE_CLASSES[tone]} ${className}`;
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

  const {
    size = "md",
    tone = "default",
    className = "",
    type = "button",
    children,
    ...rest
  } = props;
  return (
    <button
      type={type}
      className={`${BASE_CLASSES} ${SIZE_CLASSES[size]} ${TONE_CLASSES[tone]} ${className}`}
      {...rest}
    >
      {children}
    </button>
  );
}
