import { cn } from "@/lib/utils";

/** The mark: Gaelic H-posts with the ball sailing over the bar. */
export function LogoMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" aria-hidden className={cn("size-6", className)}>
      <path
        d="M7 3.5v17M17 3.5v17M7 14h10"
        stroke="currentColor"
        strokeWidth="2.1"
      />
      <circle cx="12" cy="7.6" r="2.25" fill="var(--color-pitch)" />
    </svg>
  );
}

export function Logo({ className }: { className?: string }) {
  return (
    <span className={cn("inline-flex items-center gap-2", className)}>
      <LogoMark />
      <span className="display text-[16px] tracking-[-0.01em]">WrenEye</span>
    </span>
  );
}
