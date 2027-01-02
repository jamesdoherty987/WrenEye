import { cn } from "@/lib/utils";

/** The mark: GAA posts with the ball over the bar. Same drawing as public/favicon.svg. */
export function LogoMark({ className }: { className?: string }) {
  return (
    <svg viewBox="9.3 6.5 13.4 19" aria-hidden className={cn("h-5 w-auto shrink-0 sm:h-6", className)}>
      <path d="M10.5 6.5v19M21.5 6.5v19M10.5 18.5h11" stroke="currentColor" strokeWidth="2.4" fill="none" />
      <circle cx="16" cy="11.4" r="2.6" className="fill-pitch" />
    </svg>
  );
}

export function Logo({ className }: { className?: string }) {
  return (
    <span className={cn("inline-flex items-center gap-2 sm:gap-3", className)}>
      <LogoMark />
      <span className="display text-[16px] max-[359px]:hidden tracking-[-0.01em]">Scorejury</span>
    </span>
  );
}
