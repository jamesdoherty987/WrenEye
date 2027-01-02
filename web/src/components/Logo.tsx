/** The mark: GAA posts with the ball over the bar. Same drawing as public/favicon.svg. */
export function LogoMark({ className = "h-6 w-auto" }: { className?: string }) {
  return (
    <svg viewBox="9.3 6.5 13.4 19" aria-hidden className={`shrink-0 ${className}`}>
      <path d="M10.5 6.5v19M21.5 6.5v19M10.5 18.5h11" stroke="currentColor" strokeWidth="2.4" fill="none" />
      <circle cx="16" cy="11.4" r="2.6" className="fill-pitch" />
    </svg>
  );
}
