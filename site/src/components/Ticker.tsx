const ITEMS = [
  ["Point", "var(--color-pitch)"],
  ["Wide", "var(--color-wide)"],
  ["Off the post", "var(--color-post)"],
  ["Still in play", "rgba(255,255,255,0.5)"],
] as const;

/** Scoreboard strip of the four calls. */
export function Ticker() {
  const row = [...ITEMS, ...ITEMS];
  return (
    <div aria-hidden className="overflow-hidden border-y border-white/15 py-3 sm:py-4">
      <div className="ticker">
        {[0, 1].map((k) => (
          <div key={k} className="flex shrink-0">
            {row.map(([t, c], n) => (
              <span key={n} className="display flex items-center gap-5 pr-5 text-[18px] text-white sm:gap-7 sm:pr-7 sm:text-[26px]">
                {t}
                <span className="size-1.5 sm:size-2" style={{ background: c }} />
              </span>
            ))}
          </div>
        ))}
      </div>
    </div>
  );
}
