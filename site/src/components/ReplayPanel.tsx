import { AnimatePresence, motion, useInView, useReducedMotion } from "motion/react";
import { useEffect, useRef, useState } from "react";

/**
 * Broadcast-style product shot: the posts face-on, the ball's tracked
 * flight, a lower-third with the call and a to-scale plan inset.
 * Cycles Point → Wide → Off the post.
 */

type Pt = [number, number];

type Scenario = {
  id: string;
  title: string;
  meaning: string;
  color: string;
  curve: [Pt, Pt, Pt, Pt];
  bounce?: Pt;
  planX: number;
};

const SCENARIOS: Scenario[] = [
  {
    id: "point",
    title: "Point",
    meaning: "Over the bar, between the posts",
    color: "var(--color-pitch)",
    curve: [[110, 560], [300, 220], [520, 90], [640, 172]],
    planX: 108,
  },
  {
    id: "wide",
    title: "Wide",
    meaning: "Outside the right-hand post",
    color: "var(--color-wide)",
    curve: [[110, 560], [340, 200], [700, 80], [850, 150]],
    planX: 146,
  },
  {
    id: "post",
    title: "Off the post",
    meaning: "Back off the right-hand upright",
    color: "var(--color-post)",
    curve: [[110, 560], [320, 210], [580, 100], [694, 196]],
    bounce: [790, 330],
    planX: 120,
  },
];

const bez = ([p0, p1, p2, p3]: Scenario["curve"], t: number): Pt => {
  const u = 1 - t;
  const a = u * u * u, b = 3 * u * u * t, c = 3 * u * t * t, d = t * t * t;
  return [a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0], a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1]];
};

const pathD = (s: Scenario) => {
  const [p0, p1, p2, p3] = s.curve;
  return `M${p0} C${p1} ${p2} ${p3}` + (s.bounce ? ` L${s.bounce}` : "");
};

const GHOSTS = [0.2, 0.36, 0.52, 0.68, 0.84];
const EASE = [0.16, 1, 0.3, 1] as const;

export function ReplayPanel() {
  const [i, setI] = useState(0);
  const reduced = useReducedMotion();
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref, { margin: "-10%" });
  const s = SCENARIOS[i];

  useEffect(() => {
    if (reduced || !inView) return;
    const t = setTimeout(() => setI((n) => (n + 1) % SCENARIOS.length), 5200);
    return () => clearTimeout(t);
  }, [i, reduced, inView]);

  const end: Pt = s.bounce ?? s.curve[3];
  const dur = reduced ? 0 : 1.2;

  return (
    <div ref={ref} className="relative overflow-hidden border border-white/15 bg-[#0d100e]">
      <svg viewBox="0 0 1200 560" preserveAspectRatio="xMidYMid slice" className="block aspect-[4/3] w-full sm:aspect-[1200/560]" role="img" aria-label={`Example replay: ${s.title.toLowerCase()}`}>
        <defs>
          <pattern id="net" width="16" height="16" patternUnits="userSpaceOnUse">
            <path d="M16 0H0V16" fill="none" stroke="white" strokeOpacity="0.07" />
          </pattern>
          <pattern id="mow" width="160" height="90" patternUnits="userSpaceOnUse">
            <rect width="80" height="90" fill="#0f1d14" />
            <rect x="80" width="80" height="90" fill="#0d1911" />
          </pattern>
        </defs>
        <rect y="470" width="1200" height="90" fill="url(#mow)" />
        <line x1="0" x2="1200" y1="470" y2="470" stroke="white" strokeOpacity="0.45" strokeWidth="2" />
        <rect x="500" y="330" width="200" height="140" fill="url(#net)" />
        <g stroke="#eef1ec" strokeWidth="7">
          <line x1="500" y1="470" x2="500" y2="40" />
          <line x1="700" y1="470" x2="700" y2="40" />
          <line x1="500" y1="330" x2="700" y2="330" />
        </g>

        <AnimatePresence mode="wait">
          <motion.g key={s.id} exit={{ opacity: 0 }} transition={{ duration: 0.25 }}>
            <motion.path
              d={pathD(s)}
              fill="none"
              stroke={s.color}
              strokeWidth="2.5"
              initial={{ pathLength: reduced ? 1 : 0 }}
              animate={{ pathLength: 1 }}
              transition={{ duration: dur, ease: EASE }}
            />
            {GHOSTS.map((t, n) => {
              const [x, y] = bez(s.curve, t);
              return (
                <motion.circle
                  key={n}
                  cx={x}
                  cy={y}
                  r={15 - n * 1.5}
                  fill="white"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 0.08 + n * 0.05 }}
                  transition={{ delay: reduced ? 0 : t * dur, duration: 0.2 }}
                />
              );
            })}
            <motion.g initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: dur * 0.95, duration: 0.25 }}>
              <circle cx={end[0]} cy={end[1]} r="9" fill="#f4f6f1" />
              <rect x={end[0] - 18} y={end[1] - 18} width="36" height="36" fill="none" stroke={s.color} strokeWidth="2" />
            </motion.g>
          </motion.g>
        </AnimatePresence>
      </svg>

      {/* Bug */}
      <div className="absolute top-3 left-3 flex items-stretch text-[10px] font-bold tracking-[0.12em] uppercase sm:top-5 sm:left-5 sm:text-[11px]">
        <span className="bg-paper px-2 py-1 text-ink sm:px-2.5">WrenEye</span>
        <span className="flex items-center gap-1.5 bg-black/60 px-2 py-1 text-white/80 sm:px-2.5">
          <span className="size-1.5 animate-pulse bg-red-500" />
          Replay
        </span>
      </div>

      {/* Lower third */}
      <div className="absolute bottom-3 left-3 sm:bottom-6 sm:left-6">
        <AnimatePresence mode="wait">
          <motion.div
            key={s.id}
            initial={reduced ? false : { clipPath: "inset(0 100% 0 0)" }}
            animate={{ clipPath: "inset(0 0% 0 0)" }}
            exit={{ clipPath: "inset(0 0 0 100%)" }}
            transition={{ duration: 0.45, delay: reduced ? 0 : dur * 0.9, ease: EASE }}
          >
            <p
              className="display px-3 py-1.5 text-[20px] text-ink sm:px-5 sm:py-2.5 sm:text-[40px]"
              style={{ background: s.color }}
            >
              {s.title}
            </p>
            <p className="bg-black/75 px-3 py-1 text-[11px] text-white/80 sm:px-5 sm:py-1.5 sm:text-[13px]">{s.meaning}</p>
          </motion.div>
        </AnimatePresence>
      </div>

      {/* Plan inset */}
      <div className="absolute right-6 bottom-6 hidden w-[200px] border border-white/15 bg-black/60 p-3 backdrop-blur-sm md:block">
        <p className="mb-1.5 text-[10px] font-bold tracking-[0.12em] text-white/50 uppercase">Plan, to scale</p>
        <svg viewBox="0 0 200 92" className="h-auto w-full">
          <line x1="12" x2="188" y1="28" y2="28" stroke="white" strokeOpacity="0.3" />
          <rect x="77" y="25" width="6" height="6" fill="#eef1ec" />
          <rect x="117" y="25" width="6" height="6" fill="#eef1ec" />
          <motion.path
            key={s.id}
            d={s.bounce ? `M64 88 L${s.planX - 2} 30 L150 70` : `M64 88 L${s.planX} 28 L${s.planX + (s.planX - 64) * 0.35} 6`}
            fill="none"
            stroke={s.color}
            strokeWidth="2"
            initial={{ pathLength: reduced ? 1 : 0 }}
            animate={{ pathLength: 1 }}
            transition={{ duration: dur, ease: EASE }}
          />
        </svg>
      </div>
    </div>
  );
}
