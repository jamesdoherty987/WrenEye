import { animate, useInView } from "motion/react";
import { MoveHorizontal } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { CALLS } from "@/shots";
import { cn } from "@/lib/utils";
import { useStill } from "./Clip";
import { Heading } from "./Heading";

/* Metres from the middle of the goal: inside face of the right post, its width, a football's radius. */
const HALF = 3.25;
const POST = 0.15;
const R = 0.11;
const FROM = 2.72;
const TO = 3.93;
const MIDDLE = (FROM + TO) / 2;
const START = 3.06;
const TALL = 0.62;

/** A point needs the whole ball inside the post, a wide needs all of it past the outside. */
function judge(x: number) {
  const inside = Math.round((HALF - (x + R)) * 100);
  const outside = Math.round((x - R - (HALF + POST)) * 100);
  if (inside > 0) return { call: CALLS.goal, why: `Inside the post by ${inside} cm` };
  if (outside > 0) return { call: CALLS.wide, why: `Outside the post by ${outside} cm` };
  return { call: CALLS.post, why: "Part of the ball is over the post" };
}

/** Drag the ball across the post and the call changes. */
export function TryIt() {
  const box = useRef<HTMLDivElement>(null);
  const svg = useRef<SVGSVGElement>(null);
  const grab = useRef<number | null>(null);
  const pass = useRef<{ stop: () => void } | null>(null);
  const [x, setX] = useState(START);
  const [touched, setTouched] = useState(false);
  const still = useStill();
  const seen = useInView(box, { once: true, amount: 0.6 });
  const { call, why } = judge(x);

  /** Keeps the whole ball in the picture, which shows less of the goal line on a phone. */
  const clamp = (to: number) => {
    const el = svg.current!;
    const reach = el.clientWidth / el.getScreenCTM()!.a / 2 - R - 0.02;
    return Math.min(MIDDLE + reach, TO, Math.max(MIDDLE - reach, FROM, to));
  };

  // One slow pass on arrival, to show that the ball moves
  useEffect(() => {
    if (!seen || still) return;
    pass.current = animate(0, 1, {
      duration: 3.2,
      delay: 0.3,
      ease: "easeInOut",
      onUpdate: (t) => setX(clamp(START + 0.6 * Math.sin(Math.PI * t))),
    });
    return () => pass.current?.stop();
  }, [seen, still]);

  const metres = (clientX: number) => {
    const m = svg.current!.getScreenCTM()!;
    return (clientX - m.e) / m.a;
  };
  const move = (to: number) => {
    pass.current?.stop();
    setTouched(true);
    setX(clamp(to));
  };

  return (
    <section id="try" className="border-y border-white/12 bg-ink-2 py-24 sm:py-36">
      <div className="mx-auto max-w-7xl px-5 sm:px-8">
        <div className="flex flex-col gap-5 lg:flex-row lg:items-end lg:justify-between lg:gap-12">
          <Heading>Drag the ball. See the call.</Heading>
          <p className="max-w-md text-[17px] leading-relaxed text-pretty text-white/65">
            A point needs the whole ball inside the post. A wide needs all of it outside. Anything between is off the
            post.
          </p>
        </div>

        <div
          ref={box}
          className={cn(
            "relative mt-12 cursor-grab touch-pan-y overflow-hidden bg-ink select-none active:cursor-grabbing sm:mt-16",
            "has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-3 has-[:focus-visible]:outline-pitch",
          )}
          onPointerDown={(e) => {
            const at = metres(e.clientX);
            // Take hold of the ball where it was touched, or bring it to the pointer
            grab.current = Math.abs(at - x) < R * 1.4 ? at - x : 0;
            e.currentTarget.setPointerCapture(e.pointerId);
            move(at - grab.current);
          }}
          onPointerMove={(e) => grab.current != null && move(metres(e.clientX) - grab.current)}
          onPointerUp={() => (grab.current = null)}
          onPointerCancel={() => (grab.current = null)}
        >
          <svg
            ref={svg}
            viewBox={`${FROM - 0.12} ${-TALL / 2} ${TO - FROM + 0.24} ${TALL}`}
            preserveAspectRatio="xMidYMid slice"
            className="block h-[260px] w-full sm:h-[460px]"
            aria-hidden
          >
            <defs>
              <linearGradient id="post" x1="0" x2="1">
                <stop offset="0" stopColor="#b9c0b7" />
                <stop offset="0.35" stopColor="#f6f8f4" />
                <stop offset="1" stopColor="#8f978d" />
              </linearGradient>
              <radialGradient id="leather" cx="0.36" cy="0.3" r="0.8">
                <stop offset="0" stopColor="#ffffff" />
                <stop offset="0.6" stopColor="#e3e7e0" />
                <stop offset="1" stopColor="#9aa298" />
              </radialGradient>
            </defs>
            <rect x="0" y="-2" width={HALF} height="4" fill="var(--color-pitch)" opacity={call === CALLS.goal ? 0.16 : 0.06} className="transition-opacity duration-200" />
            <rect x={HALF + POST} y="-2" width="4" height="4" fill="var(--color-wide)" opacity={call === CALLS.wide ? 0.14 : 0.03} className="transition-opacity duration-200" />
            {Array.from({ length: 21 }, (_, n) => 2.3 + n * 0.1).map((g) => (
              <line key={g} x1={g} x2={g} y1="-2" y2="2" stroke="white" strokeOpacity="0.06" strokeWidth="0.0015" />
            ))}
            <rect x={HALF} y="-2" width={POST} height="4" fill="url(#post)" />
            <g transform={`translate(${x} 0)`}>
              <circle r={R} fill="url(#leather)" />
              <g fill="none" stroke="#1c211c" strokeOpacity="0.55" strokeWidth="0.0035">
                <path d="M-0.106 -0.03Q0 0.012 0.106 -0.03M-0.1 0.045Q0 0.085 0.1 0.045M-0.034 -0.012L-0.045 -0.1M0.034 -0.012L0.045 -0.1M0 0.066V0.11" />
              </g>
              <circle r={R + 0.004} fill="none" stroke={call.color} strokeWidth="0.009" />
              {/* The ball's own edges, carried up and down to compare with the post */}
              {[-R, R].map((e) => (
                <line key={e} x1={e} x2={e} y1="-2" y2="2" stroke={call.color} strokeOpacity="0.6" strokeWidth="0.0025" strokeDasharray="0.012 0.012" />
              ))}
            </g>
          </svg>

          <div className="pointer-events-none absolute top-0 left-0">
            <p className="display w-fit px-3.5 py-2 text-[26px] text-ink sm:px-5 sm:py-3 sm:text-[48px]" style={{ background: call.color }}>
              {call.title}
            </p>
            <p className="w-fit bg-black/80 px-3.5 py-2 text-[14px] text-white/90 tabular-nums sm:px-5 sm:text-[16px]">{why}</p>
          </div>
          <p
            className={cn(
              "pointer-events-none absolute right-3 bottom-3 flex items-center gap-2 bg-black/70 px-3 py-2 text-[14px] text-white/85 transition-opacity duration-300 sm:right-5 sm:bottom-5",
              touched && "opacity-0",
            )}
          >
            <MoveHorizontal className="size-4" aria-hidden /> Drag the ball
          </p>
          <input
            type="range"
            className="sr-only"
            aria-label="Where the ball crosses, next to the right post"
            aria-valuetext={`${call.title}. ${why}`}
            min={FROM}
            max={TO}
            step={0.01}
            value={x}
            onChange={(e) => move(+e.target.value)}
          />
        </div>
        <p className="mt-3 text-[14px] text-white/55">The right post from the pitch. Post and ball drawn to scale.</p>
      </div>
    </section>
  );
}
