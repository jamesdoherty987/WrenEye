import { AnimatePresence, motion, useInView, useScroll, useTransform } from "motion/react";
import { useEffect, useRef, useState } from "react";
import { HERO_SHOTS } from "@/shots";
import { cn } from "@/lib/utils";
import { Clip, useStill } from "./Clip";
import { ContactButton } from "./ContactButton";
import { PauseButton } from "./PauseButton";

export function Hero() {
  return (
    <section className="pt-26 sm:pt-32">
      <div className="mx-auto grid max-w-7xl gap-7 px-5 sm:px-8 lg:grid-cols-[1fr_380px] lg:items-end lg:gap-10">
        <h1 className="hero-in display text-[clamp(35px,9.4vw,60px)] sm:whitespace-nowrap lg:text-[clamp(48px,5vw,70px)]">
          Point or wide?
          <br />
          <span className="text-pitch">Know for sure.</span>
        </h1>
        <div className="hero-in [--d:90ms]">
          <p className="max-w-lg text-[17px] leading-relaxed text-pretty text-white/70">
            Scorejury brings camera score calls to the club ground. Two cameras on the posts call every shot at goal, with
            the replay at the sideline in seconds.
          </p>
          <div className="mt-6 flex flex-wrap items-center gap-x-7 gap-y-3">
            <ContactButton />
            <a href="#how" className="py-2 text-[15px] font-semibold text-white/80 underline decoration-white/25 underline-offset-[6px] transition-colors hover:text-white hover:decoration-white">
              See how it works
            </a>
          </div>
        </div>
      </div>
      <Stage />
    </section>
  );
}

/** The four calls, one clip each, in turn. The picture grows to the full width as you scroll to it. */
function Stage() {
  const ref = useRef<HTMLDivElement>(null);
  const bars = useRef<(HTMLSpanElement | null)[]>([]);
  const [at, setAt] = useState(0);
  const [called, setCalled] = useState(false);
  const [paused, setPaused] = useState(false);
  // The other clips wait until the page has settled
  const [rest, setRest] = useState(false);
  const still = useStill();
  const inView = useInView(ref, { amount: 0.2 });
  const { scrollYProgress } = useScroll({ target: ref, offset: ["start 0.36", "start 0.08"] });
  const inset = useTransform(scrollYProgress, [0, 1], ["var(--gutter)", "0px"]);

  useEffect(() => {
    const t = setTimeout(() => setRest(true), 1500);
    return () => clearTimeout(t);
  }, []);

  const go = (n: number) => {
    setAt(n);
    setCalled(false);
  };
  const shot = HERO_SHOTS[at];
  const showCall = called || still;

  return (
    <motion.div
      ref={ref}
      className="hero-in relative mt-9 [--d:180ms] [--gutter:20px] sm:mt-12 sm:[--gutter:max(32px,calc((100vw-80rem)/2+32px))]"
      style={{ paddingInline: still ? "var(--gutter)" : inset }}
    >
      <div className="relative overflow-hidden bg-ink-3">
        <div className="relative aspect-[4/5] sm:aspect-video sm:max-h-[92svh] sm:w-full">
          {HERO_SHOTS.map((s, n) =>
            n === 0 || n === at || rest ? (
              <Clip
                key={s.id}
                id={s.id}
                eager={n === 0 || (rest && n === (at + 1) % HERO_SHOTS.length)}
                play={n === at && inView && !paused}
                restart={n === at}
                onTime={(t, length) => {
                  if (n !== at) return;
                  const bar = bars.current[n];
                  if (bar) bar.style.transform = `scaleX(${Math.min(1, t / length)})`;
                  if (t >= s.callAt !== called) setCalled(t >= s.callAt);
                }}
                onEnded={() => go((at + 1) % HERO_SHOTS.length)}
                className={cn(
                  "absolute inset-0 size-full object-[51%_50%] transition-opacity duration-500",
                  n === at ? "opacity-100" : "opacity-0",
                )}
              />
            ) : null,
          )}
          <div className="absolute top-0 right-0 flex">
            <p className="flex h-11 items-center bg-black/55 px-3.5 text-[13px] font-medium text-white/85 backdrop-blur-md">
              Simulated shot
            </p>
            {still ? null : <PauseButton paused={paused} onToggle={() => setPaused((p) => !p)} className="border-l border-white/10" />}
          </div>

          <div className="absolute top-11 left-0 sm:top-0">
            <AnimatePresence mode="wait">
              {showCall ? (
                <motion.div
                  key={shot.id}
                  initial={{ clipPath: "inset(0 100% 0 0)" }}
                  animate={{ clipPath: "inset(0 0% 0 0)" }}
                  exit={{ opacity: 0, transition: { duration: 0.15 } }}
                  transition={{ duration: 0.45, ease: [0.16, 1, 0.3, 1] }}
                >
                  <p className="display w-fit px-3.5 py-2 text-[26px] text-ink sm:px-5 sm:py-3 sm:text-[48px]" style={{ background: shot.call.color }}>
                    {shot.call.title}
                  </p>
                  <p className="w-fit bg-black/80 px-3.5 py-2 text-[14px] text-white/90 sm:px-5 sm:text-[16px]">{shot.detail}</p>
                </motion.div>
              ) : null}
            </AnimatePresence>
          </div>
        </div>

        <div role="group" aria-label="Choose a call to watch" className="grid grid-cols-2 bg-ink-2 sm:grid-cols-4">
          {HERO_SHOTS.map((s, n) => (
            <button
              key={s.id}
              type="button"
              aria-pressed={n === at}
              onClick={() => {
                go(n);
                setPaused(false);
              }}
              className={cn(
                "relative flex cursor-pointer items-center gap-3 px-4 py-4 text-left text-[15px] font-semibold transition-colors -outline-offset-2 sm:px-6 sm:py-5 sm:text-[16px]",
                n === at ? "bg-ink-3 text-white" : "text-white/60 hover:text-white",
              )}
            >
              <span className="size-2.5 shrink-0" style={{ background: s.call.color }} aria-hidden />
              {s.title}
              <span aria-hidden className="absolute inset-x-0 top-0 h-0.5 overflow-hidden bg-white/10">
                {n === at ? (
                  <span
                    ref={(el) => {
                      bars.current[n] = el;
                    }}
                    className="block h-full origin-left"
                    style={{ background: s.call.color, transform: still ? undefined : "scaleX(0)" }}
                  />
                ) : null}
              </span>
            </button>
          ))}
        </div>
      </div>
    </motion.div>
  );
}
