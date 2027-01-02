import { useInView } from "motion/react";
import { useRef, useState } from "react";
import { TEST_SHOTS } from "@/shots";
import { Clip, useStill } from "./Clip";
import { Heading } from "./Heading";
import { PauseButton } from "./PauseButton";
import { BlurFade } from "./ui/blur-fade";

export function TestShots() {
  const [paused, setPaused] = useState(false);
  const still = useStill();
  return (
    <section id="shots" className="py-24 sm:py-36">
      <div className="mx-auto max-w-7xl px-5 sm:px-8">
        <div className="flex flex-col gap-5 lg:flex-row lg:items-end lg:justify-between lg:gap-12">
          <Heading>Simulated in all weathers.</Heading>
          <div className="flex items-end gap-5">
            <p className="max-w-md text-[17px] leading-relaxed text-pretty text-white/65">
              We build shots on a computer-made pitch and run Scorejury's tracking on them. These are simulations, not match
              footage.
            </p>
            {still ? null : <PauseButton paused={paused} onToggle={() => setPaused((p) => !p)} className="shrink-0 bg-ink-3" />}
          </div>
        </div>
        <ul className="mt-12 grid gap-x-4 gap-y-9 sm:mt-16 sm:grid-cols-2 lg:grid-cols-3 lg:gap-x-5 lg:gap-y-11">
          {TEST_SHOTS.map((s, n) => (
            <li key={s.id}>
              <BlurFade delay={(n % 3) * 0.06}>
                <Tile shot={s} paused={paused} />
              </BlurFade>
            </li>
          ))}
        </ul>
        <p className="mt-10 flex flex-wrap gap-x-7 gap-y-2 text-[14px] text-white/60">
          <span className="flex items-center gap-2.5">
            <span className="h-1 w-6 bg-[#f2c14e]" aria-hidden /> Tracked by Scorejury
          </span>
          <span className="flex items-center gap-2.5">
            <span className="h-0.5 w-6 bg-paper" aria-hidden /> The ball's path
          </span>
        </p>
      </div>
    </section>
  );
}

function Tile({ shot, paused }: { shot: (typeof TEST_SHOTS)[number]; paused: boolean }) {
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref, { amount: 0.4 });
  return (
    <div ref={ref}>
      <div className="overflow-hidden bg-ink-3">
        {/* Zoomed towards the goal, which is a little right of centre */}
        <Clip id={shot.id} loop play={inView && !paused} className="aspect-[4/3] w-full object-[52%_50%]" />
      </div>
      <div className="mt-3.5 flex items-baseline justify-between gap-4">
        <h3 className="text-[17px] font-bold tracking-[-0.01em]">{shot.title}</h3>
        <p className="flex shrink-0 items-center gap-2 text-[14px] font-semibold" style={{ color: shot.call.color }}>
          {shot.call.title}
        </p>
      </div>
      <p className="mt-0.5 text-[15px] text-white/55">{shot.detail}</p>
    </div>
  );
}
