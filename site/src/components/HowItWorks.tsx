import { useInView } from "motion/react";
import { useRef, useState } from "react";
import { Clip, useStill } from "./Clip";
import { Heading } from "./Heading";
import { PauseButton } from "./PauseButton";
import { BlurFade } from "./ui/blur-fade";

const FACTS = [
  ["Fits the posts you have", "Two compact cameras mount behind the goal. Nothing to dig, wire or build, and they come off again after the match."],
  ["Follows the ball over the line", "Both cameras track the ball, and Scorejury works out where it crossed."],
  ["Calls it in about ten seconds", "The call is on the officials' screen at the sideline, with the replay and views of the flight drawn to scale."],
  ["Needs no signal", "No Wi-Fi and no mobile coverage. It works the same at any ground."],
];

export function HowItWorks() {
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref, { amount: 0.3 });
  const [paused, setPaused] = useState(false);
  const still = useStill();
  return (
    <section id="how" className="py-24 sm:py-36">
      <div className="mx-auto max-w-7xl px-5 sm:px-8">
        <Heading>Two cameras. One clear answer.</Heading>
        <div className="mt-12 grid gap-10 sm:mt-16 lg:grid-cols-[1.1fr_1fr] lg:items-center lg:gap-20">
          <BlurFade>
            <figure ref={ref}>
              <div className="relative">
                <Clip id="cameras" loop play={inView && !paused} className="aspect-[1088/864] w-full bg-ink-3" />
                <div aria-hidden className="absolute inset-x-0 top-0 grid grid-cols-2 p-3 text-[12px] font-medium text-white/90 sm:p-4">
                  <span className="w-fit bg-black/65 px-2.5 py-1.5">Left camera</span>
                  <span className="ml-3 w-fit sm:ml-5 bg-black/65 px-2.5 py-1.5">Right camera</span>
                </div>
                {still ? null : <PauseButton paused={paused} onToggle={() => setPaused((p) => !p)} className="absolute right-3 bottom-3 sm:right-4 sm:bottom-4" />}
              </div>
              <figcaption className="mt-3 text-[14px] text-white/55">
                What the cameras see, looking up along the goal line. Simulated shot.
              </figcaption>
            </figure>
          </BlurFade>
          <dl>
            {FACTS.map(([title, body], n) => (
              <BlurFade key={title} delay={n * 0.05} className="border-t border-white/12 py-6 last:border-b sm:py-7">
                <dt className="text-[20px] font-bold tracking-[-0.01em]">{title}</dt>
                <dd className="mt-1.5 max-w-lg text-[16px] leading-relaxed text-pretty text-white/60">{body}</dd>
              </BlurFade>
            ))}
          </dl>
        </div>
      </div>
    </section>
  );
}
