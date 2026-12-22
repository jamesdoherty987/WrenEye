import { Heading } from "./Heading";

const ITEMS = [
  ["Fits the posts you have", "Two compact camera units mount behind the goal. Nothing to dig, wire or build, and they come off again after the match."],
  ["A call in seconds", "About ten seconds after the ball crosses, the call is on the officials' screen at the sideline."],
  ["A replay with every call", "Each decision comes with the clip that made it, plus plan, side and end views of the ball's flight, drawn to scale."],
  ["Needs no signal", "WrenEye works entirely on its own. No Wi-Fi, no mobile coverage, no problem."],
];

export function Features() {
  return (
    <section className="py-20 sm:py-28">
      <div className="mx-auto max-w-6xl px-5 sm:px-8">
        <Heading>Stadium calls, without the stadium.</Heading>
        <ol className="mt-12 grid border-t border-white/15 sm:grid-cols-2">
          {ITEMS.map(([t, d], n) => (
            <li
              key={t}
              className={`border-b border-white/15 py-8 sm:py-10 ${n % 2 === 0 ? "sm:pr-10" : "sm:border-l sm:border-white/15 sm:pl-10"}`}
            >
              <span className="display text-[15px] text-pitch">0{n + 1}</span>
              <h3 className="mt-4 text-[21px] font-bold tracking-[-0.01em]">{t}</h3>
              <p className="mt-2 max-w-md text-[15.5px] leading-relaxed text-white/55">{d}</p>
            </li>
          ))}
        </ol>
      </div>
    </section>
  );
}
