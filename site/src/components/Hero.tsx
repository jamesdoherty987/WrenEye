import { ReplayPanel } from "./ReplayPanel";
import { ContactButton } from "./ContactButton";

export function Hero() {
  return (
    <section className="pt-32 pb-16 sm:pt-40 sm:pb-24">
      <div className="mx-auto max-w-6xl px-5 sm:px-8">
        <h1 className="hero-in display text-[clamp(34px,5.6vw,72px)]">
          <span className="mb-5 block text-[13px] font-semibold tracking-[0.14em] text-white/50 uppercase sm:text-[14px]">
            WrenEye · Score detection for GAA clubs
          </span>
          Point or wide?
          <br />
          <span className="text-pitch">Know for sure.</span>
        </h1>

        <div className="hero-in mt-10 flex flex-col gap-7 [--d:100ms] sm:flex-row sm:items-end sm:justify-between">
          <p className="max-w-lg text-[17px] leading-relaxed text-white/65 sm:text-[18px]">
            WrenEye is Hawk-Eye for the club ground: smaller, cheaper and built for GAA. Two cameras on the posts call
            every shot at goal, with the replay at the sideline in seconds.
          </p>
          <ContactButton className="self-start sm:self-auto" />
        </div>

        <div className="hero-in mt-14 [--d:200ms] sm:mt-16">
          <ReplayPanel />
        </div>
      </div>
    </section>
  );
}
