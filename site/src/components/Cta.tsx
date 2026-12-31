import { CONTACT_EMAIL } from "@/content";
import { ContactButton } from "./ContactButton";

export function Cta() {
  return (
    <section id="contact" className="relative isolate overflow-hidden">
      <img src="/clips/ground.webp" alt="" loading="lazy" className="absolute inset-0 -z-10 size-full object-cover object-[51%_60%]" />
      <div aria-hidden className="absolute inset-0 -z-10 bg-gradient-to-b from-ink via-ink/70 to-ink/90" />
      <div className="mx-auto flex max-w-7xl flex-col items-center px-5 py-36 text-center sm:px-8 sm:py-52">
        <h2 className="display text-[clamp(38px,6.4vw,88px)]">
          Bring it to
          <br />
          your ground.
        </h2>
        <ContactButton className="mt-10" />
        <p className="mt-5 text-[15px] text-white/75">
          or email{" "}
          <a href={`mailto:${CONTACT_EMAIL}`} className="text-white underline decoration-white/40 underline-offset-4 hover:decoration-white">
            {CONTACT_EMAIL}
          </a>
        </p>
      </div>
    </section>
  );
}
