import { CONTACT_EMAIL } from "@/content";
import { ContactButton } from "./ContactButton";

export function Cta() {
  return (
    <section id="contact" className="border-t border-white/15 py-24 sm:py-32">
      <div className="mx-auto flex max-w-6xl flex-col gap-10 px-5 sm:px-8 lg:flex-row lg:items-end lg:justify-between">
        <h2 className="display max-w-3xl text-[40px] sm:text-[68px]">
          Bring it to
          <br />
          your ground.
        </h2>
        <div className="flex flex-col items-start gap-3 lg:items-end">
          <ContactButton />
          <p className="text-[14px] text-white/50">
            or email{" "}
            <a href={`mailto:${CONTACT_EMAIL}`} className="text-white underline decoration-white/30 underline-offset-4 hover:decoration-white">
              {CONTACT_EMAIL}
            </a>
          </p>
        </div>
      </div>
    </section>
  );
}
