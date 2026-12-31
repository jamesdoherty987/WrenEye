import { Plus } from "lucide-react";
import { FAQ } from "@/content";

export function Faq() {
  return (
    <section id="questions" className="border-t border-white/12 py-24 sm:py-36">
      <div className="mx-auto grid max-w-7xl gap-10 px-5 sm:px-8 lg:grid-cols-[1fr_1.4fr] lg:gap-20">
        <h2 className="display text-[clamp(32px,4.6vw,60px)]">Questions</h2>
        <div className="border-t border-white/12">
          {FAQ.map((f) => (
            <details key={f.q} className="group border-b border-white/12">
              <summary className="flex cursor-pointer items-center justify-between gap-6 py-5 text-[17px] font-medium text-white/90 hover:text-white">
                {f.q}
                <Plus className="size-4 shrink-0 text-white/40 transition-transform group-open:rotate-45" aria-hidden />
              </summary>
              <p className="max-w-xl pr-8 pb-6 text-[16px] leading-relaxed text-white/65">{f.a}</p>
            </details>
          ))}
        </div>
      </div>
    </section>
  );
}
