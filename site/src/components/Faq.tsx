import { Plus } from "lucide-react";
import { FAQ } from "@/content";

export function Faq() {
  return (
    <section className="py-20 sm:py-28">
      <div className="mx-auto grid max-w-6xl gap-10 px-5 sm:px-8 lg:grid-cols-[1fr_1.4fr] lg:gap-20">
        <h2 className="display text-[34px] sm:text-[56px]">Questions</h2>
        <div className="border-t border-white/15">
          {FAQ.map((f) => (
            <details key={f.q} className="group border-b border-white/15">
              <summary className="flex cursor-pointer items-center justify-between gap-6 py-5 text-[17px] font-medium text-white/90 hover:text-white">
                {f.q}
                <Plus className="size-4 shrink-0 text-white/40 transition-transform group-open:rotate-45" aria-hidden />
              </summary>
              <p className="max-w-xl pr-8 pb-6 text-[15px] leading-relaxed text-white/55">{f.a}</p>
            </details>
          ))}
        </div>
      </div>
    </section>
  );
}
