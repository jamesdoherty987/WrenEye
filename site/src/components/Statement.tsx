import { Heading } from "./Heading";
import { BlurFade } from "./ui/blur-fade";

const ROWS = [
  ["Where", "A handful of major stadiums", "Any club ground"],
  ["Setup", "Permanent stadium installation", "Fits the posts you already have"],
  ["Cost", "A stadium budget", "A club budget"],
  ["Replay", "On the big screen", "At the sideline"],
];

/** WrenEye vs Hawk-Eye: why it exists. */
export function Statement() {
  return (
    <section aria-label="WrenEye compared with Hawk-Eye" className="border-y border-white/15 py-20 sm:py-28">
      <div className="mx-auto max-w-6xl px-5 sm:px-8">
        <Heading>A smaller, cheaper Hawk-Eye.</Heading>
        <BlurFade>
          <p className="mt-6 max-w-2xl text-[17px] leading-relaxed text-white/60">
            Hawk-Eye has called points at Croke Park since 2013. Club grounds still rely on an umpire's angle and a
            white flag. WrenEye brings the same certainty to club grounds, at a price clubs can pay.
          </p>
        </BlurFade>

        <BlurFade delay={0.05}>
          <table className="mt-12 w-full border-collapse text-left">
            <thead>
              <tr className="border-b border-white/15">
                <th className="w-[22%] py-4 pr-4 text-[12px] font-bold tracking-[0.12em] text-white/40 uppercase sm:w-[20%]">
                  <span className="sr-only">Feature</span>
                </th>
                <th className="py-4 pr-4 text-[12px] font-bold tracking-[0.12em] text-white/40 uppercase">Hawk-Eye</th>
                <th className="py-4 text-[12px] font-bold tracking-[0.12em] text-pitch uppercase">WrenEye</th>
              </tr>
            </thead>
            <tbody>
              {ROWS.map(([k, them, us]) => (
                <tr key={k} className="border-b border-white/15 align-top">
                  <th scope="row" className="py-5 pr-4 text-[13px] font-bold tracking-[0.08em] text-white/45 uppercase">
                    {k}
                  </th>
                  <td className="py-5 pr-4 text-[15px] text-white/50 sm:text-[17px]">{them}</td>
                  <td className="py-5 text-[15px] font-semibold text-white sm:text-[17px]">{us}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </BlurFade>
      </div>
    </section>
  );
}
