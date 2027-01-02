import { Heading } from "./Heading";
import { BlurFade } from "./ui/blur-fade";

const ROWS = [
  ["Where", "A handful of major stadiums", "Any club ground"],
  ["Setup", "Permanent stadium installation", "Fits the posts you already have"],
  ["Cost", "A stadium budget", "A club budget"],
  ["Replay", "On the big screen", "At the sideline"],
];

/** Scorejury beside the systems in stadiums: why it exists. */
export function Compare() {
  return (
    <section aria-label="Scorejury compared with stadium systems" className="border-t border-white/12 py-24 sm:py-36">
      <div className="mx-auto grid max-w-7xl gap-12 px-5 sm:px-8 lg:grid-cols-[1fr_1.25fr] lg:gap-20">
        <div>
          <Heading>Camera score calls for club grounds.</Heading>
          <p className="mt-6 max-w-md text-[17px] leading-relaxed text-pretty text-white/65">
            The biggest stadiums have cameras to call points. Club grounds still rely on an umpire's angle and a white
            flag. Scorejury changes that, at a price clubs can pay.
          </p>
        </div>
        <BlurFade>
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="text-[15px] font-bold">
                <th className="w-[20%] py-4">
                  <span className="sr-only">Feature</span>
                </th>
                <th className="py-4 pr-4 text-white/55">Stadium systems</th>
                <th className="bg-pitch/10 px-4 pt-4 pb-4 text-pitch sm:px-6">Scorejury</th>
              </tr>
            </thead>
            <tbody>
              {ROWS.map(([k, them, us]) => (
                <tr key={k} className="border-t border-white/12 align-top">
                  <th scope="row" className="py-5 pr-3 text-[15px] font-medium text-white/55">
                    {k}
                  </th>
                  <td className="py-5 pr-4 text-[15px] text-white/60 sm:text-[17px]">{them}</td>
                  <td className="bg-pitch/10 px-4 py-5 text-[15px] font-semibold text-white sm:px-6 sm:text-[17px]">{us}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </BlurFade>
      </div>
    </section>
  );
}
