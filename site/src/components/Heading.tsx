import { BlurFade } from "./ui/blur-fade";

export function Heading({ children }: { children: React.ReactNode }) {
  return (
    <BlurFade>
      <h2 className="display max-w-3xl text-[34px] text-balance sm:text-[56px]">{children}</h2>
    </BlurFade>
  );
}
