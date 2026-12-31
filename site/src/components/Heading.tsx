import { BlurFade } from "./ui/blur-fade";

export function Heading({ children }: { children: React.ReactNode }) {
  return (
    <BlurFade>
      <h2 className="display max-w-3xl text-[clamp(32px,4.6vw,60px)] text-balance">{children}</h2>
    </BlurFade>
  );
}
