import { useEffect, useState } from "react";
import { cn } from "@/lib/utils";
import { ContactButton } from "./ContactButton";
import { Logo } from "./Logo";

const LINKS = [
  ["How it works", "#how"],
  ["Try a call", "#try"],
  ["Test shots", "#shots"],
  ["Questions", "#questions"],
];

export function Nav() {
  const [solid, setSolid] = useState(false);
  useEffect(() => {
    const on = () => setSolid(scrollY > 24);
    on();
    addEventListener("scroll", on, { passive: true });
    return () => removeEventListener("scroll", on);
  }, []);
  return (
    <header
      className={cn(
        "fixed inset-x-0 top-0 z-50 border-b transition-colors duration-300",
        solid ? "border-white/10 bg-ink/80 backdrop-blur-xl" : "border-transparent",
      )}
    >
      <nav aria-label="Main" className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-6 px-5 sm:h-[72px] sm:px-8">
        <a href="/" aria-label="Scorejury home">
          <Logo />
        </a>
        <ul className="ml-auto hidden items-center gap-1 lg:flex">
          {LINKS.map(([t, href]) => (
            <li key={href}>
              <a href={href} className="block px-3.5 py-2.5 text-[15px] font-medium text-white/70 transition-colors hover:text-white">
                {t}
              </a>
            </li>
          ))}
        </ul>
        <ContactButton className="h-10 px-4 text-[14px] sm:px-5" />
      </nav>
    </header>
  );
}
