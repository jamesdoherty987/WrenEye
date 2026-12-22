import { Logo } from "./Logo";
import { ContactButton } from "./ContactButton";

export function Nav() {
  return (
    <header className="absolute inset-x-0 top-0 z-50">
      <nav aria-label="Main" className="mx-auto flex h-20 max-w-6xl items-center justify-between px-5 sm:px-8">
        <a href="/" aria-label="WrenEye home">
          <Logo />
        </a>
        <ContactButton className="h-10 px-5 text-[14px]" />
      </nav>
    </header>
  );
}
