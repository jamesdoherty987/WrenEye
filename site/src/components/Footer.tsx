import { Logo } from "./Logo";

export function Footer() {
  return (
    <footer className="border-t border-white/15">
      <div className="mx-auto flex max-w-6xl flex-col gap-4 px-5 py-8 text-[13px] text-white/40 sm:flex-row sm:items-center sm:justify-between sm:px-8">
        <Logo className="text-white/80" />
        <p className="max-w-md sm:text-right">
          <span suppressHydrationWarning>© {new Date().getFullYear()} WrenEye.</span> Hawk-Eye is a trademark of Hawk-Eye
          Innovations Ltd. WrenEye is not affiliated with it.
        </p>
      </div>
    </footer>
  );
}
