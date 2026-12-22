import { ArrowUpRight } from "lucide-react";
import { CONTACT_HREF } from "@/content";
import { cn } from "@/lib/utils";

export function ContactButton({ className }: { className?: string }) {
  return (
    <a
      href={CONTACT_HREF}
      className={cn(
        "group inline-flex h-12 items-center gap-2 bg-pitch px-6 text-[14px] font-bold tracking-[0.08em] text-ink uppercase transition-colors hover:bg-paper",
        className,
      )}
    >
      Contact
      <ArrowUpRight className="size-4 transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5" strokeWidth={2.5} />
    </a>
  );
}
