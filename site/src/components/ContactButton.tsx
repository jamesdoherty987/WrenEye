import { ArrowUpRight } from "lucide-react";
import { CONTACT_HREF } from "@/content";
import { cn } from "@/lib/utils";

export function ContactButton({ className }: { className?: string }) {
  return (
    <a
      href={CONTACT_HREF}
      className={cn(
        "group inline-flex h-12 items-center gap-2 bg-pitch px-6 text-[15px] font-bold text-ink transition-[background-color,scale] active:scale-[0.98] hover:bg-paper",
        className,
      )}
    >
      Contact
      <ArrowUpRight className="size-4 transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5" strokeWidth={2.5} />
    </a>
  );
}
