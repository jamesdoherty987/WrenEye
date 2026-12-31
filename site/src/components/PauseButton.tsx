import { Pause, Play } from "lucide-react";
import { cn } from "@/lib/utils";

export function PauseButton({ paused, onToggle, className }: { paused: boolean; onToggle: () => void; className?: string }) {
  const Icon = paused ? Play : Pause;
  return (
    <button
      type="button"
      onClick={onToggle}
      aria-label={paused ? "Play the clips" : "Pause the clips"}
      className={cn(
        "grid size-11 cursor-pointer place-items-center bg-black/55 text-white/85 backdrop-blur-md transition-colors hover:bg-black/80 hover:text-white",
        className,
      )}
    >
      <Icon className="size-4" fill="currentColor" strokeWidth={0} aria-hidden />
    </button>
  );
}
