import { useRef, useState, type ReactNode } from "react";
import { ChevronLeft, ChevronRight, Pause, Play } from "lucide-react";
import { Button, Segmented, cx } from "./ui";

export const SPEEDS = [
  { id: 1, title: "1×", hint: "Real speed" },
  { id: 0.5, title: "½", hint: "Half speed" },
  { id: 0.25, title: "¼", hint: "Quarter speed" },
] as const;

/** The replay after a call can also slow itself down for the crossing. */
export const REPLAY_SPEEDS = [{ id: 0, title: "Auto", hint: "Slows right down as the ball gets to the line" }, ...SPEEDS] as const;

/** Runs of frames where the ball was tracked, as [first, last]. */
export type Span = [number, number];

export function Timeline({
  frame,
  count,
  spans = [],
  mark,
  markTitle,
  markColor,
  onSeek,
}: {
  frame: number;
  count: number;
  spans?: Span[];
  /** Frame to flag, such as the one that crossed the line. */
  mark?: number | null;
  markTitle?: string;
  markColor?: string;
  onSeek: (frame: number) => void;
}) {
  const last = Math.max(1, count - 1);
  // While dragging, follow the pointer rather than the picture that trails it
  const [drag, setDrag] = useState<number | null>(null);
  const sent = useRef(-1);
  const at = Math.min(last, drag ?? frame);
  const pct = (f: number) => `${(100 * f) / last}%`;

  const seek = (f: number) => {
    const next = Math.round(Math.min(last, Math.max(0, f)));
    setDrag(next);
    if (next === sent.current) return;
    sent.current = next;
    onSeek(next);
  };
  const seekTo = (e: React.PointerEvent) => {
    const r = e.currentTarget.getBoundingClientRect();
    seek(((e.clientX - r.left) / r.width) * last);
  };

  return (
    <div
      role="slider"
      tabIndex={0}
      aria-label="Position in the clip"
      aria-valuemin={1}
      aria-valuemax={count}
      aria-valuenow={at + 1}
      className="group relative h-10 min-w-0 flex-1 cursor-pointer touch-none"
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        sent.current = -1;
        seekTo(e);
      }}
      onPointerMove={(e) => {
        if (e.currentTarget.hasPointerCapture(e.pointerId)) seekTo(e);
      }}
      onLostPointerCapture={() => setDrag(null)}
    >
      <div className="absolute inset-x-0 top-1/2 h-1.5 -translate-y-1/2 bg-ink-600">
        {spans.map(([a, b]) => (
          <div
            key={a}
            className="absolute inset-y-0 min-w-0.5 bg-[#f2c14e]/45"
            style={{ left: pct(a), right: `${100 - (100 * b) / last}%` }}
          />
        ))}
        <div className="absolute inset-y-0 left-0 bg-paper/80" style={{ width: pct(at) }} />
      </div>
      {mark != null ? (
        <div
          title={markTitle}
          className="absolute top-1/2 h-5 w-[3px] -translate-x-1/2 -translate-y-1/2"
          style={{ left: pct(mark), background: markColor }}
        />
      ) : null}
      <div
        className="absolute top-1/2 size-3.5 -translate-x-1/2 -translate-y-1/2 border-2 border-ink-900 bg-paper transition-transform group-hover:scale-125"
        style={{ left: pct(at) }}
      />
    </div>
  );
}

export function PlayButtons({
  playing,
  onToggle,
  onStep,
}: {
  playing: boolean;
  onToggle: () => void;
  onStep: (delta: number) => void;
}) {
  return (
    <div className="flex shrink-0 gap-1">
      <Button
        icon
        look="primary"
        aria-label={playing ? "Pause" : "Play"}
        title={playing ? "Pause (Space)" : "Play (Space)"}
        onClick={onToggle}
      >
        {playing ? <Pause size={18} fill="currentColor" /> : <Play size={18} fill="currentColor" />}
      </Button>
      <Button icon look="ghost" aria-label="Back one picture" title="Back one picture (←)" onClick={() => onStep(-1)}>
        <ChevronLeft size={20} />
      </Button>
      <Button icon look="ghost" aria-label="Forward one picture" title="Forward one picture (→)" onClick={() => onStep(1)}>
        <ChevronRight size={20} />
      </Button>
    </div>
  );
}

export function TransportBar({
  frame,
  count,
  speed,
  speeds = SPEEDS,
  onSpeed,
  play,
  timeline,
  children,
  className,
}: {
  frame: number;
  count: number;
  speed: number;
  speeds?: readonly { id: number; title: string; hint: string }[];
  onSpeed: (speed: number) => void;
  play: ReactNode;
  timeline: ReactNode;
  children?: ReactNode;
  className?: string;
}) {
  return (
    <div
      className={cx(
        "flex shrink-0 flex-wrap items-center gap-x-4 gap-y-2 border-t border-ink-600 bg-ink-900 px-4 py-2.5",
        className,
      )}
    >
      {play}
      <div className="flex min-w-[200px] flex-1 items-center gap-4">
        {timeline}
        <span className="nums shrink-0 text-[13px] text-paper/60">
          {Math.min(frame + 1, count)} / {count}
        </span>
      </div>
      <Segmented
        size="sm"
        label="Speed"
        options={speeds}
        value={speeds.find((s) => s.id === speed)?.id ?? 1}
        onChange={onSpeed}
      />
      {children}
    </div>
  );
}
