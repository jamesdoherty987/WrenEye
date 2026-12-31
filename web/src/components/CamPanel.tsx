import { useEffect, useRef, useState, type ReactNode } from "react";
import { usePicture, type Side } from "../lib/frames";
import { Bug, cx } from "./ui";

const ZOOM = 4;
const LOUPE = 168;

/**
 * One camera's picture, whole and never cropped, as large as the space allows.
 * With `onPick`, it takes taps and shows a magnifier beside the pointer.
 */
export function CamPanel({
  side,
  error,
  waiting,
  off,
  active,
  dimmed,
  onPick,
  onAspect,
  badges,
  className,
}: {
  side: Side;
  /** What's wrong with this camera; shown instead of its last picture. */
  error?: string;
  /** Said while there is no picture. */
  waiting?: ReactNode;
  /** Nothing is open, so hide the last picture. */
  off?: boolean;
  active?: boolean;
  dimmed?: boolean;
  /** Where the picture was tapped, in shown pixels, and its shown size. */
  onPick?: (x: number, y: number, w: number, h: number) => void;
  /** Width / height of the picture, whenever that changes. */
  onAspect?: (aspect: number) => void;
  badges?: ReactNode;
  className?: string;
}) {
  const latest = usePicture(side);
  const src = off ? "" : latest;
  const host = useRef<HTMLDivElement>(null);
  const [space, setSpace] = useState({ w: 0, h: 0 });
  const [aspect, setAspect] = useState(0);
  const [cursor, setCursor] = useState<{ x: number; y: number } | null>(null);
  const name = side === "L" ? "Left" : "Right";

  useEffect(() => {
    const ro = new ResizeObserver(([e]) =>
      setSpace({ w: e.contentRect.width, h: e.contentRect.height }),
    );
    if (host.current) ro.observe(host.current);
    return () => ro.disconnect();
  }, []);

  const w = aspect ? Math.min(space.w, space.h * aspect) : space.w;
  const h = aspect ? w / aspect : space.h;
  const picking = !!onPick && !error && !!src;

  return (
    <div
      ref={host}
      className={cx("relative flex min-h-0 min-w-0 items-center justify-center overflow-hidden bg-ink-950", className)}
    >
      {error ? (
        <p role="alert" className="max-w-xs px-6 text-center text-pretty text-bad">
          {error}
        </p>
      ) : src ? (
        <div
          className={cx("relative shrink-0", picking && "cursor-crosshair touch-none")}
          style={{ width: w, height: h }}
          onPointerMove={(e) => {
            if (!picking) return;
            const r = e.currentTarget.getBoundingClientRect();
            setCursor({ x: e.clientX - r.left, y: e.clientY - r.top });
          }}
          onPointerLeave={() => setCursor(null)}
          onClick={(e) => {
            if (!onPick) return;
            const r = e.currentTarget.getBoundingClientRect();
            onPick(e.clientX - r.left, e.clientY - r.top, r.width, r.height);
          }}
        >
          <img
            src={src}
            alt={`${name} camera`}
            draggable={false}
            className={cx("size-full select-none transition-opacity duration-200", dimmed && "opacity-35")}
            onLoad={(e) => {
              const next = e.currentTarget.naturalWidth / e.currentTarget.naturalHeight;
              if (next && next !== aspect) {
                setAspect(next);
                onAspect?.(next);
              }
            }}
          />
          {picking && cursor ? <Loupe src={src} at={cursor} w={w} h={h} /> : null}
        </div>
      ) : (
        <div className="max-w-xs px-6 text-center text-pretty text-paper/55">{waiting ?? "No picture yet"}</div>
      )}

      <div className="pointer-events-none absolute left-3 top-3 z-10 flex">
        <Bug tone="paper">{name}</Bug>
        {badges}
      </div>
      {active ? <div className="pointer-events-none absolute inset-0 z-10 border-2 border-pitch" /> : null}
    </div>
  );
}

function Loupe({ src, at, w, h }: { src: string; at: { x: number; y: number }; w: number; h: number }) {
  // Beside the pointer, on whichever side has room
  const left = at.x + 28 + LOUPE > w ? at.x - 28 - LOUPE : at.x + 28;
  const top = Math.min(Math.max(at.y - LOUPE / 2, 0), Math.max(0, h - LOUPE));
  return (
    <div
      aria-hidden
      className="pointer-events-none absolute z-20 border border-paper bg-ink-950 bg-no-repeat shadow-2xl shadow-black"
      style={{
        left,
        top,
        width: LOUPE,
        height: LOUPE,
        backgroundImage: `url("${src}")`,
        backgroundSize: `${w * ZOOM}px ${h * ZOOM}px`,
        backgroundPosition: `${LOUPE / 2 - at.x * ZOOM}px ${LOUPE / 2 - at.y * ZOOM}px`,
      }}
    >
      <div className="absolute inset-y-0 left-1/2 w-px -translate-x-1/2 bg-pitch" />
      <div className="absolute inset-x-0 top-1/2 h-px -translate-y-1/2 bg-pitch" />
    </div>
  );
}
