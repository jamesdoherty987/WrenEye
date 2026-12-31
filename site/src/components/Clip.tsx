import { useReducedMotion } from "motion/react";
import { useEffect, useRef, useState } from "react";
import { cn } from "@/lib/utils";

/** A silent clip that plays only while `play` is on. With motion turned off it's a picture of the result. */
export function Clip({
  id,
  play,
  restart = false,
  loop = false,
  eager = false,
  onTime,
  onEnded,
  className,
}: {
  id: string;
  play: boolean;
  /** Go back to the start each time it's told to play from stopped. */
  restart?: boolean;
  loop?: boolean;
  eager?: boolean;
  onTime?: (seconds: number, length: number) => void;
  onEnded?: () => void;
  className?: string;
}) {
  const ref = useRef<HTMLVideoElement>(null);
  const still = useStill();
  const time = useRef(onTime);
  time.current = onTime;

  useEffect(() => {
    if (restart && ref.current) ref.current.currentTime = 0;
  }, [restart]);

  useEffect(() => {
    const v = ref.current;
    if (!v || still) return;
    if (!play) return v.pause();
    // Refused when the phone is saving power: the first picture stays up
    v.play().catch(() => {});
    let raf = 0;
    const tick = () => {
      time.current?.(v.currentTime, v.duration || Infinity);
      raf = requestAnimationFrame(tick);
    };
    tick();
    return () => cancelAnimationFrame(raf);
  }, [play, still]);

  if (still) return <img src={`/clips/${id}-end.webp`} alt="" className={cn("object-cover", className)} />;
  return (
    <video
      ref={ref}
      src={`/clips/${id}.mp4`}
      poster={`/clips/${id}-start.webp`}
      preload={eager ? "auto" : "none"}
      muted
      playsInline
      loop={loop}
      onEnded={onEnded}
      aria-hidden
      tabIndex={-1}
      className={cn("object-cover", className)}
    />
  );
}

/** True once we know the visitor has motion turned off. False in the pre-rendered page. */
export function useStill() {
  const reduced = useReducedMotion();
  const [still, setStill] = useState(false);
  useEffect(() => setStill(!!reduced), [reduced]);
  return still;
}
