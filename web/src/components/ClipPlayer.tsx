import { useCallback, useEffect, useRef, useState } from "react";
import { useKeys } from "../lib/keys";
import { PlayButtons, Timeline, TransportBar } from "./Transport";
import { Bug, Empty } from "./ui";

/** The videos of a kept clip, played, stepped and scrubbed as one. */
export function ClipPlayer({ sources, count }: { sources: { src: string; label?: string }[]; count?: number }) {
  const videos = useRef<(HTMLVideoElement | null)[]>([]);
  const [failed, setFailed] = useState<string[]>([]);
  const [loaded, setLoaded] = useState<string[]>([]);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [length, setLength] = useState(0);
  const [speed, setSpeed] = useState(0.5);

  const fps = count && length > 0.05 ? Math.min(120, Math.max(5, count / length)) : 15;
  const total = count || Math.max(1, Math.round(length * fps));
  // The middle of a frame, so rounding never lands on its neighbour
  const frame = Math.min(total - 1, Math.floor(time * fps + 0.01));
  const timeOf = (f: number) => (f + 0.5) / fps;

  const each = useCallback((fn: (v: HTMLVideoElement) => void) => {
    for (const v of videos.current) if (v) fn(v);
  }, []);
  const lead = () => videos.current.find((v) => v && !v.error) ?? null;

  useEffect(() => each((v) => (v.playbackRate = speed)), [speed, each]);

  // Follow the first video while playing, and keep the second in step with it
  useEffect(() => {
    if (!playing) return;
    let id = 0;
    const tick = () => {
      const first = lead();
      if (first) {
        setTime(first.currentTime);
        each((v) => {
          if (v !== first && Math.abs(v.currentTime - first.currentTime) > 0.08) v.currentTime = first.currentTime;
        });
        if (first.ended) setPlaying(false);
      }
      id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [playing, each]);

  const seek = (f: number) => {
    const t = timeOf(Math.min(total - 1, Math.max(0, f)));
    each((v) => {
      v.pause();
      v.currentTime = t;
    });
    setPlaying(false);
    setTime(t);
  };
  const toggle = () => {
    if (playing) {
      each((v) => v.pause());
      setPlaying(false);
      return;
    }
    const from = frame >= total - 1 ? 0 : (lead()?.currentTime ?? 0);
    each((v) => {
      v.currentTime = from;
      v.playbackRate = speed;
      void v.play().catch(() => undefined);
    });
    setPlaying(true);
  };

  useKeys({
    " ": toggle,
    ArrowLeft: () => seek(frame - 1),
    ArrowRight: () => seek(frame + 1),
    Home: () => seek(0),
    End: () => seek(total - 1),
  });

  if (failed.length === sources.length) {
    return (
      <Empty title="This video won’t play">
        Browsers can’t play the way it was saved. Install ffmpeg on this computer and Scorejury will convert it.
      </Empty>
    );
  }

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex min-h-0 flex-1 gap-px bg-ink-700">
        {sources.map(({ src, label }, i) => (
          <div key={src} className="relative flex min-w-0 flex-1 items-center justify-center bg-ink-950">
            {label ? (
              <div className="absolute left-3 top-3 z-10">
                <Bug tone="paper">{label}</Bug>
              </div>
            ) : null}
            {failed.includes(src) ? (
              <span className="text-paper/60">This side won’t play</span>
            ) : (
              <video
                ref={(el) => {
                  videos.current[i] = el;
                }}
                src={src}
                muted
                playsInline
                preload="auto"
                className="size-full object-contain"
                onLoadedData={() => setLoaded((l) => (l.includes(src) ? l : [...l, src]))}
                onError={() => setFailed((f) => [...f, src])}
                onLoadedMetadata={(e) => {
                  e.currentTarget.playbackRate = speed;
                  // Paints the first picture without playing
                  e.currentTarget.currentTime = 0.001;
                  if (i === 0 || !length) setLength(e.currentTarget.duration);
                }}
              />
            )}
            {!loaded.includes(src) && !failed.includes(src) ? (
              <span className="absolute text-paper/55">Loading…</span>
            ) : null}
          </div>
        ))}
      </div>
      <TransportBar
        frame={frame}
        count={total}
        speed={speed}
        onSpeed={setSpeed}
        play={<PlayButtons playing={playing} onToggle={toggle} onStep={(d) => seek(frame + d)} />}
        timeline={<Timeline frame={frame} count={total} onSeek={seek} />}
      />
    </div>
  );
}
