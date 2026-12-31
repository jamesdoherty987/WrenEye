import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { callInfo } from "../../callLabels";
import type { Matrix34, TestShot, TestTrack, Vec3 } from "../../types";
import { Bug, cx } from "../ui";
import { COLOR, Painter, stretches, type Show } from "./draw";

/** One camera's part of the video, with the flight and the goal line drawn over it. */
export function CamView({
  title,
  video,
  frame,
  ready,
  crop,
  P,
  size,
  shot,
  truth,
  track,
  side,
  show,
  className,
}: {
  title: string;
  video: HTMLVideoElement;
  frame: number;
  /** A picture has arrived. */
  ready: boolean;
  /** [x, y, width, height] in the video. */
  crop: [number, number, number, number];
  P: Matrix34 | null;
  /** The picture size that `P` is for. */
  size: [number, number];
  shot: TestShot;
  truth: Vec3[];
  track: TestTrack | null;
  /** Which goal camera, to draw the box it found. */
  side?: 0 | 1;
  show: Show;
  className?: string;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [wide, setWide] = useState(0);

  useLayoutEffect(() => {
    const el = ref.current!;
    const watch = new ResizeObserver(() => setWide(Math.round(el.clientWidth * Math.min(2, devicePixelRatio))));
    watch.observe(el);
    return () => watch.disconnect();
  }, []);

  useEffect(() => {
    const el = ref.current;
    if (!el || !wide) return;
    const tall = Math.round((wide * crop[3]) / crop[2]);
    if (el.width !== wide || el.height !== tall) [el.width, el.height] = [wide, tall];
    const c = el.getContext("2d")!;
    c.clearRect(0, 0, wide, tall);
    if (!ready) return;
    c.drawImage(video, ...crop, 0, 0, wide, tall);
    if (!P) return;

    const px = wide / el.clientWidth;
    const paint = new Painter(c, P, wide / size[0]);
    const cross = track?.cross ?? null;
    const since = cross && track?.cross_frame != null ? frame - track.cross_frame : -1;
    const color = callInfo(track?.call).hex;
    const over = since >= 0;
    const glow = over ? Math.max(0, 1 - since / 30) : 0;

    if (show.plane) {
      paint.plane(Math.max(shot.post_top, cross ? Math.min(cross[1] + 0.8, 26) : 0), over ? color : COLOR.plane, glow, px, side != null);
    }
    if (show.truth) paint.line(truth, `${COLOR.truth}8c`, 1.5 * px, [5 * px, 5 * px]);
    if (show.tracked && track) {
      const trail = stretches(track.path, frame);
      for (const part of trail) paint.line(part, "#0a0b0a99", 5.5 * px);
      for (const part of trail) paint.line(part, COLOR.tracked, 3 * px);
      const box = side != null ? track.boxes[frame]?.[side] : null;
      const here = track.path[frame];
      if (box) {
        const k = wide / size[0];
        c.strokeStyle = COLOR.tracked;
        c.lineWidth = 2 * px;
        const pad = 4 * px;
        c.strokeRect(box[0] * k - pad, box[1] * k - pad, (box[2] - box[0]) * k + 2 * pad, (box[3] - box[1]) * k + 2 * pad);
      } else if (here && side == null) {
        paint.ring(here, COLOR.tracked, 2 * px, 9 * px, 1.5);
      }
    }
    if (over && cross) {
      if (show.truth && shot.cross) paint.ring(shot.cross, COLOR.truth, 1.5 * px, 7 * px);
      paint.ring(cross, color, 3 * px, (9 + 16 * glow) * px, 1.15 + glow);
    }
  }, [video, frame, ready, crop, P, size, shot, truth, track, side, show, wide]);

  return (
    <figure className={cx("relative overflow-hidden bg-ink-950", className)}>
      <canvas ref={ref} className="block w-full" style={{ aspectRatio: `${crop[2]} / ${crop[3]}` }} />
      <figcaption className="absolute left-2.5 top-2.5">
        <Bug>{title}</Bug>
      </figcaption>
    </figure>
  );
}
