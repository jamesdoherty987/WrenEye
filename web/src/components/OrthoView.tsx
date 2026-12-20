import { memo, useEffect, useMemo, useRef, useState } from "react";
import { getOrthoScene } from "../api/client";
import type { OrthoScene } from "../types";

type View = "front" | "end" | "plan";
type Rect = { x: number; y: number; w: number; h: number };
type Sheet = {
  w: number;
  h: number;
  /** One screen pixel, in metres. */
  px: number;
  summary: [number, number];
  rects: Record<View, Rect>;
  pt: (view: View, x: number, y: number, z: number) => [number, number];
};

const VIEWS: { id: View; title: string }[] = [
  { id: "front", title: "ELEVATION" },
  { id: "end", title: "END VIEW" },
  { id: "plan", title: "PLAN" },
];

const C = {
  frame: "#2a2e38",
  net: "#3a3f4c",
  post: "#e8eaef",
  ground: "#3f7a55",
  muted: "#8a92a3",
  ball: "#f2c14e",
  cross: "#5fd68a",
  cam: "#ff5a5f",
};

const GAP = 26;

/**
 * Three views at one scale, in metres. Stacked (first-angle) or, on a wide
 * panel, in a row: whichever draws larger in `width` × `height` pixels.
 */
function layout(s: OrthoScene, width: number, height: number): Sheet {
  const b = s.bounds;
  const w = b.x1 - b.x0;
  const h = b.y1 - b.y0;
  const d = b.z1 - b.z0;
  const stacked = Math.min((width - GAP) / (w + d), (height - 2 * GAP) / (h + d));
  const row = Math.min((width - 2 * GAP) / (2 * w + d), (height - GAP) / h);
  const wide = row > stacked;
  const px = 1 / Math.max(1, stacked, row);
  const gap = GAP * px;
  const rects = {
    front: { x: 0, y: gap, w, h },
    end: { x: w + gap, y: gap, w: d, h },
    plan: wide ? { x: w + d + 2 * gap, y: gap, w, h: d } : { x: 0, y: h + 2 * gap, w, h: d },
  };
  return {
    w: wide ? 2 * w + d + 2 * gap : w + d + gap,
    h: wide ? h + gap : h + d + 2 * gap,
    px,
    summary: wide ? [rects.plan.x, gap + d + 8 * px] : [rects.end.x, rects.plan.y],
    rects,
    pt: (view, x, y, z) => {
      const r = rects[view];
      if (view === "front") return [r.x + x - b.x0, r.y + b.y1 - y];
      if (view === "end") return [r.x + z - b.z0, r.y + b.y1 - y];
      return [r.x + x - b.x0, r.y + z - b.z0];
    },
  };
}

const path = (pts: [number, number][]) =>
  pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(4)} ${y.toFixed(4)}`).join("");

/** Goal, net, ground and call ring. Never re-renders during playback. */
const Goal = memo(function Goal({ s, sheet }: { s: OrthoScene; sheet: Sheet }) {
  const { pt, rects, px } = sheet;
  const { half, post_r: r, net, ground_y: gnd, post_top: top, bounds: b, cross } = s;
  const postX = half + r; // posts' inner faces sit at ±half

  const line = (...segs: [number, number][][]) => segs.map(path).join("");
  const box = (view: View, a: number[], c: number[]) => {
    const [x0, y0] = pt(view, a[0], a[1], a[2]);
    const [x1, y1] = pt(view, c[0], c[1], c[2]);
    return {
      x: Math.min(x0, x1),
      y: Math.min(y0, y1),
      width: Math.abs(x1 - x0),
      height: Math.abs(y1 - y0),
    };
  };

  const netD = line(
    ...Array.from({ length: 9 }, (_, i) => -half + (2 * half * (i + 1)) / 10).flatMap((x) => [
      [pt("front", x, 0, 0), pt("front", x, gnd, 0)],
      [pt("plan", x, 0, 0), pt("plan", x, 0, -net)],
    ]),
    ...[1, 2, 3].map((i) => [
      pt("front", -half, (gnd * i) / 4, 0),
      pt("front", half, (gnd * i) / 4, 0),
    ]),
    [pt("plan", -postX, 0, 0), pt("plan", -postX, 0, -net), pt("plan", postX, 0, -net), pt("plan", postX, 0, 0)],
    [pt("end", 0, 0, 0), pt("end", 0, 0, -0.4 * net), pt("end", 0, gnd, -net)],
  );
  const planeD = line(
    [pt("front", -postX, top, 0), pt("front", -postX, b.y1, 0)],
    [pt("front", postX, top, 0), pt("front", postX, b.y1, 0)],
    [pt("end", 0, top, 0), pt("end", 0, b.y1, 0)],
    [pt("plan", b.x0, 0, 0), pt("plan", b.x1, 0, 0)],
  );
  const groundD = line(
    [pt("front", b.x0, gnd, 0), pt("front", b.x1, gnd, 0)],
    [pt("end", 0, gnd, b.z0), pt("end", 0, gnd, b.z1)],
  );
  const hair = { fill: "none", vectorEffect: "non-scaling-stroke" as const };

  return (
    <>
      <defs>
        {VIEWS.map(({ id }) => (
          <clipPath key={id} id={`ortho-${id}`}>
            <rect x={rects[id].x} y={rects[id].y} width={rects[id].w} height={rects[id].h} />
          </clipPath>
        ))}
      </defs>
      {VIEWS.map(({ id, title }) => (
        <g key={id}>
          <rect
            x={rects[id].x}
            y={rects[id].y}
            width={rects[id].w}
            height={rects[id].h}
            stroke={C.frame}
            {...hair}
          />
          <text x={rects[id].x} y={rects[id].y - 7 * px} fontSize={12 * px} fill={C.muted}>
            {title}
          </text>
        </g>
      ))}
      <path d={netD} stroke={C.net} {...hair} />
      <path d={planeD} stroke={C.muted} strokeDasharray="4 4" {...hair} />
      <path d={groundD} stroke={C.ground} strokeWidth={1.5} {...hair} />
      {VIEWS.map(({ id }) => (
        <g key={id} clipPath={`url(#ortho-${id})`} stroke={C.cam}>
          {s.cams.map((c) => (
            <g key={c.side}>
              {/* A soft wash that fades with distance: there if you look for it */}
              <radialGradient
                id={`ortho-cam-${id}-${c.side}`}
                gradientUnits="userSpaceOnUse"
                cx={pt(id, ...c.pos)[0]}
                cy={pt(id, ...c.pos)[1]}
                r={0.75 * Math.max(rects[id].w, rects[id].h)}
              >
                <stop offset="0" stopColor={C.cam} stopOpacity={0.07} />
                <stop offset="1" stopColor={C.cam} stopOpacity={0} />
              </radialGradient>
              <path
                d={`${path(c.fov[id].map((p) => pt(id, ...p)))}Z`}
                fill={`url(#ortho-cam-${id}-${c.side})`}
                stroke="none"
              />
              <path
                d={path([pt(id, ...c.pos), pt(id, ...c.aim)])}
                strokeOpacity={0.22}
                strokeDasharray="2 6"
                {...hair}
              />
            </g>
          ))}
        </g>
      ))}
      <g fill={C.post}>
        <rect {...box("front", [-postX, r, 0], [postX, -r, 0])} />
        <rect {...box("plan", [-postX, 0, -r], [postX, 0, r])} />
        <rect {...box("end", [0, top, -r], [0, gnd, r])} />
        {[-postX, postX].map((x) => {
          const [cx, cy] = pt("plan", x, 0, 0);
          return (
            <g key={x}>
              <rect {...box("front", [x - r, top, 0], [x + r, gnd, 0])} />
              <circle cx={cx} cy={cy} r={r} />
            </g>
          );
        })}
      </g>
      {VIEWS.flatMap(({ id }) =>
        s.cams.map((c) => {
          const [cx, cy] = pt(id, ...c.pos);
          return (
            <g key={id + c.side} fill={C.cam}>
              <circle cx={cx} cy={cy} r={3.5 * px} stroke="#000" vectorEffect="non-scaling-stroke" />
              <text x={cx + (c.side === "L" ? -17 : 9) * px} y={cy + 14 * px} fontSize={11 * px} fillOpacity={0.7}>
                {c.side}
              </text>
            </g>
          );
        }),
      )}
      {cross
        ? VIEWS.filter(({ id }) => id === "plan" || cross.y !== null).map(({ id }) => {
            const [cx, cy] = pt(id, cross.x, cross.y ?? 0, 0);
            return (
              <g key={id} clipPath={`url(#ortho-${id})`}>
                <circle
                  cx={cx}
                  cy={cy}
                  r={s.ball_r}
                  stroke={C.cross}
                  strokeWidth={2}
                  strokeDasharray={cross.from_image ? "2 3" : undefined}
                  {...hair}
                />
              </g>
            );
          })
        : null}
    </>
  );
});

/** Word-wrap for SVG text, which can't wrap itself. */
function wrap(text: string, max: number): string[] {
  const lines: string[] = [];
  for (const word of text.split(" ")) {
    const last = lines[lines.length - 1];
    if (last !== undefined && last.length + word.length < max) lines[lines.length - 1] = `${last} ${word}`;
    else lines.push(word);
  }
  return lines;
}

const Summary = memo(function Summary({
  s,
  x,
  y,
  size: maxSize,
  room,
}: {
  s: OrthoScene;
  x: number;
  y: number;
  size: number;
  /** Height left below `y`; text shrinks to fit it. */
  room: number;
}) {
  const cm = (m: number) => +(m * 100).toFixed(1);
  const rows = [
    ...wrap(s.summary, 17).map((text) => ({ text, k: 1.4, color: s.cross ? C.cross : C.post })),
    ...(s.cross
      ? [{ text: s.cross.from_image ? "Ring: crossing seen in video" : "Ring: where it crossed", k: 1, color: C.cross }]
      : []),
    { text: `Ball r ${cm(s.ball_r)} cm · Post r ${cm(s.post_r)} cm`, k: 1, color: C.muted },
    ...(s.cams.length
      ? [s.cams_at, ...s.cams.map((c) => `${c.side}  tilt ${c.tilt}° · roll ${c.roll}°`)].map(
          (text) => ({ text, k: 0.9, color: C.muted }),
        )
      : []),
  ];
  const size = Math.min(maxSize, room / rows.reduce((sum, r) => sum + r.k * 1.3, 0.4));
  let at = y;
  return (
    <>
      {rows.map(({ text, k, color }) => {
        at += size * k * 1.3;
        return (
          <text key={text} x={x} y={at} fontSize={size * k} fontWeight={k > 1 ? 600 : 400} fill={color}>
            {text}
          </text>
        );
      })}
    </>
  );
});

/** Plan / elevation / end view of the replay, synced to `frame`. */
export function OrthoPanel({ frame }: { frame: number }) {
  const [scene, setScene] = useState<OrthoScene | null>(null);
  const [size, setSize] = useState<[number, number] | null>(null);
  const host = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let live = true;
    void getOrthoScene()
      .then((s) => live && setScene(s))
      .catch(() => undefined);
    const ro = new ResizeObserver(([e]) => setSize([e.contentRect.width, e.contentRect.height]));
    if (host.current) ro.observe(host.current);
    return () => {
      live = false;
      ro.disconnect();
    };
  }, []);

  const sheet = useMemo(() => (scene && size ? layout(scene, ...size) : null), [scene, size]);

  return (
    <div ref={host} className="m-3 min-h-0 min-w-0 flex-1 overflow-hidden">
      {scene && sheet ? <Drawing s={scene} sheet={sheet} frame={frame} /> : null}
    </div>
  );
}

function Drawing({ s, sheet, frame }: { s: OrthoScene; sheet: Sheet; frame: number }) {
  const now = s.ball[Math.min(frame, s.ball.length - 1)] ?? null;
  const trail = s.trail.filter((p) => p[0] <= frame);
  return (
    <svg
      className="h-full w-full font-sans"
      viewBox={`0 0 ${sheet.w} ${sheet.h}`}
      role="img"
      aria-label={`Plan, elevation and end view of the shot. ${s.summary}`}
    >
      <Goal s={s} sheet={sheet} />
      {VIEWS.map(({ id }) => {
        const at = now ? sheet.pt(id, now[0], now[1], now[2]) : null;
        return (
          <g key={id} clipPath={`url(#ortho-${id})`} stroke={C.ball}>
            <path
              d={path(trail.map((p) => sheet.pt(id, p[1], p[2], p[3])))}
              fill="none"
              strokeWidth={1.5}
              vectorEffect="non-scaling-stroke"
            />
            {at ? (
              <circle
                cx={at[0]}
                cy={at[1]}
                r={s.ball_r}
                fill={C.ball}
                fillOpacity={now?.[3] ? 0.85 : 0.35}
                vectorEffect="non-scaling-stroke"
              />
            ) : null}
          </g>
        );
      })}
      <Summary
        s={s}
        x={sheet.summary[0]}
        y={sheet.summary[1]}
        size={13 * sheet.px}
        room={sheet.h - sheet.summary[1]}
      />
    </svg>
  );
}
