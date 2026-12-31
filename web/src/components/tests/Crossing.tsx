import { callInfo } from "../../callLabels";
import type { TestShot, TestTrack } from "../../types";
import { cx } from "../ui";
import { BALL_R, HALF, POST_W } from "./draw";

const cm = (m: number) => (Math.abs(m) >= 1 ? `${Math.abs(m).toFixed(1)} m` : `${Math.round(Math.abs(m) * 100)} cm`);

/** "Inside the left post by 12 cm" */
export function clearance(x: number) {
  const post = x < 0 ? "left" : "right";
  const inner = HALF - (Math.abs(x) + BALL_R);
  const outer = Math.abs(x) - BALL_R - (HALF + POST_W);
  if (inner >= 0) return `Inside the ${post} post by ${cm(inner)}`;
  if (outer >= 0) return `Outside the ${post} post by ${cm(outer)}`;
  return `Over the ${post} post`;
}

/** The goal line from the pitch, close up, with the ball at its real size. */
export function Crossing({ shot, track, className }: { shot: TestShot; track: TestTrack | null; className?: string }) {
  const got = track?.cross ?? null;
  const main = got ?? shot.cross;
  if (!main) {
    return (
      <div className={cx("grid place-items-center p-6 text-center text-paper/55", className)}>
        <p className="max-w-[26ch] text-pretty">
          {shot.no_ball ? "There’s no ball in this shot, so nothing crosses the line." : "The ball never crosses the line in this shot."}
        </p>
      </div>
    );
  }
  const side = main[0] < 0 ? -1 : 1;
  const post = side * (HALF + POST_W / 2);
  // The ball and the nearest post, with a little room
  const reach = Math.max(0.62, Math.abs(main[0] - post) / 2 + 0.45, got && shot.cross ? Math.hypot(got[0] - shot.cross[0], got[1] - shot.cross[1]) + 0.3 : 0);
  const mid = (main[0] + post) / 2;
  const y = main[1];
  const px = reach / 100;
  const color = callInfo(track?.call).hex;
  const tall = 1.5 * reach;
  const step = reach > 1.3 ? 0.5 : 0.1;
  const grid: number[] = [];
  for (let g = Math.ceil((mid - 2 * reach) / step) * step; g < mid + 2 * reach; g += step) grid.push(g);
  const postTop = -shot.post_top;
  return (
    <div className={cx("relative overflow-hidden", className)}>
      <svg
        viewBox={`${mid - reach} ${-y - tall / 2} ${2 * reach} ${tall}`}
        preserveAspectRatio="xMidYMid slice"
        className="absolute inset-0 size-full"
        role="img"
        aria-label={clearance(main[0])}
      >
        <rect x={-HALF} y={-60} width={2 * HALF} height={80} fill="#5fd68a" opacity={0.07} />
        {grid.map((g) => (
          <line key={g} x1={g} x2={g} y1={-y - 9} y2={-y + 9} stroke="#edf0ea" strokeOpacity={0.07} strokeWidth={px * 0.7} />
        ))}
        {/* Above the top there is no post, only its line carried up */}
        <g stroke="#7eb6d4" strokeWidth={px} strokeDasharray={`${px * 4} ${px * 4}`} opacity={0.8}>
          {[HALF, HALF + POST_W].map((x) => (
            <line key={x} x1={side * x} x2={side * x} y1={-60} y2={postTop} />
          ))}
        </g>
        <rect x={post - POST_W / 2} y={-60} width={POST_W} height={60 + postTop} fill="#7eb6d4" opacity={0.1} />
        <rect x={post - POST_W / 2} y={postTop} width={POST_W} height={60} fill="#dfe4dc" />
        <rect x={post + POST_W / 5} y={postTop} width={(3 * POST_W) / 10} height={60} fill="#0a0b0a" opacity={0.12} />
        {got ? (
          <g>
            <circle cx={got[0]} cy={-got[1]} r={BALL_R} fill={color} fillOpacity={0.35} stroke={color} strokeWidth={px * 2} />
            <path d={`M${got[0] - 3 * px} ${-got[1]}h${6 * px}M${got[0]} ${-got[1] - 3 * px}v${6 * px}`} stroke={color} strokeWidth={px * 1.4} />
          </g>
        ) : null}
        {shot.cross ? (
          <circle cx={shot.cross[0]} cy={-shot.cross[1]} r={BALL_R} fill="none" stroke="#edf0ea" strokeWidth={px * 1.3} strokeDasharray={`${px * 5} ${px * 4}`} />
        ) : null}
      </svg>
      <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-ink-950 to-transparent px-3 pb-2.5 pt-8 text-[13px] font-semibold">
        {clearance(main[0])}
      </div>
    </div>
  );
}
