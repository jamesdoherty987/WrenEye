import type { Vec3 } from "../../types";
import { distance } from "../../lib/replay";
import { cx } from "../ui";

export type LineGoal = { half: number; postW: number; ballR: number; top: number };

/** "Inside the left post by 12 cm" */
export function clearance(x: number, goal: LineGoal, doubt = 0) {
  const post = x < 0 ? "left" : "right";
  const inner = goal.half - (Math.abs(x) + goal.ballR);
  const outer = Math.abs(x) - goal.ballR - (goal.half + goal.postW);
  const by = (m: number) => `${doubt > 0.1 ? "about " : ""}${m < 0.01 ? "less than 1 cm" : distance(m)}`;
  if (inner >= 0) return `Inside the ${post} post by ${by(inner)}`;
  if (outer >= 0) return `Outside the ${post} post by ${by(outer)}`;
  return `Over the ${post} post`;
}

/** The goal line close up, with the ball and the nearer post at their real size. */
export function Crossing({
  goal,
  got,
  truth = null,
  doubt = null,
  color,
  from,
  empty,
  className,
}: {
  goal: LineGoal;
  /** Where the ball was measured to cross. */
  got: Vec3 | null;
  /** Where it really crossed, when that's known. */
  truth?: Vec3 | null;
  /** How far off the measurement may be, sideways. */
  doubt?: number | null;
  color: string;
  /** Left and right are as seen from behind the goal, so from the pitch it's drawn the other way round. */
  from: "pitch" | "behind";
  empty: string;
  className?: string;
}) {
  const main = got ?? truth;
  if (!main) {
    return (
      <div className={cx("grid place-items-center p-6 text-center text-paper/55", className)}>
        <p className="max-w-[26ch] text-pretty">{empty}</p>
      </div>
    );
  }
  const { half, postW, ballR } = goal;
  const flip = from === "pitch" ? -1 : 1;
  const unit = ballR / 0.11;
  // Every x below is already turned the way it's drawn
  const at = flip * main[0];
  const side = at < 0 ? -1 : 1;
  const post = side * (half + postW / 2);
  // The ball and the nearest post, with a little room
  const reach = Math.max(
    0.62 * unit,
    Math.abs(at - post) / 2 + 0.45 * unit,
    got && truth ? Math.hypot(got[0] - truth[0], got[1] - truth[1]) + 0.3 * unit : 0,
  );
  const mid = (at + post) / 2;
  const y = main[1];
  const px = reach / 100;
  const tall = 1.5 * reach;
  const step = reach > 1.3 ? 0.5 : 0.1;
  const grid: number[] = [];
  for (let g = Math.ceil((mid - 2 * reach) / step) * step; g < mid + 2 * reach; g += step) grid.push(g);
  // The gap that decides it, ball edge to post edge
  const inner = half - Math.abs(at) - ballR;
  const outer = Math.abs(at) - ballR - half - postW;
  const gap = inner > 0.01 ? [at + side * ballR, side * half] : outer > 0.01 ? [at - side * ballR, side * (half + postW)] : null;
  const band = Math.min(doubt ?? 0, 3 * reach);
  return (
    <div className={cx("relative overflow-hidden", className)}>
      <svg
        viewBox={`${mid - reach} ${-y - tall / 2} ${2 * reach} ${tall}`}
        preserveAspectRatio="xMidYMid slice"
        className="absolute inset-0 size-full"
        role="img"
        aria-label={clearance(main[0], goal, doubt ?? 0)}
      >
        <rect x={-half} y={-60} width={2 * half} height={80} fill="#5fd68a" opacity={0.07} />
        {grid.map((g) => (
          <line key={g} x1={g} x2={g} y1={-y - 9} y2={-y + 9} stroke="#edf0ea" strokeOpacity={0.07} strokeWidth={px * 0.7} />
        ))}
        {/* Above the top there is no post, only its line carried up */}
        <g stroke="#7eb6d4" strokeWidth={px} strokeDasharray={`${px * 4} ${px * 4}`} opacity={0.8}>
          {[half, half + postW].map((x) => (
            <line key={x} x1={side * x} x2={side * x} y1={-60} y2={-goal.top} />
          ))}
        </g>
        <rect x={post - postW / 2} y={-60} width={postW} height={60 - goal.top} fill="#7eb6d4" opacity={0.1} />
        <rect x={post - postW / 2} y={-goal.top} width={postW} height={60} fill="#dfe4dc" />
        <rect x={post + postW / 5} y={-goal.top} width={(3 * postW) / 10} height={60} fill="#0a0b0a" opacity={0.12} />
        {got ? (
          <g>
            {band > 0.02 * unit ? (
              <rect x={at - band - ballR} y={-y - ballR} width={2 * (band + ballR)} height={2 * ballR} rx={ballR} fill={color} opacity={0.16} />
            ) : null}
            <circle cx={at} cy={-got[1]} r={ballR} fill={color} fillOpacity={0.35} stroke={color} strokeWidth={px * 2} />
            <path d={`M${at - 3 * px} ${-got[1]}h${6 * px}M${at} ${-got[1] - 3 * px}v${6 * px}`} stroke={color} strokeWidth={px * 1.4} />
            {gap ? (
              <path
                d={`M${gap[0]} ${-y}H${gap[1]}M${gap[0]} ${-y - 4 * px}v${8 * px}M${gap[1]} ${-y - 4 * px}v${8 * px}`}
                stroke="#edf0ea"
                strokeWidth={px * 1.1}
              />
            ) : null}
          </g>
        ) : null}
        {truth ? (
          <circle cx={flip * truth[0]} cy={-truth[1]} r={ballR} fill="none" stroke="#edf0ea" strokeWidth={px * 1.3} strokeDasharray={`${px * 5} ${px * 4}`} />
        ) : null}
      </svg>
      <div className="absolute inset-x-0 bottom-0 flex items-end justify-between gap-3 bg-gradient-to-t from-ink-950 to-transparent px-3 pb-2.5 pt-8 text-[13px]">
        <span className="font-semibold">{clearance(main[0], goal, doubt ?? 0)}</span>
        <span className="shrink-0 text-paper/55">{from === "pitch" ? "Seen from the pitch" : "Seen from behind the goal"}</span>
      </div>
    </div>
  );
}
