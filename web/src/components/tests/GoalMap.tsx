import { callInfo } from "../../callLabels";
import type { TestResult, TestShot } from "../../types";
import { HALF, POST_W } from "./draw";

/** The goal from the pitch, with where every shot crossed. */
export function GoalMap({
  shots,
  results,
  hot,
  onHot,
}: {
  shots: TestShot[];
  results: Map<string, TestResult>;
  hot: string | null;
  onHot: (id: string | null) => void;
}) {
  const ground = shots[0]?.ground ?? -2.62;
  const top = shots[0]?.post_top ?? 7.4;
  const crossed = shots.filter((s) => s.cross);
  const high = Math.max(12, ...crossed.map((s) => s.cross![1])) + 1.2;
  const wide = Math.max(5.6, ...crossed.map((s) => Math.abs(s.cross![0]))) + 0.7;
  const post = HALF + POST_W / 2;
  const now = crossed.find((s) => s.id === hot);
  const lit = now && results.get(now.id);
  return (
    <div className="relative min-h-0 flex-1 border border-ink-600 bg-ink-950">
      <svg
        viewBox={`${-wide} ${-high} ${2 * wide} ${high - ground + 0.7}`}
        preserveAspectRatio="xMidYMax meet"
        className="absolute inset-0 size-full"
        role="img"
        aria-label="Where every shot crossed the goal line"
      >
        {/* Seen from the pitch, like the video, so the right post is on the left */}
        <g transform="scale(-1 1)">
        <rect x={-60} y={-ground} width={120} height={9} fill="#12231a" />
        <rect x={-HALF} y={-high - 9} width={2 * HALF} height={high + 9} fill="#5fd68a" opacity={0.08} />
        {[-1, 1].map((s) => (
          <g key={s}>
            <line x1={s * post} x2={s * post} y1={-top} y2={-high - 9} stroke="#5fd68a" strokeOpacity={0.35} strokeWidth={0.05} strokeDasharray="0.25 0.25" />
            <line x1={s * post} x2={s * post} y1={-ground} y2={-top} stroke="#edf0ea" strokeWidth={POST_W * 1.2} />
          </g>
        ))}
        <line x1={-post} x2={post} y1={0.12} y2={0.12} stroke="#edf0ea" strokeWidth={0.14} />
        {crossed.map((s) => {
          const r = results.get(s.id);
          const color = r && !r.right && !s.limit ? "#f0736a" : callInfo(s.call).hex;
          const big = s.id === hot;
          return (
            <a key={s.id} href={`#tests/${s.id}`} aria-label={s.title} onMouseEnter={() => onHot(s.id)} onMouseLeave={() => onHot(null)}>
              <circle cx={s.cross![0]} cy={-s.cross![1]} r={0.42} fill="transparent" />
              <circle
                cx={s.cross![0]}
                cy={-s.cross![1]}
                r={big ? 0.32 : 0.17}
                fill={color}
                fillOpacity={r ? 0.85 : 0}
                stroke={big ? "#fff" : color}
                strokeWidth={0.06}
              />
            </a>
          );
        })}
        </g>
        {[-1, 1].map((s) => (
          <text key={s} x={-s * post} y={-ground + 0.66} textAnchor="middle" fontSize={0.8} fontWeight={700} fill="#edf0ea" fillOpacity={0.7}>
            {s < 0 ? "L" : "R"}
          </text>
        ))}
      </svg>
      <div className="pointer-events-none absolute inset-x-0 top-0 truncate bg-gradient-to-b from-ink-950 to-transparent px-2.5 pb-4 pt-2 text-[12px] font-semibold text-paper/80">
        {now ? `${now.title}${lit?.cross_error_cm != null ? `, ${lit.cross_error_cm.toFixed(1)} cm off` : ""}` : ""}
      </div>
    </div>
  );
}
