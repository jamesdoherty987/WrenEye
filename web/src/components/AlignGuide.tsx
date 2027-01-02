import type { CSSProperties, ReactNode } from "react";
import { Check, RotateCcw, Undo2 } from "lucide-react";
import { postAction } from "../api/client";
import { useKeys } from "../lib/keys";
import { errorToast, useRun, useToasts } from "../lib/toast";
import type { AlignStep, SessionState } from "../types";
import { CamPanel } from "./CamPanel";
import { Button, Notice, cx } from "./ui";

/** The eight taps, in the order the app asks for them. */
const TAPS = (["L", "R"] as const).flatMap((side) =>
  (["far", "near"] as const).flatMap((post) =>
    (["BOTTOM", "TOP"] as const).map((point) => ({ side, post, point })),
  ),
);

const TIPS: Record<string, string> = {
  "far-BOTTOM": "The far post is the one across the goal. Tap it low down, near the crossbar.",
  "far-TOP": "Same far post. Tap it as high up as you can see.",
  "near-BOTTOM": "The near post is the one beside this camera, coming in from the top of the picture. Tap its inner edge, right at the top.",
  "near-TOP": "Same edge, as far from the last tap as you can still see it. The further apart, the better.",
};

/** The two posts with the four marks, showing which is next. */
function PostsSketch({ step }: { step: AlignStep }) {
  const at = step.index % 4;
  const marks = [
    { x: 52, y: 92 },
    { x: 52, y: 26 },
    { x: 148, y: 92 },
    { x: 148, y: 26 },
  ];
  return (
    <svg viewBox="0 0 200 128" className="w-full max-w-[260px]" aria-hidden>
      <path d="M52 8v112M148 8v112M52 100h96" stroke="#434a43" strokeWidth="5" fill="none" />
      <text x="40" y="66" fontSize="11" fill="#969c94" textAnchor="end">
        Far
      </text>
      <text x="160" y="66" fontSize="11" fill="#969c94">
        Near
      </text>
      {marks.map((m, i) =>
        i < at ? (
          <circle key={i} cx={m.x} cy={m.y} r="5" fill="#5fd68a" />
        ) : i === at ? (
          <g key={i} stroke="#5fd68a" fill="none">
            <circle cx={m.x} cy={m.y} r="10" strokeWidth="2">
              <animate attributeName="r" values="8;13;8" dur="1.6s" repeatCount="indefinite" />
            </circle>
            <circle cx={m.x} cy={m.y} r="3" fill="#5fd68a" stroke="none" />
          </g>
        ) : (
          <circle key={i} cx={m.x} cy={m.y} r="4" fill="#0a0b0a" stroke="#434a43" strokeWidth="2" />
        ),
      )}
    </svg>
  );
}

/** What to tap next, and the buttons that go with it. */
export function AlignGuide({
  state,
  onSaved,
  onCancel,
}: {
  state: SessionState;
  onSaved?: () => void;
  onCancel?: () => void;
}) {
  const { busy, run } = useRun();
  const step = state.align_step;
  const count = step ? Math.min(step.index, 8) : 0;

  const save = async () => {
    if (step?.done && !busy && (await run(() => postAction("align_save"), "Posts saved"))) onSaved?.();
  };
  const undo = () => count > 0 && !busy && void run(() => postAction("align_undo"));
  const cancel = async () => {
    await run(() => postAction("close_call"));
    onCancel?.();
  };
  useKeys({ Backspace: undo, z: undo, Enter: () => void save(), Escape: () => void cancel() }, !!step);

  if (!step) return null;
  const failed = count === 8 && !step.done;
  const tap = TAPS[count];
  const found = state.align_found ?? null;

  return (
    <div className="flex flex-col gap-5">
      <div>
        <div className="mb-2 flex items-baseline justify-between">
          <h2 className="eyebrow">Mark the posts</h2>
          <span className="nums text-[13px] text-paper/60">{count} of 8</span>
        </div>
        <div className="flex gap-1" aria-hidden>
          {TAPS.map((_, i) => (
            <span
              key={i}
              className={cx("h-1 flex-1", i === 4 && "ml-2", i < count ? "bg-pitch" : i === count ? "bg-paper/50" : "bg-ink-600")}
            />
          ))}
        </div>
      </div>

      <div aria-live="polite">
        {tap ? (
          <div key={count} className="rise">
            <div className="display text-2xl">
              {tap.side === "L" ? "Left" : "Right"} picture
              <br />
              <span className="text-pitch">
                {tap.post} post, {tap.point === "BOTTOM" ? "low" : "high"}
              </span>
            </div>
            <p className="mt-3 text-pretty text-paper/70">{TIPS[`${tap.post}-${tap.point}`]}</p>
          </div>
        ) : failed ? (
          <div className="rise">
            <div className="display text-2xl text-wide">That doesn’t fit</div>
            <p className="mt-3 text-pretty text-paper/70">
              Those marks don’t make two separate posts. Undo the last few, or start over.
            </p>
          </div>
        ) : (
          <div className="rise">
            <div className="display text-2xl text-pitch">All marks are in</div>
            <p className="mt-3 text-pretty text-paper/70">
              {found === null
                ? ""
                : found === 4
                ? "Scorejury has moved them onto the edges of the posts. "
                : found
                  ? `Scorejury moved ${found} of the 4 posts’ marks onto the edges. It couldn’t make out the rest, so those stay where you tapped. `
                  : "Scorejury couldn’t make out the edges of the posts, so the marks stay where you tapped. "}
              The green and blue lines should sit on the posts in both pictures. If they do, save.
            </p>
          </div>
        )}
      </div>

      {tap ? <PostsSketch step={step} /> : null}

      <div className="flex flex-col gap-2">
        <Button
          look="primary"
          size="lg"
          off={busy || (!step.done && (failed ? "These marks don’t fit yet" : `${8 - count} marks to go`))}
          onClick={() => void save()}
        >
          <Check size={18} /> Save posts
        </Button>
        <div className="flex gap-2">
          <Button className="flex-1" off={busy || (count === 0 && "Nothing to undo")} onClick={undo} title="Undo (Z)">
            <Undo2 size={16} /> Undo
          </Button>
          <Button
            className="flex-1"
            off={busy || (count === 0 && "Nothing marked yet")}
            onClick={() => void run(() => postAction("align_reset"))}
          >
            <RotateCcw size={16} /> Start over
          </Button>
        </div>
        <Button look="ghost" off={busy} onClick={() => void cancel()} title="Cancel (Esc)">
          Cancel
        </Button>
      </div>
    </div>
  );
}

/** Both cameras side by side, taking taps while the posts are being marked. */
export function CamPair({
  state,
  className,
  style,
  badges,
  onAspect,
}: {
  state: SessionState | null;
  className?: string;
  style?: CSSProperties;
  badges?: ReactNode;
  onAspect?: (aspect: number) => void;
}) {
  const { show } = useToasts();
  const step = state?.phase === "align" ? state.align_step : null;
  const tap = step ? TAPS[step.index] : undefined;
  // A replay covers the live pictures, so a lost camera doesn't matter there
  const errors = state?.phase === "replay" ? ["", ""] : (state?.camera_errors ?? ["", ""]);
  const waiting = state?.switching
    ? "Opening…"
    : state?.source_ready
      ? "Waiting for the picture…"
      : "Nothing open yet";

  // Don't leave the last picture of a closed source up as if it were live
  const off =
    !state?.source_ready && !state?.switching && !["replay", "deciding"].includes(state?.phase ?? "");

  return (
    <div className={cx("flex min-h-0 min-w-0 gap-px bg-ink-700", className)} style={style}>
      {(["L", "R"] as const).map((side, i) => (
        <CamPanel
          key={side}
          side={side}
          className="flex-1"
          error={errors[i]}
          waiting={waiting}
          off={off}
          badges={i === 0 ? badges : undefined}
          onAspect={i === 0 ? onAspect : undefined}
          active={tap?.side === side}
          dimmed={state?.switching || (!!tap && tap.side !== side)}
          onPick={
            tap?.side === side
              ? (x, y, w, h) =>
                  void postAction("align_click", { side, x, y, view_w: w, view_h: h }).catch((e) =>
                    show(errorToast(e)),
                  )
              : undefined
          }
        />
      ))}
    </div>
  );
}

export function StalePosts() {
  return (
    <Notice tone="warn">
      The cameras were swapped or turned, or a lens was measured, since the posts were marked. Mark them again
      before trusting a call.
    </Notice>
  );
}

