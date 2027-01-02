import { useEffect, useState, type ReactNode } from "react";
import { ArrowLeft, ArrowLeftRight, ArrowRight, Camera, Check, Crosshair, Play, RotateCw } from "lucide-react";
import { getCameras, getSettings, postAction, putSettings, setSource } from "../api/client";
import { AlignGuide, CamPair, StalePosts } from "../components/AlignGuide";
import { Bug, Button, Notice, Segmented, cx } from "../components/ui";
import { useRun } from "../lib/toast";
import type { CameraItem, SessionState } from "../types";

const STEPS = ["Cameras", "Picture", "Measure", "Posts"] as const;
const GAA = { baselineCm: 650, behindCm: 5 };

export function SetupPage({ state, onFinished }: { state: SessionState | null; onFinished: () => void }) {
  const [step, setStep] = useState(0);
  const [reached, setReached] = useState(0);
  const { busy, run } = useRun();
  const [goal, setGoal] = useState<Goal>({ gaa: false, baseline: "100", behind: "5" });

  useEffect(() => {
    void getSettings()
      .then(({ settings }) =>
        setGoal({
          gaa: Boolean(settings.gaa_goal),
          baseline: String(Math.round(Number(settings.baseline_m) * 100)),
          behind: String(+(Number(settings.behind_m) * 100).toFixed(1)),
        }),
      )
      .catch(() => undefined);
  }, []);

  const open = (n: number) => {
    // Leaving half-marked posts behind would confuse the Watch page
    if (state?.phase === "align") void postAction("close_call").catch(() => undefined);
    setStep(n);
    setReached((r) => Math.max(r, n));
  };
  const goalError = checkGoal(goal);
  const next = async () => {
    if (step === 3) return onFinished();
    if (step === 2) {
      const ok = await run(
        () =>
          putSettings(
            goal.gaa
              ? { gaa_goal: true }
              : {
                  gaa_goal: false,
                  baseline_m: Number(goal.baseline) / 100,
                  behind_m: Number(goal.behind) / 100,
                },
          ),
        "Measurements saved",
      );
      if (!ok) return;
    }
    open(step + 1);
  };

  const ready = !!state?.source_ready && !state.switching;
  const aligning = state?.phase === "align";
  const blocked = [
    !ready && "Turn on the cameras or open a demo clip first",
    !ready && "Turn on the cameras or open a demo clip first",
    goalError,
    aligning ? "Save or cancel the marks first" : !state?.aligned && "Mark the posts first",
  ][step];

  return (
    <div className="flex h-full min-h-0 flex-col lg:flex-row">
      <div className="flex min-h-[40vh] min-w-0 flex-1 lg:min-h-0">
        {step === 2 ? (
          <GoalDrawing goal={goal} />
        ) : (
          <CamPair
            state={state}
            className="flex-1"
            badges={state?.has_frames && state.mode === "demo" ? <Bug>Demo</Bug> : undefined}
          />
        )}
      </div>

      <aside className="flex w-full shrink-0 flex-col overflow-y-auto border-ink-600 max-lg:border-t lg:w-[400px] lg:border-l">
        <nav aria-label="Setup steps" className="flex shrink-0 border-b border-ink-600">
          {STEPS.map((name, i) => (
            <button
              key={name}
              type="button"
              aria-current={i === step ? "step" : undefined}
              aria-disabled={i > reached || undefined}
              onClick={() => i <= reached && open(i)}
              className={cx(
                "relative flex h-14 flex-1 flex-col items-center justify-center text-[13px] font-semibold -outline-offset-2 transition-colors",
                i === step ? "text-paper" : i <= reached ? "text-paper/65 hover:text-paper" : "cursor-default text-paper/40",
              )}
            >
              <span className="flex items-center gap-1.5">
                {i < step ? <Check size={13} strokeWidth={3} className="text-pitch" /> : <span className="nums">{i + 1}</span>}
                {name}
              </span>
              <span className={cx("absolute inset-x-0 bottom-0 h-[3px]", i <= step && "bg-pitch", i < step && "opacity-40")} />
            </button>
          ))}
        </nav>

        <div key={step} className="rise flex flex-1 flex-col gap-5 p-6">
          {step === 0 ? (
            <CamerasStep state={state} busy={busy} run={run} />
          ) : step === 1 ? (
            <PictureStep busy={busy} run={run} ready={ready} />
          ) : step === 2 ? (
            <MeasureStep goal={goal} onChange={setGoal} error={goalError} />
          ) : aligning && state ? (
            <AlignGuide state={state} />
          ) : (
            <PostsStep state={state} busy={busy} run={run} ready={ready} />
          )}
        </div>

        <div className="sticky bottom-0 flex justify-between border-t border-ink-600 bg-ink-900 px-6 py-4">
          <Button look="ghost" off={step === 0} className={step === 0 ? "invisible" : "-ml-4"} onClick={() => open(step - 1)}>
            <ArrowLeft size={16} /> Back
          </Button>
          <Button
            look={step === 3 && !state?.aligned ? "secondary" : "primary"}
            off={busy || blocked}
            onClick={() => void next()}
          >
            {step === 3 ? "Finish" : step === 2 ? "Save and continue" : "Next"} <ArrowRight size={16} />
          </Button>
        </div>
      </aside>
    </div>
  );
}

type Run = (job: () => Promise<unknown>, done?: string) => Promise<boolean>;

function Heading({ title, children }: { title: string; children: ReactNode }) {
  return (
    <header>
      <h1 className="display text-2xl">{title}</h1>
      <div className="mt-3 text-pretty leading-relaxed text-paper/75">{children}</div>
    </header>
  );
}

function CamerasStep({ state, busy, run }: { state: SessionState | null; busy: boolean; run: Run }) {
  const off = busy || !!state?.switching;
  const on = state?.mode === "local" && state.source_ready;
  const broken = state?.camera_errors.some(Boolean);
  return (
    <>
      <Heading title="Turn on the cameras">
        Plug both cameras into this computer. One goes at the foot of each post, looking up and across the
        goal.
      </Heading>
      <Button
        look={on ? "secondary" : "primary"}
        size="lg"
        off={off}
        onClick={() => void run(() => setSource("local"))}
      >
        <Camera size={18} /> {state?.switching ? "Opening…" : on ? "Look for cameras again" : "Use my cameras"}
      </Button>
      <Button off={off} onClick={() => void run(() => setSource("demo", state?.demo))}>
        <Play size={16} /> No cameras? Practise on a demo clip
      </Button>
      {on ? (
        <Notice tone={broken ? "bad" : "good"}>
          {broken
            ? "Only one camera is working. You need both to mark the posts and make calls."
            : "Both cameras are on."}
        </Notice>
      ) : state?.mode === "local" && state.source_message && !state.switching ? (
        <Notice tone="warn">{state.source_message}</Notice>
      ) : null}
      {state?.cameras ? (
        <CameraPicker
          current={state.cameras}
          off={off}
          onPick={(left, right) => void run(() => setSource("local", null, { left, right }), "Cameras changed")}
        />
      ) : null}
    </>
  );
}

/** Which plugged-in camera is left and which is right. Picking the other side's swaps them. */
function CameraPicker({
  current,
  off,
  onPick,
}: {
  current: NonNullable<SessionState["cameras"]>;
  off: boolean;
  onPick: (left: CameraItem["id"] | null, right: CameraItem["id"] | null) => void;
}) {
  const [cams, setCams] = useState<CameraItem[]>([]);
  const [left, right] = current;

  useEffect(() => {
    void getCameras()
      .then(setCams)
      .catch(() => undefined);
  }, [left, right]);

  const options = [...cams];
  for (const id of current) {
    if (id !== null && !options.some((c) => c.id === id)) options.push({ id, name: `Camera ${id}` });
  }
  // Two of the same model look identical in a list, so number them
  const label = (c: CameraItem) => {
    const same = options.filter((o) => o.name === c.name);
    return same.length > 1 ? `${c.name} (${same.indexOf(c) + 1})` : c.name;
  };
  const choose = (side: "left" | "right", value: string) => {
    const id = options.find((c) => String(c.id) === value)?.id;
    if (id === undefined) return;
    if (side === "left") onPick(id, id === right ? left : right);
    else onPick(id === left ? right : left, id);
  };

  return (
    <div className="flex flex-col gap-3 border-t border-ink-600 pt-5">
      {(["left", "right"] as const).map((side) => {
        const id = side === "left" ? left : right;
        return (
          <label key={side}>
            <span className="label">{side === "left" ? "Left camera" : "Right camera"}</span>
            <select
              className="field"
              disabled={off}
              value={String(id ?? "")}
              onChange={(e) => choose(side, e.target.value)}
            >
              {id === null ? <option value="">Not found</option> : null}
              {options.map((c) => (
                <option key={String(c.id)} value={String(c.id)}>
                  {label(c)}
                </option>
              ))}
            </select>
          </label>
        );
      })}
      <Button off={off} onClick={() => onPick(right, left)}>
        <ArrowLeftRight size={16} /> Swap left and right
      </Button>
    </div>
  );
}

function PictureStep({ busy, run, ready }: { busy: boolean; run: Run; ready: boolean }) {
  const off = busy || (!ready && "Turn on the cameras first");
  return (
    <>
      <Heading title="Check the picture">
        <ol className="ml-4 list-decimal space-y-2 marker:text-paper/50">
          <li>
            Stand behind the goal and wave at the left-hand camera. You should see your hand in the{" "}
            <strong className="text-paper">Left</strong> picture. If not, go back and swap them.
          </li>
          <li>The sky, or the top of the posts, should be at the top of both pictures. If not, turn them.</li>
        </ol>
      </Heading>
      <div className="grid grid-cols-2 gap-2">
        <Button off={off} onClick={() => void run(() => postAction("orient_cycle", { side: "left" }))}>
          <RotateCw size={16} /> Left picture
        </Button>
        <Button off={off} onClick={() => void run(() => postAction("orient_cycle", { side: "right" }))}>
          <RotateCw size={16} /> Right picture
        </Button>
      </div>
      <p className="text-[13px] text-paper/60">
        Each press turns or mirrors that picture. Keep pressing and it comes back round to the start.
      </p>
    </>
  );
}

/* ————— Measure ————— */

type Goal = { gaa: boolean; baseline: string; behind: string };

function checkGoal(g: Goal): string | false {
  if (g.gaa) return false;
  const base = Number(g.baseline);
  const behind = Number(g.behind);
  if (!g.baseline.trim() || !(base >= 20 && base <= 1200)) return "The cameras must be 20 to 1200 cm apart";
  if (!g.behind.trim() || !(behind >= 0 && behind <= 50)) return "The lenses must be 0 to 50 cm behind the posts";
  return false;
}

function MeasureStep({
  goal,
  onChange,
  error,
}: {
  goal: Goal;
  onChange: (g: Goal) => void;
  error: string | false;
}) {
  return (
    <>
      <Heading title="Measure the goal">
        Scorejury turns pictures into distances with these, so use a tape measure.
      </Heading>
      <Segmented
        label="Goal"
        options={[
          { id: "gaa", title: "Full-size GAA" },
          { id: "other", title: "Other goal" },
        ]}
        value={goal.gaa ? "gaa" : "other"}
        onChange={(v) => onChange({ ...goal, gaa: v === "gaa" })}
      />
      {goal.gaa ? (
        <Notice>
          Posts 6.5 m apart, with a camera at each one and the lenses 5 cm behind the posts. If yours are
          placed differently, pick Other goal.
        </Notice>
      ) : (
        <>
          <Centimetres
            id="A"
            label="Between the two lenses"
            value={goal.baseline}
            onChange={(baseline) => onChange({ ...goal, baseline })}
          />
          <Centimetres
            id="B"
            label="From the posts back to the lenses"
            value={goal.behind}
            onChange={(behind) => onChange({ ...goal, behind })}
          />
          {error ? (
            <p role="alert" className="text-[13px] text-wide">
              {error}.
            </p>
          ) : null}
        </>
      )}
    </>
  );
}

function Centimetres({
  id,
  label,
  value,
  onChange,
}: {
  id: string;
  label: string;
  value: string;
  onChange: (v: string) => void;
}) {
  return (
    <div>
      <label className="label flex items-center gap-2" htmlFor={`cm-${id}`}>
        <span className="inline-flex size-5 items-center justify-center bg-pitch text-xs font-bold text-ink-900">{id}</span>
        {label}
      </label>
      <div className="relative">
        <input
          id={`cm-${id}`}
          inputMode="decimal"
          className="field nums !h-12 pr-12 !text-lg"
          value={value}
          onChange={(e) => onChange(e.target.value.replace(",", ".").replace(/[^\d.]/g, ""))}
        />
        <span className="pointer-events-none absolute inset-y-0 right-4 flex items-center text-paper/55">cm</span>
      </div>
    </div>
  );
}

/** The goal from above with the two distances marked. */
function GoalDrawing({ goal }: { goal: Goal }) {
  const base = goal.gaa ? GAA.baselineCm : Number(goal.baseline) || 0;
  const behind = goal.gaa ? GAA.behindCm : Number(goal.behind) || 0;
  const L = 170;
  const R = 630;
  const line = 210;
  // Not to scale, but it does move with the number
  const cam = line + 46 + Math.min(50, behind) * 0.9;
  return (
    <div className="flex flex-1 items-center justify-center bg-ink-950 p-8">
      <svg viewBox="0 0 800 440" className="max-h-full w-full max-w-4xl" role="img" aria-label="The goal from above, with a camera behind each post">
        <text x="400" y="60" textAnchor="middle" fill="#969c94" fontSize="15">
          Pitch
        </text>
        <path d="M400 74v44m-7-8 7 8 7-8" stroke="#434a43" strokeWidth="2" fill="none" />
        <path d={`M60 ${line}H740`} stroke="#2a9a55" strokeWidth="2" strokeDasharray="6 8" />
        <text x="60" y={line - 12} fill="#969c94" fontSize="14">
          Goal line
        </text>
        <path d={`M${L} ${line}H${R}`} stroke="#edf0ea" strokeWidth="5" />
        {[L, R].map((x) => (
          <g key={x}>
            <circle cx={x} cy={line} r="12" fill="#edf0ea" />
            <path
              d={x === L ? `M${x} ${cam}L${x + 190} ${cam - 118}L${x + 210} ${cam - 34}Z` : `M${x} ${cam}L${x - 190} ${cam - 118}L${x - 210} ${cam - 34}Z`}
              fill="#5fd68a"
              opacity="0.08"
            />
            <rect x={x - 15} y={cam - 10} width="30" height="20" fill="#0a0b0a" stroke="#5fd68a" strokeWidth="2.5" />
            <circle cx={x} cy={cam} r="5" fill="#5fd68a" />
          </g>
        ))}
        {/* A: between the lenses */}
        <g stroke="#5fd68a" strokeWidth="1.5" fill="none">
          <path d={`M${L} ${cam + 18}V${cam + 62}M${R} ${cam + 18}V${cam + 62}`} opacity="0.5" />
          <path d={`M${L} ${cam + 52}H${R}m-9-5 9 5-9 5M${L + 9} ${cam + 47}l-9 5 9 5`} />
        </g>
        <Measure x={400} y={cam + 52} name="A" value={base} />
        {/* B: post to lens */}
        <g stroke="#5fd68a" strokeWidth="1.5" fill="none">
          <path d={`M${R + 18} ${line}H${R + 58}M${R + 22} ${cam}H${R + 58}`} opacity="0.5" />
          <path d={`M${R + 48} ${line}V${cam}m-5-9 5 9 5-9M${R + 43} ${line + 9}l5-9 5 9`} />
        </g>
        <Measure x={R + 102} y={(line + cam) / 2} name="B" value={behind} />
      </svg>
    </div>
  );
}

function Measure({ x, y, name, value }: { x: number; y: number; name: string; value: number }) {
  return (
    <g>
      <rect x={x - 54} y={y - 16} width="108" height="32" fill="#050605" />
      <rect x={x - 48} y={y - 11} width="22" height="22" fill="#5fd68a" />
      <text x={x - 37} y={y + 5} textAnchor="middle" fontSize="14" fontWeight="700" fill="#0a0b0a">
        {name}
      </text>
      <text x={x - 18} y={y + 6} fontSize="17" fontWeight="600" fill="#edf0ea">
        {value || "?"} cm
      </text>
    </g>
  );
}

function PostsStep({ state, busy, run, ready }: { state: SessionState | null; busy: boolean; run: Run; ready: boolean }) {
  const done = !!state?.aligned && !state.posts_stale;
  return (
    <>
      <Heading title={done ? "Posts are marked" : "Mark the posts"}>
        {done
          ? "You’re ready to go. Mark them again whenever a camera is bumped or moved."
          : "Tap each post twice in both pictures, eight taps in all. The magnifier helps you land on the edge of the post."}
      </Heading>
      {state?.posts_stale ? <StalePosts /> : null}
      <Button
        look={done ? "secondary" : "primary"}
        size={done ? "md" : "lg"}
        off={busy || (!ready && "Turn on the cameras first")}
        onClick={() => void run(() => postAction("align_start"))}
      >
        <Crosshair size={17} /> {state?.aligned ? "Mark them again" : "Start marking"}
      </Button>
    </>
  );
}
