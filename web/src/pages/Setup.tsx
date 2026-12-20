import { useCallback, useEffect, useState } from "react";
import { ApiError, getCameras, getSettings, postAction, putSettings, setSource } from "../api/client";
import { CamPanel } from "../components/CamPanel";
import { TooltipButton } from "../components/TooltipButton";
import type { CameraItem, SessionState, Toast } from "../types";

const STEPS = [
  { id: "welcome", title: "Welcome" },
  { id: "cameras", title: "Cameras" },
  { id: "picture", title: "Picture" },
  { id: "measure", title: "Measure" },
  { id: "posts", title: "Posts" },
  { id: "done", title: "Done" },
] as const;

type StepId = (typeof STEPS)[number]["id"];

function StepNav({
  onBack,
  nextLabel,
  onNext,
  nextDisabled,
}: {
  onBack?: () => void;
  nextLabel: string;
  onNext: () => void;
  nextDisabled?: boolean;
}) {
  return (
    <div className="mt-6 flex flex-wrap gap-2">
      {onBack ? (
        <button type="button" className="btn-ghost min-h-10" onClick={onBack}>
          Back
        </button>
      ) : null}
      <button
        type="button"
        className="btn-primary min-h-10 px-5"
        disabled={nextDisabled}
        onClick={onNext}
      >
        {nextLabel}
      </button>
    </div>
  );
}

/** Which plugged-in camera is left and which is right. Picking the other side's swaps them. */
function CameraPicker({
  current,
  disabled,
  onPick,
}: {
  current: NonNullable<SessionState["cameras"]>;
  disabled: boolean;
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
  const label = (c: CameraItem) =>
    options.filter((o) => o.name === c.name).length > 1
      ? `${c.name} (${options.filter((o) => o.name === c.name).indexOf(c) + 1})`
      : c.name;

  const choose = (side: "left" | "right", value: string) => {
    const id = options.find((c) => String(c.id) === value)?.id;
    if (id === undefined) return;
    if (side === "left") onPick(id, id === right ? left : right);
    else onPick(id === left ? right : left, id);
  };

  return (
    <div className="mt-4 grid items-end gap-2 sm:grid-cols-[1fr_auto_1fr]">
      {(["left", "right"] as const).map((side) => (
        <label key={side} className={side === "right" ? "sm:order-3" : ""}>
          <span className="label">{side === "left" ? "Left camera" : "Right camera"}</span>
          <select
            className="field min-h-10"
            disabled={disabled}
            value={String((side === "left" ? left : right) ?? "")}
            onChange={(e) => choose(side, e.target.value)}
          >
            {(side === "left" ? left : right) === null ? <option value="">Not found</option> : null}
            {options.map((c) => (
              <option key={String(c.id)} value={String(c.id)}>
                {label(c)}
              </option>
            ))}
          </select>
        </label>
      ))}
      <button
        type="button"
        className="btn-secondary min-h-10 sm:order-2"
        disabled={disabled}
        onClick={() => onPick(right, left)}
      >
        Swap
      </button>
    </div>
  );
}

export function SetupPage({
  state,
  leftSrc,
  rightSrc,
  onToast,
  onFinished,
}: {
  state: SessionState | null;
  leftSrc: string;
  rightSrc: string;
  onToast: (t: Omit<Toast, "id">) => void;
  onFinished: () => void;
}) {
  const [step, setStep] = useState<StepId>("welcome");
  const [busy, setBusy] = useState(false);
  const [baselineCm, setBaselineCm] = useState(100);
  const [behindCm, setBehindCm] = useState(5);

  const stepIndex = STEPS.findIndex((s) => s.id === step);
  const inAlign = state?.phase === "align";
  const postsSaved = !!state?.aligned;

  useEffect(() => {
    void getSettings()
      .then((data) => {
        const b = Number(data.settings.baseline_m);
        const d = Number(data.settings.behind_m);
        if (Number.isFinite(b) && b > 0) setBaselineCm(Math.round(b * 100));
        if (Number.isFinite(d) && d >= 0) setBehindCm(Math.round(d * 100));
      })
      .catch(() => undefined);
  }, []);

  const run = useCallback(
    async (fn: () => Promise<unknown>, ok?: string): Promise<boolean> => {
      setBusy(true);
      try {
        await fn();
        if (ok) onToast({ kind: "success", title: ok });
        return true;
      } catch (e) {
        if (e instanceof ApiError) {
          onToast({ kind: "error", title: e.body.title, detail: e.body.detail, hint: e.body.hint });
        } else {
          onToast({ kind: "error", title: "Something went wrong", detail: String(e) });
        }
        return false;
      } finally {
        setBusy(false);
      }
    },
    [onToast],
  );

  function goNext() {
    const i = STEPS.findIndex((s) => s.id === step);
    if (i < STEPS.length - 1) setStep(STEPS[i + 1].id);
  }

  function goBack() {
    const i = STEPS.findIndex((s) => s.id === step);
    if (i > 0) setStep(STEPS[i - 1].id);
  }

  function clickPost(side: "L" | "R", x: number, y: number, viewW: number, viewH: number) {
    void postAction("align_click", { side, x, y, view_w: viewW, view_h: viewH }).catch((e) => {
      if (e instanceof ApiError) {
        onToast({ kind: "error", title: e.body.title, detail: e.body.detail, hint: e.body.hint });
      }
    });
  }

  async function saveMeasures() {
    const ok = await run(async () => {
      await putSettings({
        baseline_m: Math.max(0.2, baselineCm / 100),
        behind_m: Math.min(0.5, Math.max(0, behindCm / 100)),
        gaa_goal: false,
      });
    }, "Measurements saved");
    if (ok) goNext();
  }

  async function savePosts() {
    const ok = await run(() => postAction("align_save"), "Posts saved");
    if (ok) goNext();
  }

  function finish() {
    try {
      localStorage.setItem("wreneye_setup_done", "1");
    } catch {
      /* ignore */
    }
    onToast({ kind: "success", title: "Setup complete", detail: "You’re ready to watch for shots." });
    onFinished();
  }

  const showProgress = step !== "welcome" && step !== "done";

  return (
    <div className="mx-auto flex w-full max-w-5xl flex-col gap-4 pb-10">
      {showProgress ? (
        <div className="panel px-4 py-3">
          <div className="text-[11px] font-medium uppercase tracking-wider text-mist-500">
            Setup · step {stepIndex} of {STEPS.length - 2}
          </div>
          <div className="mt-2 flex flex-wrap gap-1">
            {STEPS.filter((s) => s.id !== "welcome" && s.id !== "done").map((s) => {
              const i = STEPS.findIndex((x) => x.id === s.id);
              return (
                <button
                  key={s.id}
                  type="button"
                  className={`min-h-7 px-2.5 text-xs ${
                    s.id === step
                      ? "bg-ink-700 text-mist-100"
                      : i < stepIndex
                        ? "text-pitch-400"
                        : "text-mist-500"
                  }`}
                  onClick={() => {
                    if (i <= stepIndex) setStep(s.id);
                  }}
                >
                  {s.title}
                </button>
              );
            })}
          </div>
        </div>
      ) : null}

      {step === "welcome" ? (
        <div className="panel p-6">
          <h1 className="font-display text-2xl font-semibold">Set up Wreneye</h1>
          <p className="mt-2 max-w-xl text-sm text-mist-300">
            Four short steps: turn on the cameras, check the picture, enter two tape
            measures, then tap the goal posts on screen.
          </p>
          <p className="mt-2 text-sm text-mist-500">
            Cameras can look up across the goal mouth at the sky — that’s fine.
          </p>
          <div className="mt-6">
            <button type="button" className="btn-primary min-h-11 px-6 text-sm" onClick={goNext}>
              Start setup
            </button>
          </div>
        </div>
      ) : null}

      {step === "cameras" ? (
        <div className="panel p-6">
          <h1 className="font-display text-2xl font-semibold">Turn on the cameras</h1>
          <p className="mt-2 text-sm text-mist-300">
            Plug both USB cameras into this computer, then press the big button. You should see two
            live pictures.
          </p>
          <div className="mt-5 flex flex-wrap gap-2">
            <TooltipButton
              className="btn-primary min-h-11 px-6 text-sm"
              disabled={busy || !!state?.switching}
              onClick={() =>
                run(async () => {
                  await setSource("local");
                }, "Opening cameras…")
              }
            >
              Use my cameras
            </TooltipButton>
            <TooltipButton
              className="btn-secondary min-h-11 px-4 text-sm"
              disabled={busy}
              onClick={() =>
                run(async () => {
                  await setSource("demo");
                }, "Demo opened")
              }
            >
              Practice with a demo
            </TooltipButton>
          </div>
          {state?.source_ready ? (
            <p
              className={`mt-3 text-sm ${
                state.camera_errors?.some(Boolean) ? "text-amber-warn" : "text-pitch-400"
              }`}
            >
              {state.mode === "demo"
                ? "Demo is playing. Continue when both sides show a picture."
                : state.camera_errors?.some(Boolean)
                  ? "Only one camera is working. You need both to mark the posts and make calls."
                  : "Cameras are on. Continue when both sides look live."}
            </p>
          ) : (
            <p className="mt-3 text-sm text-mist-500">
              {state?.source_message || "Waiting for cameras…"}
            </p>
          )}
          {state?.cameras ? (
            <CameraPicker
              current={state.cameras}
              disabled={busy || !!state.switching}
              onPick={(left, right) =>
                run(() => setSource("local", null, { left, right }), "Cameras changed")
              }
            />
          ) : null}
          <div className="mt-4 grid gap-2 sm:grid-cols-2">
            <CamPanel label="LEFT" src={leftSrc} error={state?.camera_errors?.[0]} emptyText="No picture yet" />
            <CamPanel label="RIGHT" src={rightSrc} error={state?.camera_errors?.[1]} emptyText="No picture yet" />
          </div>
          <StepNav
            onBack={goBack}
            nextLabel="Next"
            onNext={goNext}
            nextDisabled={!state?.source_ready}
          />
        </div>
      ) : null}

      {step === "picture" ? (
        <div className="panel p-6">
          <h1 className="font-display text-2xl font-semibold">Does the picture look right?</h1>
          <p className="mt-2 text-sm text-mist-300">
            Standing behind the goal, wave a hand in front of the left-hand camera: it should show under LEFT. If not, go back
            and press <strong>Swap</strong>. Sky or the top of the
            posts should be toward the top of each picture. Press <strong>Fix left</strong> or{" "}
            <strong>Fix right</strong> until it looks right.
          </p>
          <div className="mt-4 flex flex-wrap gap-2">
            <TooltipButton
              className="btn-secondary min-h-10"
              disabled={busy || !state?.source_ready}
              onClick={() => run(() => postAction("orient_cycle", { side: "left" }))}
            >
              Fix left
            </TooltipButton>
            <TooltipButton
              className="btn-secondary min-h-10"
              disabled={busy || !state?.source_ready}
              onClick={() => run(() => postAction("orient_cycle", { side: "right" }))}
            >
              Fix right
            </TooltipButton>
          </div>
          <div className="mt-4 grid gap-2 sm:grid-cols-2">
            <CamPanel label="LEFT" src={leftSrc} error={state?.camera_errors?.[0]} emptyText="No picture yet" />
            <CamPanel label="RIGHT" src={rightSrc} error={state?.camera_errors?.[1]} emptyText="No picture yet" />
          </div>
          <StepNav onBack={goBack} nextLabel="Looks good" onNext={goNext} />
        </div>
      ) : null}

      {step === "measure" ? (
        <div className="panel p-6">
          <h1 className="font-display text-2xl font-semibold">Two quick measurements</h1>
          <p className="mt-2 text-sm text-mist-300">
            Use a tape measure. Enter centimetres — we’ll convert the rest.
          </p>
          <div className="mt-6 grid max-w-md gap-5">
            <div>
              <label className="label" htmlFor="base-cm">
                How far apart are the two cameras?
              </label>
              <div className="flex items-center gap-2">
                <input
                  id="base-cm"
                  type="number"
                  className="field max-w-[8rem] text-lg"
                  min={20}
                  max={1200}
                  value={baselineCm}
                  onChange={(e) => setBaselineCm(Number(e.target.value))}
                />
                <span className="text-sm text-mist-500">cm · lens centre to lens centre</span>
              </div>
            </div>
            <div>
              <label className="label" htmlFor="behind-cm">
                How far behind the posts are the lenses?
              </label>
              <div className="flex items-center gap-2">
                <input
                  id="behind-cm"
                  type="number"
                  className="field max-w-[8rem] text-lg"
                  min={0}
                  max={50}
                  value={behindCm}
                  onChange={(e) => setBehindCm(Number(e.target.value))}
                />
                <span className="text-sm text-mist-500">cm · to the post face</span>
              </div>
            </div>
          </div>
          <StepNav
            onBack={goBack}
            nextLabel="Save & continue"
            onNext={() => void saveMeasures()}
            nextDisabled={busy}
          />
        </div>
      ) : null}

      {step === "posts" ? (
        <div className="flex flex-col gap-3">
          <div className="panel p-6">
            <h1 className="font-display text-2xl font-semibold">Tap the goal posts</h1>
            <p className="mt-2 text-sm text-mist-300">
              We’ll highlight which camera to click. On each post tap the{" "}
              <strong>lower</strong> mark first, then the <strong>upper</strong> mark. Do the far
              post, then the near post — left camera first, then right.
            </p>
            {state?.align_step ? (
              <div className="mt-4 border border-amber-warn/40 bg-amber-warn/10 px-4 py-3">
                <div className="text-base font-semibold text-amber-warn">{state.align_step.title}</div>
                <div className="mt-1 text-sm text-mist-300">{state.align_step.detail}</div>
              </div>
            ) : (
              <p className="mt-3 text-sm text-mist-500">
                {postsSaved
                  ? "Posts are already saved. You can re-mark them or continue."
                  : "Press Start marking when you’re ready."}
              </p>
            )}
            <div className="mt-4 flex flex-wrap gap-2">
              {!inAlign ? (
                <TooltipButton
                  className="btn-primary min-h-10 px-5"
                  disabled={busy || !state?.source_ready}
                  reason="Turn cameras on in the Cameras step first"
                  onClick={() => run(() => postAction("align_start"), "Tap the posts")}
                >
                  Start marking
                </TooltipButton>
              ) : (
                <>
                  <TooltipButton
                    className="btn-primary min-h-10 px-5"
                    disabled={busy || !state?.align_step?.done}
                    reason="Finish all 8 taps first"
                    onClick={() => void savePosts()}
                  >
                    Save posts
                  </TooltipButton>
                  <TooltipButton
                    className="btn-ghost min-h-10"
                    disabled={busy}
                    onClick={() => run(() => postAction("align_reset"))}
                  >
                    Start over
                  </TooltipButton>
                </>
              )}
            </div>
          </div>
          <div className="grid min-h-[40vh] gap-px bg-ink-700 sm:grid-cols-2">
            <CamPanel
              fill
              label="LEFT"
              src={leftSrc}
              active={inAlign && state?.align_step?.side === "L"}
              emptyText="No picture yet"
              onClickFrame={
                inAlign
                  ? (x, y, viewW, viewH) => clickPost("L", x, y, viewW, viewH)
                  : undefined
              }
            />
            <CamPanel
              fill
              label="RIGHT"
              src={rightSrc}
              active={inAlign && state?.align_step?.side === "R"}
              emptyText="No picture yet"
              onClickFrame={
                inAlign
                  ? (x, y, viewW, viewH) => clickPost("R", x, y, viewW, viewH)
                  : undefined
              }
            />
          </div>
          <StepNav
            onBack={goBack}
            nextLabel="Next"
            onNext={goNext}
            nextDisabled={!postsSaved}
          />
        </div>
      ) : null}

      {step === "done" ? (
        <div className="panel p-6">
          <h1 className="font-display text-2xl font-semibold">You’re set</h1>
          <p className="mt-2 text-sm text-mist-300">
            On <strong>Watch</strong>, press <strong>Start watching</strong> with live cameras, or{" "}
            <strong>Run call</strong> with a demo. After a call, Space plays/pauses and the arrow
            keys step one frame at a time.
          </p>
          <ul className="mt-4 list-disc space-y-1 pl-5 text-sm text-mist-500">
            <li>Moved the cameras? Open Setup again and re-tap the posts.</li>
            <li>Want sharper lenses later? Settings → Lens calibration (optional).</li>
          </ul>
          <div className="mt-6 flex flex-wrap gap-2">
            <button type="button" className="btn-primary min-h-11 px-6 text-sm" onClick={finish}>
              Go to Watch
            </button>
            <button type="button" className="btn-ghost min-h-11" onClick={() => setStep("welcome")}>
              Start setup over
            </button>
          </div>
        </div>
      ) : null}
    </div>
  );
}
