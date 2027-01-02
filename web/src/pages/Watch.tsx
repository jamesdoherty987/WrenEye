import { Suspense, lazy, useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import {
  Camera,
  Check,
  Circle,
  Crosshair,
  FolderCheck,
  Play,
  Save,
  Square,
  TriangleAlert,
  X,
} from "lucide-react";
import { getDemos, postAction, setSource } from "../api/client";
import { callInfo, normalizeCall } from "../callLabels";
import { AlignGuide, CamPair, StalePosts } from "../components/AlignGuide";
import { KeepSaveDialog } from "../components/KeepSaveDialog";
import { OrthoPanel } from "../components/OrthoView";
import { Crossing } from "../components/tests/Crossing";
import { PlayButtons, REPLAY_SPEEDS, Timeline, TransportBar } from "../components/Transport";
import { Bug, Button, CallTag, Notice, Progress, Segmented, cx } from "../components/ui";
import { useKeys } from "../lib/keys";
import { distance, gapAtLine, lastFrame, replay, useScene } from "../lib/replay";
import { useRun, useToasts } from "../lib/toast";
import type { CallState, DemoItem, OrthoScene, SessionState, TabId, Vec3 } from "../types";

const Scene3D = lazy(() => import("../components/Scene3D"));

const HIDE_DRAWING = "scorejury_hide_drawing";
const DRAWN = "scorejury_drawn_as";
const DRAWN_AS = [
  { id: "close", title: "Close-up", hint: "The ball at the post, to scale" },
  { id: "3d", title: "3D", hint: "Turn it around with the mouse" },
  { id: "flat", title: "Measured", hint: "Front, side and from above, to scale" },
] as const;

type Props = { state: SessionState | null; go: (tab: TabId) => void };

export function WatchPage({ state, go }: Props) {
  if (state?.phase === "replay") return <Replay state={state} go={go} />;
  return <Live state={state} go={go} />;
}

/* ————— Before a call ————— */

function Live({ state, go }: Props) {
  const { busy, run } = useRun();
  const [demos, setDemos] = useState<DemoItem[] | null>(null);
  const opened = useRef(false);

  const phase = state?.phase ?? "idle";
  const isDemo = state?.mode !== "local";
  const armed = !!state?.detect_armed && !isDemo;
  const deciding = phase === "deciding";
  const aligning = phase === "align";
  const ready = !!state?.source_ready && !state.switching;
  const recording = armed && /record/i.test(state?.watch_status ?? "");

  useEffect(() => {
    void getDemos()
      .then(setDemos)
      .catch(() => setDemos([]));
  }, []);

  // Something to look at straight away
  useEffect(() => {
    if (opened.current || !state || !demos?.length) return;
    opened.current = true;
    if (state.mode === "demo" && phase === "idle" && !state.source_ready && !state.switching) {
      void run(() => setSource("demo", state.demo));
    }
  }, [state, demos, phase, run]);

  const start = () => void run(() => postAction("arm"));
  const stop = () => void run(() => postAction("disarm"));
  const markPosts = () =>
    void run(async () => {
      if (armed) await postAction("disarm");
      await postAction("align_start");
    });

  useKeys(
    {
      a: () => ready && !busy && markPosts(),
      d: () => ready && !busy && (armed ? stop() : start()),
      Escape: () => armed && stop(),
    },
    !aligning && !deciding,
  );
  useKeys({ Escape: () => void postAction("close_call").catch(() => undefined) }, deciding);

  const badge = !state?.has_frames ? null : isDemo ? (
    <Bug>Demo</Bug>
  ) : (
    <Bug>
      <span className={cx("size-2", armed ? "animate-pulse bg-bad" : "bg-pitch")} aria-hidden />
      {recording ? "Recording" : armed ? "Watching" : "Live"}
    </Bug>
  );

  return (
    <div className="flex h-full min-h-0 flex-col lg:flex-row">
      <div className="relative flex min-h-[45vh] min-w-0 flex-1 lg:min-h-0">
        <CamPair state={state} className="flex-1" badges={badge} />
        {deciding && state ? <Deciding state={state} /> : null}
      </div>

      <aside className="flex w-full shrink-0 flex-col overflow-y-auto border-ink-600 bg-ink-900 max-lg:border-t lg:w-[340px] lg:border-l">
        {aligning && state ? (
          <div className="p-5">
            <AlignGuide state={state} />
          </div>
        ) : (
          <>
            <div className="flex flex-1 flex-col gap-6 p-5">
              <Segmented
                label="Picture source"
                off={busy || state?.switching || deciding}
                options={[
                  { id: "local", title: "My cameras" },
                  { id: "demo", title: "Demo clips" },
                ]}
                value={isDemo ? "demo" : "local"}
                onChange={(mode) => void run(() => setSource(mode as "demo" | "local", state?.demo))}
              />
              {isDemo ? (
                <DemoList
                  demos={demos}
                  current={state?.demo ?? null}
                  off={busy || !!state?.switching || deciding}
                  onPick={(name) => void run(() => setSource("demo", name))}
                />
              ) : (
                <section>
                  <h2 className="eyebrow mb-2">Cameras</h2>
                  <p role="status" className="text-pretty text-base font-medium">
                    {state?.switching
                      ? "Opening the cameras…"
                      : state?.watch_status || state?.source_message || "Cameras are off"}
                  </p>
                  {state && !state.source_ready && !state.switching ? (
                    <Button className="mt-3 w-full" off={busy} onClick={() => void run(() => setSource("local"))}>
                      <Camera size={16} /> Turn on the cameras
                    </Button>
                  ) : null}
                </section>
              )}
              {state ? <Readiness state={state} go={go} /> : null}
              {state?.posts_stale ? <StalePosts /> : null}
            </div>

            <div className="sticky bottom-0 flex flex-col gap-2 border-t border-ink-600 bg-ink-900 p-5">
              {armed ? (
                <Button look="stop" size="lg" off={busy} onClick={stop} title="Stop watching (D)">
                  <Square size={16} fill="currentColor" /> Stop watching
                </Button>
              ) : (
                <Button
                  look="primary"
                  size="lg"
                  off={busy || deciding || (!ready && (isDemo ? "Pick a clip first" : "Turn on the cameras first"))}
                  onClick={start}
                  title={isDemo ? "Make the call (D)" : "Start watching (D)"}
                >
                  <Play size={16} fill="currentColor" />
                  {isDemo ? "Make the call" : "Start watching"}
                </Button>
              )}
              <Button
                off={busy || deciding || (!ready && "Open a clip or turn on the cameras first")}
                onClick={markPosts}
                title="Mark the posts (A)"
              >
                <Crosshair size={16} /> {state?.aligned ? "Mark the posts again" : "Mark the posts"}
              </Button>
            </div>
          </>
        )}
      </aside>
    </div>
  );
}

function DemoList({
  demos,
  current,
  off,
  onPick,
}: {
  demos: DemoItem[] | null;
  current: string | null;
  off: boolean;
  onPick: (name: string) => void;
}) {
  return (
    <section>
      <h2 className="eyebrow mb-2">Clips</h2>
      {demos?.length === 0 ? (
        <p className="text-paper/60">There are no demo clips on this computer.</p>
      ) : (
        <ul className="border border-ink-600">
          {demos?.map((d, i) => {
            const on = d.name === current;
            return (
              <li key={d.name} className="border-b border-ink-700 last:border-0">
                <button
                  type="button"
                  aria-current={on || undefined}
                  aria-disabled={off || undefined}
                  onClick={() => !off && !on && onPick(d.name)}
                  className={cx(
                    "flex h-11 w-full items-center justify-between border-l-[3px] px-3 text-left transition-colors",
                    on ? "border-l-pitch bg-ink-700" : "border-l-transparent hover:bg-ink-800",
                  )}
                >
                  <span className={cx("font-medium", !on && "text-paper/75")}>Shot {i + 1}</span>
                  <CallTag call={d.call} className="text-[13px]" />
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}

function Readiness({
  state,
  go,
  title = "Ready to call",
}: {
  state: SessionState;
  go: (tab: TabId) => void;
  title?: string;
}) {
  const cams = state.mode === "local";
  const broken = state.camera_errors.some(Boolean);
  const rows: { ok: boolean; warn?: boolean; text: string; link?: [string, TabId] }[] = [
    {
      ok: state.source_ready && !broken,
      warn: broken,
      text: broken
        ? "A camera needs attention"
        : state.source_ready
          ? cams
            ? "Both cameras on"
            : "Clip open"
          : cams
            ? "Cameras off"
            : "No clip open",
      link: broken || (cams && !state.source_ready) ? ["Setup", "setup"] : undefined,
    },
    {
      ok: state.aligned && !state.posts_stale,
      warn: state.posts_stale,
      text: state.aligned ? (state.posts_stale ? "Posts need marking again" : "Posts marked") : "Posts not marked",
    },
    {
      ok: state.model_ready,
      text: state.model_ready ? "Ball finder trained" : "No ball finder yet",
      link: state.model_ready ? undefined : ["Train", "train"],
    },
  ];
  return (
    <section>
      <h2 className="eyebrow mb-3">{title}</h2>
      <ul className="flex flex-col gap-2.5">
        {rows.map((r) => (
          <li key={r.text} className="flex items-center gap-2.5">
            {r.ok ? (
              <Check size={16} strokeWidth={3} className="shrink-0 text-pitch" aria-label="Done" />
            ) : r.warn ? (
              <TriangleAlert size={16} className="shrink-0 text-wide" aria-label="Needs attention" />
            ) : (
              <Circle size={16} className="shrink-0 text-ink-500" aria-label="To do" />
            )}
            <span className={r.ok ? "text-paper/85" : "text-paper/65"}>{r.text}</span>
            {r.link ? (
              <button
                type="button"
                className="ml-auto text-[13px] font-semibold text-pitch hover:underline"
                onClick={() => go(r.link![1])}
              >
                {r.link[0]}
              </button>
            ) : null}
          </li>
        ))}
      </ul>
    </section>
  );
}

function Deciding({ state }: { state: SessionState }) {
  const part = state.decide_progress;
  return (
    <div className="absolute inset-0 z-20 flex items-center justify-center bg-ink-950/75" role="status">
      <div className="rise w-72 text-center">
        <div className="display text-3xl">Checking</div>
        <p className="mt-2 text-paper/70">
          {part === null ? "Getting the clip ready" : "Following the ball in both pictures"}
        </p>
        {part === null ? (
          <div className="mt-5 h-1 overflow-hidden bg-ink-600">
            <div className="sweep h-full w-1/4 bg-pitch" />
          </div>
        ) : (
          <Progress className="mt-5" label="Checking the clip" value={part} />
        )}
        <Button
          look="ghost"
          size="sm"
          className="mt-4"
          onClick={() => void postAction("close_call").catch(() => undefined)}
        >
          Cancel
        </Button>
      </div>
    </div>
  );
}

/* ————— After a call ————— */

function Replay({ state, go }: { state: SessionState; go: (tab: TabId) => void }) {
  const { call } = state;
  const { busy, run } = useRun();
  const { show } = useToasts();
  const { scene, spans } = useScene(call.ortho_id);
  const info = callInfo(call.banner || call.call);
  const [aspect, setAspect] = useState(0.625);
  const [saving, setSaving] = useState(false);
  const cross = scene?.cross?.frame ?? null;
  // Without a tracked ball the drawing is just an empty goal
  const measured = !call.example;
  // The choice sticks from replay to replay
  const [drawing, setDrawing] = useState(() => localStorage.getItem(HIDE_DRAWING) !== "1");
  const toggleDrawing = () => {
    localStorage.setItem(HIDE_DRAWING, drawing ? "1" : "0");
    setDrawing(!drawing);
  };
  const [drawnAs, pickDrawnAs] = useState(() => (DRAWN_AS.find((d) => d.id === localStorage.getItem(DRAWN))?.id ?? "3d"));
  const setDrawnAs = (as: (typeof DRAWN_AS)[number]["id"]) => {
    localStorage.setItem(DRAWN, as);
    pickDrawnAs(as);
  };

  const close = () => void run(() => postAction("close_call"));
  const canSave = call.can_keep && !call.kept_path;
  useKeys({
    " ": () => replay.toggle(),
    ArrowLeft: () => replay.step(-1),
    ArrowRight: () => replay.step(1),
    Home: () => replay.seek(0),
    End: () => replay.seek(lastFrame(call)),
    c: () => cross !== null && replay.seek(cross),
    v: () => measured && toggleDrawing(),
    s: () => canSave && setSaving(true),
    Escape: close,
  });

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex min-h-0 flex-1 [container-type:size] max-lg:flex-col">
        <CamPair
          state={state}
          onAspect={setAspect}
          badges={
            <Bug>
              <span className="size-2 bg-bad" aria-hidden /> Replay
            </Bug>
          }
          className="shrink-0 max-lg:h-[45%] lg:w-[var(--cams)]"
          // As tall as the pictures allow, leaving the rest for the call and the drawing
          style={{ "--cams": `min(${measured && drawing ? 58 : 70}cqw, ${200 * aspect}cqh)` } as CSSProperties}
        />
        <div className="flex min-h-0 min-w-0 flex-1 flex-col bg-ink-900 max-lg:overflow-y-auto">
          <Verdict call={call} scene={scene} />
          <div className={cx("flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-5 pt-3", measured && drawing && "max-lg:min-h-[440px]")}>
            {measured ? (
              <div className="flex shrink-0 items-center justify-between">
                {drawing ? (
                  <Segmented size="sm" label="Show the shot as" options={DRAWN_AS} value={drawnAs} onChange={setDrawnAs} />
                ) : null}
                <Button
                  size="sm"
                  look="ghost"
                  className={drawing ? "-mr-3" : "-ml-3"}
                  onClick={toggleDrawing}
                  title={drawing ? "More room for the pictures (V)" : "Show the drawing (V)"}
                >
                  {drawing ? "Hide" : "Show the drawing"}
                </Button>
              </div>
            ) : null}
            {!measured ? (
              <Readiness state={state} go={go} title="To measure shots, Scorejury needs" />
            ) : scene && drawing ? (
              <div className="min-h-0 flex-1">
                {drawnAs === "close" ? (
                  <CloseUp scene={scene} color={info.hex} />
                ) : drawnAs === "flat" ? (
                  <OrthoPanel scene={scene} frame={call.frame_i} color={info.hex} />
                ) : (
                  <Suspense fallback={null}>
                    <ReplayIn3D scene={scene} call={call.call} frame={call.frame_i} />
                  </Suspense>
                )}
              </div>
            ) : null}
          </div>
        </div>
      </div>

      <TransportBar
        frame={call.frame_i}
        count={call.frame_n}
        speed={call.speed}
        speeds={REPLAY_SPEEDS}
        onSpeed={(s) => replay.speed(s)}
        play={<PlayButtons playing={call.playing} onToggle={replay.toggle} onStep={replay.step} />}
        timeline={
          <Timeline
            frame={call.frame_i}
            count={call.frame_n}
            spans={spans}
            mark={cross}
            markTitle="Crossed the line"
            markColor={info.hex}
            onSeek={replay.seek}
          />
        }
      >
        <div className="flex gap-2">
          {cross !== null ? (
            <Button onClick={() => replay.seek(cross)} title="Go to the crossing (C)">
              <Crosshair size={16} /> Crossing
            </Button>
          ) : null}
          {call.kept_path ? (
            <Button onClick={() => go("clips")}>
              <FolderCheck size={16} className="text-pitch" /> Saved, open Clips
            </Button>
          ) : (
            <Button off={!canSave && "There’s nothing to save"} onClick={() => setSaving(true)} title="Save (S)">
              <Save size={16} /> Save clip
            </Button>
          )}
          <Button look="ghost" off={busy} onClick={close} title="Close (Esc)">
            <X size={16} /> Close
          </Button>
        </div>
      </TransportBar>

      {saving ? (
        <KeepSaveDialog
          call={call.call || call.banner}
          example={call.example}
          onClose={() => setSaving(false)}
          onSaved={(title, already) => {
            setSaving(false);
            show({
              kind: "success",
              title: already ? "Already saved" : "Clip saved",
              detail: title || undefined,
              actionLabel: "Open Clips",
              onAction: () => go("clips"),
            });
          }}
        />
      ) : null}
    </div>
  );
}

function Verdict({ call, scene }: { call: CallState; scene: OrthoScene | null }) {
  const info = callInfo(call.banner || call.call);
  const pct = Math.round(call.confidence ?? 0);
  const key = normalizeCall(call.banner || call.call);
  const gap = key === "no_cross" || key === "no_call" ? "" : gapAtLine(scene);
  const cross = scene?.cross;
  // Test rigs are small, so metres would say little there
  const facts = [
    cross?.speed_kmh ? `${cross.speed_kmh} km/h` : "",
    cross?.y != null ? `${cross.y < 1 ? `${Math.round(cross.y * 100)} cm` : `${cross.y.toFixed(1)} m`} over the bar` : "",
    cross?.doubt ? `measured to within ${distance(Math.max(0.01, cross.doubt))}` : "",
  ].filter(Boolean);
  return (
    <section aria-label="Call" className="shrink-0 border-b border-ink-600 p-5">
      <div className="flex items-stretch gap-4" key={call.ortho_id}>
        <div className={cx("w-1.5 shrink-0", info.bg)} aria-hidden />
        <div className="min-w-0 flex-1">
          <h1 className={cx("display wipe text-4xl xl:text-5xl", info.text)}>{info.title}</h1>
          <p className="mt-2 text-pretty text-base text-paper/80">
            {key === "post" && scene?.hit_post && !cross ? "The ball came back off the post." : info.meaning}
            {gap ? <span className="block text-paper/60">{gap}</span> : null}
          </p>
          {facts.length ? <p className="nums mt-1 text-[13px] text-paper/50">{facts.join(", ")}</p> : null}
        </div>
        {pct > 0 ? (
          <div className="shrink-0 text-right" title={call.confidence_note}>
            <div className="nums text-3xl font-bold leading-none">{pct}%</div>
            <div className="mt-1.5 text-[13px] text-paper/60">sure</div>
          </div>
        ) : null}
      </div>
      {call.example ? (
        <Notice tone="warn" className="mt-4">
          This is the demo’s known answer. Scorejury couldn’t follow the ball itself in this clip, so nothing
          was measured.
        </Notice>
      ) : null}
    </section>
  );
}

/** The goal line at the nearer post, seen from behind the goal like the two cameras. */
function CloseUp({ scene, color }: { scene: OrthoScene; color: string }) {
  const { cross } = scene;
  return (
    <Crossing
      goal={{ half: scene.half, postW: 2 * scene.post_r, ballR: scene.ball_r, top: scene.post_top }}
      got={cross && cross.y != null ? [cross.x, cross.y, 0] : null}
      doubt={cross?.doubt ?? null}
      color={color}
      from="behind"
      empty={scene.hit_post ? "The ball came back off the post, so it never crossed the line." : "The ball wasn’t seen crossing the line."}
      className="size-full min-h-[320px] bg-ink-950"
    />
  );
}

const NO_TRUTH: Vec3[] = [];
const SHOW = { plane: true, tracked: true, truth: false };

function ReplayIn3D({ scene, call, frame }: { scene: OrthoScene; call: string; frame: number }) {
  const goal = useMemo(
    () => ({ half: scene.half, postW: 2 * scene.post_r, top: scene.post_top, ground: scene.ground_y }),
    [scene],
  );
  const track = useMemo(() => {
    const { cross } = scene;
    return {
      call,
      path: scene.ball.map((p) => p && (p.slice(0, 3) as Vec3)),
      cross: cross && cross.y != null ? ([cross.x, cross.y, 0] as Vec3) : null,
      crossFrame: cross?.frame ?? null,
    };
  }, [scene, call]);
  return <Scene3D goal={goal} truth={NO_TRUTH} track={track} frame={frame} show={SHOW} className="size-full min-h-[320px]" />;
}
