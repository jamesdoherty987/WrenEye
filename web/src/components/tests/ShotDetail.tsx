import { Suspense, lazy, useEffect, useMemo, useState } from "react";
import { ArrowLeft, ChevronLeft, ChevronRight, Crosshair } from "lucide-react";
import { getTestFlight, getTestTrack, testVideo } from "../../api/client";
import { callInfo } from "../../callLabels";
import { useKeys } from "../../lib/keys";
import type { TestFlight, TestRun, TestShot, TestTrack, Vec3 } from "../../types";
import { Verdict, runName } from "../../pages/Tests";
import { PlayButtons, Timeline, TransportBar, type Span } from "../Transport";
import { Button, CallTag, Notice, cx } from "../ui";
import { CamView } from "./CamView";
import { Crossing } from "./Crossing";
import { BALL_R, HALF, POST_W, type Show } from "./draw";
import { useClip } from "./useClip";

const Scene3D = lazy(() => import("../Scene3D"));

const NO_PATH: Vec3[] = [];
const LAYERS: { id: keyof Show; title: string; swatch: string }[] = [
  { id: "tracked", title: "Tracking", swatch: "bg-[#f2c14e]" },
  { id: "plane", title: "Goal line", swatch: "bg-pitch" },
  { id: "truth", title: "True flight", swatch: "bg-paper" },
];

const go = (id?: string) => {
  location.hash = id ? `tests/${id}` : "tests";
};

/** Frames where both cameras followed the ball. */
function spansOf(track: TestTrack | null): Span[] {
  const out: Span[] = [];
  track?.path.forEach((p, i) => {
    if (!p) return;
    const last = out[out.length - 1];
    if (last && i - last[1] <= 3) last[1] = i;
    else out.push([i, i]);
  });
  return out;
}

export function ShotDetail({
  shot,
  run,
  runs,
  onRun,
  place,
  prev,
  next,
}: {
  shot: TestShot;
  run: TestRun | null;
  runs: TestRun[];
  onRun: (id: string) => void;
  place: [number, number];
  prev?: string;
  next?: string;
}) {
  const [flight, setFlight] = useState<TestFlight | null>(null);
  const [track, setTrack] = useState<TestTrack | null>(null);
  const [show, setShow] = useState<Show>({ plane: true, tracked: true, truth: true });
  const clip = useClip(testVideo(shot.id), shot.fps, shot.frames);
  const result = run?.results.find((r) => r.id === shot.id) ?? null;
  const failed = result?.call === "failed";

  useEffect(() => {
    let on = true;
    setFlight(null);
    getTestFlight(shot.id).then((f) => on && setFlight(f), () => {});
    return () => {
      on = false;
    };
  }, [shot.id]);
  const runId = result && !failed ? run!.id : null;
  useEffect(() => {
    let on = true;
    setTrack(null);
    if (runId) getTestTrack(runId, shot.id).then((t) => on && setTrack(t), () => {});
    return () => {
      on = false;
    };
  }, [runId, shot.id]);

  const goal = useMemo(() => ({ half: HALF, postW: POST_W, top: shot.post_top, ground: shot.ground }), [shot.post_top, shot.ground]);
  const flown = useMemo(
    () => track && { call: track.call, path: track.path, cross: track.cross ?? null, crossFrame: track.cross_frame ?? null },
    [track],
  );
  const spans = useMemo(() => spansOf(track), [track]);
  const mark = track?.cross_frame ?? shot.cross_frame;
  const toCross = () => mark != null && clip.seek(mark);
  useKeys({
    " ": clip.toggle,
    ArrowLeft: () => clip.step(-1),
    ArrowRight: () => clip.step(1),
    Home: () => clip.seek(0),
    End: () => clip.seek(shot.frames - 1),
    c: toCross,
    "[": () => prev && go(prev),
    "]": () => next && go(next),
    Escape: () => go(),
  });

  const truth = flight?.path ?? NO_PATH;
  const info = callInfo(result?.call ?? shot.call);
  const view = flight?.view;
  const shared = { video: clip.video, frame: clip.frame, ready: clip.ready, shot, truth, track, show };
  const history = runs.flatMap((r) => {
    const own = r.results.find((x) => x.id === shot.id);
    return own ? [{ run: r, own }] : [];
  });

  return (
    <div className="flex min-h-full flex-col">
      <div className="mx-auto flex w-full max-w-[1760px] flex-1 flex-col gap-3 px-5 pb-4 pt-4">
        <header className="flex flex-wrap items-center gap-x-5 gap-y-3">
          <Button look="ghost" icon aria-label="All shots" title="All shots (Esc)" onClick={() => go()} className="-ml-2.5 -mr-3">
            <ArrowLeft size={20} />
          </Button>
          <div className="min-w-0">
            <h1 className="display truncate text-xl">{shot.title}</h1>
            <p className="mt-1.5 truncate text-[13px] text-paper/60">
              {[shot.about, shot.look_title.toLowerCase(), shot.speed_kmh ? `${shot.speed_kmh} km/h` : ""].filter(Boolean).join(", ")}
            </p>
          </div>
          {result ? (
            <div className={cx("flex h-11 items-center gap-3 border-l-[3px] bg-ink-850 pl-3 pr-4", result.right ? "border-pitch" : result.limit ? "border-ink-500" : "border-bad")}>
              <Verdict result={result} big />
              <span className={cx("display text-lg", info.text)}>{failed ? "Couldn’t run" : info.title}</span>
              {result.right ? null : <span className="text-[13px] text-paper/60">should be {callInfo(shot.call).title.toLowerCase()}</span>}
            </div>
          ) : (
            <span className="text-[13px] text-paper/60">
              Not in this run. The true call is <CallTag call={shot.call} />
            </span>
          )}
          <div className="ml-auto flex items-center gap-1">
            <span className="nums mr-2 text-[13px] text-paper/50">
              {place[0]} of {place[1]}
            </span>
            <Button icon aria-label="Previous shot" title="Previous shot ([)" off={!prev} onClick={() => go(prev)}>
              <ChevronLeft size={20} />
            </Button>
            <Button icon aria-label="Next shot" title="Next shot (])" off={!next} onClick={() => go(next)}>
              <ChevronRight size={20} />
            </Button>
          </div>
        </header>

        {shot.limit ? <Notice>{shot.limit} It’s here to show where the rig stops working, and doesn’t count in the score.</Notice> : null}
        {clip.failed ? <Notice tone="bad">This video didn’t load.</Notice> : null}

        {/* Heights match: 16:9 beside two 5:8 pictures */}
        <div className="flex gap-2 max-xl:flex-col">
        <div className="grid shrink-0 grid-cols-[1280fr_450fr_450fr] gap-2 max-md:grid-cols-2 xl:w-[min(calc(100%-240px),calc(43vh*3.056))] [&>*:first-child]:max-md:col-span-2">
          {view ? (
            <>
              <CamView {...shared} title="From the pitch" crop={view.pitch} P={view.P} size={[view.pitch[2], view.pitch[3]]} />
              <CamView {...shared} title="Left camera" crop={view.left} P={track?.P[0] ?? null} size={track?.size ?? [800, 1280]} side={0} />
              <CamView {...shared} title="Right camera" crop={view.right} P={track?.P[1] ?? null} size={track?.size ?? [800, 1280]} side={1} />
            </>
          ) : (
            <div className="col-span-3 animate-pulse bg-ink-850" style={{ aspectRatio: "2200 / 720" }} />
          )}
        </div>
          <section className="relative min-w-0 flex-1 bg-ink-850">
            <div className="flex flex-col gap-4 overflow-y-auto p-4 xl:absolute xl:inset-0">
            <Facts shot={shot} result={result} />
            {history.length ? (
              <div>
                <h2 className="eyebrow mb-1.5">This shot in each run</h2>
                <ul>
                  {history.map(({ run: r, own }) => (
                    <li key={r.id}>
                      <button
                        type="button"
                        aria-pressed={r.id === run?.id}
                        onClick={() => onRun(r.id)}
                        className={cx("flex w-full items-center gap-2.5 px-2 py-1.5 text-left text-[13px] transition-colors", r.id === run?.id ? "bg-ink-700" : "hover:bg-ink-800")}
                      >
                        <Verdict result={own} />
                        <span className="min-w-0 flex-1 truncate">{runName(r)}</span>
                        <span className="nums text-paper/55">{own.cross_error_cm != null ? `${own.cross_error_cm.toFixed(1)} cm off` : callInfo(own.call).title}</span>
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}
            </div>
          </section>
        </div>

        <div className="grid min-h-[320px] flex-1 grid-cols-[1.5fr_1fr] gap-2 max-lg:grid-cols-1">
          <Suspense fallback={<div className="animate-pulse bg-ink-850" />}>
            {flight ? <Scene3D goal={goal} truth={truth} track={flown} frame={clip.frame} show={show} className="max-lg:min-h-[340px]" /> : <div className="bg-ink-850" />}
          </Suspense>
          <section className="relative flex min-h-[280px] flex-col bg-ink-850">
            <h2 className="eyebrow absolute left-2.5 top-2.5 z-10 bg-ink-950/85 px-2 py-1.5">At the goal line, to scale</h2>
            <Crossing
              goal={{ half: HALF, postW: POST_W, ballR: BALL_R, top: shot.post_top }}
              got={track?.cross ?? null}
              truth={shot.cross}
              doubt={track?.doubt_cm != null ? track.doubt_cm / 100 : null}
              color={callInfo(track?.call).hex}
              from="pitch"
              empty={shot.no_ball ? "There’s no ball in this shot, so nothing crosses the line." : "The ball never crosses the line in this shot."}
              className="flex-1"
            />
          </section>
        </div>
      </div>

      <TransportBar
        className="sticky bottom-0 z-20"
        frame={clip.frame}
        count={shot.frames}
        speed={clip.speed}
        onSpeed={clip.setSpeed}
        play={<PlayButtons playing={clip.playing} onToggle={clip.toggle} onStep={clip.step} />}
        timeline={
          <Timeline
            frame={clip.frame}
            count={shot.frames}
            spans={spans}
            mark={mark}
            markTitle={track?.cross ? `${info.title}, crossed here` : "Crossed here"}
            markColor={info.hex}
            onSeek={clip.seek}
          />
        }
      >
        <Button size="sm" off={mark == null ? "It never crosses" : false} title="Go to the crossing (C)" onClick={toCross}>
          <Crosshair size={15} /> Crossing
        </Button>
        <div role="group" aria-label="Show" className="flex gap-1">
          {LAYERS.map((l) => (
            <button
              key={l.id}
              type="button"
              aria-pressed={show[l.id]}
              onClick={() => setShow((s) => ({ ...s, [l.id]: !s[l.id] }))}
              className={cx(
                "flex h-8 items-center gap-2 px-2.5 text-[13px] font-semibold transition-colors hover:bg-ink-700",
                show[l.id] ? "text-paper" : "text-paper/45",
              )}
            >
              <span className={cx("size-2.5", show[l.id] ? l.swatch : "bg-ink-500")} aria-hidden />
              {l.title}
            </button>
          ))}
        </div>
      </TransportBar>
    </div>
  );
}

function Facts({ shot, result }: { shot: TestShot; result: TestRun["results"][number] | null }) {
  const cm = (v?: number | null) => (v == null ? "–" : `${v.toFixed(1)} cm`);
  const rows: [string, string][] = [
    ["Off at the goal line", cm(result?.cross_error_cm)],
    ["It expected to be within", cm(result?.doubt_cm)],
    ["Off in flight, typically", cm(result?.track_error_cm)],
    ["Tracked by both", result?.seen == null ? "–" : result.seen ? `${result.seen} pictures` : "Only one saw it"],
    ["Height over the bar", shot.cross ? `${shot.cross[1].toFixed(1)} m` : "–"],
    ["Confidence", result?.confidence ? `${result.confidence}%` : "–"],
  ];
  return (
    <dl>
      {rows.map(([k, v]) => (
        <div key={k} className="flex items-baseline justify-between gap-4 border-b border-ink-700 py-1.5 last:border-0">
          <dt className="text-[13px] text-paper/60">{k}</dt>
          <dd className="nums whitespace-nowrap font-semibold">{v}</dd>
        </div>
      ))}
    </dl>
  );
}
