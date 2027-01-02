import { useCallback, useEffect, useRef, useState } from "react";
import { Camera, ChevronDown, Download, GraduationCap, Play, Square, X } from "lucide-react";
import {
  generateBoard,
  getBoardInfo,
  lensAuto,
  lensCapture,
  lensPractice,
  lensReset,
  lensSolve,
  lensStatus,
  postAction,
  type LensResult,
  type LensStatus,
  type Side,
} from "../api/client";
import { useRun } from "../lib/toast";
import type { SessionState } from "../types";
import { CamPair } from "./AlignGuide";
import { Bug, Button, Notice, Progress, cx } from "./ui";

const BOARD = "/api/calib/board/image";

/** Optional: measure each lens with a printed board, for a little more accuracy. */
export function LensCalibration({ state }: { state: SessionState | null }) {
  const [open, setOpen] = useState(false);
  return (
    <section>
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center justify-between gap-6 border-y border-ink-600 py-4 text-left"
      >
        <span>
          <span className="block text-lg font-bold">Lens calibration</span>
          <span className="mt-0.5 block text-[13px] text-paper/60">
            Optional. Measure each lens with a printed board for a little more accuracy.
          </span>
        </span>
        <ChevronDown className={cx("shrink-0 text-paper/60 transition-transform", open && "rotate-180")} size={20} />
      </button>
      {open ? <Body state={state} /> : null}
    </section>
  );
}

const NOTES: Record<string, string> = {
  search: "Looking for the board",
  hold: "Hold it still",
  move: "Got that one, now move it",
  taken: "Taken",
  done: "All taken",
};

function Body({ state }: { state: SessionState | null }) {
  const { busy, run } = useRun();
  const [lens, setLens] = useState<LensStatus | null>(null);
  const [board, setBoard] = useState("");
  const [results, setResults] = useState<Partial<Record<Side, LensResult>>>({});
  const practice = !!lens?.practice;
  const live =
    !!state?.source_ready && !!state.has_frames && state.phase !== "replay" && (state.mode === "local" || practice);

  const refresh = useCallback(async () => setLens(await lensStatus()), []);
  useEffect(() => {
    void refresh().catch(() => undefined);
    void getBoardInfo()
      .then((b) => b.exists && setBoard(BOARD))
      .catch(() => undefined);
  }, [refresh]);

  // Pictures arrive by themselves while it is taking them
  const auto = !!lens?.auto;
  useEffect(() => {
    if (!auto) return;
    const timer = setInterval(() => void refresh().catch(() => undefined), 400);
    return () => clearInterval(timer);
  }, [auto, refresh]);

  // Leaving the page stops it, and gives back whatever was open before practising
  const leave = useRef({ auto, practice });
  leave.current = { auto, practice };
  useEffect(
    () => () => {
      if (leave.current.auto) void lensAuto(false).catch(() => undefined);
      if (leave.current.practice) void lensPractice(false).catch(() => undefined);
    },
    [],
  );

  // Outline the board on the pictures while this is open
  useEffect(() => {
    if (!live) return;
    void postAction("board_detect_on").catch(() => undefined);
    return () => void postAction("board_detect_off").catch(() => undefined);
  }, [live]);

  const practise = (on: boolean) =>
    void run(async () => {
      await lensPractice(on);
      setResults({});
      await refresh();
    });

  const need = lens?.need ?? 12;
  const target = lens?.auto_target ?? 14;
  const taken = (lens?.captures.left ?? 0) + (lens?.captures.right ?? 0);
  return (
    <div className="rise flex flex-col gap-8 pt-6">
      <div className="flex flex-col gap-5 sm:flex-row sm:items-start">
        <div className="flex-1">
          <h3 className="font-semibold">1. Print the board</h3>
          <p className="mt-1 text-pretty text-paper/70">
            Print it on A4 at full size and stick it to something flat and stiff. Keep the edge marked TOP at the
            top. A pole on the back helps you reach the cameras.
          </p>
          <div className="mt-3 flex gap-2">
            {board ? (
              <a className="btn btn-secondary" href={board} download="scorejury-board.png">
                <Download size={16} /> Download
              </a>
            ) : (
              <Button
                off={busy}
                onClick={() =>
                  void run(async () => {
                    await generateBoard();
                    setBoard(`${BOARD}?t=${Date.now()}`);
                  })
                }
              >
                Make the board
              </Button>
            )}
          </div>
        </div>
        {board ? <img src={board} alt="Calibration board" className="w-44 bg-white" /> : null}
      </div>

      <div>
        <div className="flex flex-wrap items-start justify-between gap-x-6 gap-y-3">
          <div className="min-w-0 flex-1 basis-80">
            <h3 className="font-semibold">2. Hold it up to each camera</h3>
            <p className="mt-1 text-pretty text-paper/70">
              Hold it still for a second, then move it: near, far, tilted, and into every corner. Scorejury takes a
              picture each time it is still somewhere new.
            </p>
          </div>
          {practice ? (
            <Button off={busy} onClick={() => practise(false)}>
              <X size={16} /> Stop practising
            </Button>
          ) : lens?.can_practise ? (
            <Button off={busy} onClick={() => practise(true)}>
              <GraduationCap size={16} /> Practise with sample clips
            </Button>
          ) : null}
        </div>
        {practice ? (
          <Notice className="mt-4">
            These are made clips of a board in front of two bent lenses. Nothing you measure here is saved, so
            your own cameras stay as they are.
          </Notice>
        ) : null}
        {live ? (
          <CamPair state={state} className="mt-4 h-[46vh]" badges={practice ? <Bug>Practice</Bug> : undefined} />
        ) : practice ? null : (
          <Notice className="mt-4">
            Turn on the cameras in Setup first{lens?.can_practise ? ", or practise with the sample clips" : ""}.
          </Notice>
        )}

        <div className="mt-4 flex flex-wrap items-center gap-3">
          <Button
            look={auto ? "secondary" : "primary"}
            off={busy || (!live && "Turn on the cameras first")}
            onClick={() =>
              void run(async () => {
                await lensAuto(!auto);
                await refresh();
              })
            }
          >
            {auto ? <Square size={16} /> : <Play size={16} />}
            {auto ? "Stop taking pictures" : "Take the pictures for me"}
          </Button>
          <Button
            look="ghost"
            off={busy || (!taken && "No pictures taken yet")}
            onClick={() =>
              void run(async () => {
                await lensReset();
                setResults({});
                await refresh();
              })
            }
          >
            Clear the pictures
          </Button>
        </div>

        <div className="mt-6 grid gap-8 sm:grid-cols-2">
          {(["left", "right"] as const).map((side) => {
            const n = lens?.captures[side] ?? 0;
            const name = side === "left" ? "Left" : "Right";
            const got = results[side];
            return (
              <div key={side} className="flex gap-4">
                <Covered lens={lens} side={side} />
                <div className="min-w-0 flex-1">
                  <div className="flex justify-between gap-3">
                    <span className="font-semibold">{name} camera</span>
                    <span className="nums text-paper/60">
                      {!auto && n >= need ? `${n} pictures` : `${n} of ${auto ? target : need}`}
                    </span>
                  </div>
                  <Progress className="mt-2" label={`${name} pictures`} value={Math.min(1, n / (auto ? target : need))} />
                  <div className="mt-2 h-5 text-[13px] text-paper/60" aria-live="polite">
                    {NOTES[lens?.note[side] ?? ""] ?? ""}
                  </div>
                  <div className="mt-2 flex gap-2">
                    <Button
                      className="flex-1"
                      off={busy || (!live && "Turn on the cameras first")}
                      onClick={() =>
                        void run(async () => {
                          await lensCapture(side);
                          await refresh();
                        })
                      }
                    >
                      <Camera size={16} /> Take one
                    </Button>
                    <Button
                      className="flex-1"
                      look="primary"
                      off={busy || (n < need && `${need - n} more pictures needed`)}
                      onClick={() =>
                        void run(async () => {
                          const { data } = await lensSolve(side);
                          if (data) setResults((r) => ({ ...r, [side]: data }));
                          await refresh();
                        })
                      }
                    >
                      Measure
                    </Button>
                  </div>
                  {got ? <Result got={got} /> : null}
                </div>
              </div>
            );
          })}
        </div>
        <p className="mt-6 text-[13px] text-paper/60">
          {practice
            ? "Your own cameras are not affected."
            : lens?.path
              ? "Using the measured lenses."
              : "Using the lens maker’s numbers."}
        </p>
      </div>
    </div>
  );
}

/** The picture in twelve parts, filled in where the board has been. */
function Covered({ lens, side }: { lens: LensStatus | null; side: Side }) {
  const [across, down] = lens?.areas ?? [3, 4];
  const cells = lens?.covered[side] ?? Array<boolean>(across * down).fill(false);
  const n = cells.filter(Boolean).length;
  return (
    <div
      role="img"
      aria-label={`The board has been in ${n} of ${cells.length} parts of the picture`}
      title="Where the board has been"
      className="grid w-[72px] shrink-0 content-start gap-0.5"
      style={{ gridTemplateColumns: `repeat(${across}, 1fr)` }}
    >
      {cells.map((on, i) => (
        <span key={i} className={cx("aspect-square transition-colors", on ? "bg-pitch" : "bg-ink-700")} />
      ))}
    </div>
  );
}

function Result({ got }: { got: LensResult }) {
  const poor = got.rms > 1;
  return (
    <dl className="rise mt-4 border-t border-ink-600 text-[13px]">
      <Row name="Average error" value={`${got.rms.toFixed(2)} px`} tone={poor ? "text-wide" : "text-pitch"} />
      <Row name="Focal length" value={`${got.focal.toFixed(0)} px`} />
      {got.practice && got.true_focal ? <Row name="True focal length" value={`${got.true_focal.toFixed(0)} px`} /> : null}
      {got.practice && got.off_px !== undefined ? <Row name="Off across the picture" value={`${got.off_px.toFixed(1)} px`} /> : null}
      <p className="pt-2 text-pretty text-paper/60">
        {poor
          ? "Over 1 px is poor. Clear the pictures and try again with the board flatter and stiller."
          : got.mark_posts_again
            ? "Good. Mark the posts again in Setup, because the picture has been straightened."
            : "Good. The picture above is now straightened."}
      </p>
    </dl>
  );
}

function Row({ name, value, tone }: { name: string; value: string; tone?: string }) {
  return (
    <div className="flex justify-between gap-3 border-b border-ink-700 py-1.5">
      <dt className="text-paper/60">{name}</dt>
      <dd className={cx("nums font-semibold", tone)}>{value}</dd>
    </div>
  );
}
