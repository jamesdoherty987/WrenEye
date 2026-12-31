import { useCallback, useEffect, useState } from "react";
import { Camera, ChevronDown, Download } from "lucide-react";
import {
  generateBoard,
  getBoardInfo,
  lensCapture,
  lensReset,
  lensSolve,
  lensStatus,
  postAction,
  type LensStatus,
} from "../api/client";
import { useRun, useToasts } from "../lib/toast";
import type { SessionState } from "../types";
import { CamPair } from "./AlignGuide";
import { Button, Notice, Progress, cx } from "./ui";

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

function Body({ state }: { state: SessionState | null }) {
  const { busy, run } = useRun();
  const { show } = useToasts();
  const [lens, setLens] = useState<LensStatus | null>(null);
  const [board, setBoard] = useState("");
  const live = !!state?.source_ready && !!state.has_frames && state.phase !== "replay";

  const refresh = useCallback(async () => setLens(await lensStatus()), []);
  useEffect(() => {
    void refresh().catch(() => undefined);
    void getBoardInfo()
      .then((b) => b.exists && setBoard(BOARD))
      .catch(() => undefined);
  }, [refresh]);

  // Outline the board on the pictures while this is open
  useEffect(() => {
    if (!live) return;
    void postAction("board_detect_on").catch(() => undefined);
    return () => void postAction("board_detect_off").catch(() => undefined);
  }, [live]);

  const need = lens?.need ?? 12;
  return (
    <div className="rise flex flex-col gap-8 pt-6">
      <div className="flex flex-col gap-5 sm:flex-row sm:items-start">
        <div className="flex-1">
          <h3 className="font-semibold">1. Print the board</h3>
          <p className="mt-1 text-pretty text-paper/70">
            Print it at full size and stick it to something flat and stiff. Keep the edge marked TOP at the
            top.
          </p>
          <div className="mt-3 flex gap-2">
            {board ? (
              <a className="btn btn-secondary" href={board} download="wreneye-board.png">
                <Download size={16} /> Download
              </a>
            ) : null}
            <Button
              look={board ? "ghost" : "secondary"}
              off={busy}
              onClick={() =>
                void run(async () => {
                  await generateBoard();
                  setBoard(`${BOARD}?t=${Date.now()}`);
                })
              }
            >
              {board ? "Make it again" : "Make the board"}
            </Button>
          </div>
        </div>
        {board ? <img src={board} alt="Calibration board" className="w-44 bg-white p-2" /> : null}
      </div>

      <div>
        <h3 className="font-semibold">2. Take {need} pictures with each camera</h3>
        <p className="mt-1 text-pretty text-paper/70">
          Hold the board still, then move it: near, far, tilted, and into every corner. Its outline shows on
          the picture when WrenEye can see it.
        </p>
        {live ? (
          <CamPair state={state} className="mt-4 h-[46vh]" />
        ) : (
          <Notice className="mt-4">Turn on the cameras in Setup first.</Notice>
        )}
        <div className="mt-4 grid gap-6 sm:grid-cols-2">
          {(["left", "right"] as const).map((side) => {
            const n = lens?.captures[side] ?? 0;
            const name = side === "left" ? "Left" : "Right";
            return (
              <div key={side}>
                <div className="flex justify-between">
                  <span className="font-semibold">{name}</span>
                  <span className="nums text-paper/60">
                    {n} of {need}
                  </span>
                </div>
                <Progress className="mt-2" label={`${name} pictures`} value={n / need} />
                <div className="mt-3 flex gap-2">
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
                    <Camera size={16} /> Take
                  </Button>
                  <Button
                    className="flex-1"
                    look="primary"
                    off={busy || (n < need && `${need - n} more pictures needed`)}
                    onClick={() =>
                      void run(async () => {
                        const res = await lensSolve(side);
                        await refresh();
                        const rms = res.data?.rms;
                        show({
                          kind: rms !== undefined && rms > 1 ? "warn" : "success",
                          title: `${name} lens measured`,
                          detail:
                            rms === undefined
                              ? undefined
                              : `Average error ${rms.toFixed(2)} px. ${rms > 1 ? "Over 1 px is poor, so try sharper pictures." : "Under 1 px is good."}`,
                        });
                      })
                    }
                  >
                    Measure
                  </Button>
                </div>
              </div>
            );
          })}
        </div>
        <div className="mt-4 flex items-center justify-between gap-4 text-[13px] text-paper/60">
          <span>{lens?.path ? "Using the measured lenses." : "Using the lens maker’s numbers."}</span>
          <Button
            size="sm"
            look="ghost"
            off={busy || (!lens?.captures.left && !lens?.captures.right && "No pictures taken yet")}
            onClick={() =>
              void run(async () => {
                await lensReset();
                await refresh();
              })
            }
          >
            Clear the pictures
          </Button>
        </div>
      </div>
    </div>
  );
}
