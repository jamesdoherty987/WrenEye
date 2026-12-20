import { useCallback, useEffect, useState } from "react";
import {
  ApiError,
  generateBoard,
  getBoardInfo,
  lensCapture,
  lensReset,
  lensSolve,
  lensStatus,
  postAction,
} from "../api/client";
import { CamPanel } from "../components/CamPanel";
import { TooltipButton } from "../components/TooltipButton";
import type { SessionState, Toast } from "../types";

type Sub = "board" | "lens" | "plane" | "orient";

export function CalibratePage({
  state,
  leftSrc,
  rightSrc,
  onToast,
}: {
  state: SessionState | null;
  leftSrc: string;
  rightSrc: string;
  onToast: (t: Omit<Toast, "id">) => void;
}) {
  const [sub, setSub] = useState<Sub>("board");
  const [boardPath, setBoardPath] = useState<string | null>(null);
  const [minCaps, setMinCaps] = useState(12);
  const [caps, setCaps] = useState<Record<string, number>>({ left: 0, right: 0 });
  const [summary, setSummary] = useState("");
  const [busy, setBusy] = useState(false);

  const refreshLens = useCallback(async () => {
    const s = await lensStatus();
    setCaps(s.captures);
    setMinCaps(s.need);
    setSummary(s.summary);
  }, []);

  useEffect(() => {
    void getBoardInfo()
      .then((b) => {
        setBoardPath(b.exists ? "/api/calib/board/image" : null);
        setMinCaps(b.min_captures);
      })
      .catch(() => undefined);
    void refreshLens().catch(() => undefined);
  }, [refreshLens]);

  async function run(fn: () => Promise<unknown>, ok?: string) {
    setBusy(true);
    try {
      await fn();
      if (ok) onToast({ kind: "success", title: ok });
    } catch (e) {
      if (e instanceof ApiError) {
        onToast({ kind: "error", title: e.body.title, detail: e.body.detail, hint: e.body.hint });
      } else {
        onToast({ kind: "error", title: "Failed", detail: String(e) });
      }
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex min-h-0 flex-col gap-3 pb-8">
      <div className="flex shrink-0 flex-wrap gap-2">
        {([
          ["board", "Board"],
          ["lens", "Lens"],
          ["plane", "Plane"],
          ["orient", "Orient"],
        ] as const).map(([id, title]) => (
          <button
            key={id}
            className={`chip ${sub === id ? "border-steel-500 text-steel-400" : ""}`}
            onClick={() => setSub(id)}
          >
            {title}
          </button>
        ))}
      </div>

      {sub === "board" ? (
        <div className="grid gap-3 lg:grid-cols-[1fr_1fr]">
          <div className="panel p-4">
            <h2 className="font-display text-lg font-semibold">ChArUco board</h2>
            <p className="mt-1 text-sm text-mist-300">
              Checkerboard with ArUco marker squares — unique orientation for lens calib.
            </p>
            <ol className="mt-3 list-decimal space-y-1 pl-5 text-sm text-mist-300">
              <li>Generate / print the board (keep the blue TOP edge up).</li>
              <li>Open Live → Local cams (or Demo), then come back here.</li>
              <li>Lens tab → capture ≥12 sharp poses per camera → Solve.</li>
            </ol>
            <div className="mt-4 flex flex-wrap gap-2">
              <TooltipButton
                className="btn-primary"
                disabled={busy}
                onClick={() =>
                  run(async () => {
                    await generateBoard();
                    setBoardPath(`/api/calib/board/image?t=${Date.now()}`);
                  }, "Board generated")
                }
              >
                Generate / download PNG
              </TooltipButton>
              <TooltipButton
                className="btn-secondary"
                disabled={busy || !state?.source_ready}
                reason="Open a Live source first"
                onClick={() =>
                  run(() => postAction(state?.board_detect ? "board_detect_off" : "board_detect_on"))
                }
              >
                {state?.board_detect ? "Stop live detect" : "Detect live"}
              </TooltipButton>
            </div>
            {boardPath ? (
              <a className="mt-3 inline-block text-sm text-steel-400 underline" href={boardPath} target="_blank" rel="noreferrer">
                Open board image
              </a>
            ) : null}
          </div>
          <div className="panel overflow-hidden p-2">
            {boardPath ? (
              <img src={boardPath} alt="ChArUco board" className="w-full rounded-none bg-white" />
            ) : (
              <div className="flex aspect-[4/3] items-center justify-center text-mist-500">Generate a board</div>
            )}
          </div>
        </div>
      ) : null}

      {sub === "lens" ? (
        <div className="flex flex-col gap-3">
          <div className="panel p-4">
            <h2 className="font-display text-lg font-semibold">Lens calibration</h2>
            <p className="text-sm text-mist-300">
              Hold the board in view. Capture ≥{minCaps} sharp poses per camera, then Solve.
            </p>
            <div className="mt-2 text-xs text-mist-500">{summary || "No lens calib loaded"}</div>
            <div className="mt-3 flex flex-wrap gap-2">
              <span className="chip">L captures {caps.left || 0}/{minCaps}</span>
              <span className="chip">R captures {caps.right || 0}/{minCaps}</span>
            </div>
            <div className="mt-3 flex flex-wrap gap-2">
              <TooltipButton
                className="btn-secondary"
                disabled={busy || !state?.has_frames}
                reason="Need live frames — open a source on Live"
                onClick={() =>
                  run(async () => {
                    await lensCapture("left");
                    await refreshLens();
                  }, "Left capture saved")
                }
              >
                Capture L
              </TooltipButton>
              <TooltipButton
                className="btn-secondary"
                disabled={busy || !state?.has_frames}
                reason="Need live frames"
                onClick={() =>
                  run(async () => {
                    await lensCapture("right");
                    await refreshLens();
                  }, "Right capture saved")
                }
              >
                Capture R
              </TooltipButton>
              <TooltipButton
                className="btn-primary"
                disabled={busy || (caps.left || 0) < minCaps}
                reason={`Need ${minCaps} left captures`}
                onClick={() =>
                  run(async () => {
                    const res = await lensSolve("left");
                    await refreshLens();
                    onToast({
                      kind: "success",
                      title: "Left lens solved",
                      detail: `RMS ${(res as { data?: { rms?: number } }).data?.rms?.toFixed?.(3) ?? ""} px`,
                    });
                  })
                }
              >
                Solve L
              </TooltipButton>
              <TooltipButton
                className="btn-primary"
                disabled={busy || (caps.right || 0) < minCaps}
                reason={`Need ${minCaps} right captures`}
                onClick={() =>
                  run(async () => {
                    const res = await lensSolve("right");
                    await refreshLens();
                    onToast({
                      kind: "success",
                      title: "Right lens solved",
                      detail: `RMS ${(res as { data?: { rms?: number } }).data?.rms?.toFixed?.(3) ?? ""} px`,
                    });
                  })
                }
              >
                Solve R
              </TooltipButton>
              <TooltipButton className="btn-ghost" disabled={busy} onClick={() => run(() => lensReset(), "Captures cleared")}>
                Reset captures
              </TooltipButton>
            </div>
          </div>
          <div className="grid gap-3 lg:grid-cols-2">
            <CamPanel label="LEFT" src={leftSrc} error={state?.phase === "replay" ? "" : state?.camera_errors?.[0]} emptyText="Open Live source for preview" />
            <CamPanel label="RIGHT" src={rightSrc} error={state?.phase === "replay" ? "" : state?.camera_errors?.[1]} emptyText="Open Live source for preview" />
          </div>
        </div>
      ) : null}

      {sub === "plane" ? (
        <div className="flex flex-col gap-3">
          <div className="panel p-4">
            <h2 className="font-display text-lg font-semibold">Line plane (Align)</h2>
            <p className="text-sm text-mist-300">
              Guided 8-click wizard: far then near posts on LEFT, then RIGHT. Same as Live → Align.
            </p>
            {state?.align_step ? (
              <div className="mt-3 rounded-none border border-amber-warn/40 bg-amber-warn/10 px-3 py-2 text-sm">
                <div className="font-medium text-amber-warn">{state.align_step.title}</div>
                <div className="text-mist-300">{state.align_step.detail}</div>
              </div>
            ) : (
              <div className="mt-2 text-xs text-mist-500">
                {state?.aligned ? "Plane loaded" : "Not aligned yet"}
              </div>
            )}
            <div className="mt-3 flex flex-wrap gap-2">
              <TooltipButton
                className="btn-primary"
                disabled={busy || !state?.source_ready}
                reason="Open a source on Live first"
                onClick={() => run(() => postAction("align_start"), "Align started")}
              >
                Start Align
              </TooltipButton>
              <TooltipButton
                className="btn-secondary"
                disabled={busy || state?.phase !== "align"}
                reason="Start Align first"
                onClick={() => run(() => postAction("align_save"), "Plane saved")}
              >
                Save plane
              </TooltipButton>
              <TooltipButton
                className="btn-ghost"
                disabled={busy}
                onClick={() => {
                  if (confirm("Reset all Align clicks?")) void run(() => postAction("align_reset"));
                }}
              >
                Reset clicks
              </TooltipButton>
            </div>
          </div>
          <div className="grid gap-3 lg:grid-cols-2">
            <CamPanel
              label="LEFT"
              src={leftSrc} error={state?.phase === "replay" ? "" : state?.camera_errors?.[0]}
              active={state?.phase === "align" && state?.align_step?.side === "L"}
              onClickFrame={
                state?.phase === "align"
                  ? (x, y, viewW, viewH) =>
                      run(() => postAction("align_click", { side: "L", x, y, view_w: viewW, view_h: viewH }))
                  : undefined
              }
            />
            <CamPanel
              label="RIGHT"
              src={rightSrc} error={state?.phase === "replay" ? "" : state?.camera_errors?.[1]}
              active={state?.phase === "align" && state?.align_step?.side === "R"}
              onClickFrame={
                state?.phase === "align"
                  ? (x, y, viewW, viewH) =>
                      run(() => postAction("align_click", { side: "R", x, y, view_w: viewW, view_h: viewH }))
                  : undefined
              }
            />
          </div>
        </div>
      ) : null}

      {sub === "orient" ? (
        <div className="flex flex-col gap-3">
          <div className="panel p-4">
            <h2 className="font-display text-lg font-semibold">Camera orientation</h2>
            <p className="text-sm text-mist-300">
              Cycle rotate / flip per camera. Re-Align after changing orientation.
            </p>
            <div className="mt-3 flex flex-wrap gap-2">
              <span className="chip">L {state?.orient_left}</span>
              <span className="chip">R {state?.orient_right}</span>
            </div>
            <div className="mt-3 flex gap-2">
              <TooltipButton
                className="btn-secondary"
                disabled={busy || !state?.source_ready}
                reason="Open a source first"
                onClick={() => run(() => postAction("orient_cycle", { side: "left" }))}
              >
                Cycle left
              </TooltipButton>
              <TooltipButton
                className="btn-secondary"
                disabled={busy || !state?.source_ready}
                reason="Open a source first"
                onClick={() => run(() => postAction("orient_cycle", { side: "right" }))}
              >
                Cycle right
              </TooltipButton>
            </div>
          </div>
          <div className="grid gap-3 lg:grid-cols-2">
            <CamPanel label="LEFT" src={leftSrc} error={state?.phase === "replay" ? "" : state?.camera_errors?.[0]} />
            <CamPanel label="RIGHT" src={rightSrc} error={state?.phase === "replay" ? "" : state?.camera_errors?.[1]} />
          </div>
        </div>
      ) : null}
    </div>
  );
}
