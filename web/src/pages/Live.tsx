import { useEffect, useRef, useState, type CSSProperties } from "react";
import { ApiError, getDemos, postAction, setSource } from "../api/client";
import { CamPanel } from "../components/CamPanel";
import { KeepSaveDialog, type KeepSaveFields } from "../components/KeepSaveDialog";
import { OrthoPanel } from "../components/OrthoView";
import { TooltipButton } from "../components/TooltipButton";
import { callMeaning, callTitle } from "../callLabels";
import type { DemoItem, SessionState, Toast } from "../types";

export function LivePage({
  state,
  leftSrc,
  rightSrc,
  onToast,
  onOpenLabel,
  onOpenSetup,
}: {
  state: SessionState | null;
  leftSrc: string;
  rightSrc: string;
  onToast: (t: Omit<Toast, "id">) => void;
  onOpenLabel: () => void;
  onOpenSetup?: () => void;
}) {
  const [demos, setDemos] = useState<DemoItem[]>([]);
  const [busy, setBusy] = useState(false);
  const [saveOpen, setSaveOpen] = useState(false);
  // Drawing beside the replay video; the choice sticks from replay to replay
  const [drawing, setDrawing] = useState(true);
  const [camAspect, setCamAspect] = useState(0.625);
  const replayCmdLock = useRef(false);

  useEffect(() => {
    let cancelled = false;
    const load = (attempt = 0) => {
      void getDemos()
        .then((list) => {
          if (cancelled) return;
          if (list.length === 0 && attempt < 4) {
            window.setTimeout(() => load(attempt + 1), 350 * (attempt + 1));
            return;
          }
          setDemos(list);
        })
        .catch((e) => {
          if (cancelled) return;
          if (attempt < 4) {
            window.setTimeout(() => load(attempt + 1), 350 * (attempt + 1));
            return;
          }
          if (e instanceof ApiError) {
            onToast({ kind: "error", title: e.body.title, detail: e.body.detail, hint: e.body.hint });
          }
        });
    };
    load();
    return () => {
      cancelled = true;
    };
  }, [onToast]);

  useEffect(() => {
    if (state?.phase !== "replay" || state.call.kept_path) setSaveOpen(false);
  }, [state?.phase, state?.call?.kept_path]);

  function replayCmd(
    name: string,
    payload: Record<string, unknown> = {},
    opts?: { queue?: boolean },
  ) {
    // Short debounce so Space doesn't double-fire via focused buttons.
    // Never wait on the network — a hung lock made keys feel "dead".
    if (!opts?.queue) {
      if (replayCmdLock.current) return;
      replayCmdLock.current = true;
      window.setTimeout(() => {
        replayCmdLock.current = false;
      }, 120);
    }
    void postAction(name, payload).catch((e) => {
      if (e instanceof ApiError) {
        onToast({ kind: "error", title: e.body.title, detail: e.body.detail, hint: e.body.hint });
      }
    });
  }

  // Replay keys: Space play/pause · ←/→ one frame · Home/End
  // Capture + keyup preventDefault so focused buttons don't get a second
  // synthetic click from Space (classic double-toggle bug).
  useEffect(() => {
    if (state?.phase !== "replay") return;
    const isTyping = (t: EventTarget | null) => {
      if (t instanceof HTMLTextAreaElement || t instanceof HTMLSelectElement) return true;
      if (t instanceof HTMLInputElement) {
        // Timeline scrubber is an <input type="range"> — must NOT swallow replay keys
        return t.type !== "range" && t.type !== "button" && t.type !== "submit";
      }
      return false;
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (isTyping(e.target)) return;
      if (e.repeat) return;
      const key = e.key;
      if (key === " " || key === "Spacebar") {
        e.preventDefault();
        e.stopPropagation();
        if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
        replayCmd("replay_toggle");
        return;
      }
      if (key === "v" || key === "V") {
        setDrawing((on) => !on);
        return;
      }
      if (key === "ArrowLeft") {
        e.preventDefault();
        e.stopPropagation();
        if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
        replayCmd("replay_step", { delta: -1 });
        return;
      }
      if (key === "ArrowRight") {
        e.preventDefault();
        e.stopPropagation();
        if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
        replayCmd("replay_step", { delta: 1 });
        return;
      }
      if (key === "Home") {
        e.preventDefault();
        e.stopPropagation();
        replayCmd("replay_seek", { frame: 0 });
        return;
      }
      if (key === "End") {
        e.preventDefault();
        e.stopPropagation();
        const n = state.call?.frame_n || 1;
        replayCmd("replay_seek", { frame: Math.max(0, n - 1) });
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (isTyping(e.target)) return;
      if (e.key === " " || e.key === "Spacebar") {
        e.preventDefault();
        e.stopPropagation();
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    window.addEventListener("keyup", onKeyUp, true);
    return () => {
      window.removeEventListener("keydown", onKeyDown, true);
      window.removeEventListener("keyup", onKeyUp, true);
    };
  }, [state?.phase, state?.call?.frame_n, onToast]);

  const switching = !!state?.switching;
  const ready = !!state?.source_ready;
  const phase = state?.phase || "idle";
  const inReplay = phase === "replay";
  const inAlign = phase === "align";
  const deciding = phase === "deciding";
  const mode = state?.mode || "demo";
  const call = state?.call;
  const showDrawing = inReplay && drawing && !!call?.ortho_id;
  const demoName = state?.demo || demos[0]?.name || "";
  const currentDemo = demos.find((d) => d.name === demoName);
  const clipLabel = currentDemo?.label || demoName || "No clip selected";

  async function run(fn: () => Promise<unknown>, okMsg?: string) {
    setBusy(true);
    try {
      await fn();
      if (okMsg) onToast({ kind: "success", title: okMsg });
    } catch (e) {
      if (e instanceof ApiError) {
        onToast({ kind: "error", title: e.body.title, detail: e.body.detail, hint: e.body.hint });
      } else {
        onToast({ kind: "error", title: "Action failed", detail: String(e) });
      }
    } finally {
      setBusy(false);
    }
  }

  function light(fn: () => Promise<unknown>) {
    void fn().catch((e) => {
      if (e instanceof ApiError) {
        onToast({ kind: "error", title: e.body.title, detail: e.body.detail, hint: e.body.hint });
      }
    });
  }

  // A replay covers the live pictures, so a lost camera doesn't matter there
  const camErrors = inReplay ? ["", ""] : (state?.camera_errors ?? ["", ""]);
  const armed = !!state?.detect_armed && mode !== "demo";
  const cameraNote = state?.watch_status || state?.source_message || "My cameras";

  return (
    <div className="flex h-full min-h-0 flex-col bg-black">
      {inAlign && state?.align_step?.title ? (
        <div className="shrink-0 border-b border-amber-warn/40 bg-amber-warn/10 px-3 py-1 text-center text-xs text-amber-warn">
          {state.align_step.title}
        </div>
      ) : null}

      <div className="flex h-9 shrink-0 items-center gap-2 border-b border-ink-700 bg-ink-950 px-2">
        <div className="seg">
          {(["demo", "local"] as const).map((m) => (
            <TooltipButton
              key={m}
              className={mode === m ? "seg-item-on" : "seg-item"}
              disabled={switching || busy || inReplay}
              reason={inReplay ? "Close the call first" : "Switching…"}
              onClick={() =>
                run(async () => {
                  await setSource(m, m === "demo" ? demoName || demos[0]?.name : null);
                })
              }
            >
              {m === "local" ? "My cameras" : "Demo"}
            </TooltipButton>
          ))}
        </div>

        {mode === "demo" ? (
          <>
            {inReplay ? (
              <div
                className="min-w-0 flex-1 truncate font-mono text-xs text-mist-200"
                title={clipLabel}
              >
                {clipLabel}
              </div>
            ) : (
              <select
                className="field min-h-7 min-w-[14rem] flex-1 py-1 font-mono text-xs"
                disabled={switching || busy || demos.length === 0}
                value={demoName}
                onChange={(e) => run(() => setSource("demo", e.target.value))}
                title={clipLabel}
              >
                {demos.length === 0 ? (
                  <option value="">No demos found</option>
                ) : (
                  demos.map((d) => (
                    <option key={d.name} value={d.name}>
                      {d.label}
                    </option>
                  ))
                )}
              </select>
            )}
            {!inReplay ? (
              <>
                <TooltipButton
                  className="btn-ghost min-h-7 shrink-0 px-1.5 text-sm"
                  disabled={switching || busy}
                  onClick={() => run(() => postAction("demo_prev"))}
                  title="Previous clip"
                >
                  ‹
                </TooltipButton>
                <TooltipButton
                  className="btn-ghost min-h-7 shrink-0 px-1.5 text-sm"
                  disabled={switching || busy}
                  onClick={() => run(() => postAction("demo_next"))}
                  title="Next clip"
                >
                  ›
                </TooltipButton>
              </>
            ) : null}
          </>
        ) : (
          <span
            className="min-w-0 flex-1 truncate text-xs text-mist-300"
            title={cameraNote}
            role="status"
          >
            {cameraNote}
          </span>
        )}

        {inReplay && call?.ortho_id ? (
          <button
            type="button"
            aria-pressed={drawing}
            className={`${drawing ? "seg-item-on" : "seg-item"} ml-auto shrink-0 border border-ink-700`}
            title="Show or hide the drawing (V)"
            onClick={() => setDrawing((on) => !on)}
            onMouseDown={(e) => e.preventDefault()}
          >
            Drawing
          </button>
        ) : null}
        {!inReplay ? (
          <div className="ml-auto flex shrink-0 items-center gap-1">
            <TooltipButton
              className={`min-h-7 px-3 text-xs ${
                armed
                  ? "btn border border-coral-bad/50 bg-coral-bad/20 text-coral-bad hover:bg-coral-bad/30"
                  : "btn-primary"
              }`}
              disabled={!ready || busy || switching || deciding || inAlign}
              reason={
                inAlign
                  ? "Finish marking posts first"
                  : !ready
                    ? "Turn on cameras or pick a demo first"
                    : deciding
                      ? "Still deciding…"
                      : "Busy"
              }
              title={
                mode === "demo"
                  ? "Run this demo and open the call replay"
                  : armed
                    ? "Stop watching for the ball"
                    : "Start watching for the ball"
              }
              onClick={() =>
                run(async () => {
                  if (armed) {
                    await postAction("disarm");
                    return;
                  }
                  await postAction("arm");
                })
              }
            >
              {deciding
                ? "Calling…"
                : armed
                  ? "Stop"
                  : mode === "demo"
                    ? "Run call"
                    : "Start watching"}
            </TooltipButton>
            {inAlign ? (
              <>
                <TooltipButton
                  className="btn-primary min-h-7 px-3 text-xs"
                  disabled={!ready || busy || switching}
                  onClick={() => run(() => postAction("align_save"))}
                >
                  Save posts
                </TooltipButton>
                <TooltipButton
                  className="btn-ghost min-h-7 px-2 text-xs"
                  disabled={busy}
                  onClick={() => run(() => postAction("align_reset"))}
                >
                  Start over
                </TooltipButton>
                <TooltipButton
                  className="btn-ghost min-h-7 px-2 text-xs"
                  disabled={busy}
                  title="Leave Align (Esc)"
                  onClick={() => run(() => postAction("close_call"))}
                >
                  Cancel
                </TooltipButton>
              </>
            ) : (
              <TooltipButton
                className="btn-secondary min-h-7 px-3 text-xs"
                disabled={!ready || busy || switching || deciding}
                reason={
                  !ready
                    ? "Pick a demo (or turn on cameras) first"
                    : deciding
                      ? "Still deciding…"
                      : "Busy"
                }
                title="Mark far + near posts (keyboard A). Works on demo clips."
                onClick={() =>
                  run(async () => {
                    if (armed) await postAction("disarm");
                    await postAction("align_start");
                  }, "Tap the posts")
                }
              >
                A · Align
              </TooltipButton>
            )}
            {onOpenSetup && mode !== "demo" ? (
              <TooltipButton
                className="btn-ghost min-h-7 px-2 text-xs"
                disabled={busy || switching || armed || deciding || inAlign}
                reason={
                  inAlign
                    ? "Finish or cancel Align first"
                    : armed
                      ? "Stop watching first"
                      : "Busy"
                }
                onClick={onOpenSetup}
              >
                Setup
              </TooltipButton>
            ) : null}
          </div>
        ) : null}
      </div>

      {/* Cams at natural aspect, no crop; the drawing fills the width they can't use */}
      <div className="flex min-h-0 flex-1 bg-black [container-type:size] max-md:flex-col">
        <div
          className={`flex min-h-0 min-w-0 items-stretch justify-center gap-px overflow-hidden ${
            showDrawing ? "shrink-0 max-md:h-1/2 md:w-[var(--cams-w)]" : "flex-1"
          }`}
          style={{ "--cams-w": `min(55cqw, ${200 * camAspect}cqh)` } as CSSProperties}
        >
          <CamPanel
            fill
            label="L"
            onAspect={setCamAspect}
            src={leftSrc}
            error={camErrors[0]}
            active={inAlign && state?.align_step?.side === "L"}
            emptyText={switching ? "Opening…" : ready ? "" : "No source"}
            onClickFrame={
              inAlign
                ? (x, y, viewW, viewH) =>
                    light(() =>
                      postAction("align_click", { side: "L", x, y, view_w: viewW, view_h: viewH }),
                    )
                : undefined
            }
          />
          <CamPanel
            fill
            label="R"
            src={rightSrc}
            error={camErrors[1]}
            active={inAlign && state?.align_step?.side === "R"}
            emptyText={switching ? "Opening…" : ready ? "" : "No source"}
            onClickFrame={
              inAlign
                ? (x, y, viewW, viewH) =>
                    light(() =>
                      postAction("align_click", { side: "R", x, y, view_w: viewW, view_h: viewH }),
                    )
                : undefined
            }
          />
        </div>
        {showDrawing && call ? <OrthoPanel key={call.ortho_id} frame={call.frame_i} /> : null}
      </div>

      {inReplay && call ? (
        <div className="flex h-10 shrink-0 items-center gap-2 border-t border-ink-700 bg-ink-950 px-2">
          <div
            className="w-[7rem] shrink-0 truncate font-display text-sm font-semibold tracking-wide text-pitch-400"
            title={call.metrics || call.detail || callMeaning(call.banner || call.call)}
          >
            {callTitle(call.banner || call.call)}
          </div>
          {(call.confidence ?? 0) > 0 ? (
            <span
              className="shrink-0 font-mono text-[11px] tabular-nums text-mist-300"
              title={call.confidence_note || "Call confidence"}
            >
              {Math.round(call.confidence ?? 0)}%
            </span>
          ) : null}
          <TooltipButton
            className="btn-secondary min-h-7 shrink-0 px-2.5 text-xs"
            onClick={() => replayCmd(call.playing ? "replay_pause" : "replay_play")}
            title="Space — play/pause Call replay"
            onMouseDown={(e) => e.preventDefault()}
          >
            {call.playing ? "Pause" : "Play"}
          </TooltipButton>
          <TooltipButton
            className="btn-ghost min-h-7 shrink-0 px-1.5 text-xs"
            onClick={() => replayCmd("replay_step", { delta: -1 })}
            title="← one frame"
            onMouseDown={(e) => e.preventDefault()}
          >
            ‹
          </TooltipButton>
          <TooltipButton
            className="btn-ghost min-h-7 shrink-0 px-1.5 text-xs"
            onClick={() => replayCmd("replay_step", { delta: 1 })}
            title="→ one frame"
            onMouseDown={(e) => e.preventDefault()}
          >
            ›
          </TooltipButton>
          <input
            type="range"
            className="h-1 min-w-0 flex-1 cursor-pointer accent-steel-500"
            min={0}
            max={Math.max(0, (call.frame_n || 1) - 1)}
            value={call.frame_i || 0}
            onChange={(e) =>
              replayCmd("replay_seek", { frame: Number(e.target.value) }, { queue: true })
            }
          />
          <span
            className="w-14 shrink-0 text-right font-mono text-[11px] tabular-nums text-mist-500"
            title="Space play/pause · ← → one frame"
          >
            {(call.frame_i || 0) + 1}/{call.frame_n || 0}
          </span>
          <div className="flex shrink-0 border border-ink-700">
            {[1, 0.5, 0.25].map((sp) => (
              <button
                key={sp}
                type="button"
                className={`min-h-7 px-2 text-[11px] ${
                  call.speed === sp
                    ? "bg-ink-700 text-mist-100"
                    : "text-mist-500 hover:text-mist-100"
                }`}
                onClick={() => replayCmd("replay_speed", { speed: sp })}
              >
                {sp === 1 ? "1×" : sp === 0.5 ? "½" : "¼"}
              </button>
            ))}
          </div>
          <div className="mx-0.5 h-4 w-px shrink-0 bg-ink-700" />
          <TooltipButton
            className="btn-primary min-h-7 shrink-0 px-3 text-xs"
            disabled={!call.can_keep || busy || !!call.kept_path}
            reason={
              call.kept_path ? "Already kept" : call.discarded ? "Discarded" : "Nothing to keep"
            }
            onClick={() => setSaveOpen(true)}
          >
            {call.kept_path ? "Saved" : "Save…"}
          </TooltipButton>
          {!call.kept_path ? (
            <TooltipButton
              className="btn-ghost min-h-7 shrink-0 px-2 text-xs"
              disabled={!!call.discarded || busy}
              onClick={() => run(() => postAction("discard_replay"))}
            >
              Discard
            </TooltipButton>
          ) : (
            <TooltipButton
              className="btn-secondary min-h-7 shrink-0 px-2 text-xs"
              onClick={onOpenLabel}
            >
              Inspect
            </TooltipButton>
          )}
          <TooltipButton
            className="btn-ghost min-h-7 shrink-0 px-2 text-xs"
            onClick={() => run(() => postAction("close_call"))}
          >
            Close
          </TooltipButton>
        </div>
      ) : null}

      <KeepSaveDialog
        open={saveOpen && inReplay && !!call && !call.kept_path}
        autoCall={call?.call || call?.banner || ""}
        busy={busy}
        onCancel={() => setSaveOpen(false)}
        onSave={(fields: KeepSaveFields) => {
          void run(async () => {
            const res = (await postAction("keep_replay", {
              name: fields.name,
              title: fields.name,
              label: fields.label,
              outcome: fields.label,
              place: fields.place,
              verdict: fields.verdict,
              call_correct: fields.call_correct,
              note: fields.note,
            })) as { data?: { path?: string; already?: boolean } };
            setSaveOpen(false);
            onToast({
              kind: "success",
              title: res.data?.already ? "Already saved" : "Saved",
              detail: fields.name || res.data?.path,
              actionLabel: "Open Clips",
              onAction: onOpenLabel,
            });
          });
        }}
      />
    </div>
  );
}
