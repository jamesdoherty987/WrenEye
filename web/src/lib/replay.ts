import { useEffect, useMemo, useState } from "react";
import { getOrthoScene } from "../api/client";
import type { Span } from "../components/Transport";
import type { CallState, OrthoScene } from "../types";
import { sendAction } from "./socket";

/** The 3D side of the replay on screen. It never changes while the replay is open. */
export function useScene(orthoId: number | undefined) {
  const [scene, setScene] = useState<OrthoScene | null>(null);
  useEffect(() => {
    setScene(null);
    if (!orthoId) return;
    let live = true;
    void getOrthoScene()
      .then((s) => live && setScene(s))
      .catch(() => undefined);
    return () => {
      live = false;
    };
  }, [orthoId]);

  /** Runs of frames in which both cameras had the ball. */
  const spans = useMemo(() => {
    const out: Span[] = [];
    scene?.ball.forEach((p, i) => {
      if (!p?.[3]) return;
      const run = out[out.length - 1];
      if (run && run[1] === i - 1) run[1] = i;
      else out.push([i, i]);
    });
    return out;
  }, [scene]);

  return { scene, spans };
}

/** Replay controls. They go over the open socket, so scrubbing stays quick. */
export const replay = {
  toggle: () => sendAction("replay_toggle"),
  step: (delta: number) => sendAction("replay_step", { delta }),
  seek: (frame: number) => sendAction("replay_seek", { frame }),
  speed: (speed: number) => sendAction("replay_speed", { speed }),
};

export const lastFrame = (call: CallState) => Math.max(0, call.frame_n - 1);

/** 0.27 → 27 cm, 1.62 → 1.6 m */
export const distance = (m: number) => (m < 1 ? `${Math.round(m * 100)} cm` : `${m.toFixed(1)} m`);

/** How far the ball was from the nearer post when it crossed, edge to edge. */
export function gapAtLine(scene: OrthoScene | null) {
  if (!scene?.cross) return "";
  const { cross } = scene;
  const x = cross.x;
  const post = x < 0 ? "left" : "right";
  const inside = scene.half - Math.abs(x) - scene.ball_r;
  const outside = Math.abs(x) - scene.ball_r - scene.half - 2 * scene.post_r;
  const far = (m: number) => (m < 0.01 ? "Less than 1 cm" : (cross.doubt ?? 0) > 0.1 ? `About ${distance(m)}` : distance(m));
  if (inside >= 0) return `${far(inside)} inside the ${post} post.`;
  if (outside >= 0) return `${far(outside)} outside the ${post} post.`;
  return `It overlapped the ${post} post.`;
}
