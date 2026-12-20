import type { AppErrorBody, CameraItem, DemoItem, EventItem, LogEntry, OrthoScene, SessionState } from "../types";

export class ApiError extends Error {
  body: AppErrorBody;
  constructor(body: AppErrorBody) {
    super(body.title);
    this.body = body;
  }
}

async function parse<T>(res: Response): Promise<T> {
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new ApiError({
      code: data.code || "HTTP_ERROR",
      title: data.title || res.statusText || "Request failed",
      detail: data.detail || "",
      hint: data.hint || "See Activity log",
      log_id: data.log_id || "",
    });
  }
  return data as T;
}

export async function getState(): Promise<SessionState> {
  return parse(await fetch("/api/state"));
}

export async function getOrthoScene(): Promise<OrthoScene | null> {
  const data = await parse<{ scene: OrthoScene | null }>(await fetch("/api/replay/ortho"));
  return data.scene;
}

export async function getDemos(): Promise<DemoItem[]> {
  const data = await parse<{ demos: DemoItem[] }>(await fetch("/api/demos"));
  return data.demos;
}

export async function getCameras(): Promise<CameraItem[]> {
  const data = await parse<{ cameras: CameraItem[] }>(await fetch("/api/cameras"));
  return data.cameras;
}

export async function setSource(
  mode: string,
  demo?: string | null,
  cams?: { left: CameraItem["id"] | null; right: CameraItem["id"] | null },
) {
  return parse(
    await fetch("/api/source", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode, demo: demo || null, ...cams }),
    }),
  );
}

export async function postAction(name: string, payload: Record<string, unknown> = {}) {
  return parse(
    await fetch("/api/action", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, payload }),
    }),
  );
}

export async function getLogs(level = "all"): Promise<LogEntry[]> {
  const data = await parse<{ logs: LogEntry[] }>(
    await fetch(`/api/logs?level=${encodeURIComponent(level)}`),
  );
  return data.logs;
}

export async function clearLogs() {
  return parse(await fetch("/api/logs/clear", { method: "POST" }));
}

export async function getSettings() {
  return parse<{
    settings: Record<string, unknown>;
    editable: string[];
    session_active: boolean;
  }>(await fetch("/api/settings"));
}

export async function putSettings(updates: Record<string, unknown>) {
  return parse(
    await fetch("/api/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ updates }),
    }),
  );
}

export async function getEvents(): Promise<{ events: EventItem[]; progress: { labeled: number; total_entries: number } }> {
  return parse(await fetch("/api/events"));
}

export async function getSaved(): Promise<{ saved: EventItem[]; progress: { labeled: number; total_entries: number } }> {
  return parse(await fetch("/api/saved"));
}

export async function putLabel(
  kind: "event" | "saved",
  id: string,
  label: string,
  note = "",
  auto_call = "",
  extras?: { call_correct?: boolean | null; title?: string },
) {
  const path = kind === "saved" ? `/api/saved/${id}/label` : `/api/events/${id}/label`;
  return parse(
    await fetch(path, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        label,
        note,
        source: kind,
        auto_call,
        call_correct: extras?.call_correct ?? null,
        title: extras?.title ?? "",
      }),
    }),
  );
}

export async function syncManifest(ids?: string[]) {
  return parse(
    await fetch("/api/labels/sync-manifest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids: ids ?? null }),
    }),
  );
}

export async function patchSavedNote(id: string, note: string) {
  return parse(
    await fetch(`/api/saved/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ note }),
    }),
  );
}

export type CategoryOutcome = { id: string; title: string };

export async function getCategories() {
  return parse<{
    places: string[];
    outcomes: CategoryOutcome[];
    verdicts: CategoryOutcome[];
  }>(await fetch("/api/categories"));
}

export async function addPlace(name: string) {
  return parse<{
    ok: boolean;
    data?: { place: string; places: string[]; outcomes: CategoryOutcome[] };
    place?: string;
    places?: string[];
  }>(
    await fetch("/api/categories/places", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    }),
  );
}

export async function patchSavedCategories(
  id: string,
  fields: {
    place?: string;
    outcome?: string;
    verdict?: string;
    title?: string;
    note?: string;
  },
) {
  return parse(
    await fetch(`/api/saved/${encodeURIComponent(id)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(fields),
    }),
  );
}

export type TrainVideo = {
  id: string;
  name: string;
  file?: string;
  source?: "folder" | "saved" | "demo" | string;
  place?: string;
  outcome?: string;
  verdict?: string;
  good_for_negatives?: boolean;
  n_frames: number;
  fps: number;
  width: number;
  height: number;
  ball: number;
  negative: number;
  skip: number;
  done: number;
  todo: number;
};

export type TrainStats = {
  train_images: number;
  with_ball: number;
  negatives: number;
  videos: number;
  model_exists: boolean;
  model_path: string | null;
};

export type TrainStripFrame = { i: number; status: string; boxes?: number[][] };

export async function getTrainVideos() {
  return parse<{ videos: TrainVideo[]; stats: TrainStats }>(await fetch("/api/train/videos"));
}

/** Path-safe video id (saved/demo use --- instead of /). */
function trainVidEnc(videoId: string) {
  return encodeURIComponent(videoId.replace(/\//g, "---"));
}

export async function getTrainVideoMeta(videoId: string) {
  return parse<TrainVideo>(await fetch(`/api/train/videos/${trainVidEnc(videoId)}/meta`));
}

export async function getTrainStrip(videoId: string, start: number, count: number) {
  return parse<{ frames: TrainStripFrame[] }>(
    await fetch(`/api/train/videos/${trainVidEnc(videoId)}/strip?start=${start}&count=${count}`),
  );
}

export async function getTrainOverview(videoId: string, buckets = 180) {
  return parse<{ buckets: TrainStripFrame[]; n_frames: number }>(
    await fetch(`/api/train/videos/${trainVidEnc(videoId)}/overview?buckets=${buckets}`),
  );
}

export async function getTrainLabels(videoId: string) {
  return parse<{
    n_frames: number;
    labels: Record<string, string>;
    boxes: Record<string, number[][]>;
    counts: { ball: number; negative: number; skip: number; todo: number; done: number };
  }>(await fetch(`/api/train/videos/${trainVidEnc(videoId)}/labels`));
}

export async function getTrainNextTodo(videoId: string, after = -1) {
  return parse<{ frame_i: number | null }>(
    await fetch(`/api/train/videos/${trainVidEnc(videoId)}/next-todo?after=${after}`),
  );
}

export async function postTrainLabel(
  videoId: string,
  frameI: number,
  action: "ball" | "negative" | "skip" | "clear",
  box?: { x: number; y: number; w: number; h: number } | null,
) {
  return parse<{
    ok: boolean;
    data: {
      frame_i: number;
      status: string;
      file: string;
      boxes: number[][];
      next_todo: number | null;
    };
  }>(
    await fetch(`/api/train/videos/${trainVidEnc(videoId)}/frame/${frameI}/label`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, box: box ?? null }),
    }),
  );
}

/** Skip unlabeled static frames (motion filter) so Train focuses on movers. */
export async function postTrainSkipStatic(videoId: string) {
  return parse<{
    ok: boolean;
    data: {
      video_id: string;
      n_frames: number;
      skipped: number;
      kept_todo: number;
      already_labeled: number;
      motion_frames: number;
      next_todo: number | null;
    };
  }>(await fetch(`/api/train/videos/${trainVidEnc(videoId)}/skip-static`, { method: "POST" }));
}

export function trainFrameUrl(videoId: string, frameI: number, bust = 0) {
  return `/api/train/videos/${trainVidEnc(videoId)}/frame/${frameI}?t=${bust}`;
}

export async function getTrainStatus() {
  return parse<{
    running: boolean;
    started_at: number | null;
    log_tail: string[];
    last: { ok: boolean; code: number; finished_at: number } | null;
    stats: TrainStats;
  }>(await fetch("/api/train/status"));
}

export async function startTrain() {
  return parse<{
    ok: boolean;
    data: {
      running?: boolean;
      stats?: TrainStats;
      sync?: { checked: number; written: number; missing_video: number; errors: string[] };
      log_tail?: string[];
      last?: unknown;
    };
  }>(await fetch("/api/train/start", { method: "POST" }));
}

export async function getBoardInfo() {
  return parse<{ config: Record<string, unknown>; exists: boolean; path: string | null; min_captures: number }>(
    await fetch("/api/calib/board"),
  );
}

export async function generateBoard() {
  return parse(await fetch("/api/calib/board/generate", { method: "POST" }));
}

export async function lensCapture(side: string) {
  return parse(
    await fetch(`/api/calib/lens/capture?side=${encodeURIComponent(side)}`, { method: "POST" }),
  );
}

export async function lensStatus() {
  return parse<{
    captures: Record<string, number>;
    need: number;
    summary: string;
    path: string | null;
  }>(await fetch("/api/calib/lens/status"));
}

export async function lensSolve(side: string) {
  return parse(
    await fetch(`/api/calib/lens/solve?side=${encodeURIComponent(side)}`, { method: "POST" }),
  );
}

export async function lensReset(side?: string) {
  const q = side ? `?side=${encodeURIComponent(side)}` : "";
  return parse(await fetch(`/api/calib/lens/reset${q}`, { method: "POST" }));
}

export type WsHandlers = {
  onState?: (state: SessionState) => void;
  onFrames?: (leftB64: string, rightB64: string, ts?: number) => void;
  onLog?: (entry: LogEntry) => void;
  onError?: (err: AppErrorBody) => void;
  onStatus?: (status: "connecting" | "open" | "closed" | "reconnecting") => void;
};

export function connectWs(handlers: WsHandlers) {
  let ws: WebSocket | null = null;
  let closed = false;
  let attempt = 0;
  let timer: number | undefined;

  const url = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`;

  const connect = () => {
    if (closed) return;
    handlers.onStatus?.(attempt === 0 ? "connecting" : "reconnecting");
    ws = new WebSocket(url);
    ws.onopen = () => {
      attempt = 0;
      handlers.onStatus?.("open");
    };
    ws.onclose = () => {
      handlers.onStatus?.("closed");
      if (closed) return;
      attempt += 1;
      const delay = Math.min(8000, 400 * 2 ** Math.min(attempt, 4));
      timer = window.setTimeout(connect, delay);
    };
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "state" && msg.state) handlers.onState?.(msg.state);
        if (msg.type === "frames") {
          handlers.onFrames?.(msg.left_b64 || "", msg.right_b64 || "", msg.ts);
        }
        if (msg.type === "log") handlers.onLog?.(msg as LogEntry);
        if (msg.type === "logs" && Array.isArray(msg.logs)) {
          for (const e of msg.logs) handlers.onLog?.(e);
        }
        if (msg.type === "error") handlers.onError?.(msg as AppErrorBody);
      } catch {
        /* ignore */
      }
    };
  };

  connect();

  return {
    send(obj: unknown) {
      if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
    },
    close() {
      closed = true;
      if (timer) window.clearTimeout(timer);
      ws?.close();
    },
  };
}
