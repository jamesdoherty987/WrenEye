import type {
  AppErrorBody,
  CameraItem,
  DemoItem,
  EventItem,
  OrthoScene,
  TestFlight,
  TestRun,
  TestRunner,
  TestShot,
  TestTrack,
} from "../types";

export class ApiError extends Error {
  body: AppErrorBody;
  constructor(body: AppErrorBody) {
    super(body.title);
    this.body = body;
  }
}

async function request<T>(method: string, url: string, body?: unknown): Promise<T> {
  const res = await fetch(url, {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    // Some errors carry only `detail`; a list there means the app sent bad input
    const detail = typeof data.detail === "string" ? data.detail : "";
    throw new ApiError({
      code: data.code || "HTTP_ERROR",
      title: data.title || detail || res.statusText || "Request failed",
      detail: data.title ? detail : "",
      hint: data.hint || "",
      log_id: data.log_id || "",
    });
  }
  return data as T;
}

const get = <T>(url: string) => request<T>("GET", url);
const post = <T>(url: string, body?: unknown) => request<T>("POST", url, body);

export const getOrthoScene = () =>
  get<{ scene: OrthoScene | null }>("/api/replay/ortho").then((d) => d.scene);
export const getDemos = () => get<{ demos: DemoItem[] }>("/api/demos").then((d) => d.demos);
export const getCameras = () =>
  get<{ cameras: CameraItem[] }>("/api/cameras").then((d) => d.cameras);

export function setSource(
  mode: "demo" | "local",
  demo?: string | null,
  cams?: { left: CameraItem["id"] | null; right: CameraItem["id"] | null },
) {
  return post("/api/source", { mode, demo: demo || null, ...cams });
}

export function postAction<T = { data?: Record<string, unknown> }>(
  name: string,
  payload: Record<string, unknown> = {},
) {
  return post<T>("/api/action", { name, payload });
}

export const clearLogs = () => post("/api/logs/clear");

export const getSettings = () =>
  get<{ settings: Record<string, unknown>; editable: string[]; session_active: boolean }>(
    "/api/settings",
  );
export const putSettings = (updates: Record<string, unknown>) =>
  request<{ data?: { settings: Record<string, unknown>; deferred: boolean } }>(
    "PUT",
    "/api/settings",
    { updates },
  );

export type RefereeInfo = {
  on: boolean;
  /** Watches and phones showing the calls right now. */
  devices: number;
  code: string;
  /** Addresses on this computer's networks, the most likely one first. */
  links: string[];
  local_link: string;
};

export const getReferee = () => get<RefereeInfo>("/api/referee");
export const setReferee = (on: boolean) => post<RefereeInfo>("/api/referee", { on });
export const newRefereeCode = () => post<RefereeInfo>("/api/referee/code");
export const testReferee = () => post<RefereeInfo>("/api/referee/test");

export const getEvents = () => get<{ events: EventItem[] }>("/api/events").then((d) => d.events);
export const getSaved = () => get<{ saved: EventItem[] }>("/api/saved").then((d) => d.saved);

export function putLabel(
  item: Pick<EventItem, "kind" | "id" | "call" | "title">,
  label: { label: string; note: string; call_correct: boolean | null },
) {
  const folder = item.kind === "saved" ? "saved" : "events";
  return request("PUT", `/api/${folder}/${encodeURIComponent(item.id)}/label`, {
    ...label,
    source: item.kind,
    auto_call: item.call,
    title: item.title ?? "",
  });
}

export const syncManifest = () =>
  post<{ data: { synced: number; skipped: number } }>("/api/labels/sync-manifest", { ids: null });

export type CategoryOutcome = { id: string; title: string };

export const getCategories = () =>
  get<{ places: string[]; outcomes: CategoryOutcome[]; verdicts: CategoryOutcome[] }>(
    "/api/categories",
  );

export const addPlace = (name: string) =>
  post<{ data: { place: string; places: string[] } }>("/api/categories/places", { name }).then(
    (d) => d.data,
  );

export function patchSaved(
  id: string,
  fields: { place?: string; outcome?: string; verdict?: string; title?: string; note?: string },
) {
  return request("PATCH", `/api/saved/${encodeURIComponent(id)}`, fields);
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

export type TrainCounts = { ball: number; negative: number; skip: number; todo: number; done: number };
export type TrainAction = "ball" | "negative" | "skip" | "clear";
export type TrainJob = {
  running: boolean;
  started_at: number | null;
  log_tail: string[];
  last: { ok: boolean; code: number; finished_at: number } | null;
  stats: TrainStats;
};

/** Ids with a slash (saved and demo clips) use --- in the address. */
const trainUrl = (videoId: string) =>
  `/api/train/videos/${encodeURIComponent(videoId.replace(/\//g, "---"))}`;

export const getTrainVideos = () =>
  get<{ videos: TrainVideo[]; stats: TrainStats }>("/api/train/videos");

export const getTrainLabels = (videoId: string) =>
  get<{
    n_frames: number;
    labels: Record<string, string>;
    boxes: Record<string, number[][]>;
    counts: TrainCounts;
  }>(`${trainUrl(videoId)}/labels`);

export const postTrainLabel = (
  videoId: string,
  frameI: number,
  action: TrainAction,
  box: { x: number; y: number; w: number; h: number } | null,
) =>
  post<{ data: { status: string; boxes: number[][]; next_todo: number | null } }>(
    `${trainUrl(videoId)}/frame/${frameI}/label`,
    { action, box },
  ).then((d) => d.data);

/** Skip the unlabelled frames in which nothing moves. */
export const postTrainSkipStatic = (videoId: string) =>
  post<{ data: { skipped: number; kept_todo: number; next_todo: number | null } }>(
    `${trainUrl(videoId)}/skip-static`,
  ).then((d) => d.data);

export const trainFrameUrl = (videoId: string, frameI: number) =>
  `${trainUrl(videoId)}/frame/${frameI}`;

export const getTrainStatus = () => get<TrainJob>("/api/train/status");
export const startTrain = () => post<{ data: { stats?: TrainStats } }>("/api/train/start");

export const getBoardInfo = () =>
  get<{ exists: boolean; min_captures: number }>("/api/calib/board");
export const generateBoard = () => post("/api/calib/board/generate");

export type Side = "left" | "right";
export type LensStatus = {
  captures: Record<Side, number>;
  need: number;
  /** Taking pictures by itself, and how many a side it stops at. */
  auto: boolean;
  auto_target: number;
  /** Parts of the picture (across, down) the board has been in, row by row. */
  areas: [number, number];
  covered: Record<Side, boolean[]>;
  note: Record<Side, "" | "search" | "hold" | "move" | "taken" | "done">;
  summary: string;
  path: string | null;
  /** On the practice clips: nothing measured there is saved. */
  practice: boolean;
  can_practise: boolean;
};
export type LensResult = {
  rms: number;
  focal: number;
  practice: boolean;
  true_focal?: number;
  off_px?: number;
  mark_posts_again?: boolean;
};
export const lensStatus = () => get<LensStatus>("/api/calib/lens/status");
export const lensCapture = (side: Side) => post(`/api/calib/lens/capture?side=${side}`);
export const lensAuto = (on: boolean) => post(`/api/calib/lens/auto?on=${on}`);
export const lensPractice = (on: boolean) => post(`/api/calib/practice?on=${on}`);
export const lensSolve = (side: Side) => post<{ data?: LensResult }>(`/api/calib/lens/solve?side=${side}`);
export const lensReset = () => post("/api/calib/lens/reset");

export const getTests = () => get<{ shots: TestShot[]; runs: TestRun[]; runner: TestRunner }>("/api/tests");
export const getTestFlight = (shot: string) => get<TestFlight>(`/api/tests/shots/${shot}`);
export const getTestTrack = (run: string, shot: string) => get<TestTrack>(`/api/tests/runs/${run}/${shot}`);
export const testVideo = (shot: string) => `/api/tests/shots/${shot}/video`;
export const testThumb = (shot: string) => `/api/tests/shots/${shot}/thumb`;
export const startTests = (shots: string[] | null) => post<{ data: TestRunner }>("/api/tests/run", { shots });
export const stopTests = () => post("/api/tests/stop");
