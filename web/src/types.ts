export type TabId = "watch" | "setup" | "clips" | "train" | "settings";

export type AppErrorBody = {
  code: string;
  title: string;
  detail: string;
  hint: string;
  log_id: string;
};

export type AlignStep = {
  index: number;
  side: string;
  point: string;
  title: string;
  detail: string;
  done: boolean;
  post: string;
};

export type CallState = {
  banner: string;
  detail: string;
  call: string;
  frame_i: number;
  frame_n: number;
  playing: boolean;
  speed: number;
  metrics: string;
  kept_path: string | null;
  discarded: boolean;
  can_keep: boolean;
  note: string;
  confidence?: number;
  confidence_note?: string;
  ortho_id?: number;
  /** The known answer for a demo, shown because no ball model is installed. */
  example: boolean;
  /** Pictures per second in the clip. */
  clip_fps: number;
};

/** Metres: X to the right post, Y up from the crossbar, Z into the field. */
export type OrthoScene = {
  gaa: boolean;
  width: number;
  half: number;
  post_r: number;
  ball_r: number;
  ground_y: number;
  post_top: number;
  net: number;
  bounds: { x0: number; x1: number; y0: number; y1: number; z0: number; z1: number };
  /** Per frame [x, y, z, tracked]; tracked = 0 where a short gap was bridged. */
  ball: ([number, number, number, number] | null)[];
  /** [frame, x, y, z], drawn up to the current frame; passes through `cross`. */
  trail: [number, number, number, number][];
  cross: { x: number; y: number | null; from_image: boolean; frame: number | null } | null;
  summary: string;
  cams: {
    side: "L" | "R";
    pos: [number, number, number];
    /** End of the centre line of sight. */
    aim: [number, number, number];
    /** Outline of the field of view, per drawing. */
    fov: Record<"front" | "end" | "plan", [number, number, number][]>;
    tilt: number;
    roll: number;
  }[];
  cams_at: string;
};

export type SessionState = {
  mode: "local" | "demo" | string;
  demo: string | null;
  phase: string;
  source_ready: boolean;
  source_message: string;
  switching: boolean;
  aligned: boolean;
  /** Posts were marked with the cameras in another order or turned differently. */
  posts_stale: boolean;
  /** A trained ball model is installed. */
  model_ready: boolean;
  /** 0..1 while a call is being worked out, or null. */
  decide_progress: number | null;
  fps: number;
  ae_on: boolean;
  detect_armed: boolean;
  /** What the cameras are doing while watching, or what's wrong with them. */
  watch_status: string;
  /** [left, right] camera ids while the cameras are on; null where none is plugged in. */
  cameras: [CameraItem["id"] | null, CameraItem["id"] | null] | null;
  /** [left, right]: why that camera has no picture, or "". */
  camera_errors: [string, string];
  orient: string;
  orient_left: string;
  orient_right: string;
  align_step: AlignStep | null;
  align_counts: Record<string, number>;
  call: CallState;
  board_detect: boolean;
  has_frames: boolean;
};

export type LogEntry = {
  id: string;
  t: number;
  level: "info" | "action" | "warn" | "error" | string;
  message: string;
  hint?: string;
  code?: string;
  detail?: string;
};

export type CameraItem = {
  id: number | string;
  name: string;
};

export type DemoItem = {
  name: string;
  label: string;
  call: string;
  path: string;
};

export type EventItem = {
  id: string;
  kind: "event" | "saved";
  title?: string;
  call: string;
  banner: string;
  note?: string;
  n_frames?: number;
  message?: string;
  has_video: boolean;
  has_still?: boolean;
  label?: {
    label: string;
    note?: string;
    auto_call?: string;
    call_correct?: boolean | null;
    title?: string;
  } | null;
  call_correct?: boolean | null;
  place?: string;
  outcome?: string;
  verdict?: string;
  folder?: "unlabeled" | "goal" | "wide" | "post" | "no_cross" | "no_ball" | "other" | "discard" | string;
  path?: string;
  mtime: number;
};

export type Toast = {
  id: string;
  kind: "success" | "warn" | "error" | "info";
  title: string;
  detail?: string;
  hint?: string;
  actionLabel?: string;
  onAction?: () => void;
};
