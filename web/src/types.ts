export type TabId = "watch" | "setup" | "clips" | "tests" | "train" | "settings";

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
  cross: {
    x: number;
    y: number | null;
    from_image: boolean;
    frame: number | null;
    /** How far off x may be, 19 times in 20. */
    doubt?: number | null;
    speed_kmh?: number | null;
  } | null;
  /** It came off a post, whether or not it then crossed. */
  hit_post?: boolean;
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
  /** How many of the four posts the marks were moved onto, once all eight are in. Null if it wasn't tried. */
  align_found?: number | null;
  call: CallState;
  board_detect: boolean;
  has_frames: boolean;
  /** Calls on a watch or phone: switched on, and how many devices show them. */
  referee: { on: boolean; devices: number };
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

export type Vec3 = [number, number, number];
/** Three rows of four: world metres to picture. */
export type Matrix34 = number[][];

/** One made shot, in the same metres as OrthoScene. */
export type TestShot = {
  id: string;
  title: string;
  about: string;
  group: string;
  look: string;
  look_title: string;
  place: string;
  speed_kmh: number | null;
  /** The true call. */
  call: string;
  /** Why the cameras can't be expected to call it, or "". */
  limit: string;
  no_ball: boolean;
  fps: number;
  frames: number;
  cross: Vec3 | null;
  cross_frame: number | null;
  post_top: number;
  ground: number;
  /** On the small picture, 0..1 across and down. */
  sketch: {
    trail: [number, number][];
    plane: ([number, number] | null)[];
    cross: [number, number] | null;
  };
};

export type TestFlight = {
  id: string;
  /** The true position in every picture. */
  path: Vec3[];
  view: {
    size: [number, number];
    /** [x, y, width, height] of each camera in the video. */
    pitch: [number, number, number, number];
    left: [number, number, number, number];
    right: [number, number, number, number];
    P: Matrix34;
  };
};

export type TestResult = {
  id: string;
  call: string;
  want: string;
  right: boolean;
  limit: boolean;
  confidence?: number;
  cross?: Vec3 | null;
  cross_frame?: number | null;
  cross_error_cm?: number | null;
  /** What the app itself expected, 19 times in 20. */
  doubt_cm?: number | null;
  speed_kmh?: number | null;
  track_error_cm?: number | null;
  /** Pictures where both cameras followed the ball, of those where they could. */
  seen?: number;
  could_see?: number;
  seconds?: number;
};

type Box = [number, number, number, number];
export type TestTrack = TestResult & {
  path: (Vec3 | null)[];
  boxes: [Box | null, Box | null][];
  /** Goal camera picture size, upright. */
  size: [number, number];
  P: [Matrix34, Matrix34];
};

export type TestRun = {
  id: string;
  name: string;
  started: string;
  finished: boolean;
  finder: "model" | "movement";
  all_shots: boolean;
  planned: number;
  bundled: boolean;
  score: {
    right: number;
    shots: number;
    blind_spots: number;
    cross_error_cm: number | null;
    worst_cross_error_cm: number | null;
    track_error_cm: number | null;
  };
  results: TestResult[];
};

export type TestRunner = { running: boolean; run?: string; done?: number; total?: number; error?: string };
