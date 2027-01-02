import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent } from "react";
import {
  Ban,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Eraser,
  FastForward,
  GraduationCap,
  SkipForward,
  Wind,
} from "lucide-react";
import {
  getTrainLabels,
  getTrainStatus,
  getTrainVideos,
  postTrainLabel,
  postTrainSkipStatic,
  startTrain,
  trainFrameUrl,
  type TrainAction,
  type TrainJob,
  type TrainStats,
  type TrainVideo,
} from "../api/client";
import { callInfo, placeTitle } from "../callLabels";
import { Button, Empty, Notice, Progress, Segmented, cx } from "../components/ui";
import { useKeys } from "../lib/keys";
import { errorToast, useRun, useToasts } from "../lib/toast";
import { loadFrame, preload } from "../lib/trainFrames";

type Box = { x: number; y: number; w: number; h: number };
type Mark = { status: string; boxes: number[][] };
type Marks = Record<number, Mark>;

const MIN_BOX = 0.008;
const HOLD_MS = 280;
const RUN_MS = 1000 / 15;
const AHEAD = 12;

const STATUS: Record<string, { title: string; color: string; text: string }> = {
  ball: { title: "Ball", color: "#5fd68a", text: "text-pitch" },
  negative: { title: "No ball", color: "#f0736a", text: "text-bad" },
  skip: { title: "Skipped", color: "#434a43", text: "text-paper/55" },
};

/* ————— Clips ————— */

const isDone = (v: TrainVideo) => v.n_frames > 0 && v.done >= v.n_frames;

function nameOf(v: TrainVideo) {
  if (v.source === "folder") return (v.name || v.id).replace(/\.mp4$/i, "").replace(/^football_0*/, "Video ");
  // demo/demo_goal_2/left.mp4 is "Point 2, left"
  const demo = v.id.match(/^demo\/demo_(pitch_)?(.+?)(?:_(\d+))?\/(\w+)\./);
  if (demo) {
    const [, pitch, call, n, side] = demo;
    return `${pitch ? "Pitch: " : ""}${callInfo(call).title}${n ? ` ${n}` : ""}, ${side}`;
  }
  const name = v.name.replace(/^Saved · /, "");
  // A clip saved without a name shows its call instead of its folder
  const unnamed = name.match(/event_(\w+?)_\d{8}_\d{6}/);
  return unnamed ? `Called ${callInfo(unnamed[1]).title.toLowerCase()}` : name.replace(/_/g, " ");
}

function groupOf(v: TrainVideo) {
  if (v.source === "demo") return "Demo clips";
  if (v.source === "folder") return "Training videos";
  return placeTitle(v.place);
}

/** The clip to go on with: the same group first. */
function nextClip(from: string, videos: TrainVideo[]) {
  const open = videos.filter((v) => v.id !== from && !isDone(v));
  const here = videos.find((v) => v.id === from);
  return (here && open.find((v) => groupOf(v) === groupOf(here))) ?? open[0] ?? null;
}

export function TrainPage() {
  const { show } = useToasts();
  const [videos, setVideos] = useState<TrainVideo[] | null>(null);
  const [stats, setStats] = useState<TrainStats | null>(null);
  const [picked, setPicked] = useState("");

  const refresh = useCallback(async () => {
    try {
      const data = await getTrainVideos();
      setVideos(data.videos);
      setStats(data.stats);
      setPicked((id) => id || (data.videos.find((v) => !isDone(v)) ?? data.videos[0])?.id || "");
    } catch (e) {
      setVideos((v) => v ?? []);
      show(errorToast(e));
    }
  }, [show]);
  useEffect(() => void refresh(), [refresh]);

  /** Counts for the clip on screen, so the list keeps up without asking the server. */
  const onCounts = useCallback(
    (id: string, c: Pick<TrainVideo, "ball" | "negative" | "skip" | "done" | "todo">) =>
      setVideos((all) => all?.map((v) => (v.id === id ? { ...v, ...c } : v)) ?? null),
    [],
  );

  const video = videos?.find((v) => v.id === picked) ?? null;
  const next = videos ? nextClip(picked, videos) : null;

  if (videos && !videos.length) {
    return (
      <Empty title="Nothing to learn from yet">
        Save a replay from Watch, or copy videos into <code>dataset/football/videos</code> on this computer.
      </Empty>
    );
  }
  return (
    <div className="flex h-full min-h-0 max-lg:flex-col">
      <aside className="flex shrink-0 flex-col border-ink-600 max-lg:h-[36vh] max-lg:border-b lg:w-[300px] lg:border-r">
        <ClipList videos={videos ?? []} picked={picked} onPick={setPicked} />
        <Trainer videos={videos ?? []} stats={stats} onStats={setStats} onFinished={refresh} />
      </aside>
      {video ? (
        <Labeller
          key={video.id}
          video={video}
          next={next}
          onNext={() => next && setPicked(next.id)}
          onCounts={onCounts}
        />
      ) : (
        <div className="flex-1 bg-ink-950" />
      )}
    </div>
  );
}

function ClipList({
  videos,
  picked,
  onPick,
}: {
  videos: TrainVideo[];
  picked: string;
  onPick: (id: string) => void;
}) {
  const [show, setShow] = useState<"todo" | "done" | "all">("all");
  const todo = videos.filter((v) => !isDone(v)).length;
  const groups = useMemo(() => {
    const out = new Map<string, TrainVideo[]>();
    for (const v of videos) {
      if (show !== "all" && isDone(v) !== (show === "done")) continue;
      const g = groupOf(v);
      out.set(g, [...(out.get(g) ?? []), v]);
    }
    return [...out].sort(([a], [b]) => a.localeCompare(b));
  }, [videos, show]);

  return (
    <>
      <div className="border-b border-ink-600 p-3">
        <Segmented
          size="sm"
          label="Which clips"
          options={[
            { id: "all", title: "All" },
            { id: "todo", title: `To do ${todo}` },
            { id: "done", title: `Done ${videos.length - todo}` },
          ]}
          value={show}
          onChange={setShow}
        />
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto">
        {groups.map(([title, clips]) => (
          <details key={title} open className="group border-b border-ink-700">
            <summary className="flex h-10 cursor-pointer list-none items-center justify-between px-4 -outline-offset-2 hover:bg-ink-800 [&::-webkit-details-marker]:hidden">
              <span className="eyebrow">{title}</span>
              <ChevronDown size={15} className="text-paper/50 transition-transform group-open:rotate-180" />
            </summary>
            <ul>
              {clips.map((v) => {
                const on = v.id === picked;
                return (
                  <li key={v.id}>
                    <button
                      type="button"
                      aria-current={on || undefined}
                      onClick={() => onPick(v.id)}
                      className={cx(
                        "block w-full border-l-[3px] px-3.5 py-2.5 text-left -outline-offset-2 transition-colors",
                        on ? "border-l-pitch bg-ink-700" : "border-l-transparent hover:bg-ink-800",
                      )}
                    >
                      <span className="flex items-baseline justify-between gap-3">
                        <span className="truncate font-medium first-letter:uppercase">{nameOf(v)}</span>
                        <span className={cx("nums shrink-0 text-[12px]", isDone(v) ? "font-semibold text-pitch" : "text-paper/55")}>
                          {isDone(v) ? "Done" : `${v.todo} left`}
                        </span>
                      </span>
                      <Progress className="mt-2 !h-[3px]" label={`${nameOf(v)} labelled`} value={v.done / (v.n_frames || 1)} />
                    </button>
                  </li>
                );
              })}
            </ul>
          </details>
        ))}
        {!groups.length && videos.length ? (
          <p className="px-5 py-10 text-center text-paper/60">
            {show === "todo" ? "Every clip is labelled." : "No clip is finished yet."}
          </p>
        ) : null}
      </div>
    </>
  );
}

/* ————— Training ————— */

function Trainer({
  videos,
  stats,
  onStats,
  onFinished,
}: {
  videos: TrainVideo[];
  stats: TrainStats | null;
  onStats: (s: TrainStats) => void;
  onFinished: () => void;
}) {
  const { show } = useToasts();
  const { busy, run } = useRun();
  const [job, setJob] = useState<TrainJob | null>(null);
  const wasRunning = useRef(false);

  const check = useCallback(async () => {
    const st = await getTrainStatus();
    setJob(st);
    onStats(st.stats);
    if (wasRunning.current && !st.running) {
      onFinished();
      show(
        st.last?.ok
          ? { kind: "success", title: "Ball finder trained", detail: "Scorejury uses it from the next call." }
          : { kind: "error", title: "Training stopped early", detail: st.log_tail.at(-1) },
      );
    }
    wasRunning.current = st.running;
  }, [onFinished, onStats, show]);

  useEffect(() => void check().catch(() => undefined), [check]);
  const running = !!job?.running;
  useEffect(() => {
    if (!running) return;
    const id = window.setInterval(() => void check().catch(() => undefined), 1500);
    return () => window.clearInterval(id);
  }, [running, check]);

  // Labelled pictures count even before they're copied into the training folder
  const balls = Math.max(stats?.with_ball ?? 0, videos.reduce((n, v) => n + v.ball, 0));
  const empties = Math.max(stats?.negatives ?? 0, videos.reduce((n, v) => n + v.negative, 0));
  const lastLine = job?.log_tail.at(-1);

  return (
    <section aria-label="Training" className="flex flex-col gap-3 border-t border-ink-600 p-4">
      <div className="flex gap-6">
        <div>
          <div className="nums text-xl font-bold text-pitch">{balls}</div>
          <div className="text-[13px] text-paper/60">with a ball</div>
        </div>
        <div>
          <div className="nums text-xl font-bold text-bad">{empties}</div>
          <div className="text-[13px] text-paper/60">without</div>
        </div>
      </div>
      {running ? (
        <div role="status">
          <div className="h-1 overflow-hidden bg-ink-600">
            <div className="sweep h-full w-1/4 bg-pitch" />
          </div>
          <p className="mt-2 truncate text-[13px] text-paper/60" title={job?.log_tail.join("\n")}>
            {lastLine || "Starting…"}
          </p>
        </div>
      ) : null}
      <Button
        look={running ? "secondary" : "primary"}
        off={busy || running || (balls < 1 && "Box the ball in some pictures first")}
        onClick={() =>
          void run(async () => {
            await startTrain();
            wasRunning.current = true;
            await check();
          }, "Training started")
        }
      >
        <GraduationCap size={17} /> {running ? "Training…" : stats?.model_exists ? "Train again" : "Train the ball finder"}
      </Button>
    </section>
  );
}

/* ————— Labelling ————— */

function Labeller({
  video,
  next,
  onNext,
  onCounts,
}: {
  video: TrainVideo;
  next: TrainVideo | null;
  onNext: () => void;
  onCounts: (id: string, c: { ball: number; negative: number; skip: number; done: number; todo: number }) => void;
}) {
  const { show } = useToasts();
  const { busy, run } = useRun();
  const id = video.id;
  const total = video.n_frames;
  const [marks, setMarks] = useState<Marks | null>(null);
  const [frame, setFrame] = useState(0);
  const live = useRef({ marks: {} as Marks, frame: 0 });
  live.current = { marks: marks ?? {}, frame };

  const firstTodo = useCallback(
    (from: number, m: Marks) => {
      for (let k = 0; k < total; k++) if (!m[(from + k) % total]) return (from + k) % total;
      return null;
    },
    [total],
  );

  const load = useCallback(async () => {
    const data = await getTrainLabels(id);
    const out: Marks = {};
    for (const [i, status] of Object.entries(data.labels)) out[+i] = { status, boxes: data.boxes[i] ?? [] };
    setMarks(out);
    return out;
  }, [id]);

  useEffect(() => {
    let live = true;
    load()
      .then((m) => live && setFrame(firstTodo(0, m) ?? 0))
      .catch((e) => {
        if (!live) return;
        setMarks({});
        show(errorToast(e));
      });
    return () => {
      live = false;
    };
  }, [load, firstTodo, show]);

  const counts = useMemo(() => {
    const c = { ball: 0, negative: 0, skip: 0, done: 0, todo: 0 };
    for (const m of Object.values(marks ?? {})) {
      c.done++;
      if (m.status === "ball" || m.status === "negative" || m.status === "skip") c[m.status]++;
    }
    c.todo = Math.max(0, total - c.done);
    return c;
  }, [marks, total]);
  useEffect(() => {
    if (marks) onCounts(id, counts);
  }, [id, marks, counts, onCounts]);

  // Skipped pictures drop out of the timeline
  const kept = useMemo(() => {
    const out: number[] = [];
    for (let i = 0; i < total; i++) if (marks?.[i]?.status !== "skip") out.push(i);
    return out;
  }, [marks, total]);
  const at = nearest(kept, frame);

  const move = useCallback(
    (by: number) => {
      const i = kept[Math.min(kept.length - 1, Math.max(0, nearest(kept, live.current.frame) + by))];
      if (i !== undefined) setFrame(i);
      return i;
    },
    [kept],
  );

  /* Holding an arrow plays the clip as fast as the pictures arrive, up to 15 a second */
  const holding = useRef(0);
  const stop = useCallback(() => {
    holding.current = 0;
  }, []);
  const moveRef = useRef(move);
  moveRef.current = move;
  const keptRef = useRef(kept);
  keptRef.current = kept;
  const hold = (dir: number) => {
    if (holding.current === dir) return;
    holding.current = dir;
    move(dir);
    const run = async () => {
      if (holding.current !== dir) return;
      const start = performance.now();
      const pos = nearest(keptRef.current, live.current.frame) + dir;
      const i = keptRef.current[pos];
      if (i === undefined) return stop();
      await loadFrame(trainFrameUrl(id, i)).catch(() => undefined);
      if (holding.current !== dir) return;
      setFrame(i);
      window.setTimeout(run, Math.max(0, RUN_MS - (performance.now() - start)));
    };
    window.setTimeout(run, HOLD_MS);
  };
  useEffect(() => {
    const up = (e: KeyboardEvent) => e.key.startsWith("Arrow") && stop();
    window.addEventListener("keyup", up);
    window.addEventListener("blur", stop);
    return () => {
      stop();
      window.removeEventListener("keyup", up);
      window.removeEventListener("blur", stop);
    };
  }, [stop]);

  useEffect(() => {
    if (!marks) return;
    const dir = holding.current || 1;
    const urls = Array.from({ length: AHEAD }, (_, k) => kept[at + dir * (k + 1)])
      .filter((i) => i !== undefined)
      .map((i) => trainFrameUrl(id, i));
    preload(urls);
  }, [id, at, kept, marks]);

  /**
   * Shown at once and saved behind the scenes, in order. A picture that already
   * had a label is a correction, so stay on it to see the change.
   */
  const saving = useRef<Promise<unknown>>(Promise.resolve());
  const apply = (action: TrainAction, box: Box | null = null) => {
    if (!marks) return;
    stop();
    const i = frame;
    const fixing = !!marks[i];
    if (action === "clear" && !fixing) return;
    const after = { ...marks };
    if (action === "clear") delete after[i];
    else {
      after[i] = {
        status: action,
        boxes: box ? [[box.x + box.w / 2, box.y + box.h / 2, box.w, box.h]] : [],
      };
    }
    setMarks(after);
    if (!fixing || action === "skip") setFrame(firstTodo(i + 1, after) ?? i);
    saving.current = saving.current
      .then(() => postTrainLabel(id, i, action, box))
      .catch((e) => {
        show(errorToast(e));
        return load(); // back to what is really saved
      });
  };

  const skipStill = () =>
    void run(async () => {
      await saving.current;
      const res = await postTrainSkipStatic(id);
      const m = await load();
      setFrame(firstTodo(0, m) ?? frame);
      show({
        kind: "success",
        title: res.skipped ? `Skipped ${res.skipped} still pictures` : "Nothing to skip",
        detail: res.kept_todo ? `${res.kept_todo} left to label.` : undefined,
      });
    });

  const status = marks?.[frame]?.status ?? "";
  const done = !!marks && counts.todo === 0;
  const goOn = () => {
    const i = marks && firstTodo(frame + 1, marks);
    if (i !== null) setFrame(i);
    else if (next) onNext();
  };

  useKeys({
    ArrowRight: () => hold(1),
    ArrowLeft: () => hold(-1),
    n: () => apply("negative"),
    s: () => apply("skip"),
    " ": () => apply("skip"),
    Delete: () => apply("clear"),
    Backspace: () => apply("clear"),
    Tab: goOn,
  });

  return (
    <section className="flex min-h-0 min-w-0 flex-1 flex-col" aria-label="Label pictures">
      <div className="flex min-h-14 shrink-0 flex-wrap items-center gap-x-4 gap-y-2 border-b border-ink-600 px-4 py-2">
        <div className="min-w-0">
          <span className="font-semibold">
            <span className="inline-block first-letter:uppercase">{nameOf(video)}</span>
          </span>
          {video.outcome && video.outcome !== "uncategorized" ? (
            <span className="ml-3 text-[13px] text-paper/60">{callInfo(video.outcome).title}</span>
          ) : null}
        </div>
        <p className="text-[13px] text-paper/60 max-xl:hidden">
          Drag a box tightly around the ball. No ball? Press <kbd>N</kbd>. Can’t tell? <kbd>Space</kbd>
        </p>
        <div className="ml-auto flex gap-2">
          <Button
            size="sm"
            off={busy || (done && "Every picture is labelled")}
            title="Skip every picture in which nothing moves"
            onClick={skipStill}
          >
            <Wind size={15} /> {busy ? "Looking…" : "Skip still pictures"}
          </Button>
          <Button size="sm" look={done ? "primary" : "secondary"} off={!next && "This is the last clip to do"} onClick={onNext}>
            Next clip <SkipForward size={15} />
          </Button>
        </div>
      </div>

      <Canvas id={id} frame={frame} mark={marks?.[frame]} onBox={(b) => apply("ball", b)}>
        {done ? (
          <div className="pointer-events-none absolute inset-x-0 top-4 z-10 flex justify-center">
            <Notice tone="good" className="rise !bg-ink-900">
              <span className="font-semibold text-paper">Clip finished.</span>{" "}
              {next ? (
                <>
                  Press <kbd>Tab</kbd> for the next one.
                </>
              ) : (
                "That was the last one, so train the ball finder."
              )}
            </Notice>
          </div>
        ) : null}
      </Canvas>

      <Strip kept={kept} marks={marks ?? {}} at={at} onPick={setFrame} />
      <div className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-2 px-4 py-2.5">
        <div className="flex gap-1">
          <Button icon look="ghost" aria-label="Back one picture" title="Back one picture (←)" onClick={() => move(-1)}>
            <ChevronLeft size={20} />
          </Button>
          <Button icon look="ghost" aria-label="Forward one picture" title="Forward one picture (→)" onClick={() => move(1)}>
            <ChevronRight size={20} />
          </Button>
        </div>
        <span className="nums w-24 text-[13px] text-paper/60">
          {kept.length ? at + 1 : 0} / {kept.length}
        </span>
        <div className="flex gap-2">
          <Button off={!marks} onClick={() => apply("negative")} title="No ball in this picture (N)">
            <Ban size={16} className="text-bad" /> No ball
          </Button>
          <Button off={!marks} onClick={() => apply("skip")} title="Leave this picture out (Space)">
            <FastForward size={16} /> Skip
          </Button>
          {status ? (
            <Button look="ghost" onClick={() => apply("clear")} title="Clear this label (Delete)">
              <Eraser size={16} /> Clear
            </Button>
          ) : null}
        </div>
        <span className={cx("flex items-center gap-1.5 font-semibold", STATUS[status]?.text ?? "text-paper/55")}>
          {status ? <Check size={16} strokeWidth={3} /> : null}
          {STATUS[status]?.title ?? "Not labelled"}
        </span>
        <span className="nums ml-auto flex gap-4 text-[13px] text-paper/60">
          <span>
            <b className="text-pitch">{counts.ball}</b> ball
          </span>
          <span>
            <b className="text-bad">{counts.negative}</b> no ball
          </span>
          <span>
            <b className="text-paper">{counts.todo}</b> left
          </span>
        </span>
      </div>
    </section>
  );
}

/** Position in `sorted` of the first entry at or after `value`, or the last one. */
function nearest(sorted: number[], value: number) {
  let lo = 0;
  let hi = sorted.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid] < value) lo = mid + 1;
    else hi = mid;
  }
  return Math.max(0, lo);
}

/** The picture, taking a dragged box. Keeps the last picture up until the next is ready. */
function Canvas({
  id,
  frame,
  mark,
  onBox,
  children,
}: {
  id: string;
  frame: number;
  mark: Mark | undefined;
  onBox: (box: Box) => void;
  children?: React.ReactNode;
}) {
  const host = useRef<HTMLDivElement>(null);
  const [space, setSpace] = useState({ w: 0, h: 0 });
  const [shown, setShown] = useState<{ frame: number; src: string; aspect: number } | null>(null);
  const [broken, setBroken] = useState(false);
  const [cursor, setCursor] = useState<{ x: number; y: number } | null>(null);
  const [draft, setDraft] = useState<Box | null>(null);
  const from = useRef<{ x: number; y: number } | null>(null);

  useEffect(() => {
    const ro = new ResizeObserver(([e]) => setSpace({ w: e.contentRect.width, h: e.contentRect.height }));
    if (host.current) ro.observe(host.current);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    let wanted = true;
    const src = trainFrameUrl(id, frame);
    from.current = null;
    setDraft(null);
    loadFrame(src)
      .then((img) => {
        if (!wanted) return;
        setBroken(false);
        setShown({ frame, src, aspect: img.naturalWidth / img.naturalHeight });
      })
      .catch(() => wanted && setBroken(true));
    return () => {
      wanted = false;
    };
  }, [id, frame]);

  // A box belongs to the picture it was drawn on, never to the one still loading
  const ready = shown?.frame === frame && !broken;
  const w = shown ? Math.min(space.w, space.h * shown.aspect) : 0;
  const h = shown ? w / shown.aspect : 0;

  const point = (e: PointerEvent) => {
    const r = e.currentTarget.getBoundingClientRect();
    const clamp = (v: number) => Math.min(1, Math.max(0, v));
    return { x: clamp((e.clientX - r.left) / r.width), y: clamp((e.clientY - r.top) / r.height) };
  };
  const finish = () => {
    from.current = null;
    setDraft(null);
    if (draft && ready && draft.w >= MIN_BOX && draft.h >= MIN_BOX) onBox(draft);
  };

  const boxes = draft
    ? [draft]
    : ready
      ? (mark?.boxes ?? []).map(([cx, cy, bw, bh]) => ({ x: cx - bw / 2, y: cy - bh / 2, w: bw, h: bh }))
      : [];
  const guides = draft
    ? { x: [draft.x, draft.x + draft.w], y: [draft.y, draft.y + draft.h] }
    : cursor
      ? { x: [cursor.x], y: [cursor.y] }
      : null;
  const pct = (v: number) => `${v * 100}%`;

  return (
    <div ref={host} className="relative flex min-h-0 flex-1 items-center justify-center overflow-hidden bg-ink-950">
      {children}
      {broken ? (
        <p className="text-paper/60">This picture won’t load.</p>
      ) : shown ? (
        <div
          className="relative shrink-0 cursor-none touch-none"
          style={{ width: w, height: h }}
          onPointerDown={(e) => {
            if (e.button !== 0 || !ready) return;
            e.currentTarget.setPointerCapture(e.pointerId);
            from.current = point(e);
            setDraft({ ...from.current, w: 0, h: 0 });
          }}
          onPointerMove={(e) => {
            const p = point(e);
            setCursor(p);
            const o = from.current;
            if (o) {
              setDraft({
                x: Math.min(o.x, p.x),
                y: Math.min(o.y, p.y),
                w: Math.abs(p.x - o.x),
                h: Math.abs(p.y - o.y),
              });
            }
          }}
          onPointerUp={finish}
          onPointerCancel={() => {
            from.current = null;
            setDraft(null);
          }}
          onPointerLeave={() => !from.current && setCursor(null)}
        >
          <img src={shown.src} alt={`Picture ${shown.frame + 1}`} draggable={false} className="size-full select-none" />
          <svg className="pointer-events-none absolute inset-0 size-full overflow-visible" aria-hidden>
            {guides ? (
              // White on black, so the lines show on any picture
              ["#000", "#fff"].map((color, k) => (
                <g key={color} stroke={color} strokeDasharray="5 5" strokeDashoffset={5 * k} opacity="0.75">
                  {guides.x.map((v) => (
                    <line key={`x${v}`} x1={pct(v)} x2={pct(v)} y1="0" y2="100%" />
                  ))}
                  {guides.y.map((v) => (
                    <line key={`y${v}`} y1={pct(v)} y2={pct(v)} x1="0" x2="100%" />
                  ))}
                </g>
              ))
            ) : null}
            {boxes.map((b, i) => (
              <rect
                key={i}
                x={pct(b.x)}
                y={pct(b.y)}
                width={pct(b.w)}
                height={pct(b.h)}
                fill="#5fd68a"
                fillOpacity="0.12"
                stroke="#5fd68a"
                strokeWidth="2"
              />
            ))}
          </svg>
        </div>
      ) : (
        <p className="text-paper/55">Loading…</p>
      )}
    </div>
  );
}

/** Every picture still in play, coloured by its label. Drag to move. */
function Strip({
  kept,
  marks,
  at,
  onPick,
}: {
  kept: number[];
  marks: Marks;
  at: number;
  onPick: (frame: number) => void;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const ro = new ResizeObserver(([e]) => setWidth(e.contentRect.width));
    if (canvas.current) ro.observe(canvas.current);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const el = canvas.current;
    const ctx = el?.getContext("2d");
    if (!el || !ctx || !width) return;
    const dpr = window.devicePixelRatio || 1;
    el.width = width * dpr;
    el.height = 28 * dpr;
    const step = el.width / Math.max(1, kept.length);
    kept.forEach((i, k) => {
      ctx.fillStyle = STATUS[marks[i]?.status]?.color ?? "#1f231f";
      const x = Math.floor(k * step);
      ctx.fillRect(x, 0, Math.max(1, Math.ceil(step) - (step > 5 * dpr ? dpr : 0)), el.height);
    });
  }, [kept, marks, width]);

  const pick = (e: PointerEvent) => {
    const r = e.currentTarget.getBoundingClientRect();
    const k = Math.floor(((e.clientX - r.left) / r.width) * kept.length);
    const i = kept[Math.min(kept.length - 1, Math.max(0, k))];
    if (i !== undefined) onPick(i);
  };

  return (
    <div
      className="relative h-7 shrink-0 cursor-pointer touch-none border-y border-ink-600 bg-ink-850"
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        pick(e);
      }}
      onPointerMove={(e) => e.currentTarget.hasPointerCapture(e.pointerId) && pick(e)}
    >
      <canvas ref={canvas} className="block size-full" />
      {kept.length ? (
        <div
          className="pointer-events-none absolute -inset-y-1 w-1 -translate-x-1/2 border border-ink-900 bg-paper"
          style={{ left: `${(100 * (at + 0.5)) / kept.length}%`, width: 6 }}
        />
      ) : null}
    </div>
  );
}
