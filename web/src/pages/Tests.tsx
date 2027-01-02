import { useCallback, useEffect, useMemo, useState } from "react";
import { Check, Play, Square, X } from "lucide-react";
import { getTests, startTests, stopTests, testThumb, testVideo } from "../api/client";
import { GoalMap } from "../components/tests/GoalMap";
import { ShotDetail } from "../components/tests/ShotDetail";
import { Button, CallTag, Empty, Notice, Progress, cx } from "../components/ui";
import { callInfo } from "../callLabels";
import { errorToast, useToasts } from "../lib/toast";
import type { TestResult, TestRun, TestRunner, TestShot } from "../types";

type Outcome = "all" | "wrong" | "right" | "blind";
const POLL_MS = 1500;

const shotInAddress = () => location.hash.split("/")[1] ?? "";

export function runName(run: TestRun) {
  return run.name || new Date(run.started).toLocaleString(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
}

/** Made shots on a full-size pitch, and how each run of them went. */
export function TestsPage() {
  const [data, setData] = useState<{ shots: TestShot[]; runs: TestRun[]; runner: TestRunner } | null>(null);
  const [failed, setFailed] = useState(false);
  const [picked, setPicked] = useState<string | null>(null);
  const [open, setOpen] = useState(shotInAddress);
  const [group, setGroup] = useState("");
  const [look, setLook] = useState("");
  const [outcome, setOutcome] = useState<Outcome>("all");
  const [hot, setHot] = useState<string | null>(null);
  const { show } = useToasts();

  const load = useCallback(
    () =>
      getTests().then(
        (d) => {
          setData(d);
          setFailed(false);
        },
        () => setFailed(true),
      ),
    [],
  );
  useEffect(() => void load(), [load]);
  const running = !!data?.runner.running;
  useEffect(() => {
    if (!running) return;
    const t = setInterval(load, POLL_MS);
    return () => clearInterval(t);
  }, [running, load]);
  const runError = data?.runner.error;
  useEffect(() => {
    if (runError) show({ kind: "error", title: "The test run stopped", detail: runError });
  }, [runError, show]);

  useEffect(() => {
    const read = () => setOpen(shotInAddress());
    window.addEventListener("hashchange", read);
    return () => window.removeEventListener("hashchange", read);
  }, []);

  const shots = data?.shots ?? [];
  const runs = data?.runs ?? [];
  // A run of a few shots shouldn’t hide the last full one, unless it was just started
  const run = runs.find((r) => r.id === picked) ?? runs.find((r) => r.all_shots) ?? runs[0] ?? null;
  const before = run ? (runs[runs.indexOf(run) + 1] ?? null) : null;
  const results = useMemo(() => new Map(run?.results.map((r) => [r.id, r])), [run]);
  const earlier = useMemo(() => new Map(before?.results.map((r) => [r.id, r])), [before]);
  const groups = useMemo(() => [...new Set(shots.map((s) => s.group))], [shots]);
  const looks = useMemo(() => [...new Map(shots.map((s) => [s.look, s.look_title]))], [shots]);

  const listed = shots.filter((s) => {
    const r = results.get(s.id);
    if ((group && s.group !== group) || (look && s.look !== look)) return false;
    if (outcome === "all") return true;
    if (outcome === "blind") return !!s.limit;
    return !!r && !s.limit && r.right === (outcome === "right");
  });
  const filtered = !!(group || look) || outcome !== "all";

  const start = async (ids: string[] | null) => {
    try {
      const { data } = await startTests(ids);
      setPicked(data.run ?? null);
      await load();
    } catch (e) {
      show(errorToast(e));
    }
  };

  if (!data) {
    return (
      <Empty title={failed ? "The test shots didn’t load" : "Loading the test shots"}>
        {failed ? (
          <Button className="mt-3" onClick={load}>
            Try again
          </Button>
        ) : null}
      </Empty>
    );
  }
  if (!shots.length) {
    return (
      <Empty title="No test shots here">
        They belong in samples/pitch_tests. Make them with tools/render_pitch_demo.py.
      </Empty>
    );
  }

  const at = shots.findIndex((s) => s.id === open);
  if (at >= 0) {
    // Step through what was on screen, as long as this shot is part of it
    const row = listed.some((s) => s.id === open) ? listed : shots;
    const i = row.findIndex((s) => s.id === open);
    return (
      <ShotDetail
        shot={shots[at]}
        run={results.has(open) ? run : (runs.find((r) => r.results.some((x) => x.id === open)) ?? run)}
        runs={runs}
        onRun={setPicked}
        place={[i + 1, row.length]}
        prev={row[i - 1]?.id}
        next={row[i + 1]?.id}
      />
    );
  }

  const score = run?.score;
  const busy = running && run?.id === data.runner.run;
  return (
    <div className="mx-auto flex max-w-[1680px] gap-8 px-5 py-6 max-lg:flex-col xl:px-8">
      <aside className="flex shrink-0 flex-col gap-6 lg:sticky lg:top-6 lg:h-[calc(100vh-104px)] lg:w-[272px]">
        <div>
          <h1 className="display text-2xl">Pitch tests</h1>
          <p className="mt-2 text-pretty leading-relaxed text-paper/60">
            Made shots on a full-size goal, where the true flight is known. Each run tracks them all and makes the call.
          </p>
        </div>
        {busy ? (
          <div className="flex flex-col gap-2.5">
            <Progress label="Test run" value={(data.runner.done ?? 0) / (data.runner.total || 1)} />
            <div className="flex items-center justify-between">
              <span className="nums text-paper/70">
                {data.runner.done} of {data.runner.total} shots
              </span>
              <Button size="sm" look="ghost" onClick={() => void stopTests().then(load)}>
                <Square size={13} fill="currentColor" /> Stop
              </Button>
            </div>
          </div>
        ) : (
          <Button look="primary" off={running} onClick={() => start(filtered ? listed.map((s) => s.id) : null)}>
            <Play size={16} fill="currentColor" />
            {filtered ? listed.length === 1 ? "Run this shot" : `Run these ${listed.length}` : `Run all ${shots.length} shots`}
          </Button>
        )}
        <RunList runs={runs} current={run} onPick={setPicked} />
        <div className="flex min-h-[260px] flex-1 flex-col max-lg:hidden">
          <h2 className="eyebrow mb-2">Where they crossed</h2>
          <GoalMap shots={listed} results={results} hot={hot} onHot={setHot} />
        </div>
      </aside>

      <div className="min-w-0 flex-1">
        {run && score ? <Score run={run} before={before} /> : <Notice className="mb-6">No runs yet. Run the shots to see how the tracking does.</Notice>}

        <div className="sticky top-0 z-20 -mx-1 mb-5 flex flex-wrap items-center gap-x-5 gap-y-2 bg-ink-900/95 px-1 py-3">
          <Chips
            label="Result"
            value={outcome}
            onChange={(v) => setOutcome(v as Outcome)}
            options={[
              ["all", "All"],
              ["wrong", `Wrong${run ? ` ${score!.shots - score!.right}` : ""}`],
              ["right", `Right${run ? ` ${score!.right}` : ""}`],
              ["blind", "Can’t be seen"],
            ]}
          />
          <Pick label="Kind of shot" value={group} onChange={setGroup} all="Every kind of shot" options={groups.map((g) => [g, g])} />
          <Pick label="Light" value={look} onChange={setLook} all="Every light" options={looks} />
          {filtered ? (
            <button
              type="button"
              className="text-[13px] font-semibold text-paper/60 underline-offset-4 hover:text-paper hover:underline"
              onClick={() => {
                setGroup("");
                setLook("");
                setOutcome("all");
              }}
            >
              Clear
            </button>
          ) : null}
        </div>

        {listed.length ? null : (
          <Empty title={outcome === "wrong" ? "None wrong" : "Nothing matches"}>
            {outcome === "wrong" ? "Every shot here got the right call." : "Try another kind of shot or light."}
          </Empty>
        )}
        {groups.map((g) => {
          const row = listed.filter((s) => s.group === g);
          if (!row.length) return null;
          return (
            <section key={g} className="mb-9">
              <h2 className="mb-3 flex items-baseline gap-3">
                <span className="display text-base">{g}</span>
                <span className="nums text-[13px] text-paper/50">{row.length}</span>
              </h2>
              <div className="grid grid-cols-[repeat(auto-fill,minmax(250px,1fr))] gap-x-4 gap-y-6">
                {row.map((s) => (
                  <Card
                    key={s.id}
                    shot={s}
                    result={results.get(s.id)}
                    earlier={earlier.get(s.id)}
                    waiting={busy}
                    hot={hot === s.id}
                    onHot={setHot}
                  />
                ))}
              </div>
            </section>
          );
        })}
      </div>
    </div>
  );
}

function Score({ run, before }: { run: TestRun; before: TestRun | null }) {
  const s = run.score;
  const same = before && before.score.shots === s.shots ? before.score : null;
  const worst = run.results.find((r) => !r.limit && r.cross_error_cm === s.worst_cross_error_cm);
  const up = same ? s.right - same.right : 0;
  return (
    <div className="mb-3 flex flex-wrap items-end gap-x-12 gap-y-4 border-b border-ink-600 pb-6">
      <div>
        <div className="eyebrow mb-2">Right calls</div>
        <div className="display nums flex items-baseline gap-2 text-6xl">
          {s.right}
          <span className="text-2xl text-paper/45">/ {s.shots}</span>
          {up ? (
            <span className={cx("ml-2 text-lg", up > 0 ? "text-pitch" : "text-bad")}>
              {up > 0 ? "+" : "−"}
              {Math.abs(up)}
            </span>
          ) : null}
        </div>
      </div>
      <Figure title="Typical miss at the line" value={s.cross_error_cm} was={same?.cross_error_cm} />
      <Figure title="Worst miss at the line" value={s.worst_cross_error_cm} was={same?.worst_cross_error_cm} note={worst?.seen === 0 ? "only one camera saw it" : ""} />
      <Figure title="Typical miss in flight" value={s.track_error_cm} was={same?.track_error_cm} />
      <p className="ml-auto max-w-[34ch] text-pretty text-[13px] leading-relaxed text-paper/55">
        {run.finder === "model" ? "The ball was found by your trained model." : "The ball was found by its movement, because no trained model is installed."}
        {s.blind_spots ? ` ${s.blind_spots} shots the cameras can’t see are left out of the score.` : ""}
      </p>
    </div>
  );
}

function Figure({ title, value, was, note }: { title: string; value: number | null; was?: number | null; note?: string }) {
  const change = value != null && was != null ? value - was : 0;
  return (
    <div>
      <div className="eyebrow mb-2">{title}</div>
      <div className="nums flex items-baseline gap-1.5 text-2xl font-semibold">
        {value == null ? "–" : value.toFixed(1)}
        {value == null ? null : <span className="text-sm text-paper/50">cm</span>}
        {Math.abs(change) >= 0.1 ? (
          <span className={cx("text-[13px]", change < 0 ? "text-pitch" : "text-bad")}>
            {change > 0 ? "+" : "−"}
            {Math.abs(change).toFixed(1)}
          </span>
        ) : null}
        {note ? <span className="ml-1 text-[13px] font-normal text-paper/55">{note}</span> : null}
      </div>
    </div>
  );
}

function RunList({ runs, current, onPick }: { runs: TestRun[]; current: TestRun | null; onPick: (id: string) => void }) {
  if (!runs.length) return null;
  return (
    <div className="flex min-h-[150px] flex-col">
      <h2 className="eyebrow mb-2">Runs</h2>
      <ul className="max-h-[212px] min-h-0 overflow-y-auto border-y border-ink-600">
        {runs.map((r) => (
          <li key={r.id} className="border-b border-ink-700 last:border-0">
            <button
              type="button"
              aria-pressed={r.id === current?.id}
              onClick={() => onPick(r.id)}
              className={cx(
                "relative flex w-full items-center gap-3 py-2.5 pl-3 pr-2 text-left transition-colors",
                r.id === current?.id ? "bg-ink-800 before:absolute before:inset-y-0 before:left-0 before:w-[3px] before:bg-pitch" : "hover:bg-ink-850",
              )}
            >
              <span className="min-w-0 flex-1">
                <span className="block truncate font-semibold">{runName(r)}</span>
                <span className="block truncate text-[12px] text-paper/50">
                  {r.results.length < r.planned ? `${r.results.length} of ${r.planned} shots` : r.planned === 1 ? "1 shot" : `${r.planned} shots`}
                  {r.bundled ? " · came with Scorejury" : ""}
                </span>
              </span>
              <span className="nums shrink-0 font-semibold">
                {r.score.right}
                <span className="text-paper/45">/{r.score.shots}</span>
              </span>
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}

function Card({
  shot,
  result,
  earlier,
  waiting,
  hot,
  onHot,
}: {
  shot: TestShot;
  result?: TestResult;
  earlier?: TestResult;
  waiting: boolean;
  hot: boolean;
  onHot: (id: string | null) => void;
}) {
  const [near, setNear] = useState(false);
  const { trail, plane, cross } = shot.sketch;
  const pt = (p: [number, number]) => `${(p[0] * 160).toFixed(1)},${(p[1] * 90).toFixed(1)}`;
  const changed = result && earlier && !shot.limit && result.right !== earlier.right;
  const over = (on: boolean) => {
    setNear(on);
    onHot(on ? shot.id : null);
  };
  return (
    <a
      href={`#tests/${shot.id}`}
      onMouseEnter={() => over(true)}
      onMouseLeave={() => over(false)}
      onFocus={() => onHot(shot.id)}
      onBlur={() => onHot(null)}
      className="group block"
    >
      <div
        className={cx(
          "relative aspect-video overflow-hidden bg-ink-800 outline outline-2 outline-offset-2 transition-[outline-color]",
          hot ? "outline-paper/70" : "outline-transparent",
        )}
      >
        <img src={testThumb(shot.id)} alt="" loading="lazy" className="size-full object-cover" />
        {near ? (
          // The pitch view is the left part of the video
          <video src={testVideo(shot.id)} autoPlay loop muted playsInline className="absolute inset-0 size-full object-cover object-left" />
        ) : null}
        <svg viewBox="0 0 160 90" className="absolute inset-0 size-full" aria-hidden>
          {plane.every(Boolean) ? (
            <polygon points={(plane as [number, number][]).map(pt).join(" ")} fill="#5fd68a" fillOpacity="0.14" stroke="#5fd68a" strokeOpacity="0.7" strokeWidth="0.5" />
          ) : null}
          <polyline points={trail.map(pt).join(" ")} fill="none" stroke="#0a0b0a" strokeOpacity="0.45" strokeWidth="2" strokeLinejoin="round" />
          <polyline points={trail.map(pt).join(" ")} fill="none" stroke="#f2c14e" strokeWidth="1" strokeLinejoin="round" />
          {cross ? <circle cx={cross[0] * 160} cy={cross[1] * 90} r="2.6" fill="none" stroke={callInfo(shot.call).hex} strokeWidth="1.1" /> : null}
        </svg>
        <span className="absolute bottom-0 left-0 bg-ink-950/80 px-2 py-1 text-[11px] font-semibold text-paper/85">{shot.look_title}</span>
        {shot.speed_kmh ? (
          <span className="nums absolute bottom-0 right-0 bg-ink-950/80 px-2 py-1 text-[11px] font-semibold text-paper/85">{shot.speed_kmh} km/h</span>
        ) : null}
        {changed ? (
          <span className={cx("absolute right-0 top-0 px-2 py-1 text-[11px] font-bold text-ink-900", result.right ? "bg-pitch" : "bg-bad")}>
            {result.right ? "Fixed" : "Broke"}
          </span>
        ) : null}
      </div>
      <h3 className="mt-2.5 truncate font-semibold group-hover:underline group-hover:underline-offset-4">{shot.title}</h3>
      <div className="mt-1 flex min-h-5 items-center gap-2 text-[13px]">
        {result ? (
          <>
            <Verdict result={result} />
            <CallTag call={result.call} />
            {result.right && result.cross_error_cm != null ? (
              <span className="nums ml-auto text-paper/50">{result.cross_error_cm.toFixed(1)} cm off</span>
            ) : null}
            {!result.right && !shot.limit ? <span className="ml-auto truncate text-paper/50">was {callInfo(shot.call).title.toLowerCase()}</span> : null}
          </>
        ) : (
          <span className="text-paper/45">{waiting ? "Waiting" : "Not in this run"}</span>
        )}
      </div>
    </a>
  );
}

export function Verdict({ result, big }: { result: TestResult; big?: boolean }) {
  const size = big ? 18 : 13;
  if (result.limit && !result.right) {
    return <span className="border border-ink-500 px-1.5 text-[11px] font-semibold text-paper/70">Can’t be seen</span>;
  }
  return (
    <span
      title={result.right ? "Right call" : "Wrong call"}
      className={cx("grid shrink-0 place-items-center text-ink-900", big ? "size-7" : "size-[18px]", result.right ? "bg-pitch" : "bg-bad")}
    >
      {result.right ? <Check size={size} strokeWidth={3.5} aria-label="Right call" /> : <X size={size} strokeWidth={3.5} aria-label="Wrong call" />}
    </span>
  );
}

function Chips({ label, value, options, onChange }: { label: string; value: string; options: [string, string][]; onChange: (v: string) => void }) {
  return (
    <div role="group" aria-label={label} className="flex flex-wrap gap-1">
      {options.map(([id, title]) => (
        <button
          key={id}
          type="button"
          aria-pressed={value === id}
          onClick={() => onChange(id)}
          className={cx(
            "nums h-8 px-3 text-[13px] font-semibold transition-colors",
            value === id ? "bg-paper text-ink-900" : "bg-ink-800 text-paper/70 hover:bg-ink-700 hover:text-paper",
          )}
        >
          {title}
        </button>
      ))}
    </div>
  );
}

function Pick({ label, value, all, options, onChange }: { label: string; value: string; all: string; options: [string, string][]; onChange: (v: string) => void }) {
  return (
    <select aria-label={label} value={value} onChange={(e) => onChange(e.target.value)} className="field h-8 w-auto pr-7 text-[13px]">
      <option value="">{all}</option>
      {options.map(([id, title]) => (
        <option key={id} value={id}>
          {title}
        </option>
      ))}
    </select>
  );
}
