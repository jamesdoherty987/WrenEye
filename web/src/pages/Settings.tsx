import { useEffect, useState } from "react";
import { getSettings, putSettings } from "../api/client";
import { LensCalibration } from "../components/LensCalibration";
import { RefereeWatch } from "../components/RefereeWatch";
import { Button, Segmented, cx } from "../components/ui";
import { errorToast, useRun, useToasts } from "../lib/toast";
import type { SessionState } from "../types";

type Field = {
  key: string;
  label: string;
  help: string;
} & (
  | { type: "bool" }
  | { type: "number"; unit?: string; min: number; max: number; /** Shown value = stored × scale */ scale?: number }
);

const SECTIONS: { title: string; fields: Field[] }[] = [
  {
    title: "Goal and cameras",
    fields: [
      {
        key: "gaa_goal",
        type: "bool",
        label: "Full-size GAA goal",
        help: "Posts 6.5 m apart, lenses 5 cm behind them. Turn off to use your own measurements.",
      },
      { key: "baseline_m", type: "number", scale: 100, unit: "cm", min: 20, max: 1200, label: "Between the lenses", help: "Straight line from one lens to the other." },
      { key: "behind_m", type: "number", scale: 100, unit: "cm", min: 0, max: 50, label: "Behind the posts", help: "From the front of the posts back to the lenses." },
      { key: "ball_diameter_m", type: "number", scale: 100, unit: "cm", min: 3, max: 50, label: "Ball size", help: "Across the ball. A football is 22 cm, a sliotar about 7 cm." },
      { key: "h_angle_deg", type: "number", unit: "°", min: 5, max: 175, label: "Camera turn", help: "90° looks straight across the goal at the other post. Marking the posts fine-tunes it." },
      { key: "v_angle_deg", type: "number", unit: "°", min: 5, max: 175, label: "Camera tilt", help: "How far up the cameras look. 90° is straight up." },
    ],
  },
  {
    title: "Finding the ball",
    fields: [
      { key: "yolo_conf", type: "number", scale: 100, unit: "%", min: 1, max: 95, label: "How sure to be", help: "Lower finds faint, fast balls but makes more mistakes." },
      { key: "imgsz", type: "number", unit: "px", min: 160, max: 1280, label: "Detail when making a call", help: "Bigger is more accurate and slower." },
      { key: "live_imgsz", type: "number", unit: "px", min: 160, max: 1280, label: "Detail while watching", help: "Lower this if the picture stutters on this computer." },
      { key: "show_plane", type: "bool", label: "Draw the posts on the picture", help: "Shows where Scorejury thinks the posts and goal line are." },
    ],
  },
];

const FIELDS = SECTIONS.flatMap((s) => s.fields);
type Values = Record<string, string | boolean>;

/** Numbers stay text while they're edited, so clearing a box doesn't turn it into 0. */
function toForm(raw: Record<string, unknown>): Values {
  return Object.fromEntries(
    FIELDS.map((f) => [
      f.key,
      f.type === "bool" ? Boolean(raw[f.key]) : String(+(Number(raw[f.key]) * (f.scale ?? 1)).toFixed(3)),
    ]),
  );
}

function problem(f: Field, v: string | boolean | undefined) {
  if (f.type === "bool") return "";
  const n = Number(v);
  if (!String(v ?? "").trim() || Number.isNaN(n)) return "Enter a number";
  return n < f.min || n > f.max ? `Use ${f.min} to ${f.max}${f.unit === "°" ? "" : " "}${f.unit ?? ""}` : "";
}

export function SettingsPage({ state }: { state: SessionState | null }) {
  const { show } = useToasts();
  const { busy, run } = useRun();
  const [saved, setSaved] = useState<Values | null>(null);
  const [form, setForm] = useState<Values>({});

  useEffect(() => {
    void getSettings()
      .then(({ settings }) => {
        setSaved(toForm(settings));
        setForm(toForm(settings));
      })
      .catch((e) => show(errorToast(e)));
  }, [show]);

  const changed = saved ? FIELDS.filter((f) => form[f.key] !== saved[f.key]) : [];
  const bad = changed.filter((f) => problem(f, form[f.key]));

  // Closing the window with edits in it asks first
  useEffect(() => {
    if (!changed.length) return;
    const warn = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [changed.length]);

  const save = () =>
    run(async () => {
      const updates = Object.fromEntries(
        changed.map((f) => [f.key, f.type === "bool" ? form[f.key] : Number(form[f.key]) / (f.scale ?? 1)]),
      );
      const res = await putSettings(updates);
      if (res.data) {
        setSaved(toForm(res.data.settings));
        setForm(toForm(res.data.settings));
      }
      show({
        kind: "success",
        title: "Settings saved",
        detail: res.data?.deferred ? "They apply from the next call, or when you mark the posts again." : undefined,
      });
    });

  return (
    <div className="mx-auto flex max-w-3xl flex-col gap-10 px-5 py-10">
      <h1 className="display text-4xl">Settings</h1>
      {saved
        ? SECTIONS.map((sec) => (
            <section key={sec.title}>
              <h2 className="mb-1 text-lg font-bold">{sec.title}</h2>
              <div className="divide-y divide-ink-700 border-y border-ink-600">
                {sec.fields.map((f) => {
                  const fixed = form.gaa_goal === true && (f.key === "baseline_m" || f.key === "behind_m");
                  const err = fixed ? "" : problem(f, form[f.key]);
                  return (
                    <div key={f.key} className="flex items-center justify-between gap-6 py-4">
                      <div className="min-w-0">
                        <label htmlFor={f.key} className="font-semibold">
                          {f.label}
                        </label>
                        <p id={`${f.key}-help`} className={cx("mt-0.5 text-pretty text-[13px]", err ? "text-wide" : "text-paper/60")}>
                          {err || (fixed ? "Set by the full-size GAA goal." : f.help)}
                        </p>
                      </div>
                      {f.type === "bool" ? (
                        <Segmented
                          label={f.label}
                          className="w-28 shrink-0"
                          options={[
                            { id: "on", title: "On" },
                            { id: "off", title: "Off" },
                          ]}
                          value={form[f.key] ? "on" : "off"}
                          onChange={(v) => setForm((x) => ({ ...x, [f.key]: v === "on" }))}
                        />
                      ) : (
                        <div className="relative w-28 shrink-0">
                          <input
                            id={f.key}
                            inputMode="decimal"
                            aria-describedby={`${f.key}-help`}
                            aria-invalid={!!err}
                            disabled={fixed}
                            className={cx("field nums pr-10 disabled:opacity-40", err && "!border-wide")}
                            value={String(form[f.key] ?? "")}
                            onChange={(e) =>
                              setForm((x) => ({ ...x, [f.key]: e.target.value.replace(",", ".").replace(/[^\d.]/g, "") }))
                            }
                          />
                          <span className="pointer-events-none absolute inset-y-0 right-3 flex items-center text-paper/50">
                            {f.unit}
                          </span>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </section>
          ))
        : null}

      {changed.length ? (
        <div className="rise sticky bottom-4 z-10 flex items-center justify-between gap-4 border border-ink-500 bg-ink-800 px-5 py-3 shadow-2xl shadow-black">
          <span className="font-semibold">
            {changed.length === 1 ? "1 change" : `${changed.length} changes`} not saved
          </span>
          <div className="flex gap-2">
            <Button look="ghost" onClick={() => saved && setForm(saved)}>
              Undo
            </Button>
            <Button look="primary" off={busy || (bad.length > 0 && "Fix the highlighted boxes first")} onClick={() => void save()}>
              Save
            </Button>
          </div>
        </div>
      ) : null}

      <RefereeWatch devices={state?.referee.devices ?? 0} />
      <LensCalibration state={state} />
    </div>
  );
}
