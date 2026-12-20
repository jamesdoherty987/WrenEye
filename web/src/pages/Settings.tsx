import { useEffect, useState } from "react";
import { ApiError, getSettings, putSettings } from "../api/client";
import type { Toast } from "../types";

type Field = {
  key: string;
  label: string;
  type: "number" | "bool";
  step?: number;
  hint?: string;
};

const SECTIONS: { title: string; fields: Field[] }[] = [
  {
    title: "Cameras & goal",
    fields: [
      { key: "gaa_goal", label: "GAA goal width", type: "bool", hint: "Use standard 6.5 m goal presets" },
      { key: "baseline_m", label: "Camera spacing (m)", type: "number", step: 0.01, hint: "Prefer Setup in centimetres" },
      { key: "behind_m", label: "Behind posts (m)", type: "number", step: 0.01 },
      { key: "h_angle_deg", label: "Horizontal angle (°)", type: "number", step: 0.5 },
      { key: "v_angle_deg", label: "Vertical angle (°)", type: "number", step: 0.5 },
      { key: "ball_diameter_m", label: "Ball diameter (m)", type: "number", step: 0.01 },
    ],
  },
  {
    title: "Detection",
    fields: [
      { key: "live_imgsz", label: "Live detect size", type: "number", step: 32 },
      { key: "imgsz", label: "Quality detect size", type: "number", step: 32 },
      { key: "yolo_conf", label: "Detect confidence", type: "number", step: 0.01 },
      { key: "show_plane", label: "Show post lines on video", type: "bool" },
    ],
  },
];

export function SettingsPage({ onToast }: { onToast: (t: Omit<Toast, "id">) => void }) {
  const [values, setValues] = useState<Record<string, unknown>>({});
  const [editable, setEditable] = useState<string[]>([]);
  const [sessionActive, setSessionActive] = useState(false);
  const [busy, setBusy] = useState(false);
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});

  useEffect(() => {
    void getSettings()
      .then((data) => {
        setValues(data.settings);
        setEditable(data.editable);
        setSessionActive(data.session_active);
      })
      .catch((e) => {
        if (e instanceof ApiError) {
          onToast({ kind: "error", title: e.body.title, detail: e.body.detail, hint: e.body.hint });
        }
      });
  }, [onToast]);

  function setField(key: string, value: unknown) {
    setValues((v) => ({ ...v, [key]: value }));
    setFieldErrors((e) => {
      const next = { ...e };
      delete next[key];
      return next;
    });
  }

  async function save() {
    setBusy(true);
    setFieldErrors({});
    try {
      const updates: Record<string, unknown> = {};
      for (const key of editable) {
        if (key in values) updates[key] = values[key];
      }
      const res = await putSettings(updates);
      const msg =
        (res as { data?: { message?: string; deferred?: boolean } }).data?.message || "Saved";
      onToast({
        kind: (res as { data?: { deferred?: boolean } }).data?.deferred ? "warn" : "success",
        title: msg,
      });
    } catch (e) {
      if (e instanceof ApiError) {
        const detail = e.body.detail || "";
        const m = detail.match(/^(\w+):/);
        if (m) setFieldErrors({ [m[1]]: detail });
        onToast({ kind: "error", title: e.body.title, detail, hint: e.body.hint });
      }
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mx-auto flex w-full max-w-3xl flex-col gap-4 pb-8">
      {sessionActive ? (
        <div className="rounded-none border border-amber-warn/40 bg-amber-warn/10 px-4 py-3 text-sm text-amber-warn">
          A live session is active — changes apply next time you start watching or re-run Setup.
        </div>
      ) : null}

      {SECTIONS.map((sec) => (
        <section key={sec.title} className="panel p-4">
          <h2 className="font-display text-lg font-semibold">{sec.title}</h2>
          <div className="mt-3 grid gap-3 sm:grid-cols-2">
            {sec.fields.map((f) => (
              <div key={f.key}>
                <label className="label" htmlFor={f.key}>
                  {f.label}
                </label>
                {f.type === "bool" ? (
                  <label className="flex min-h-10 items-center gap-2 text-sm">
                    <input
                      id={f.key}
                      type="checkbox"
                      checked={Boolean(values[f.key])}
                      onChange={(e) => setField(f.key, e.target.checked)}
                    />
                    {f.hint || "Enabled"}
                  </label>
                ) : (
                  <input
                    id={f.key}
                    className={`field ${fieldErrors[f.key] ? "border-coral-bad" : ""}`}
                    type="number"
                    step={f.step}
                    value={Number(values[f.key] ?? 0)}
                    onChange={(e) => setField(f.key, e.target.value === "" ? 0 : Number(e.target.value))}
                  />
                )}
                {fieldErrors[f.key] ? (
                  <div className="mt-1 text-xs text-coral-bad">{fieldErrors[f.key]}</div>
                ) : f.hint && f.type !== "bool" ? (
                  <div className="mt-1 text-xs text-mist-500">{f.hint}</div>
                ) : null}
              </div>
            ))}
          </div>
        </section>
      ))}

      <div className="flex gap-2">
        <button className="btn-primary" disabled={busy} onClick={() => void save()}>
          Save settings
        </button>
      </div>
    </div>
  );
}
