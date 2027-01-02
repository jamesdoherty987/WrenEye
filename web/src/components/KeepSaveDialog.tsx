import { useEffect, useState } from "react";
import { Plus } from "lucide-react";
import { addPlace, getCategories, postAction } from "../api/client";
import { LABELS, callInfo, normalizeCall, placeTitle } from "../callLabels";
import { useRun } from "../lib/toast";
import { Button, Dialog, cx } from "./ui";

const LAST_PLACE = "scorejury_last_place";

export function Choice({
  on,
  onClick,
  children,
  dot,
  hint,
}: {
  on: boolean;
  onClick: () => void;
  children: React.ReactNode;
  dot?: string;
  hint?: string;
}) {
  return (
    <button
      type="button"
      aria-pressed={on}
      onClick={onClick}
      className={cx(
        "flex h-9 items-center gap-2 border px-3 text-[13px] font-semibold transition-colors",
        on
          ? "border-paper bg-paper text-ink-900"
          : "border-ink-500 bg-ink-800 text-paper/80 hover:border-paper/40 hover:text-paper",
      )}
    >
      {dot ? <span className={cx("size-2 shrink-0", dot)} aria-hidden /> : null}
      {children}
      {hint ? <span className={cx("text-[11px] font-medium", on ? "text-ink-900/55" : "text-paper/45")}>{hint}</span> : null}
    </button>
  );
}

/**
 * Keep the replay on screen. Asks what really happened; whether the call was
 * right follows from that.
 */
export function KeepSaveDialog({
  call,
  example,
  onClose,
  onSaved,
}: {
  call: string;
  /** The call is a demo's known answer, so there's no verdict on it. */
  example: boolean;
  onClose: () => void;
  onSaved: (title: string, already: boolean) => void;
}) {
  const auto = normalizeCall(call);
  const { busy, run } = useRun();
  const [name, setName] = useState("");
  const [note, setNote] = useState("");
  const [truth, setTruth] = useState<string | null>(null);
  const [place, setPlace] = useState(() => localStorage.getItem(LAST_PLACE) ?? "");
  const [places, setPlaces] = useState<string[]>([]);
  const [newPlace, setNewPlace] = useState<string | null>(null);

  useEffect(() => {
    void getCategories()
      .then((c) => setPlaces(c.places))
      .catch(() => undefined);
  }, []);

  const createPlace = async () => {
    if (!newPlace?.trim()) return setNewPlace(null);
    await run(async () => {
      const res = await addPlace(newPlace.trim());
      setPlaces(res.places);
      setPlace(res.place);
      setNewPlace(null);
    });
  };

  const save = () =>
    run(async () => {
      const right = truth && auto && !example && truth !== "no_ball" ? truth === auto : null;
      const res = await postAction<{ data?: { already?: boolean } }>("keep_replay", {
        name: name.trim(),
        label: truth ?? "",
        place,
        verdict: right === null ? "unsure" : right ? "correct" : "incorrect",
        note: note.trim(),
      });
      localStorage.setItem(LAST_PLACE, place);
      onSaved(name.trim(), !!res.data?.already);
    });

  return (
    <Dialog
      title="Save this clip"
      onClose={onClose}
      footer={
        <>
          <Button look="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button look="primary" off={busy} onClick={() => void save()}>
            {busy ? "Saving…" : "Save clip"}
          </Button>
        </>
      }
    >
      <form
        className="flex flex-col gap-6"
        onSubmit={(e) => {
          e.preventDefault();
          void save();
        }}
      >
        <fieldset>
          <legend className="label">What really happened?</legend>
          <div className="flex flex-wrap gap-2">
            {LABELS.map((l) => (
              <Choice
                key={l.id}
                on={truth === l.id}
                dot={callInfo(l.id).bg}
                onClick={() => setTruth(truth === l.id ? null : l.id)}
              >
                {callInfo(l.id).title}
              </Choice>
            ))}
          </div>
          <p className="mt-2 text-[13px] text-paper/60">
            {!truth
              ? `Scorejury said ${callInfo(call).title.toLowerCase()}. Not sure? Leave this and label it later in Clips.`
              : truth === "no_ball"
                ? "Clips with no ball teach the ball finder what to ignore."
                : example
                  ? "Saved as a labelled clip."
                  : truth === auto
                    ? "Saved as a correct call."
                    : `Saved as a wrong call. Scorejury said ${callInfo(call).title.toLowerCase()}.`}
          </p>
        </fieldset>

        <fieldset>
          <legend className="label">Where was it?</legend>
          <div className="flex flex-wrap gap-2">
            {places.map((p) => (
              <Choice key={p} on={place === p} onClick={() => setPlace(place === p ? "" : p)}>
                {placeTitle(p)}
              </Choice>
            ))}
            {newPlace === null ? (
              <Button size="sm" look="ghost" className="!h-9" onClick={() => setNewPlace("")}>
                <Plus size={15} /> New place
              </Button>
            ) : (
              <input
                autoFocus
                aria-label="New place"
                className="field !h-9 !w-48"
                placeholder="Name, then Enter"
                value={newPlace}
                onChange={(e) => setNewPlace(e.target.value)}
                onBlur={() => void createPlace()}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    void createPlace();
                  } else if (e.key === "Escape") {
                    e.preventDefault();
                    setNewPlace(null);
                  }
                }}
              />
            )}
          </div>
        </fieldset>

        <div className="grid gap-4">
          <div>
            <label className="label" htmlFor="keep-name">
              Name <span className="text-paper/50">(optional)</span>
            </label>
            <input
              id="keep-name"
              className="field"
              placeholder="Near post, first half"
              value={name}
              onChange={(e) => setName(e.target.value)}
            />
          </div>
          <div>
            <label className="label" htmlFor="keep-note">
              Note <span className="text-paper/50">(optional)</span>
            </label>
            <textarea
              id="keep-note"
              rows={2}
              className="field resize-y"
              value={note}
              onChange={(e) => setNote(e.target.value)}
            />
          </div>
        </div>
        <button type="submit" hidden />
      </form>
    </Dialog>
  );
}
