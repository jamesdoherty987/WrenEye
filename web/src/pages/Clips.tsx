import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Check, ListChecks, Search, X } from "lucide-react";
import { getCategories, getEvents, getSaved, patchSaved, putLabel, syncManifest } from "../api/client";
import { LABELS, callInfo, normalizeCall, placeTitle } from "../callLabels";
import { ClipPlayer } from "../components/ClipPlayer";
import { Button, CallTag, Empty, Segmented, cx } from "../components/ui";
import { useKeys } from "../lib/keys";
import { errorToast, useRun, useToasts } from "../lib/toast";
import type { EventItem, TabId } from "../types";

type Kind = "saved" | "event";

const labelOf = (item: EventItem) => (item.folder === "unlabeled" ? "" : normalizeCall(item.folder));

/** Whether Scorejury agreed with the label; null while there is nothing to compare. */
function wasRight(item: EventItem): boolean | null {
  return item.call_correct ?? item.label?.call_correct ?? null;
}

function takenAt(item: EventItem) {
  const m = item.id.match(/(\d{4})(\d\d)(\d\d)_(\d\d)(\d\d)(\d\d)/);
  if (!m) return new Date(item.mtime * 1000);
  const [y, mo, d, h, mi, s] = m.slice(1).map(Number);
  return new Date(y, mo - 1, d, h, mi, s);
}

const when = (d: Date) =>
  d.toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });

const nameOf = (item: EventItem) =>
  (item.title || item.label?.title || "").trim() ||
  `Called ${callInfo(item.call || item.banner).title.toLowerCase()}`;

export function ClipsPage({ go }: { go: (tab: TabId) => void }) {
  const { show } = useToasts();
  const { busy, run } = useRun();
  const [clips, setClips] = useState<Record<Kind, EventItem[]> | null>(null);
  const [kind, setKind] = useState<Kind>("saved");
  const [search, setSearch] = useState("");
  const [folder, setFolder] = useState("all");
  const [place, setPlace] = useState("all");
  const [picked, setPicked] = useState<string | null>(null);
  const [note, setNote] = useState("");

  const refresh = useCallback(async () => {
    const [saved, event] = await Promise.all([getSaved(), getEvents()]);
    for (const items of [saved, event]) items.sort((a, b) => +takenAt(b) - +takenAt(a));
    setClips({ saved, event });
    return { saved, event };
  }, []);

  useEffect(() => {
    void refresh()
      .then((c) => {
        if (!c.saved.length && c.event.length) setKind("event");
      })
      .catch((e) => {
        setClips({ saved: [], event: [] });
        show(errorToast(e));
      });
  }, [refresh, show]);

  const all = clips?.[kind] ?? [];
  const places = useMemo(() => [...new Set(all.map((x) => x.place).filter(Boolean))].sort() as string[], [all]);
  const labelled = all.filter(labelOf).length;

  const list = useMemo(() => {
    const words = search.trim().toLowerCase();
    return all.filter(
      (x) =>
        (folder === "all" ||
          (folder === "todo" ? !labelOf(x) : folder === "wrong" ? wasRight(x) === false : labelOf(x) === folder)) &&
        (place === "all" || x.place === place) &&
        (!words || `${nameOf(x)} ${x.label?.note ?? ""} ${x.note ?? ""} ${x.place ?? ""}`.toLowerCase().includes(words)),
    );
  }, [all, folder, place, search]);

  const current = list.find((x) => x.id === picked) ?? list[0] ?? null;
  const at = current ? list.indexOf(current) : -1;

  const savedNote = current ? (current.kind === "saved" ? current.note : current.label?.note) || "" : "";
  useEffect(() => setNote(savedNote), [current?.id, savedNote]);

  const label = (id: string) => {
    if (!current || busy) return;
    const auto = normalizeCall(current.call);
    const comparable = auto && id !== "discard" && id !== "no_ball";
    const next = list[at + 1]?.id ?? list[at - 1]?.id ?? null;
    void run(async () => {
      await putLabel(current, { label: id, note, call_correct: comparable ? id === auto : null });
      await refresh();
      setPicked(next);
    });
  };

  const edit = (fields: Parameters<typeof patchSaved>[1]) =>
    current &&
    void run(async () => {
      await patchSaved(current.id, fields);
      await refresh();
    });

  const saveNote = () => {
    if (!current || note === savedNote) return;
    if (current.kind === "saved") edit({ note });
    else if (current.label) {
      const { label: was, call_correct = null } = current.label;
      void run(async () => {
        await putLabel(current, { label: was, note, call_correct });
        await refresh();
      });
    }
  };

  useKeys({
    ...Object.fromEntries(LABELS.map((l) => [l.key, () => label(l.id)])),
    s: () => label("discard"),
    "[": () => at > 0 && setPicked(list[at - 1].id),
    "]": () => at < list.length - 1 && setPicked(list[at + 1].id),
  });

  if (clips && !clips.saved.length && !clips.event.length) {
    return (
      <Empty title="No clips yet">
        <p>Every shot Scorejury calls shows up here. Save a replay from Watch to keep its video.</p>
        <Button look="primary" className="mt-5" onClick={() => go("watch")}>
          Go to Watch
        </Button>
      </Empty>
    );
  }

  return (
    <div className="flex h-full min-h-0 max-lg:h-auto max-lg:flex-col">
      <aside className="flex shrink-0 flex-col border-ink-600 max-lg:h-[44vh] max-lg:border-b lg:w-[300px] lg:border-r">
        <div className="flex flex-col gap-2 border-b border-ink-600 p-3">
          <Segmented
            size="sm"
            label="Which clips"
            options={[
              { id: "saved", title: `Saved ${clips?.saved.length ?? ""}`, hint: "Replays you chose to keep" },
              { id: "event", title: `All calls ${clips?.event.length ?? ""}`, hint: "Every call Scorejury made" },
            ]}
            value={kind}
            onChange={(k) => {
              setKind(k);
              setFolder("all");
              setPlace("all");
            }}
          />
          <div className="relative">
            <Search size={15} className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-paper/50" />
            <input
              type="search"
              aria-label="Search clips"
              placeholder="Search"
              className="field !h-9 !pl-9"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </div>
          <div className="flex gap-2">
            <select aria-label="Show" className="field !h-9 flex-1 !px-2" value={folder} onChange={(e) => setFolder(e.target.value)}>
              <option value="all">All labels</option>
              <option value="todo">Not labelled</option>
              <option value="wrong">Wrong calls</option>
              {[...LABELS.map((l) => l.id), "discard" as const].map((id) => (
                <option key={id} value={id}>
                  {callInfo(id).title}
                </option>
              ))}
            </select>
            {kind === "saved" && places.length > 1 ? (
              <select aria-label="Place" className="field !h-9 flex-1 !px-2" value={place} onChange={(e) => setPlace(e.target.value)}>
                <option value="all">All places</option>
                {places.map((p) => (
                  <option key={p} value={p}>
                    {placeTitle(p)}
                  </option>
                ))}
              </select>
            ) : null}
          </div>
        </div>

        <ul className="min-h-0 flex-1 overflow-y-auto">
          {list.map((item) => (
            <ClipRow key={item.id} item={item} on={item === current} onPick={() => setPicked(item.id)} />
          ))}
          {clips && !list.length ? <li className="px-5 py-10 text-center text-paper/60">Nothing matches.</li> : null}
        </ul>

        <div className="flex h-11 shrink-0 items-center justify-between border-t border-ink-600 px-4 text-[13px] text-paper/60">
          <span className="nums">
            {labelled} of {all.length} labelled
          </span>
          {kind === "saved" && labelled ? (
            <button
              type="button"
              className="flex items-center gap-1.5 font-semibold hover:text-paper"
              title="Add the labelled clips to the set that tools/validate_shots.py checks Scorejury against"
              onClick={() =>
                void run(async () => {
                  const { data } = await syncManifest();
                  show({
                    kind: "success",
                    title: `${data.synced} ${data.synced === 1 ? "clip" : "clips"} in the test set`,
                    detail: data.skipped ? `${data.skipped} left out: no ball, or no video.` : undefined,
                  });
                })
              }
            >
              <ListChecks size={15} /> Update test set
            </button>
          ) : null}
        </div>
      </aside>

      {current ? (
        <>
          <section className="min-h-0 min-w-0 flex-1 max-lg:h-[60vh] max-lg:flex-none" aria-label="Video">
            <Media key={`${current.kind}/${current.id}`} item={current} />
          </section>
          <aside className="flex w-full shrink-0 flex-col gap-6 overflow-y-auto border-ink-600 p-5 max-lg:border-t lg:w-[300px] lg:border-l">
            <header>
              <div className="nums text-[13px] text-paper/60">{when(takenAt(current))}</div>
              <div className="eyebrow mt-4">Scorejury said</div>
              <div className={cx("display mt-1.5 text-2xl", callInfo(current.call).text)}>{callInfo(current.call).title}</div>
              <RightOrWrong item={current} />
            </header>

            <div>
              <h2 className="label">What really happened?</h2>
              <div className="flex flex-col gap-1.5">
                {LABELS.map((l) => {
                  const on = labelOf(current) === l.id;
                  const info = callInfo(l.id);
                  return (
                    <button
                      key={l.id}
                      type="button"
                      aria-pressed={on}
                      onClick={() => label(l.id)}
                      className={cx(
                        "flex h-10 items-center gap-2.5 border px-3 text-left font-semibold transition-colors",
                        on ? "border-paper bg-paper text-ink-900" : "border-ink-500 bg-ink-800 hover:border-paper/40 hover:bg-ink-700",
                      )}
                    >
                      <span className={cx("size-2.5", info.bg)} aria-hidden />
                      {info.title}
                      {on ? <Check size={16} strokeWidth={3} className="ml-auto" /> : <kbd className="ml-auto">{l.key}</kbd>}
                    </button>
                  );
                })}
                <Button look="ghost" size="sm" onClick={() => label("discard")} title="Not useful, leave it out (S)">
                  {labelOf(current) === "discard" ? "Skipped" : "Skip this clip"}
                </Button>
              </div>
            </div>

            <div className="flex flex-col gap-4 border-t border-ink-600 pt-5">
              {current.kind === "saved" ? <Details key={current.id} item={current} onEdit={edit} /> : null}
              <div>
                <label className="label" htmlFor="clip-note">
                  Note
                </label>
                <textarea
                  id="clip-note"
                  rows={3}
                  className="field resize-y"
                  value={note}
                  onChange={(e) => setNote(e.target.value)}
                  onBlur={saveNote}
                />
              </div>
            </div>
          </aside>
        </>
      ) : clips ? (
        <div className="flex-1">
          <Empty title={all.length ? "Nothing matches" : kind === "saved" ? "Nothing saved yet" : "No calls yet"}>
            {all.length ? (
              <Button
                className="mt-3"
                onClick={() => {
                  setSearch("");
                  setFolder("all");
                  setPlace("all");
                }}
              >
                Show all clips
              </Button>
            ) : kind === "saved" ? (
              "Press Save clip on a replay to keep it here."
            ) : (
              "Calls Scorejury makes on real shots show up here."
            )}
          </Empty>
        </div>
      ) : null}
    </div>
  );
}

function ClipRow({ item, on, onPick }: { item: EventItem; on: boolean; onPick: () => void }) {
  const ref = useRef<HTMLLIElement>(null);
  useEffect(() => {
    if (on) ref.current?.scrollIntoView({ block: "nearest" });
  }, [on]);
  const label = labelOf(item);
  const right = wasRight(item);
  return (
    <li ref={ref}>
      <button
        type="button"
        aria-current={on || undefined}
        onClick={onPick}
        className={cx(
          "flex w-full flex-col gap-1 border-b border-l-[3px] border-b-ink-700 px-3.5 py-2.5 text-left -outline-offset-2 transition-colors",
          on ? "border-l-pitch bg-ink-700" : "border-l-transparent hover:bg-ink-800",
        )}
      >
        <span className="flex items-baseline justify-between gap-3">
          <span className="truncate font-semibold">{nameOf(item)}</span>
          <span className="nums shrink-0 text-[12px] text-paper/55">{when(takenAt(item))}</span>
        </span>
        <span className="flex items-center justify-between gap-3 text-[13px]">
          {label ? <CallTag call={label} /> : <span className="text-paper/55">Not labelled</span>}
          {right === false ? (
            <span className="font-semibold text-bad">Wrong call</span>
          ) : item.place && item.place !== "uncategorized" ? (
            <span className="truncate text-paper/55">{placeTitle(item.place)}</span>
          ) : null}
        </span>
      </button>
    </li>
  );
}

function RightOrWrong({ item }: { item: EventItem }) {
  const right = wasRight(item);
  if (right === null) return null;
  return (
    <div className={cx("mt-2 flex items-center gap-1.5 font-semibold", right ? "text-pitch" : "text-bad")}>
      {right ? <Check size={16} strokeWidth={3} /> : <X size={16} strokeWidth={3} />}
      {right ? "Right call" : "Wrong call"}
    </div>
  );
}

function Details({ item, onEdit }: { item: EventItem; onEdit: (f: { title?: string; place?: string }) => void }) {
  const [title, setTitle] = useState(item.title ?? "");
  const [places, setPlaces] = useState<string[]>([]);
  useEffect(() => {
    void getCategories()
      .then((c) => setPlaces(c.places))
      .catch(() => undefined);
  }, []);
  const current = item.place || "uncategorized";
  const options = [...new Set(["uncategorized", ...places, current])];
  return (
    <>
      <div>
        <label className="label" htmlFor="clip-title">
          Name
        </label>
        <input
          id="clip-title"
          className="field"
          value={title}
          onChange={(e) => setTitle(e.target.value)}
          onBlur={() => title.trim() !== (item.title ?? "") && onEdit({ title: title.trim() })}
          onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
        />
      </div>
      <div>
        <label className="label" htmlFor="clip-place">
          Place
        </label>
        <select id="clip-place" className="field" value={current} onChange={(e) => onEdit({ place: e.target.value })}>
          {options.map((p) => (
            <option key={p} value={p}>
              {placeTitle(p)}
            </option>
          ))}
        </select>
      </div>
    </>
  );
}

function Media({ item }: { item: EventItem }) {
  const folder = `/api/${item.kind === "saved" ? "saved" : "events"}/${encodeURIComponent(item.id)}/media`;
  if (item.has_video) {
    return (
      <ClipPlayer
        count={item.n_frames}
        sources={
          item.kind === "saved"
            ? [
                { src: `${folder}?which=left`, label: "Left" },
                { src: `${folder}?which=right`, label: "Right" },
              ]
            : [{ src: folder }]
        }
      />
    );
  }
  if (item.has_still && item.kind === "saved") {
    return <img src={`${folder}?which=still`} alt="Still from the clip" className="size-full bg-ink-950 object-contain" />;
  }
  return <Empty title="No video">Only the result of this call was kept.</Empty>;
}
