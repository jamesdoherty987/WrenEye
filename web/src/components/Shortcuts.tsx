import { Dialog } from "./ui";

const GROUPS: { title: string; keys: [string[], string][] }[] = [
  {
    title: "Watch",
    keys: [
      [["D"], "Make the call, or start and stop watching"],
      [["A"], "Mark the posts"],
      [["Esc"], "Stop, cancel or close"],
    ],
  },
  {
    title: "Marking the posts",
    keys: [
      [["Z"], "Undo the last mark"],
      [["Enter"], "Save the posts"],
    ],
  },
  {
    title: "Replay",
    keys: [
      [["Space"], "Play or pause"],
      [["←", "→"], "One picture back or forward"],
      [["Home", "End"], "Start or end of the clip"],
      [["C"], "Go to the crossing"],
      [["V"], "Show or hide the drawing"],
      [["S"], "Save the clip"],
    ],
  },
  {
    title: "Clips",
    keys: [
      [["1", "–", "5"], "Label the clip and go to the next"],
      [["S"], "Skip the clip"],
      [["[", "]"], "Previous or next clip"],
    ],
  },
  {
    title: "Tests",
    keys: [
      [["Space"], "Play or pause"],
      [["C"], "Go to the crossing"],
      [["[", "]"], "Previous or next shot"],
      [["Esc"], "Back to all shots"],
    ],
  },
  {
    title: "Train",
    keys: [
      [["Drag"], "Draw a box around the ball"],
      [["N"], "No ball in this picture"],
      [["Space"], "Skip this picture"],
      [["←", "→"], "Move through pictures, hold to run"],
      [["Tab"], "Next picture to do, or next clip"],
      [["Del"], "Clear the label"],
    ],
  },
];

export function Shortcuts({ onClose }: { onClose: () => void }) {
  return (
    <Dialog title="Keyboard shortcuts" className="max-w-3xl" onClose={onClose}>
      <div className="gap-10 sm:columns-2">
        {GROUPS.map((g) => (
          <section key={g.title} className="mb-6 break-inside-avoid">
            <h3 className="eyebrow mb-2">{g.title}</h3>
            <dl className="flex flex-col gap-2">
              {g.keys.map(([keys, what]) => (
                <div key={what} className="flex items-start justify-between gap-4">
                  <dt className="text-paper/80">{what}</dt>
                  <dd className="flex shrink-0 gap-1">
                    {keys.map((k) => (k === "–" ? <span key={k}>–</span> : <kbd key={k}>{k}</kbd>))}
                  </dd>
                </div>
              ))}
            </dl>
          </section>
        ))}
      </div>
    </Dialog>
  );
}
