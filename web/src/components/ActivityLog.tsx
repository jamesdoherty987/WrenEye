import { useEffect, useRef, useState } from "react";
import { Check, Copy } from "lucide-react";
import type { LogEntry } from "../types";
import { Button, Dialog, Segmented, cx } from "./ui";

const COLOR: Record<string, string> = { error: "text-bad", warn: "text-wide", action: "text-pitch" };

const time = (t: number) => new Date(t * 1000).toLocaleTimeString([], { hour12: false });

export function ActivityLog({
  logs,
  onClose,
  onClear,
}: {
  logs: LogEntry[];
  onClose: () => void;
  onClear: () => void;
}) {
  const [show, setShow] = useState<"all" | "problems">("all");
  const [copied, setCopied] = useState(false);
  const end = useRef<HTMLDivElement>(null);
  const rows = show === "all" ? logs : logs.filter((l) => l.level === "error" || l.level === "warn");

  useEffect(() => {
    end.current?.scrollIntoView({ block: "end" });
  }, [rows.length]);

  return (
    <Dialog
      title="Activity"
      className="max-w-3xl"
      onClose={onClose}
      footer={
        <>
          <Segmented
            size="sm"
            className="mr-auto"
            label="Which entries"
            options={[
              { id: "all", title: "Everything" },
              { id: "problems", title: "Problems" },
            ]}
            value={show}
            onChange={setShow}
          />
          <Button size="sm" look="ghost" off={!logs.length} onClick={onClear}>
            Clear
          </Button>
          <Button
            size="sm"
            off={!rows.length}
            onClick={async () => {
              await navigator.clipboard.writeText(
                rows
                  .map((l) => [time(l.t), l.level, l.message, l.hint, l.detail].filter(Boolean).join(" "))
                  .join("\n"),
              );
              setCopied(true);
              window.setTimeout(() => setCopied(false), 1500);
            }}
          >
            {copied ? <Check size={15} /> : <Copy size={15} />}
            {copied ? "Copied" : "Copy"}
          </Button>
        </>
      }
    >
      <ul className="h-[50vh] overflow-y-auto">
        {rows.map((l) => (
          <li key={l.id} className="flex gap-4 border-b border-ink-700 py-2 last:border-0">
            <span className="nums shrink-0 text-[13px] text-paper/50">{time(l.t)}</span>
            <div className="min-w-0 break-words">
              <span className={COLOR[l.level] ?? "text-paper/85"}>{l.message}</span>
              {l.hint ? <div className="text-[13px] text-paper/60">{l.hint}</div> : null}
            </div>
          </li>
        ))}
        {rows.length === 0 ? (
          <li className="py-16 text-center text-paper/55">
            {show === "problems" ? "No problems so far." : "Nothing has happened yet."}
          </li>
        ) : null}
        <div ref={end} />
      </ul>
    </Dialog>
  );
}
