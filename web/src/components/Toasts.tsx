import { X } from "lucide-react";
import { useToasts } from "../lib/toast";
import { Button, cx } from "./ui";

const EDGE = { success: "border-l-pitch", warn: "border-l-wide", error: "border-l-bad", info: "border-l-post" };

export function Toasts() {
  const { toasts, dismiss } = useToasts();
  return (
    <div
      aria-live="polite"
      className="pointer-events-none fixed inset-x-4 bottom-20 z-50 flex flex-col items-center gap-2"
    >
      {toasts.map((t) => (
        <div
          key={t.id}
          role={t.kind === "error" ? "alert" : "status"}
          className={cx(
            "rise pointer-events-auto flex w-full max-w-sm items-start gap-2 border border-l-[3px] border-ink-500 bg-ink-800 py-2.5 pl-4 pr-2 shadow-xl shadow-black/50",
            EDGE[t.kind],
          )}
        >
          <div className="min-w-0 flex-1 py-0.5">
            <div className="font-semibold">{t.title}</div>
            {t.detail ? <div className="mt-0.5 break-words text-[13px] text-paper/70">{t.detail}</div> : null}
            {t.hint ? <div className="mt-0.5 text-[13px] text-paper/70">{t.hint}</div> : null}
            {t.actionLabel ? (
              <button
                type="button"
                className="mt-1.5 text-[13px] font-semibold text-pitch hover:underline"
                onClick={() => {
                  t.onAction?.();
                  dismiss(t.id);
                }}
              >
                {t.actionLabel}
              </button>
            ) : null}
          </div>
          <Button look="ghost" size="sm" icon aria-label="Dismiss" onClick={() => dismiss(t.id)}>
            <X size={16} />
          </Button>
        </div>
      ))}
    </div>
  );
}
