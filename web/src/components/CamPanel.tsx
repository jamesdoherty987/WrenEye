import { useEffect, useState } from "react";

function CamError({ text }: { text: string }) {
  return (
    <div
      role="alert"
      className="flex h-full w-full items-center justify-center px-6 text-center text-sm text-coral-bad"
    >
      <span className="max-w-xs">{text}</span>
    </div>
  );
}

export function CamPanel({
  label,
  src,
  active,
  onClickFrame,
  emptyText,
  error,
  fill,
  onAspect,
}: {
  label: string;
  src: string;
  active?: boolean;
  onClickFrame?: (x: number, y: number, viewW: number, viewH: number) => void;
  emptyText?: string;
  /** What's wrong with this camera; shown instead of its last picture. */
  error?: string;
  /** Fill parent height (Live/replay). Never crops — letterboxes if needed. */
  fill?: boolean;
  /** Width / height of the picture, whenever one loads. */
  onAspect?: (aspect: number) => void;
}) {
  // Hold last good frame so brief src gaps never flash empty.
  const [shown, setShown] = useState(src);
  useEffect(() => {
    if (src) setShown(src);
  }, [src]);

  const display = shown || src;

  if (fill) {
    return (
      <div
        className={`relative flex h-full min-h-0 min-w-0 flex-1 items-center justify-center overflow-hidden bg-black ${
          active ? "ring-1 ring-inset ring-amber-warn" : ""
        }`}
      >
        <div className="pointer-events-none absolute left-1.5 top-1.5 z-10 bg-black/70 px-1.5 py-0.5 font-mono text-[10px] font-semibold tracking-widest text-mist-300">
          {label}
        </div>
        {error ? (
          <CamError text={error} />
        ) : display ? (
          <img
            src={display}
            alt={label}
            // Intrinsic size + max bounds = full FOV, never object-cover crop
            className="max-h-full max-w-full object-contain"
            style={{ width: "auto", height: "auto", objectFit: "contain" }}
            draggable={false}
            onLoad={(e) => onAspect?.(e.currentTarget.naturalWidth / e.currentTarget.naturalHeight)}
            onClick={(e) => {
              if (!onClickFrame) return;
              const rect = e.currentTarget.getBoundingClientRect();
              onClickFrame(e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height);
            }}
          />
        ) : (
          <div className="px-6 text-center text-sm text-mist-500">{emptyText || "No frame"}</div>
        )}
      </div>
    );
  }

  return (
    <div
      className={`relative min-w-0 overflow-hidden border border-ink-700 bg-black aspect-video w-full ${
        active ? "ring-1 ring-inset ring-amber-warn" : ""
      }`}
    >
      <div className="pointer-events-none absolute left-1.5 top-1.5 z-10 bg-black/70 px-1.5 py-0.5 font-mono text-[10px] font-semibold tracking-widest text-mist-300">
        {label}
      </div>
      {error ? (
        <CamError text={error} />
      ) : display ? (
        <img
          src={display}
          alt={label}
          className="h-full w-full object-contain"
          style={{ objectFit: "contain" }}
          draggable={false}
          onClick={(e) => {
            if (!onClickFrame) return;
            const rect = e.currentTarget.getBoundingClientRect();
            onClickFrame(e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height);
          }}
        />
      ) : (
        <div className="flex aspect-video w-full items-center justify-center px-6 text-center text-sm text-mist-500">
          {emptyText || "No frame"}
        </div>
      )}
    </div>
  );
}
