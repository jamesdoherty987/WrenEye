/**
 * The latest camera pictures, kept outside React state so that a new picture
 * re-renders the panel that shows it and nothing else.
 */
import { useSyncExternalStore } from "react";

export type Side = "L" | "R";

const urls: Record<Side, string> = { L: "", R: "" };
const listeners = new Set<() => void>();
let onDemand: (wanted: boolean) => void = () => undefined;

function subscribe(listener: () => void) {
  listeners.add(listener);
  if (listeners.size === 1) onDemand(true);
  return () => {
    listeners.delete(listener);
    if (listeners.size === 0) onDemand(false);
  };
}

/** Called when the first panel appears and when the last one goes. */
export function onPictureDemand(fn: (wanted: boolean) => void) {
  onDemand = fn;
  fn(listeners.size > 0);
}

export function picturesWanted() {
  return listeners.size > 0;
}

/** One message: length of the left JPEG (4 bytes), left JPEG, right JPEG. */
export function showFrames(data: ArrayBuffer) {
  const n = new DataView(data).getUint32(0);
  const parts: Record<Side, ArrayBuffer> = { L: data.slice(4, 4 + n), R: data.slice(4 + n) };
  for (const side of ["L", "R"] as const) {
    if (parts[side].byteLength === 0) continue;
    const old = urls[side];
    urls[side] = URL.createObjectURL(new Blob([parts[side]], { type: "image/jpeg" }));
    // The <img> may still be decoding the old one
    if (old) window.setTimeout(() => URL.revokeObjectURL(old), 500);
  }
  for (const listener of listeners) listener();
}

export function usePicture(side: Side) {
  return useSyncExternalStore(subscribe, () => urls[side]);
}
