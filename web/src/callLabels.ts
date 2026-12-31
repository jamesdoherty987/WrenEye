/** How each call is worded and coloured. Internal codes stay goal/wide/post/no_cross. */

export type CallKey = "goal" | "wide" | "post" | "no_cross" | "no_ball" | "discard" | "short" | "no_call" | "other";

type CallInfo = { title: string; meaning: string; text: string; bg: string; /** For drawings */ hex: string };

const CALLS: Record<CallKey, CallInfo> = {
  goal: {
    title: "Point",
    meaning: "The ball crossed between the posts.",
    text: "text-pitch",
    bg: "bg-pitch",
    hex: "#5fd68a",
  },
  wide: {
    title: "Wide",
    meaning: "The ball crossed outside the posts.",
    text: "text-wide",
    bg: "bg-wide",
    hex: "#e8a645",
  },
  post: {
    title: "Off the post",
    meaning: "The ball hit a post at the line.",
    text: "text-post",
    bg: "bg-post",
    hex: "#7eb6d4",
  },
  no_cross: {
    title: "Still in play",
    meaning: "The ball wasn’t seen crossing the line.",
    text: "text-paper",
    bg: "bg-paper",
    hex: "#edf0ea",
  },
  no_ball: {
    title: "No ball",
    meaning: "Something moved, but it wasn’t a ball.",
    text: "text-paper/60",
    bg: "bg-paper/50",
    hex: "#969c94",
  },
  discard: { title: "Skipped", meaning: "", text: "text-paper/50", bg: "bg-ink-500", hex: "#434a43" },
  short: {
    title: "Too short",
    meaning: "The clip was too short for a fair call.",
    text: "text-paper/70",
    bg: "bg-paper/60",
    hex: "#969c94",
  },
  no_call: {
    title: "No call",
    meaning: "The cameras didn’t see enough of the ball to be sure.",
    text: "text-paper/70",
    bg: "bg-paper/60",
    hex: "#969c94",
  },
  other: { title: "Other", meaning: "", text: "text-paper/70", bg: "bg-paper/60", hex: "#969c94" },
};

const ALIASES: Record<string, CallKey> = {
  point: "goal",
  on_post: "post",
  onpost: "post",
  off_the_post: "post",
  no_goal: "no_cross",
  no_point: "no_cross",
  nocross: "no_cross",
  still_in_play: "no_cross",
  in_play: "no_cross",
  none: "no_cross",
  noball: "no_ball",
  empty: "no_ball",
  negative: "no_ball",
  too_short: "short",
  nocall: "no_call",
};

export function normalizeCall(raw: string | null | undefined): CallKey | "" {
  const s = (raw || "").trim().toLowerCase().replace(/[-\s]+/g, "_");
  if (s in CALLS) return s as CallKey;
  return ALIASES[s] ?? "";
}

export function callInfo(raw: string | null | undefined): CallInfo {
  const key = normalizeCall(raw);
  return key ? CALLS[key] : { ...CALLS.other, title: (raw || "").replace(/_/g, " ") || "No call" };
}

export const LABELS = [
  { id: "goal", key: "1" },
  { id: "wide", key: "2" },
  { id: "post", key: "3" },
  { id: "no_cross", key: "4" },
  { id: "no_ball", key: "5" },
] as const;

export function placeTitle(place: string | undefined) {
  if (!place || place === "uncategorized") return "No place";
  const words = place.replace(/_/g, " ");
  return words[0].toUpperCase() + words.slice(1);
}
