import clips from "./clips.json";

/** The four calls, with the site's colour for each. */
export const CALLS = {
  goal: { title: "Point", color: "var(--color-pitch)" },
  wide: { title: "Wide", color: "var(--color-wide)" },
  post: { title: "Off the post", color: "var(--color-post)" },
  no_cross: { title: "Still in play", color: "var(--color-paper)" },
} as const;

export type Shot = {
  id: string;
  title: string;
  detail: string;
  call: (typeof CALLS)[keyof typeof CALLS];
  /** Seconds into the clip when the call is made. */
  callAt: number;
};

const shot = (id: keyof typeof clips, title: string, detail: string): Shot => ({
  id,
  title,
  detail,
  call: CALLS[clips[id].call as keyof typeof CALLS],
  callAt: clips[id].callAt,
});

/** Distances are what Scorejury measured in these computer-made shots. Left and right are as seen in the clip. */
export const HERO_SHOTS = [
  shot("light_sunset_point", "Point", "1.9 m inside the right post"),
  shot("out_by_8", "Wide", "7 cm outside the left post"),
  shot("hits_post_back", "Off the post", "Back out off the left upright"),
  shot("falls_short", "Still in play", "Dropped short of the line"),
];

export const TEST_SHOTS = [
  shot("fast_night", "Under floodlights", "121 km/h"),
  shot("light_rain_point", "In the rain", "62 km/h"),
  shot("slow_mist", "Through mist", "34 km/h"),
  shot("fast_close_sunset", "Into a low sun", "114 km/h"),
  shot("high_23", "Way up in cloud", "23 m over the bar"),
  shot("wide_drift", "Across a full stand", "70 km/h"),
];
