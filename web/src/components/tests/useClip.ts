import { useCallback, useEffect, useRef, useState } from "react";

/** Plays one video a known picture at a time, and says which one is showing. */
export function useClip(src: string, fps: number, frames: number) {
  const [video] = useState(() => {
    const v = document.createElement("video");
    v.muted = true;
    v.playsInline = true;
    v.preload = "auto";
    return v;
  });
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [ready, setReady] = useState(false);
  const [failed, setFailed] = useState(false);
  const [speed, setSpeed] = useState(0.5);
  const at = useRef(0);
  at.current = frame;

  useEffect(() => {
    setFrame(0);
    setReady(false);
    setFailed(false);
    video.src = src;
    video.play().catch(() => setPlaying(false));
    return () => {
      video.pause();
      video.removeAttribute("src");
      video.load();
    };
  }, [video, src]);

  useEffect(() => {
    let call = 0;
    const seen = (_: number, info: { mediaTime: number }) => {
      setReady(true);
      setFrame(Math.min(frames - 1, Math.round(info.mediaTime * fps)));
      call = video.requestVideoFrameCallback(seen);
    };
    call = video.requestVideoFrameCallback(seen);
    const sync = () => setPlaying(!video.paused && !video.ended);
    const broken = () => video.getAttribute("src") && setFailed(true);
    for (const e of ["play", "pause", "ended"]) video.addEventListener(e, sync);
    video.addEventListener("error", broken);
    return () => {
      video.cancelVideoFrameCallback(call);
      for (const e of ["play", "pause", "ended"]) video.removeEventListener(e, sync);
      video.removeEventListener("error", broken);
    };
  }, [video, fps, frames]);

  useEffect(() => {
    video.playbackRate = video.defaultPlaybackRate = speed;
  }, [video, speed]);

  const seek = useCallback(
    (f: number) => {
      video.pause();
      const next = Math.round(Math.min(frames - 1, Math.max(0, f)));
      at.current = next;
      // Aim for the middle of the picture: its edge can land on the one before
      video.currentTime = (next + 0.5) / fps;
    },
    [video, fps, frames],
  );
  const step = useCallback((d: number) => seek(at.current + d), [seek]);
  const toggle = useCallback(() => {
    if (!video.paused && !video.ended) return video.pause();
    if (at.current >= frames - 2) video.currentTime = 0;
    video.play().catch(() => {});
  }, [video, frames]);

  return { video, frame, playing, ready, failed, speed, setSpeed, seek, step, toggle };
}
