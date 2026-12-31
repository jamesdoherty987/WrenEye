import { useEffect, useRef } from "react";

function isTyping(target: EventTarget | null) {
  if (target instanceof HTMLTextAreaElement || target instanceof HTMLSelectElement) return true;
  return (
    target instanceof HTMLInputElement &&
    !["range", "button", "submit", "checkbox", "radio"].includes(target.type)
  );
}

/**
 * Page shortcuts, keyed by `KeyboardEvent.key` (letters in lower case).
 * Off while typing or while a dialog is open. Space and Enter leave a button
 * that has keyboard focus alone. Only arrow keys repeat when held.
 */
export function useKeys(map: Record<string, (e: KeyboardEvent) => void>, on = true) {
  const latest = useRef(map);
  latest.current = map;
  useEffect(() => {
    if (!on) return;
    const down = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (isTyping(e.target) || document.querySelector("dialog[open]")) return;
      const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
      if (
        (key === " " || key === "Enter") &&
        e.target instanceof HTMLElement &&
        e.target.matches("button:focus-visible, a:focus-visible")
      ) {
        return;
      }
      const fn = latest.current[key];
      if (!fn) return;
      // Tab stays Tab for people who move around with it
      if (key === "Tab" && document.activeElement?.matches(":focus-visible")) return;
      e.preventDefault();
      if (e.repeat && !key.startsWith("Arrow")) return;
      // Otherwise Space also presses the button that was clicked last
      if (document.activeElement instanceof HTMLButtonElement) document.activeElement.blur();
      fn(e);
    };
    window.addEventListener("keydown", down);
    return () => window.removeEventListener("keydown", down);
  }, [on]);
}
